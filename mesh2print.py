#!/usr/bin/env python3
"""
mesh2print.py -- Convert Sketchfab / game-rip render meshes into watertight,
print-ready STLs. Runs headless inside Blender.

The problem this solves: game/viz assets are surface soup -- zero-thickness
panels, duplicated per-face vertices, flipped normals, interior junk, and
dozens of disconnected shells. Slicers (Bambu Studio, Prusa, Cura) need
watertight solids, so half the model silently disappears on import.

Pipeline (validated on a Project CARS 3 Porsche Taycan rip, Blender 5.1):
  1. Import (OBJ / glTF / GLB / FBX / STL / PLY autodetected by extension)
  2. Join all meshes, apply transforms
  3. Strip faces by material-name keywords (interior junk: cockpit, leather...)
  4. Weld duplicated vertices  -> reconnects the triangle soup
  5. Recalculate normals outward
  6. Scale to print size (ratio like 1:24 with unit autodetect, or target length)
  7. Lay flat (longest axis horizontal) + optional
  8. Solidify with SPIKE-PROOF settings + dimension sanity check & retry
     (naive solidify on non-manifold junctions shoots vertices to infinity)
  9. Voxel remesh -> single watertight solid (OpenVDB)
 10. Island pruning: keep the main body, drop voxel crumbs, WARN if a large
     island (e.g. a detached wheel) would be dropped
 11. Decimate (remeshed surfaces are ~2x oversampled)
 12. Ground + center, export binary STL in mm

Usage (macOS):
  /Applications/Blender.app/Contents/MacOS/Blender --background --python mesh2print.py -- \
      --input ~/Downloads/model/source/car.obj \
      --output ~/Downloads/car_print.stl \
      --scale 24

  Everything after the bare `--` goes to this script, not to Blender.

Common flags:
  --scale N             print at 1:N. Source units autodetected (m vs mm) for
                        vehicle-sized objects; override with --units m|mm.
  --target-length MM    alternative to --scale: longest dimension in mm.
  --thickness MM        solidify wall thickness (default 1.0)
  --voxel MM            remesh voxel size (default 0.3; smaller = more detail,
                        more RAM). 0.2 is a good ceiling on 32GB+ machines.
  --decimate R          post-remesh decimate ratio (default 0.5, ~lossless)
  --kill KEYWORDS       comma list of material-name substrings to delete
                        (default: common game-interior names; pass "" to keep all)
  --keep-islands N      keep the N largest disconnected islands (default 1)
  --no-lay-flat         skip auto-orientation
  --save-blend PATH     also save a .blend of the result for manual touch-up
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector

# Material-name substrings that mark not-worth-printing interior geometry.
# Tuned on racing-game exports (Project CARS, Assetto Corsa, Forza rips).
DEFAULT_KILL = [
    "cockpit", "interior", "leather", "alcantara", "carpet", "cloth",
    "stitching", "carbon_int", "gaugeglass", "gauge", "lcd", "dash",
    "seat", "mirror_skin", "_sw", "steering", "swheel", "pedal", "driver",
]

IMPORTERS = {
    ".obj":  lambda p: bpy.ops.wm.obj_import(filepath=p),
    ".gltf": lambda p: bpy.ops.import_scene.gltf(filepath=p),
    ".glb":  lambda p: bpy.ops.import_scene.gltf(filepath=p),
    ".fbx":  lambda p: bpy.ops.import_scene.fbx(filepath=p),
    ".stl":  lambda p: bpy.ops.wm.stl_import(filepath=p),
    ".ply":  lambda p: bpy.ops.wm.ply_import(filepath=p),
}


def log(msg: str) -> None:
    print(f"[mesh2print] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="mesh2print")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    scale = ap.add_mutually_exclusive_group()
    scale.add_argument("--scale", type=float, help="print at 1:N")
    scale.add_argument("--target-length", type=float, help="longest dim in mm")
    ap.add_argument("--units", choices=["auto", "m", "mm"], default="auto",
                    help="source file units when using --scale")
    ap.add_argument("--thickness", type=float, default=1.0)
    ap.add_argument("--voxel", type=float, default=0.3)
    ap.add_argument("--decimate", type=float, default=0.5)
    ap.add_argument("--weld-dist", type=float, default=1e-4)
    ap.add_argument("--kill", default=",".join(DEFAULT_KILL))
    ap.add_argument("--keep-islands", type=int, default=1)
    ap.add_argument("--island-warn-faces", type=int, default=500)
    ap.add_argument("--no-lay-flat", action="store_true")
    ap.add_argument("--save-blend", default=None)
    args = ap.parse_args(argv)
    if args.scale is None and args.target_length is None:
        args.target_length = 200.0
        log("no --scale/--target-length given, defaulting to 200mm longest dim")
    return args


# --------------------------------------------------------------------------
# Scene / import
# --------------------------------------------------------------------------

def clean_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_model(path: Path) -> bpy.types.Object:
    importer = IMPORTERS.get(path.suffix.lower())
    if importer is None:
        sys.exit(f"[mesh2print] unsupported format: {path.suffix}")
    before = set(bpy.data.objects)
    importer(str(path))
    imported = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in imported if o.type == "MESH"]
    if not meshes:
        sys.exit("[mesh2print] no mesh objects found in file")
    # Remove non-mesh imports (armatures, empties, cameras from glTF scenes)
    for o in imported:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    # Join into one object with transforms applied
    ctx = bpy.context
    ctx.view_layer.objects.active = meshes[0]
    for o in bpy.data.objects:
        o.select_set(o in meshes)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = ctx.view_layer.objects.active
    obj.name = "print_model"
    log(f"imported {len(meshes)} mesh object(s), "
        f"{len(obj.data.vertices)} verts, {len(obj.data.polygons)} faces")
    return obj


# --------------------------------------------------------------------------
# Repair steps
# --------------------------------------------------------------------------

def strip_materials(obj: bpy.types.Object, keywords: list[str]) -> int:
    if not keywords:
        return 0
    kill = {
        i for i, slot in enumerate(obj.material_slots)
        if slot.material and any(k in slot.material.name.lower() for k in keywords)
    }
    if not kill:
        return 0
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    doomed = [f for f in bm.faces if f.material_index in kill]
    n = len(doomed)
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(obj.data)
    bm.free()
    names = [obj.material_slots[i].material.name for i in sorted(kill)]
    log(f"stripped {n} faces from {len(kill)} materials: {', '.join(names[:8])}"
        + (" ..." if len(names) > 8 else ""))
    return n


def weld_and_normals(obj: bpy.types.Object, dist: float) -> dict:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    stats = {
        "verts_before": before,
        "verts_after": len(bm.verts),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
    }
    bm.to_mesh(obj.data)
    bm.free()
    log(f"welded {before} -> {stats['verts_after']} verts, "
        f"{stats['boundary_edges']} boundary edges remain (solidify handles these)")
    return stats


def scale_object(obj, args) -> None:
    dims = obj.dimensions
    longest = max(dims)
    if args.target_length is not None:
        factor = args.target_length / longest
    else:
        units = args.units
        if units == "auto":
            # Vehicle heuristic: >100 units long means source is in mm/cm-ish,
            # <100 means meters. Works for cars, bikes, furniture.
            units = "mm" if longest > 100 else "m"
            log(f"unit autodetect: longest dim {longest:.1f} -> assuming {units}")
        real_mm = longest if units == "mm" else longest * 1000.0
        factor = (real_mm / args.scale) / longest
    obj.scale = (factor,) * 3
    _apply(obj, scale=True)
    log(f"scaled x{factor:.5f} -> {_fmt_dims(obj)} mm")


def lay_flat(obj) -> None:
    """Permute axes so: longest -> Y, middle -> X, shortest -> Z (height)."""
    dims = list(obj.dimensions)
    order = sorted(range(3), key=lambda i: -dims[i])  # indices by size desc
    target = {order[0]: 1, order[1]: 0, order[2]: 2}   # src axis -> dst axis
    cols = [Vector((0, 0, 0)) for _ in range(3)]
    for src, dst in target.items():
        cols[src] = Vector([1.0 if i == dst else 0.0 for i in range(3)])
    m = Matrix((cols[0], cols[1], cols[2])).transposed().to_4x4()
    if m.to_3x3().determinant() < 0:          # keep right-handed (no mirroring)
        m = Matrix.Diagonal(Vector((-1, 1, 1))).to_4x4() @ m
    obj.data.transform(m)
    obj.data.update()
    log(f"laid flat -> {_fmt_dims(obj)} mm (L on Y, W on X, H on Z)")


def solidify(obj, thickness: float) -> None:
    """Spike-proof solidify with a dimension sanity check and one retry.

    Failure mode this guards against: on messy non-manifold junctions,
    solidify's even-thickness offset can shoot vertices out by meters,
    which the later remesh then faithfully turns into a giant blob.
    """
    before = Vector(obj.dimensions)
    for attempt, clamp in enumerate((1.0, 0.5), start=1):
        snapshot = obj.data.copy()
        mod = obj.modifiers.new("Solidify", "SOLIDIFY")
        mod.thickness = thickness
        mod.offset = 0.0
        mod.use_even_offset = False                   # even offset = spike source
        mod.nonmanifold_thickness_mode = "FIXED"
        mod.thickness_clamp = clamp
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
        growth = max(obj.dimensions[i] - before[i] for i in range(3))
        if growth <= thickness * 4 + 2.0:             # sane: grew ~wall thickness
            bpy.data.meshes.remove(snapshot)
            log(f"solidified {thickness}mm walls (attempt {attempt}, "
                f"max growth {growth:.2f}mm) -> {_fmt_dims(obj)} mm")
            return
        log(f"WARNING: solidify spiked (grew {growth:.1f}mm), retrying clamped")
        old = obj.data
        obj.data = snapshot                            # roll back and retry
        bpy.data.meshes.remove(old)
    sys.exit("[mesh2print] solidify kept spiking; try --thickness 0.8 or "
             "clean the mesh manually around reported areas")


def remesh(obj, voxel: float) -> None:
    t0 = time.time()
    mod = obj.modifiers.new("Remesh", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = voxel
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    log(f"voxel remeshed @ {voxel}mm in {time.time()-t0:.0f}s -> "
        f"{len(obj.data.polygons)} faces (watertight by construction)")


def prune_islands(obj, keep: int, warn_faces: int) -> None:
    """Keep the N largest connected components; delete voxel crumbs.

    Pure-bmesh union-find -- no operator/context juggling, headless-safe.
    Warns loudly if a dropped island is big (a detached wheel/spoiler means
    the source had a real gap; re-run with --keep-islands 2+ or bigger voxel).
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()

    parent = list(range(len(bm.verts)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in bm.edges:
        ra, rb = find(e.verts[0].index), find(e.verts[1].index)
        if ra != rb:
            parent[rb] = ra

    from collections import Counter
    face_root = {}
    comp_faces = Counter()
    for f in bm.faces:
        r = find(f.verts[0].index)
        face_root[f] = r
        comp_faces[r] += 1

    ranked = comp_faces.most_common()
    keepers = {r for r, _ in ranked[:keep]}
    dropped = ranked[keep:]
    big_drops = [(r, n) for r, n in dropped if n >= warn_faces]
    for _, n in big_drops:
        log(f"WARNING: dropping a LARGE island ({n} faces) -- if this is a "
            f"wheel/wing you wanted, re-run with --keep-islands {keep + 1} "
            f"or a larger --voxel to fuse it")
    doomed = [f for f in bm.faces if face_root[f] not in keepers]
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    log(f"islands: {len(ranked)} found, kept {min(keep, len(ranked))}, "
        f"dropped {len(dropped)} ({sum(n for _, n in dropped)} faces)")


def decimate(obj, ratio: float) -> None:
    if not 0 < ratio < 1:
        return
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.ratio = ratio
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    log(f"decimated to {len(obj.data.polygons)} faces")


def ground_and_center(obj) -> None:
    mins = Vector((1e18,) * 3)
    maxs = Vector((-1e18,) * 3)
    for c in obj.bound_box:
        wc = obj.matrix_world @ Vector(c)
        mins = Vector(map(min, mins, wc))
        maxs = Vector(map(max, maxs, wc))
    center = (mins + maxs) / 2
    obj.location.x -= center.x
    obj.location.y -= center.y
    obj.location.z -= mins.z
    _apply(obj, location=True)


def export_stl(obj, path: Path) -> None:
    for o in bpy.data.objects:
        o.select_set(o is obj)
    bpy.context.view_layer.objects.active = obj
    if hasattr(bpy.ops.wm, "stl_export"):              # Blender 4.x / 5.x
        bpy.ops.wm.stl_export(filepath=str(path), export_selected_objects=True)
    else:                                              # legacy 3.x
        bpy.ops.export_mesh.stl(filepath=str(path), use_selection=True)
    log(f"exported {path} ({path.stat().st_size / 1e6:.1f} MB)")


# --------------------------------------------------------------------------
# Helpers / main
# --------------------------------------------------------------------------

def _apply(obj, location=False, rotation=False, scale=False) -> None:
    bpy.context.view_layer.objects.active = obj
    for o in bpy.data.objects:
        o.select_set(o is obj)
    bpy.ops.object.transform_apply(location=location, rotation=rotation, scale=scale)


def _fmt_dims(obj) -> str:
    return " x ".join(f"{d:.1f}" for d in obj.dimensions)


def main() -> None:
    args = parse_args()
    in_path = Path(args.input).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve()
    if not in_path.exists():
        sys.exit(f"[mesh2print] input not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kill = [k.strip().lower() for k in args.kill.split(",") if k.strip()]

    t0 = time.time()
    clean_scene()
    obj = import_model(in_path)
    strip_materials(obj, kill)
    weld_and_normals(obj, args.weld_dist)
    scale_object(obj, args)
    if not args.no_lay_flat:
        lay_flat(obj)
    solidify(obj, args.thickness)
    remesh(obj, args.voxel)
    prune_islands(obj, args.keep_islands, args.island_warn_faces)
    decimate(obj, args.decimate)
    ground_and_center(obj)
    export_stl(obj, out_path)

    if args.save_blend:
        bp = Path(args.save_blend).expanduser().resolve()
        bpy.ops.wm.save_as_mainfile(filepath=str(bp))
        log(f"saved blend: {bp}")

    summary = {
        "output": str(out_path),
        "dimensions_mm": [round(d, 2) for d in obj.dimensions],
        "faces": len(obj.data.polygons),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("[mesh2print] DONE " + json.dumps(summary))


if __name__ == "__main__":
    main()
