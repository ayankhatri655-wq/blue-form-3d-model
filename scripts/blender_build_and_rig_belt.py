#!/usr/bin/env python3
"""
Blender 4.2 LTS (and 3.6+/4.x) headless pipeline to clean, UV-unwrap,
texture-project, rig, pose-test, render, and export the Blue Form Science
character with the glowing "BLUE" championship belt.

Designed to run inside Google Colab (free T4 GPU or CPU) after Hunyuan3D-2
generates the base sculpted .glb/.obj mesh, or locally with Blender CLI.

Usage:
  /content/blender/blender --background --python-exit-code 1 \
    --python blender_build_and_rig_belt.py -- \
    --input /content/blue_form_belt_raw.glb \
    --tex-dir /content/proj_textures \
    --out-dir /content/blue_form_out \
    --render
"""

import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Build & rig Blue Form Science belt character")
    p.add_argument("--input", required=True, help="Input .glb/.gltf/.obj mesh")
    p.add_argument("--tex-dir", required=True, help="Directory with prepared projection PNGs + meta.json")
    p.add_argument("--out-dir", default="/content/blue_form_out", help="Output directory")
    p.add_argument("--height", type=float, default=1.82, help="Normalized character height in meters")
    p.add_argument("--target-tris", type=int, default=55000, help="Target triangle count (0 = keep raw)")
    p.add_argument("--smooth-iters", type=int, default=3, help="Gentle smooth iterations (0 = off)")
    p.add_argument("--tex-size", type=int, default=2048, help="Baked PBR atlas resolution")
    p.add_argument("--mixamo-names", action="store_true", help="Use mixamorig:* bone naming")
    p.add_argument("--no-root", action="store_true", help="Omit Root bone at origin")
    p.add_argument("--outline", action="store_true", help="Add thin comic outline modifier (.blend only)")
    p.add_argument("--flip-front", action="store_true", help="Force 180-degree Z flip after auto-orient")
    p.add_argument("--belt-mode", choices=["projected", "pro3d", "hybrid"], default="projected",
                   help="projected=baked image belt, pro3d=real beveled 3D belt, hybrid=projected body + 3D 'BLUE' plaque")
    p.add_argument("--preserve-existing-tex", action="store_true",
                   help="Keep imported mesh textures/materials (e.g. from Hunyuan3DPaintPipeline)")
    p.add_argument("--force-capsule-weights", action="store_true",
                   help="Skip ARMATURE_AUTO and use strict region-aware capsule weights (prevents cross-gap bleed)")
    p.add_argument("--skip-bake", action="store_true", help="Skip baking if textures already exist")
    p.add_argument("--samples", type=int, default=28, help="Cycles CPU render samples for previews")
    p.add_argument("--render", action="store_true", help="Render verification PNGs + pose test")
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def log(msg):
    print(f"[BlueFormBelt] {msg}", flush=True)


def filter_op_kwargs(op, kwargs):
    """Keep only kwargs supported by the installed Blender version."""
    try:
        props = set(op.get_rna_type().properties.keys())
        return {k: v for k, v in kwargs.items() if k in props}
    except Exception:
        return kwargs


def get_world_verts(obj):
    n = len(obj.data.vertices)
    coords = np.empty(n * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", coords)
    coords = coords.reshape((n, 3))
    mw = np.array(obj.matrix_world, dtype=np.float32)
    hom = np.concatenate([coords, np.ones((n, 1), dtype=np.float32)], axis=1)
    return (hom @ mw.T)[:, :3]


def import_and_join(input_path):
    ext = os.path.splitext(input_path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=input_path)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=input_path)
        else:
            bpy.ops.import_scene.obj(filepath=input_path)
    else:
        raise ValueError(f"Unsupported input format: {ext}")

    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh objects found in {input_path}")

    # Remove imported non-mesh helper nodes (empties/cameras/lights)
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()

    obj = bpy.context.view_layer.objects.active
    obj.name = "BlueFormCharacter"
    obj.data.name = "BlueFormCharacterMesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def keep_largest_island(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0002)
    bpy.ops.mesh.delete_loose()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Separate loose parts and keep the largest by vertex count
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    try:
        bpy.ops.mesh.separate(type="LOOSE")
    except RuntimeError:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")

    parts = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(parts) > 1:
        parts.sort(key=lambda o: len(o.data.vertices), reverse=True)
        main_obj = parts[0]
        removed = 0
        for p in parts[1:]:
            removed += len(p.data.vertices)
            bpy.data.objects.remove(p, do_unlink=True)
        log(f"Removed {len(parts) - 1} floater island(s) ({removed} verts).")
    else:
        main_obj = parts[0]

    main_obj.name = "BlueFormCharacter"
    main_obj.data.name = "BlueFormCharacterMesh"
    bpy.ops.object.select_all(action="DESELECT")
    main_obj.select_set(True)
    bpy.context.view_layer.objects.active = main_obj
    return main_obj


def orient_and_normalize(obj, target_height=1.82, flip_front=False):
    verts = get_world_verts(obj)
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    h = max(z_max - z_min, 1e-6)

    # Auto-verify front faces -Y (toes protrude toward front -Y)
    foot_mask = verts[:, 2] < (z_min + 0.06 * h)
    if foot_mask.sum() > 10:
        fy = verts[foot_mask, 1]
        y_mid = float(0.5 * (verts[:, 1].min() + verts[:, 1].max()))
        front_ext = y_mid - float(fy.min())   # protrusion toward -Y
        back_ext = float(fy.max()) - y_mid    # protrusion toward +Y
        if front_ext < back_ext * 0.9:
            log(f"Auto-rotating 180 deg around Z (front_ext={front_ext:.4f} < back_ext={back_ext:.4f})")
            obj.rotation_euler.z += math.pi
            bpy.context.view_layer.objects.active = obj
            obj.select_set(True)
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    if flip_front:
        log("Applying manual --flip-front (180 deg around Z)")
        obj.rotation_euler.z += math.pi
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    verts = get_world_verts(obj)
    x_min, x_max = float(verts[:, 0].min()), float(verts[:, 0].max())
    y_min, y_max = float(verts[:, 1].min()), float(verts[:, 1].max())
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())

    # Center torso Y around 0 (ignore protruding toes)
    torso_mask = (verts[:, 2] > z_min + 0.45 * (z_max - z_min)) & (verts[:, 2] < z_min + 0.78 * (z_max - z_min))
    if torso_mask.sum() > 50:
        y_center = float(0.5 * (verts[torso_mask, 1].min() + verts[torso_mask, 1].max()))
    else:
        y_center = float(0.5 * (y_min + y_max))

    x_center = float(0.5 * (x_min + x_max))
    scale = target_height / max(z_max - z_min, 1e-6)

    new_coords = np.empty_like(verts)
    new_coords[:, 0] = (verts[:, 0] - x_center) * scale
    new_coords[:, 1] = (verts[:, 1] - y_center) * scale
    new_coords[:, 2] = (verts[:, 2] - z_min) * scale

    obj.matrix_world = Matrix.Identity(4)
    obj.data.vertices.foreach_set("co", new_coords.reshape(-1))
    obj.data.update()
    log(
        f"Normalized mesh: {len(obj.data.vertices):,} verts, {len(obj.data.polygons):,} faces, "
        f"height={target_height:.2f}m, width={float(new_coords[:,0].max()-new_coords[:,0].min()):.3f}m"
    )


def smooth_and_decimate(obj, smooth_iters=3, target_tris=55000):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    if smooth_iters > 0:
        sm = obj.modifiers.new(name="GentleSmooth", type="LAPLACIANSMOOTH")
        sm.lambda_factor = 0.30
        sm.lambda_border = 0.0
        sm.iterations = smooth_iters
        sm.use_volume_preserve = True
        sm.use_normalized = True
        bpy.ops.object.modifier_apply(modifier=sm.name)
        log(f"Applied volume-preserving Laplacian Smooth ({smooth_iters} iters).")

    # Approximate triangle count
    tri_count = sum(max(len(p.vertices) - 2, 1) for p in obj.data.polygons)
    if target_tris > 0 and tri_count > target_tris * 1.05:
        ratio = float(target_tris) / float(tri_count)
        dec = obj.modifiers.new(name="RigDecimate", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.05, min(1.0, ratio))
        dec.use_collapse_triangulate = False
        bpy.ops.object.modifier_apply(modifier=dec.name)
        new_tris = sum(max(len(p.vertices) - 2, 1) for p in obj.data.polygons)
        log(f"Decimated mesh: {tri_count:,} -> {new_tris:,} tris (ratio={ratio:.3f}).")

    # Re-ground bottom cleanly at Z=0
    verts = get_world_verts(obj)
    z_min = float(verts[:, 2].min())
    if abs(z_min) > 1e-5:
        verts[:, 2] -= z_min
        obj.data.vertices.foreach_set("co", verts.reshape(-1))
        obj.data.update()

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()


def x_clusters(verts_slice, gap_thresh):
    """Split a Z-slice of vertices into sorted X clusters separated by gaps > gap_thresh."""
    if len(verts_slice) < 4:
        return []
    order = np.argsort(verts_slice[:, 0])
    sv = verts_slice[order]
    xs = sv[:, 0]
    diffs = np.diff(xs)
    splits = np.where(diffs > gap_thresh)[0] + 1
    groups = np.split(sv, splits)
    return [g for g in groups if len(g) >= max(4, int(len(verts_slice) * 0.015))]


def compute_landmarks(obj, belt_meta):
    """Measure joint positions directly from the actual 3D mesh cross-sections."""
    verts = get_world_verts(obj)
    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    h = z_max - z_min
    x_min = float(verts[:, 0].min())
    x_max = float(verts[:, 0].max())

    def slice_at(zn, tol=0.012):
        zc = z_min + zn * h
        m = np.abs(verts[:, 2] - zc) <= tol * h
        return verts[m]

    def centroid_xy(arr):
        return (float(arr[:, 0].mean()), float(arr[:, 1].mean()))

    # 1. Find crotch_z (highest Z where 2 leg clusters are cleanly separated near X=0)
    crotch_z_n = 0.42
    for zn in np.linspace(0.28, 0.49, 43):
        cl = x_clusters(slice_at(zn, 0.008), gap_thresh=0.018 * h)
        if len(cl) >= 2:
            # Check there's a gap straddling X=0
            has_mid = any(c1[:, 0].max() < 0.015 * h and c2[:, 0].min() > -0.015 * h
                          for c1, c2 in zip(cl[:-1], cl[1:]))
            if has_mid:
                crotch_z_n = float(zn)

    # 2. Find armpit_z and torso_half_x around belt height
    armpit_z_n = 0.67
    hand_bottom_z_n = 0.43
    arm_gap_samples = []
    for zn in np.linspace(0.38, 0.74, 73):
        cl = x_clusters(slice_at(zn, 0.007), gap_thresh=0.016 * h)
        if len(cl) >= 3:
            # Verify a center torso cluster and outer left/right clusters
            cl_mid = [c for c in cl if c[:, 0].min() < 0 and c[:, 0].max() > 0]
            if cl_mid:
                arm_gap_samples.append((float(zn), cl_mid[0]))
    if arm_gap_samples:
        hand_bottom_z_n = arm_gap_samples[0][0]
        armpit_z_n = arm_gap_samples[-1][0]

    # Belt Z center from image detection (fallback to waist band above crotch)
    belt_v_min = float(belt_meta.get("belt_v_min", 0.45))
    belt_v_max = float(belt_meta.get("belt_v_max", 0.60))
    belt_v_mid = 0.5 * (belt_v_min + belt_v_max)

    # Measure torso half-width at belt height from the central cluster
    belt_candidates = [cm for zn, cm in arm_gap_samples if belt_v_min <= zn <= belt_v_max]
    if belt_candidates:
        torso_half_x = max(float(np.abs(cm[:, 0]).max()) for cm in belt_candidates)
    else:
        torso_half_x = 0.115 * h

    # 3. Find neck_z (narrowest horizontal span in upper body)
    neck_z_n = 0.88
    best_w = 1e9
    for zn in np.linspace(0.81, 0.93, 25):
        sl = slice_at(zn, 0.008)
        if len(sl) < 10:
            continue
        w = float(sl[:, 0].max() - sl[:, 0].min())
        if w < best_w:
            best_w = w
            neck_z_n = float(zn)

    # Head base / chin is slightly above narrowest neck center
    head_base_z_n = min(0.915, neck_z_n + 0.015)

    # 4. Trace torso centerlines
    def mid_xy_at(zn):
        sl = slice_at(zn, 0.012)
        m = np.abs(sl[:, 0]) < min(torso_half_x * 0.95, 0.10 * h)
        if m.sum() >= 5:
            return (0.0, float(sl[m, 1].mean()))
        return (0.0, 0.0)

    hips_z_n = max(crotch_z_n + 0.04, 0.455)
    spine_z_n = hips_z_n + 0.075
    spine1_z_n = spine_z_n + 0.085
    chest_z_n = max(spine1_z_n + 0.07, armpit_z_n + 0.01)
    neck_base_z_n = min(neck_z_n - 0.035, 0.83)
    shoulder_z_n = min(0.80, neck_base_z_n - 0.025)

    hips_xy = mid_xy_at(hips_z_n)
    spine_xy = mid_xy_at(spine_z_n)
    spine1_xy = mid_xy_at(spine1_z_n)
    chest_xy = mid_xy_at(chest_z_n)
    neck_base_xy = mid_xy_at(neck_base_z_n)
    head_base_xy = mid_xy_at(head_base_z_n)
    head_top_sl = slice_at(0.97, 0.025)
    head_top_y = float(head_top_sl[:, 1].mean()) if len(head_top_sl) >= 5 else head_base_xy[1]

    # Belt front-center position (just inside front surface of belt)
    belt_sl = slice_at(belt_v_mid, 0.018)
    belt_mid = belt_sl[np.abs(belt_sl[:, 0]) < torso_half_x * 0.7]
    if len(belt_mid) >= 10:
        belt_y = float(np.percentile(belt_mid[:, 1], 18))
    else:
        belt_y = -0.09 * h

    # 5. Trace arms (L = +X, R = -X)
    def trace_arm(side):
        def arm_pt(zn, fallback_x_frac):
            zc = z_min + zn * h
            sl = slice_at(zn, 0.010)
            cl = x_clusters(sl, gap_thresh=0.015 * h)
            outer = [c for c in cl if (c[:, 0].mean() * side) > 0.085 * h]
            if len(cl) >= 3 and outer:
                target = max(outer, key=lambda c: c[:, 0].mean() * side)
                cx, cy = centroid_xy(target)
                return [cx, cy, zc]
            # Above armpit (shoulder joint): use outer lateral band
            band = sl[(sl[:, 0] * side) > (torso_half_x * 0.85)]
            if len(band) >= 6:
                cx = float(side * np.percentile(np.abs(band[:, 0]), 65))
                cy = float(band[:, 1].mean())
                return [cx, cy, zc]
            return [side * fallback_x_frac * h, 0.0, zc]

        # Measure hand/wrist heights relative to detected arm bottom
        arm_span = max(shoulder_z_n - hand_bottom_z_n, 0.25)
        elbow_z_n = shoulder_z_n - 0.43 * arm_span
        wrist_z_n = shoulder_z_n - 0.78 * arm_span
        hand_tip_z_n = max(hand_bottom_z_n + 0.008, shoulder_z_n - 0.96 * arm_span)

        # Refine shoulder X strictly inside deltoid outer mass
        sh_sl = slice_at(shoulder_z_n - 0.015, 0.014)
        sh_side = sh_sl[(sh_sl[:, 0] * side) > 0.05 * h]
        if len(sh_side) >= 10:
            sh_max_x = float(np.max(np.abs(sh_side[:, 0])))
            sh_x = side * sh_max_x * 0.72
            sh_y = float(sh_side[np.abs(sh_side[:, 0]) > sh_max_x * 0.55, 1].mean())
        else:
            sh_x, sh_y = side * 0.125 * h, 0.0

        shoulder = [sh_x, sh_y, z_min + (shoulder_z_n - 0.01) * h]
        elbow = arm_pt(elbow_z_n, 0.165)
        wrist = arm_pt(wrist_z_n, 0.175)
        hand_tip = arm_pt(hand_tip_z_n, 0.178)
        clav_head = [side * 0.032 * h, float(chest_xy[1]), z_min + (shoulder_z_n + 0.005) * h]
        return {
            "clavicle_head": clav_head,
            "shoulder": shoulder,
            "elbow": elbow,
            "wrist": wrist,
            "hand_tip": hand_tip,
        }

    # 6. Trace legs (L = +X, R = -X)
    def trace_leg(side):
        def leg_pt(zn, fallback_x_frac):
            zc = z_min + zn * h
            sl = slice_at(zn, 0.010)
            s = sl[(sl[:, 0] * side) > 0.008 * h]
            if len(s) >= 8:
                cx, cy = centroid_xy(s)
                return [cx, cy, zc]
            return [side * fallback_x_frac * h, 0.0, zc]

        knee_z_n = 0.275
        ankle_z_n = 0.048
        hip_pt = leg_pt(max(crotch_z_n + 0.04, 0.45), 0.068)
        knee_pt = leg_pt(knee_z_n, 0.072)
        ankle_pt = leg_pt(ankle_z_n, 0.095)

        # Foot ball & toe tip from bottom 4% slice
        foot_sl = verts[(verts[:, 2] < z_min + 0.04 * h) & ((verts[:, 0] * side) > 0.02 * h)]
        if len(foot_sl) >= 12:
            toe_y = float(np.percentile(foot_sl[:, 1], 4))
            heel_y = float(np.percentile(foot_sl[:, 1], 95))
            ball_y = heel_y + 0.68 * (toe_y - heel_y)
            foot_x = float(foot_sl[:, 0].mean())
        else:
            foot_x = ankle_pt[0]
            ball_y = -0.065 * h
            toe_y = -0.095 * h

        return {
            "hip": hip_pt,
            "knee": knee_pt,
            "ankle": ankle_pt,
            "ball": [foot_x, ball_y, z_min + 0.014 * h],
            "toe": [foot_x, toe_y, z_min + 0.010 * h],
        }

    landmarks = {
        "bounds": {
            "x_min": x_min,
            "x_max": x_max,
            "z_min": z_min,
            "z_max": z_max,
            "height": h,
        },
        "crotch_z_n": crotch_z_n,
        "armpit_z_n": armpit_z_n,
        "hand_bottom_z_n": hand_bottom_z_n,
        "neck_z_n": neck_z_n,
        "torso_half_x_at_belt": torso_half_x,
        "belt_v_min": belt_v_min,
        "belt_v_max": belt_v_max,
        "belt_anchor": [0.0, belt_y, z_min + belt_v_mid * h],
        "Hips": [0.0, hips_xy[1], z_min + hips_z_n * h],
        "Spine": [0.0, spine_xy[1], z_min + spine_z_n * h],
        "Spine1": [0.0, spine1_xy[1], z_min + spine1_z_n * h],
        "Chest": [0.0, chest_xy[1], z_min + chest_z_n * h],
        "Neck": [0.0, neck_base_xy[1], z_min + neck_base_z_n * h],
        "Head": [0.0, head_base_xy[1], z_min + head_base_z_n * h],
        "HeadTop": [0.0, head_top_y, z_max],
        "L_arm": trace_arm(1.0),
        "R_arm": trace_arm(-1.0),
        "L_leg": trace_leg(1.0),
        "R_leg": trace_leg(-1.0),
    }
    log(
        f"Landmarks detected: crotch={crotch_z_n:.3f}, armpit={armpit_z_n:.3f}, "
        f"neck={neck_z_n:.3f}, belt_v=[{belt_v_min:.3f},{belt_v_max:.3f}], "
        f"torso_half_x={torso_half_x:.3f}m"
    )
    return landmarks


def load_image(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def make_bake_target(name, size, colorspace="sRGB"):
    img = bpy.data.images.new(name=name, width=size, height=size, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    return img


def configure_cycles_cpu(scene, samples=4):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 2


def unwrap_and_bake_textures(obj, landmarks, tex_dir, out_dir, tex_size=2048, skip_bake=False, skip_back_strap=False):
    tex_out = os.path.join(out_dir, "textures")
    os.makedirs(tex_out, exist_ok=True)
    albedo_path = os.path.join(tex_out, "blue_form_albedo.png")
    orm_path = os.path.join(tex_out, "blue_form_orm.png")
    emissive_path = os.path.join(tex_out, "blue_form_emission.png")
    bump_path = os.path.join(tex_out, "blue_form_bump.png")

    if skip_bake and all(os.path.exists(p) for p in (albedo_path, orm_path, emissive_path, bump_path)):
        log("Skipping bake — reusing existing textures.")
        return albedo_path, orm_path, emissive_path, bump_path

    # Smart UV project
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    else:
        obj.data.uv_layers[0].name = "UVMap"
    obj.data.uv_layers.active_index = 0
    obj.data.uv_layers[0].active = True
    obj.data.uv_layers[0].active_render = True

    log(f"Running Smart UV Project + island packing on {len(obj.data.polygons):,} faces...")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008, scale_to_bounds=False)
    bpy.ops.uv.pack_islands(margin=0.006)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Build temporary orthographic projection bake material
    b = landmarks["bounds"]
    x_min, x_max = b["x_min"], b["x_max"]
    z_min, z_max = b["z_min"], b["z_max"]
    x_span = max(x_max - x_min, 1e-5)
    z_span = max(z_max - z_min, 1e-5)
    torso_half_x = landmarks["torso_half_x_at_belt"] * 1.07

    mat = bpy.data.materials.new("TempBakeProjection")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (1100, 0)
    emit_node = nt.nodes.new("ShaderNodeEmission")
    emit_node.location = (880, 0)
    emit_node.inputs["Strength"].default_value = 1.0
    nt.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1200, 100)
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_pos.location = (-980, 220)
    sep_nrm = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_nrm.location = (-980, -140)
    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    nt.links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    # Orthographic UV mapping: u = (X - x_min)/(x_max - x_min), v = (Z - z_min)/(z_max - z_min)
    map_u = nt.nodes.new("ShaderNodeMapRange")
    map_u.location = (-740, 320)
    map_u.clamp = True
    map_u.inputs["From Min"].default_value = x_min
    map_u.inputs["From Max"].default_value = x_max
    map_u.inputs["To Min"].default_value = 0.0
    map_u.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_pos.outputs["X"], map_u.inputs["Value"])

    map_v = nt.nodes.new("ShaderNodeMapRange")
    map_v.location = (-740, 120)
    map_v.clamp = True
    map_v.inputs["From Min"].default_value = z_min
    map_v.inputs["From Max"].default_value = z_max
    map_v.inputs["To Min"].default_value = 0.0
    map_v.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_pos.outputs["Z"], map_v.inputs["Value"])

    comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
    comb_uv.location = (-500, 220)
    nt.links.new(map_u.outputs["Result"], comb_uv.inputs["X"])
    nt.links.new(map_v.outputs["Result"], comb_uv.inputs["Y"])

    # Smooth front/back blend based on Normal.Y (-Y = front, +Y = back)
    # fac = 0 -> front, fac = 1 -> back
    fb_map = nt.nodes.new("ShaderNodeMapRange")
    fb_map.location = (-500, -140)
    fb_map.clamp = True
    fb_map.interpolation_type = "SMOOTHSTEP"
    fb_map.inputs["From Min"].default_value = -0.18
    fb_map.inputs["From Max"].default_value = 0.22
    fb_map.inputs["To Min"].default_value = 0.0
    fb_map.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_nrm.outputs["Y"], fb_map.inputs["Value"])

    # Central torso X mask so belt metals/glow/strap never paint onto forearms/hands!
    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    abs_x.location = (-740, -340)
    nt.links.new(sep_pos.outputs["X"], abs_x.inputs[0])

    torso_mask = nt.nodes.new("ShaderNodeMapRange")
    torso_mask.location = (-500, -360)
    torso_mask.clamp = True
    torso_mask.inputs["From Min"].default_value = torso_half_x
    torso_mask.inputs["From Max"].default_value = torso_half_x + 0.025
    torso_mask.inputs["To Min"].default_value = 1.0
    torso_mask.inputs["To Max"].default_value = 0.0
    nt.links.new(abs_x.outputs["Value"], torso_mask.inputs["Value"])

    # Load prepared front/back projection textures
    front_alb_img = load_image(os.path.join(tex_dir, "front_albedo.png"), "sRGB")
    back_alb_body_img = load_image(os.path.join(tex_dir, "back_albedo_nostrap.png"), "sRGB")
    back_alb_img = back_alb_body_img if skip_back_strap else load_image(os.path.join(tex_dir, "back_albedo.png"), "sRGB")
    front_orm_img = load_image(os.path.join(tex_dir, "front_orm.png"), "Non-Color")
    back_orm_img = load_image(os.path.join(tex_dir, "back_orm.png"), "Non-Color")
    front_emi_img = load_image(os.path.join(tex_dir, "front_emission.png"), "sRGB")
    back_emi_img = load_image(os.path.join(tex_dir, "back_emission.png"), "sRGB")
    front_bmp_img = load_image(os.path.join(tex_dir, "front_bump.png"), "Non-Color")

    def make_tex(img, loc):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.location = loc
        n.image = img
        n.extension = "EXTEND"
        nt.links.new(comb_uv.outputs["Vector"], n.inputs["Vector"])
        return n

    tex_f_alb = make_tex(front_alb_img, (-180, 460))
    tex_b_alb_strap = make_tex(back_alb_img, (-180, 210))
    tex_b_alb_body = make_tex(back_alb_body_img, (-180, -30))
    tex_f_orm = make_tex(front_orm_img, (-180, -290))
    tex_b_orm = make_tex(back_orm_img, (-180, -520))
    tex_f_emi = make_tex(front_emi_img, (-180, -760))
    tex_b_emi = make_tex(back_emi_img, (-180, -980))
    tex_f_bmp = make_tex(front_bmp_img, (-180, -1200))

    def make_mix(fac_socket, a_socket, b_socket, loc):
        m = nt.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.clamp_factor = True
        m.location = loc
        # In Blender 4.x ShaderNodeMix has duplicate socket names ("A","B","Result")
        # for FLOAT/VECTOR/RGBA, so always grab sockets by type explicitly!
        fac_in = next(s for s in m.inputs if s.name == "Factor" and s.type == "VALUE")
        rgba_ins = [s for s in m.inputs if s.type == "RGBA"]
        rgba_out = next(s for s in m.outputs if s.type == "RGBA")
        nt.links.new(fac_socket, fac_in)
        nt.links.new(a_socket, rgba_ins[0])
        nt.links.new(b_socket, rgba_ins[1])
        return rgba_out

    # Back albedo mixes strap strictly on central torso, body-only on arms!
    mix_back_alb = make_mix(torso_mask.outputs["Result"], tex_b_alb_body.outputs["Color"], tex_b_alb_strap.outputs["Color"], (180, 120))
    mix_alb_fb = make_mix(fb_map.outputs["Result"], tex_f_alb.outputs["Color"], mix_back_alb, (460, 260))

    # Clean solid side-profile fallback color (eliminates ALL black stripes & smeared edge pixels where |n.y| is small!)
    def srgb_hex_lin(h):
        h = h.lstrip("#")
        def c(v):
            return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        return (c(int(h[0:2], 16) / 255.0), c(int(h[2:4], 16) / 255.0), c(int(h[4:6], 16) / 255.0), 1.0)

    def make_band_mask(val_sock, lo, hi, loc):
        g1 = nt.nodes.new("ShaderNodeMapRange")
        g1.location = (loc[0], loc[1] + 80)
        g1.clamp = True
        g1.inputs["From Min"].default_value = lo - 0.004
        g1.inputs["From Max"].default_value = lo + 0.004
        g1.inputs["To Min"].default_value = 0.0
        g1.inputs["To Max"].default_value = 1.0
        nt.links.new(val_sock, g1.inputs["Value"])
        g2 = nt.nodes.new("ShaderNodeMapRange")
        g2.location = (loc[0], loc[1] - 80)
        g2.clamp = True
        g2.inputs["From Min"].default_value = hi - 0.004
        g2.inputs["From Max"].default_value = hi + 0.004
        g2.inputs["To Min"].default_value = 1.0
        g2.inputs["To Max"].default_value = 0.0
        nt.links.new(val_sock, g2.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.location = (loc[0] + 180, loc[1])
        nt.links.new(g1.outputs["Result"], mul.inputs[0])
        nt.links.new(g2.outputs["Result"], mul.inputs[1])
        return mul.outputs["Value"]

    abs_ny = nt.nodes.new("ShaderNodeMath")
    abs_ny.operation = "ABSOLUTE"
    abs_ny.location = (180, 520)
    nt.links.new(sep_nrm.outputs["Y"], abs_ny.inputs[0])

    side_fac = nt.nodes.new("ShaderNodeMapRange")
    side_fac.location = (360, 520)
    side_fac.clamp = True
    side_fac.interpolation_type = "SMOOTHSTEP"
    side_fac.inputs["From Min"].default_value = 0.14
    side_fac.inputs["From Max"].default_value = 0.44
    side_fac.inputs["To Min"].default_value = 1.0
    side_fac.inputs["To Max"].default_value = 0.0
    nt.links.new(abs_ny.outputs["Value"], side_fac.inputs["Value"])

    skin_rgb = nt.nodes.new("ShaderNodeRGB")
    skin_rgb.location = (180, 740)
    skin_rgb.outputs["Color"].default_value = srgb_hex_lin("#1B6FE8")
    shorts_rgb = nt.nodes.new("ShaderNodeRGB")
    shorts_rgb.location = (180, 880)
    shorts_rgb.outputs["Color"].default_value = srgb_hex_lin("#4E5259")
    wrap_rgb = nt.nodes.new("ShaderNodeRGB")
    wrap_rgb.location = (180, 1020)
    wrap_rgb.outputs["Color"].default_value = srgb_hex_lin("#40444B")

    # Region masks in normalized Z [0..1]
    shorts_z = make_band_mask(map_v.outputs["Result"], 0.258, 0.548, (-180, 860))
    shorts_m = nt.nodes.new("ShaderNodeMath")
    shorts_m.operation = "MULTIPLY"
    shorts_m.location = (10, 860)
    nt.links.new(shorts_z, shorts_m.inputs[0])
    nt.links.new(torso_mask.outputs["Result"], shorts_m.inputs[1])

    inv_torso = nt.nodes.new("ShaderNodeMath")
    inv_torso.operation = "SUBTRACT"
    inv_torso.location = (-180, 1080)
    inv_torso.inputs[0].default_value = 1.0
    nt.links.new(torso_mask.outputs["Result"], inv_torso.inputs[1])

    wrap_z = make_band_mask(map_v.outputs["Result"], 0.452, 0.506, (-180, 1220))
    wrap_m = nt.nodes.new("ShaderNodeMath")
    wrap_m.operation = "MULTIPLY"
    wrap_m.location = (10, 1180)
    nt.links.new(wrap_z, wrap_m.inputs[0])
    nt.links.new(inv_torso.outputs["Value"], wrap_m.inputs[1])

    side_skin_shorts = make_mix(shorts_m.outputs["Value"], skin_rgb.outputs["Color"], shorts_rgb.outputs["Color"], (380, 840))
    clean_side_col = make_mix(wrap_m.outputs["Value"], side_skin_shorts, wrap_rgb.outputs["Color"], (540, 840))

    mix_alb = make_mix(side_fac.outputs["Result"], mix_alb_fb, clean_side_col, (660, 320))

    # For ORM: default body matte on arms; allow front/back metallic only on torso
    body_orm = nt.nodes.new("ShaderNodeCombineColor")
    body_orm.location = (180, -400)
    body_orm.inputs["Red"].default_value = 1.0
    body_orm.inputs["Green"].default_value = 0.62
    body_orm.inputs["Blue"].default_value = 0.02

    mix_orm_fb = make_mix(fb_map.outputs["Result"], tex_f_orm.outputs["Color"], tex_b_orm.outputs["Color"], (180, -220))
    mix_orm = make_mix(torso_mask.outputs["Result"], body_orm.outputs["Color"], mix_orm_fb, (460, -220))

    # For emission: black outside torso, blend front/back glow on torso
    black_node = nt.nodes.new("ShaderNodeRGB")
    black_node.location = (180, -700)
    black_node.outputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    mix_emi_fb = make_mix(fb_map.outputs["Result"], tex_f_emi.outputs["Color"], tex_b_emi.outputs["Color"], (180, -860))
    mix_emi = make_mix(torso_mask.outputs["Result"], black_node.outputs["Color"], mix_emi_fb, (460, -800))

    # For bump: mid-gray (0.5) on back/arms, front relief on front torso
    gray_node = nt.nodes.new("ShaderNodeRGB")
    gray_node.location = (180, -1120)
    gray_node.outputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
    mix_bmp_fb = make_mix(fb_map.outputs["Result"], tex_f_bmp.outputs["Color"], gray_node.outputs["Color"], (180, -1240))
    mix_bmp = make_mix(torso_mask.outputs["Result"], gray_node.outputs["Color"], mix_bmp_fb, (460, -1200))

    # Target image node for Cycles baking (switched per channel)
    bake_node = nt.nodes.new("ShaderNodeTexImage")
    bake_node.location = (880, -320)

    obj.data.materials.clear()
    obj.data.materials.append(mat)

    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    configure_cycles_cpu(scene, samples=4)
    scene.render.bake.margin = 16
    scene.render.bake.use_clear = True
    scene.render.bake.use_selected_to_active = False

    channels = [
        ("albedo", mix_alb, albedo_path, "sRGB"),
        ("orm", mix_orm, orm_path, "Non-Color"),
        ("emission", mix_emi, emissive_path, "sRGB"),
        ("bump", mix_bmp, bump_path, "Non-Color"),
    ]

    for ch_name, src_socket, save_path, cspace in channels:
        log(f"Baking {ch_name} ({tex_size}x{tex_size}, {cspace})...")
        nt.links.new(src_socket, emit_node.inputs["Color"])
        target_img = make_bake_target(f"Baked_{ch_name}", tex_size, cspace)
        bake_node.image = target_img

        for n in nt.nodes:
            n.select = False
        bake_node.select = True
        nt.nodes.active = bake_node

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        bpy.ops.object.bake(type="EMIT", margin=16, use_clear=True)
        target_img.filepath_raw = save_path
        target_img.file_format = "PNG"
        target_img.save()
        log(f"  Saved {save_path}")

    # Remove temp bake material to keep file clean
    bpy.data.materials.remove(mat, do_unlink=True)
    return albedo_path, orm_path, emissive_path, bump_path


def apply_final_pbr_material(obj, albedo_path, orm_path, emissive_path, bump_path):
    mat = bpy.data.materials.new("BlueFormBeltMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Base color
    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.location = (-360, 280)
    tex_alb.image = load_image(albedo_path, "sRGB")
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    # ORM (G = Roughness, B = Metallic)
    tex_orm = nt.nodes.new("ShaderNodeTexImage")
    tex_orm.location = (-360, 0)
    tex_orm.image = load_image(orm_path, "Non-Color")
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-80, 0)
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    # Emission (glowing cyan belt halo)
    tex_emi = nt.nodes.new("ShaderNodeTexImage")
    tex_emi.location = (-360, -280)
    tex_emi.image = load_image(emissive_path, "sRGB")
    nt.links.new(tex_emi.outputs["Color"], bsdf.inputs["Emission Color"])
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 2.2

    # Subtle bump for belt plate relief in Blender renders
    tex_bmp = nt.nodes.new("ShaderNodeTexImage")
    tex_bmp.location = (-360, -560)
    tex_bmp.image = load_image(bump_path, "Non-Color")
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-40, -480)
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.008
    nt.links.new(tex_bmp.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    log("Assigned final PBR + Emissive material (BlueFormBeltMat).")


def add_comic_outline(obj):
    mat = bpy.data.materials.new("ComicOutline")
    mat.use_nodes = True
    mat.use_backface_culling = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.015, 0.02, 0.04, 1.0)
        bsdf.inputs["Roughness"].default_value = 1.0
    obj.data.materials.append(mat)
    sol = obj.modifiers.new(name="ComicOutline", type="SOLIDIFY")
    sol.thickness = 0.0026
    sol.offset = 1.0
    sol.use_flip_normals = True
    sol.material_offset = len(obj.data.materials) - 1
    log("Added thin ComicOutline Solidify modifier.")


def bone_name(logical, mixamo=False):
    if not mixamo:
        return logical
    mapping = {
        "Root": "Root",
        "Hips": "mixamorig:Hips",
        "Spine": "mixamorig:Spine",
        "Spine1": "mixamorig:Spine1",
        "Chest": "mixamorig:Spine2",
        "Neck": "mixamorig:Neck",
        "Head": "mixamorig:Head",
        "Belt": "Belt",
        "Shoulder.L": "mixamorig:LeftShoulder",
        "UpperArm.L": "mixamorig:LeftArm",
        "Forearm.L": "mixamorig:LeftForeArm",
        "Hand.L": "mixamorig:LeftHand",
        "Thigh.L": "mixamorig:LeftUpLeg",
        "Shin.L": "mixamorig:LeftLeg",
        "Foot.L": "mixamorig:LeftFoot",
        "ToeBase.L": "mixamorig:LeftToeBase",
        "Shoulder.R": "mixamorig:RightShoulder",
        "UpperArm.R": "mixamorig:RightArm",
        "Forearm.R": "mixamorig:RightForeArm",
        "Hand.R": "mixamorig:RightHand",
        "Thigh.R": "mixamorig:RightUpLeg",
        "Shin.R": "mixamorig:RightLeg",
        "Foot.R": "mixamorig:RightFoot",
        "ToeBase.R": "mixamorig:RightToeBase",
    }
    return mapping.get(logical, logical)


def build_armature(landmarks, mixamo=False, include_root=True):
    arm_data = bpy.data.armatures.new("BlueFormRig")
    arm_obj = bpy.data.objects.new("BlueFormRig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    arm_obj.show_in_front = True
    arm_data.display_type = "OCTAHEDRAL"

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def bn(k):
        return bone_name(k, mixamo)

    def add_b(key, head, tail, parent=None, connect=False, deform=True):
        b = eb.new(bn(key))
        b.head = Vector(head)
        t = Vector(tail)
        if (t - b.head).length < 0.01:
            t = b.head + Vector((0.0, 0.0, 0.05))
        b.tail = t
        b.use_deform = deform
        if parent is not None:
            b.parent = eb[bn(parent)]
            b.use_connect = connect
        return b

    if include_root:
        add_b("Root", (0.0, 0.0, 0.0), (0.0, -0.18, 0.0), parent=None, connect=False, deform=False)
        hips_parent = "Root"
    else:
        hips_parent = None

    add_b("Hips", landmarks["Hips"], landmarks["Spine"], parent=hips_parent, connect=False)
    add_b("Spine", landmarks["Spine"], landmarks["Spine1"], parent="Hips", connect=True)
    add_b("Spine1", landmarks["Spine1"], landmarks["Chest"], parent="Spine", connect=True)
    add_b("Chest", landmarks["Chest"], landmarks["Neck"], parent="Spine1", connect=True)
    add_b("Neck", landmarks["Neck"], landmarks["Head"], parent="Chest", connect=True)
    add_b("Head", landmarks["Head"], landmarks["HeadTop"], parent="Neck", connect=True)

    # Belt anchor bone attached to Hips (rigidly drives separate Pro 3D belt mesh when present)
    ba = landmarks["belt_anchor"]
    add_b("Belt", ba, (ba[0], ba[1] - 0.10, ba[2]), parent="Hips", connect=False, deform=True)

    for s in ("L", "R"):
        arm = landmarks[f"{s}_arm"]
        add_b(f"Shoulder.{s}", arm["clavicle_head"], arm["shoulder"], parent="Chest", connect=False)
        add_b(f"UpperArm.{s}", arm["shoulder"], arm["elbow"], parent=f"Shoulder.{s}", connect=True)
        add_b(f"Forearm.{s}", arm["elbow"], arm["wrist"], parent=f"UpperArm.{s}", connect=True)
        add_b(f"Hand.{s}", arm["wrist"], arm["hand_tip"], parent=f"Forearm.{s}", connect=True)

        leg = landmarks[f"{s}_leg"]
        add_b(f"Thigh.{s}", leg["hip"], leg["knee"], parent="Hips", connect=False)
        add_b(f"Shin.{s}", leg["knee"], leg["ankle"], parent=f"Thigh.{s}", connect=True)
        add_b(f"Foot.{s}", leg["ankle"], leg["ball"], parent=f"Shin.{s}", connect=True)
        add_b(f"ToeBase.{s}", leg["ball"], leg["toe"], parent=f"Foot.{s}", connect=True)

    bpy.ops.armature.select_all(action="SELECT")
    bpy.ops.armature.calculate_roll(type="GLOBAL_POS_Y")
    bpy.ops.object.mode_set(mode="OBJECT")
    log(f"Built BlueFormRig with {len(arm_data.bones)} bones (mixamo_names={mixamo}, root={include_root}).")
    return arm_obj


def point_to_segment_dist_sq(points, a, b):
    """Vectorized squared distance from N points (N,3) to segment AB."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return np.sum((points - a) ** 2, axis=1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab[None, :]
    return np.sum((points - proj) ** 2, axis=1)


def compute_weight_stats(obj, deform_names):
    n_verts = len(obj.data.vertices)
    deform_idx = {obj.vertex_groups[name].index for name in deform_names if name in obj.vertex_groups}
    unweighted = 0
    for v in obj.data.vertices:
        total = sum(g.weight for g in v.groups if g.group in deform_idx)
        if total < 1e-4:
            unweighted += 1
    pct = 100.0 * (n_verts - unweighted) / max(n_verts, 1)
    return n_verts, unweighted, pct


def region_aware_fallback_weights(obj, arm_obj, landmarks, exclude_names=None):
    """
    Bulletproof capsule-distance skinning that respects air gaps between arms,
    torso/belt, and left/right legs so limbs never drag neighboring geometry.
    """
    exclude_names = set(exclude_names or ())
    verts = get_world_verts(obj)
    h = landmarks["bounds"]["height"]
    z_min = landmarks["bounds"]["z_min"]
    crotch_z = z_min + landmarks["crotch_z_n"] * h
    armpit_z = z_min + landmarks["armpit_z_n"] * h
    neck_z = z_min + landmarks["neck_z_n"] * h
    torso_half_x = landmarks["torso_half_x_at_belt"] * 1.08

    # Clear existing vertex groups & create fresh deform groups
    obj.vertex_groups.clear()
    deform_bones = [b for b in arm_obj.data.bones if b.use_deform and b.name not in exclude_names]
    name_to_vg = {b.name: obj.vertex_groups.new(name=b.name) for b in deform_bones}
    bone_segs = [
        (b.name, np.array(b.head_local, dtype=np.float32), np.array(b.tail_local, dtype=np.float32))
        for b in deform_bones
    ]

    # Classify each vertex into an anatomical mask so distant air-gap bones don't pull it
    x = verts[:, 0]
    z = verts[:, 2]
    abs_x = np.abs(x)

    is_left_leg = (z < crotch_z + 0.015 * h) & (x >= 0.0)
    is_right_leg = (z < crotch_z + 0.015 * h) & (x < 0.0)
    hand_z = z_min + landmarks["hand_bottom_z_n"] * h
    is_left_arm = (z >= hand_z - 0.02 * h) & (z <= armpit_z + 0.04 * h) & (x > torso_half_x * 0.96)
    is_right_arm = (z >= hand_z - 0.02 * h) & (z <= armpit_z + 0.04 * h) & (x < -torso_half_x * 0.96)
    is_head_neck = z > neck_z - 0.055 * h

    def bone_region(bname):
        bl = bname.lower()
        if "leftarm" in bl or "leftforearm" in bl or "lefthand" in bl or bname.endswith("Arm.L") or bname.endswith("Forearm.L") or bname.endswith("Hand.L"):
            return "L_ARM"
        if "rightarm" in bl or "rightforearm" in bl or "righthand" in bl or bname.endswith("Arm.R") or bname.endswith("Forearm.R") or bname.endswith("Hand.R"):
            return "R_ARM"
        if "leftupleg" in bl or "leftleg" in bl or "leftfoot" in bl or "lefttoebase" in bl or ".L" in bname and ("Thigh" in bname or "Shin" in bname or "Foot" in bname or "ToeBase" in bname):
            return "L_LEG"
        if "rightupleg" in bl or "rightleg" in bl or "rightfoot" in bl or "righttoebase" in bl or ".R" in bname and ("Thigh" in bname or "Shin" in bname or "Foot" in bname or "ToeBase" in bname):
            return "R_LEG"
        if "neck" in bl or "head" in bl:
            return "HEAD"
        return "TORSO"

    b_regions = [bone_region(bn) for bn, _, _ in bone_segs]
    n_verts = len(verts)
    n_bones = len(bone_segs)
    raw_w = np.zeros((n_verts, n_bones), dtype=np.float32)

    eps = 0.014 * h
    for bi, (bname, a, b) in enumerate(bone_segs):
        dsq = point_to_segment_dist_sq(verts, a, b)
        # Sharp inverse-quartic falloff for clean joint articulation
        w = 1.0 / ((dsq + eps * eps) ** 2.0)
        reg = b_regions[bi]
        if reg == "L_ARM":
            allow = is_left_arm | (z > armpit_z - 0.025 * h) & (x > 0.04 * h)
            w = np.where(allow, w, 0.0)
        elif reg == "R_ARM":
            allow = is_right_arm | (z > armpit_z - 0.025 * h) & (x < -0.04 * h)
            w = np.where(allow, w, 0.0)
        elif reg == "L_LEG":
            allow = is_left_leg | ((z >= crotch_z) & (z < crotch_z + 0.09 * h) & (x > -0.02 * h))
            w = np.where(allow, w, 0.0)
        elif reg == "R_LEG":
            allow = is_right_leg | ((z >= crotch_z) & (z < crotch_z + 0.09 * h) & (x < 0.02 * h))
            w = np.where(allow, w, 0.0)
        elif reg == "TORSO":
            w = np.where(is_left_arm | is_right_arm | (z < crotch_z - 0.03 * h), 0.0, w)
            # Keep neck/head strictly controlled by Neck/Head bones
            if "Chest" not in bname and "Shoulder" not in bname:
                w = np.where(is_head_neck, 0.0, w)
        elif reg == "HEAD":
            w = np.where(z > armpit_z + 0.05 * h, w, 0.0)
        raw_w[:, bi] = w

    # Safety: if any vertex got all zeros, assign nearest bone
    row_sums = raw_w.sum(axis=1)
    zero_rows = np.where(row_sums < 1e-12)[0]
    if len(zero_rows) > 0:
        d_mat = np.stack(
            [point_to_segment_dist_sq(verts[zero_rows], a, b) for _, a, b in bone_segs],
            axis=1,
        )
        nearest = np.argmin(d_mat, axis=1)
        raw_w[zero_rows, nearest] = 1.0

    # Keep top 4 influences per vertex and normalize
    top_k = min(4, n_bones)
    top_idx = np.argpartition(raw_w, -top_k, axis=1)[:, -top_k:]
    top_val = np.take_along_axis(raw_w, top_idx, axis=1)
    top_sum = np.maximum(top_val.sum(axis=1, keepdims=True), 1e-12)
    top_val /= top_sum

    for vi in range(n_verts):
        for k in range(top_k):
            val = float(top_val[vi, k])
            if val >= 0.005:
                bi = int(top_idx[vi, k])
                name_to_vg[bone_segs[bi][0]].add([vi], val, "REPLACE")

    # Parent mesh to armature with ARMATURE modifier (no re-solve)
    obj.parent = arm_obj
    mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    if mod is None:
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True


def bind_and_verify_weights(obj, arm_obj, landmarks, exclude_names=None, force_capsule=False):
    exclude_names = set(exclude_names or ())
    deform_names = [b.name for b in arm_obj.data.bones if b.use_deform and b.name not in exclude_names]
    # Temporarily disable deform on excluded accessory bones (e.g. Belt) during ARMATURE_AUTO
    saved_deform = {}
    for b in arm_obj.data.bones:
        if b.name in exclude_names:
            saved_deform[b.name] = b.use_deform
            b.use_deform = False

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    method = "ARMATURE_AUTO"
    need_fallback = bool(force_capsule)
    if not need_fallback:
        try:
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
            n_verts, unweighted, pct = compute_weight_stats(obj, deform_names)
            log(f"ARMATURE_AUTO coverage: {pct:.2f}% ({unweighted}/{n_verts} unweighted).")
            if unweighted > max(50, int(0.015 * n_verts)):
                log("Heat weights left too many unweighted verts — switching to region-aware fallback.")
                need_fallback = True
        except RuntimeError as exc:
            log(f"ARMATURE_AUTO failed ({exc}) — using region-aware fallback.")
            need_fallback = True
    else:
        log("Using strict region-aware capsule weights (--force-capsule-weights).")

    if need_fallback:
        method = "REGION_AWARE_CAPSULE_FALLBACK"
        # Clear any old armature modifier before running fallback
        for m in list(obj.modifiers):
            if m.type == "ARMATURE":
                obj.modifiers.remove(m)
        region_aware_fallback_weights(obj, arm_obj, landmarks, exclude_names=exclude_names)

    # Remove excluded vertex group on body mesh if any, then restore deform flag for Belt mesh
    for ename in exclude_names:
        if ename in obj.vertex_groups:
            obj.vertex_groups.remove(obj.vertex_groups[ename])
    for ename, old_val in saved_deform.items():
        if ename in arm_obj.data.bones:
            arm_obj.data.bones[ename].use_deform = old_val

    # Limit to 4 bone influences & normalize (glTF/game-engine standard)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    try:
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
        bpy.ops.object.mode_set(mode="OBJECT")
    except Exception as exc:
        bpy.ops.object.mode_set(mode="OBJECT")
        log(f"Note: vertex group limit/normalize warning: {exc}")

    n_verts, unweighted, pct = compute_weight_stats(obj, deform_names)
    audit = {
        "bones_total": len(arm_obj.data.bones),
        "bones_deform": len(deform_names),
        "weighting_method": method,
        "vertices_total": n_verts,
        "vertices_unweighted": unweighted,
        "weight_coverage_pct": round(pct, 2),
    }
    log(f"Rig audit: {json.dumps(audit)}")
    return audit


def setup_studio(scene, samples=28):
    configure_cycles_cpu(scene, samples=samples)
    scene.render.resolution_x = 768
    scene.render.resolution_y = 1024
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("BlueFormStudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.045, 0.068, 0.125, 1.0)
        bg.inputs["Strength"].default_value = 0.9

    def add_area(name, loc, target, energy, color, size):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    add_area("KeyLight", (2.1, -2.9, 2.5), (0.0, 0.0, 1.0), 340.0, (1.0, 0.99, 0.96), 2.4)
    add_area("FillLight", (-2.4, -2.2, 1.6), (0.0, 0.0, 1.0), 170.0, (0.82, 0.91, 1.0), 2.8)
    add_area("RimLight", (-0.5, 2.5, 2.1), (0.0, 0.0, 1.05), 290.0, (0.42, 0.86, 1.0), 2.0)

    cam_d = bpy.data.cameras.new("RenderCamera")
    cam_d.lens = 58.0
    cam_o = bpy.data.objects.new("RenderCamera", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    return cam_o


def aim_camera(cam, loc, target, lens=58.0):
    cam.data.lens = lens
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def build_debug_bone_overlay(arm_obj):
    """Build visible glowing bone cones so Cycles renders actually show the skeleton."""
    col = bpy.data.collections.new("DebugBoneOverlay")
    bpy.context.scene.collection.children.link(col)

    mat = bpy.data.materials.new("DebugBoneMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.15, 0.95, 1.0, 1.0)
    emit.inputs["Strength"].default_value = 3.5
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    # Create posed joint spheres and thin rods slightly offset toward camera (-Y) so visible
    for pb in arm_obj.pose.bones:
        head = arm_obj.matrix_world @ pb.head
        tail = arm_obj.matrix_world @ pb.tail
        vec = tail - head
        length = vec.length
        if length < 0.01:
            continue
        # Rod along bone
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.010, depth=length, location=(head + tail) * 0.5)
        rod = bpy.context.active_object
        rod.rotation_mode = "QUATERNION"
        rod.rotation_quaternion = vec.to_track_quat("Z", "Y")
        rod.data.materials.append(mat)
        for c in list(rod.users_collection):
            c.objects.unlink(rod)
        col.objects.link(rod)

        # Joint sphere at head
        bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.019, location=head)
        sph = bpy.context.active_object
        sph.data.materials.append(mat)
        for c in list(sph.users_collection):
            c.objects.unlink(sph)
        col.objects.link(sph)

    return col, mat


def render_verification_views(mesh_objs, arm_obj, cam, landmarks, out_dir, mixamo=False):
    if not isinstance(mesh_objs, (list, tuple)):
        mesh_objs = [mesh_objs]
    rdir = os.path.join(out_dir, "renders")
    os.makedirs(rdir, exist_ok=True)
    scene = bpy.context.scene

    # Center target vertically
    belt_z = landmarks["belt_anchor"][2]
    shots = [
        ("render_front.png", (0.0, -3.9, 0.92), (0.0, 0.0, 0.91), 58.0, (768, 1024)),
        ("render_3quarter.png", (2.15, -3.25, 1.12), (0.0, 0.0, 0.91), 56.0, (768, 1024)),
        ("render_side.png", (3.9, 0.0, 0.92), (0.0, 0.0, 0.91), 58.0, (768, 1024)),
        ("render_back.png", (0.0, 3.9, 0.92), (0.0, 0.0, 0.91), 58.0, (768, 1024)),
        ("render_belt_closeup.png", (0.0, -1.22, belt_z), (0.0, -0.05, belt_z), 72.0, (768, 640)),
    ]

    for fname, loc, target, lens, (rx, ry) in shots:
        aim_camera(cam, loc, target, lens)
        scene.render.resolution_x = rx
        scene.render.resolution_y = ry
        scene.render.filepath = os.path.join(rdir, fname)
        log(f"Rendering {fname}...")
        bpy.ops.render.render(write_still=True)

    # Pose test + semi-translucent character skeleton preview
    log("Posing BlueFormRig for rig verification render...")
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    pose_rotations = {
        bone_name("UpperArm.L", mixamo): (math.radians(-62), math.radians(15), math.radians(-20)),
        bone_name("Forearm.L", mixamo): (math.radians(-58), 0.0, math.radians(-10)),
        bone_name("UpperArm.R", mixamo): (math.radians(-22), 0.0, math.radians(26)),
        bone_name("Forearm.R", mixamo): (math.radians(-35), 0.0, 0.0),
        bone_name("Head", mixamo): (math.radians(-8), math.radians(16), 0.0),
        bone_name("Thigh.L", mixamo): (math.radians(-28), 0.0, 0.0),
        bone_name("Shin.L", mixamo): (math.radians(38), 0.0, 0.0),
    }
    for bname, rot in pose_rotations.items():
        pb = arm_obj.pose.bones.get(bname)
        if pb:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler(rot, "XYZ")
    bpy.context.view_layer.update()

    # Render clean posed shot
    aim_camera(cam, (1.6, -3.55, 1.05), (0.0, 0.0, 0.91), 54.0)
    scene.render.resolution_x = 768
    scene.render.resolution_y = 1024
    scene.render.filepath = os.path.join(rdir, "render_rig_pose_test.png")
    bpy.ops.render.render(write_still=True)

    # Render transparent skeleton-only overlay (Colab/Kaggle alpha-composites it over posed render for true X-Ray view)
    bpy.ops.object.mode_set(mode="OBJECT")
    dbg_col, dbg_mat = build_debug_bone_overlay(arm_obj)
    for m_obj in mesh_objs:
        m_obj.hide_render = True
    prev_transp = scene.render.film_transparent
    prev_color_mode = scene.render.image_settings.color_mode
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = os.path.join(rdir, "render_skeleton_pose.png")
    bpy.ops.render.render(write_still=True)
    scene.render.film_transparent = prev_transp
    scene.render.image_settings.color_mode = prev_color_mode
    for m_obj in mesh_objs:
        m_obj.hide_render = False

    # Clean up debug overlay geometry
    for o in list(dbg_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(dbg_col)
    bpy.data.materials.remove(dbg_mat, do_unlink=True)

    # Reset armature cleanly to Rest Pose before saving/exporting!
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    log("Reset BlueFormRig to clean Rest Pose.")

    # Restore hero front camera
    aim_camera(cam, (0.0, -3.9, 0.92), (0.0, 0.0, 0.91), 58.0)


def make_belt_material(name, hex_col, roughness=0.25, metallic=0.85, emission_hex=None, emission_strength=0.0):
    def h2l(h):
        h = h.lstrip("#")
        def c(v):
            return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        return (c(int(h[0:2], 16) / 255.0), c(int(h[2:4], 16) / 255.0), c(int(h[4:6], 16) / 255.0), 1.0)

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = h2l(hex_col)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if emission_hex and emission_strength > 0:
            bsdf.inputs["Emission Color"].default_value = h2l(emission_hex)
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def compute_waist_contour(obj, z_mid, h, torso_half_x, n_bins=72, clearance=0.008):
    """Measure a smooth, symmetric radial waist contour around z_mid for snug 3D belt fit."""
    verts = get_world_verts(obj)
    m = (np.abs(verts[:, 2] - z_mid) <= 0.042 * h) & (np.abs(verts[:, 0]) <= torso_half_x * 1.06)
    sl = verts[m]
    if len(sl) < 30:
        rx = max(torso_half_x, 0.14)
        ry = 0.105
        return 0.0, (lambda theta: rx * ry / max(math.sqrt((ry * math.sin(theta)) ** 2 + (rx * math.cos(theta)) ** 2), 1e-4) + clearance), rx + clearance

    y_center = float(0.5 * (sl[:, 1].min() + sl[:, 1].max()))
    dx = sl[:, 0]
    dy = -(sl[:, 1] - y_center)  # +dy points forward toward -Y
    thetas = np.arctan2(dx, dy)   # 0=front, +pi/2=left(+X), +/-pi=back
    radii = np.sqrt(dx * dx + dy * dy)

    edges = np.linspace(-math.pi, math.pi, n_bins + 1)
    bin_r = np.full(n_bins, np.nan, dtype=np.float32)
    for i in range(n_bins):
        in_bin = (thetas >= edges[i]) & (thetas < edges[i + 1])
        if in_bin.sum() >= 3:
            bin_r[i] = float(np.percentile(radii[in_bin], 96))

    centers = 0.5 * (edges[:-1] + edges[1:])
    valid = ~np.isnan(bin_r)
    if valid.sum() < 4:
        r_med = float(np.median(radii))
        bin_r[:] = r_med
    else:
        # Circular linear interpolation across missing angular bins
        ext_c = np.concatenate([centers[valid] - 2 * math.pi, centers[valid], centers[valid] + 2 * math.pi])
        ext_r = np.concatenate([bin_r[valid], bin_r[valid], bin_r[valid]])
        bin_r = np.interp(centers, ext_c, ext_r).astype(np.float32)

    # Enforce left-right symmetry and circular Gaussian smooth
    rev = bin_r[::-1]
    bin_r = 0.5 * (bin_r + rev)
    k = np.array([0.05, 0.12, 0.20, 0.26, 0.20, 0.12, 0.05], dtype=np.float32)
    padded = np.concatenate([bin_r[-3:], bin_r, bin_r[:3]])
    bin_r = np.convolve(padded, k, mode="valid") + clearance

    def r_fn(theta):
        t = ((theta + math.pi) % (2.0 * math.pi)) - math.pi
        ext_c2 = np.concatenate([centers - 2 * math.pi, centers, centers + 2 * math.pi])
        ext_r2 = np.concatenate([bin_r, bin_r, bin_r])
        return float(np.interp(t, ext_c2, ext_r2))

    return y_center, r_fn, r_fn(0.0)


def create_curved_band_mesh(name, y_center, r_fn, z_mid, th_min, th_max, n_seg, half_h_fn, r_in_off, r_out_off, mat, closed=False):
    import bmesh
    bm = bmesh.new()
    count = n_seg if closed else (n_seg + 1)
    thetas = np.linspace(th_min, th_max, n_seg, endpoint=not closed) if closed else np.linspace(th_min, th_max, count)

    rings = []
    for th in thetas:
        thf = float(th)
        r0 = r_fn(thf) + r_in_off
        r1 = r_fn(thf) + r_out_off
        hh = float(half_h_fn(thf))
        st, ct = math.sin(thf), math.cos(thf)
        v_in_b = bm.verts.new((r0 * st, y_center - r0 * ct, z_mid - hh))
        v_in_t = bm.verts.new((r0 * st, y_center - r0 * ct, z_mid + hh))
        v_out_t = bm.verts.new((r1 * st, y_center - r1 * ct, z_mid + hh))
        v_out_b = bm.verts.new((r1 * st, y_center - r1 * ct, z_mid - hh))
        rings.append((v_in_b, v_in_t, v_out_t, v_out_b))

    n_pairs = len(rings) if closed else (len(rings) - 1)
    for i in range(n_pairs):
        a = rings[i]
        b = rings[(i + 1) % len(rings)]
        bm.faces.new((a[0], b[0], b[1], a[1]))  # inner
        bm.faces.new((a[1], b[1], b[2], a[2]))  # top
        bm.faces.new((a[2], b[2], b[3], a[3]))  # outer
        bm.faces.new((a[3], b[3], b[0], a[0]))  # bottom

    if not closed:
        bm.faces.new((rings[0][0], rings[0][1], rings[0][2], rings[0][3]))
        bm.faces.new((rings[-1][3], rings[-1][2], rings[-1][1], rings[-1][0]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def create_curved_plate_mesh(name, poly_pts, y_center, r_fn, r_front_ref, z_mid, th_center, r_in_off, r_out_off, mat, n_rings=3):
    """Build a smoothly curved star-shaped championship plate slab centered at th_center."""
    import bmesh
    bm = bmesh.new()
    m = len(poly_pts)

    def to_pt(x_arc, z_loc, r_off):
        th = th_center + (x_arc / max(r_front_ref, 0.05))
        rr = r_fn(th) + r_off
        return (rr * math.sin(th), y_center - rr * math.cos(th), z_mid + z_loc)

    c_in = bm.verts.new(to_pt(0.0, 0.0, r_in_off))
    c_out = bm.verts.new(to_pt(0.0, 0.0, r_out_off))
    in_rings = []
    out_rings = []
    for ri in range(1, n_rings + 1):
        f = ri / n_rings
        in_rings.append([bm.verts.new(to_pt(px * f, pz * f, r_in_off)) for px, pz in poly_pts])
        out_rings.append([bm.verts.new(to_pt(px * f, pz * f, r_out_off)) for px, pz in poly_pts])

    for i in range(m):
        j = (i + 1) % m
        bm.faces.new((c_in, in_rings[0][j], in_rings[0][i]))
        bm.faces.new((c_out, out_rings[0][i], out_rings[0][j]))
        for ri in range(n_rings - 1):
            bm.faces.new((in_rings[ri][i], in_rings[ri][j], in_rings[ri + 1][j], in_rings[ri + 1][i]))
            bm.faces.new((out_rings[ri][i], out_rings[ri + 1][i], out_rings[ri + 1][j], out_rings[ri][j]))
        # Outer bevel wall
        bm.faces.new((in_rings[-1][i], in_rings[-1][j], out_rings[-1][j], out_rings[-1][i]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def create_curved_blue_text(y_center, r_fn, r_front_ref, z_mid, r_off, target_w, target_h, front_mat, rim_mat):
    """Build bold extruded & beveled 3D 'BLUE' lettering curved snugly along the front shield."""
    curve = bpy.data.curves.new(name="BlueBeltTextCurve", type="FONT")
    curve.body = "BLUE"
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.space_character = 1.07
    curve.extrude = 0.011
    curve.bevel_depth = 0.0022
    curve.bevel_resolution = 2
    curve.resolution_u = 8

    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ]
    for fp in font_candidates:
        if os.path.exists(fp):
            try:
                curve.font = bpy.data.fonts.load(fp, check_existing=True)
                log(f"Loaded bold font for 3D belt text: {fp}")
                break
            except Exception:
                pass

    txt_obj = bpy.data.objects.new("BlueBeltText", curve)
    bpy.context.scene.collection.objects.link(txt_obj)
    bpy.ops.object.select_all(action="DESELECT")
    txt_obj.select_set(True)
    bpy.context.view_layer.objects.active = txt_obj
    bpy.ops.object.convert(target="MESH")

    mesh = txt_obj.data
    n_v = len(mesh.vertices)
    coords = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape((n_v, 3))

    # Scale flat text (X=width, Y=height, Z=depth) to exact target dimensions
    xs, ys, zs = coords[:, 0], coords[:, 1], coords[:, 2]
    cx, cy, cz = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max()), zs.min()
    sx = target_w / max(float(xs.max() - xs.min()), 1e-4)
    sy = target_h / max(float(ys.max() - ys.min()), 1e-4)
    depth_span = max(float(zs.max() - zs.min()), 1e-4)
    sz = 0.011 / depth_span

    new_c = np.empty_like(coords)
    for i in range(n_v):
        x_arc = float(xs[i] - cx) * sx
        z_loc = float(ys[i] - cy) * sy
        d_out = float(zs[i] - cz) * sz
        th = x_arc / max(r_front_ref, 0.05)
        rr = r_fn(th) + r_off + d_out
        new_c[i, 0] = rr * math.sin(th)
        new_c[i, 1] = y_center - rr * math.cos(th)
        new_c[i, 2] = z_mid + z_loc

    mesh.vertices.foreach_set("co", new_c.reshape(-1))
    mesh.update()

    # Ensure outward normals before tagging front face vs dark bevel rim
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Assign crisp silver-ice front face and dark navy bevel/side rim
    mesh.materials.clear()
    mesh.materials.append(front_mat)
    mesh.materials.append(rim_mat)
    for p in mesh.polygons:
        p.material_index = 0 if p.normal.y < -0.58 else 1
        p.use_smooth = False
    return txt_obj


def build_pro_3d_belt(body_obj, arm_obj, landmarks, mixamo=False, plaque_only=False):
    """
    Build a razor-sharp curved 3D championship belt modeled after the Blue Form
    reference image, rigidly skinned (weight 1.0) to the Belt bone so 'BLUE'
    never blurs, stretches, or reverses on the back!
    """
    h = landmarks["bounds"]["height"]
    z_mid = landmarks["belt_anchor"][2]
    torso_half_x = landmarks["torso_half_x_at_belt"]
    y_center, r_fn, r_front = compute_waist_contour(body_obj, z_mid, h, torso_half_x, clearance=0.008)

    mat_strap = make_belt_material("BeltStrapMat", "#20242D", roughness=0.58, metallic=0.14)
    mat_silver = make_belt_material("BeltSilverMat", "#D6E5F5", roughness=0.19, metallic=0.92)
    mat_gun = make_belt_material("BeltGunmetalMat", "#182436", roughness=0.28, metallic=0.82)
    mat_ice = make_belt_material("BeltIceBlueMat", "#386BA6", roughness=0.22, metallic=0.78)
    mat_glow = make_belt_material("BeltCyanGlowMat", "#2AE6FF", roughness=0.14, metallic=0.12,
                                  emission_hex="#1FD8FF", emission_strength=4.2)
    mat_letter_face = make_belt_material("BeltTextFaceMat", "#EAF4FF", roughness=0.15, metallic=0.82)
    mat_letter_rim = make_belt_material("BeltTextRimMat", "#0D1C30", roughness=0.30, metallic=0.78)

    parts = []

    if not plaque_only:
        # 1. Curved 360-degree dark charcoal leather strap (tapers gently at back)
        def strap_hh(th):
            front_blend = 0.5 * (1.0 + math.cos(th))
            return 0.044 + 0.015 * front_blend

        parts.append(create_curved_band_mesh("Belt_Strap", y_center, r_fn, z_mid, -math.pi, math.pi, 72,
                                             strap_hh, 0.000, 0.012, mat_strap, closed=True))

        # Silver top/bottom piping & glowing cyan side/back accent lines
        for sgn, tag in ((1.0, "Top"), (-1.0, "Bot")):
            def pipe_hh(_th):
                return 0.0042
            parts.append(create_curved_band_mesh(f"Belt_Pipe_{tag}", y_center, r_fn, z_mid + sgn * 0.038,
                                                 -math.pi, math.pi, 64, pipe_hh, 0.008, 0.0145, mat_silver, closed=True))
            def glow_hh(_th):
                return 0.0026
            parts.append(create_curved_band_mesh(f"Belt_GlowTrim_{tag}", y_center, r_fn, z_mid + sgn * 0.032,
                                                 -math.pi, math.pi, 64, glow_hh, 0.010, 0.0155, mat_glow, closed=True))

        # 6 rear silver snap studs on the back strap
        for dth in (-0.50, -0.32, -0.15, 0.15, 0.32, 0.50):
            for sz_off in (-0.015, 0.015):
                th = math.pi + dth
                rr = r_fn(th) + 0.013
                bpy.ops.mesh.primitive_uv_sphere_add(
                    segments=10, ring_count=6, radius=0.0052,
                    location=(rr * math.sin(th), y_center - rr * math.cos(th), z_mid + sz_off),
                )
                stud = bpy.context.active_object
                stud.data.materials.append(mat_silver)
                parts.append(stud)

        # 2. Scalloped octagonal center championship shield silhouette
        def shield_poly(sx, sy):
            # Clockwise-ish star-shaped octagon matching front_belt.jpg crown + wings
            pts = [
                (0.00, 1.00), (0.34, 0.88), (0.64, 0.68), (0.94, 0.42),
                (1.00, 0.00), (0.94, -0.42), (0.64, -0.68), (0.34, -0.88),
                (0.00, -1.00), (-0.34, -0.88), (-0.64, -0.68), (-0.94, -0.42),
                (-1.00, 0.00), (-0.94, 0.42), (-0.64, 0.68), (-0.34, 0.88),
            ]
            return [(px * sx, py * sy) for px, py in pts]

        parts.append(create_curved_plate_mesh("Belt_MainGlowHalo", shield_poly(0.118, 0.092), y_center, r_fn, r_front,
                                              z_mid, 0.0, 0.009, 0.017, mat_glow, n_rings=3))
        parts.append(create_curved_plate_mesh("Belt_MainGunmetal", shield_poly(0.112, 0.087), y_center, r_fn, r_front,
                                              z_mid, 0.0, 0.010, 0.021, mat_gun, n_rings=3))
        parts.append(create_curved_plate_mesh("Belt_MainSilver", shield_poly(0.104, 0.080), y_center, r_fn, r_front,
                                              z_mid, 0.0, 0.014, 0.026, mat_silver, n_rings=4))
        parts.append(create_curved_plate_mesh("Belt_MainIcePanel", shield_poly(0.088, 0.064), y_center, r_fn, r_front,
                                              z_mid, 0.0, 0.020, 0.0285, mat_ice, n_rings=3))

        # Horizontal bright silver framing bar behind 'BLUE' text
        banner_pts = [(-0.090, 0.031), (0.090, 0.031), (0.094, 0.0), (0.090, -0.031), (-0.090, -0.031), (-0.094, 0.0)]
        parts.append(create_curved_plate_mesh("Belt_TextBanner", banner_pts, y_center, r_fn, r_front,
                                              z_mid, 0.0, 0.022, 0.031, mat_gun, n_rings=3))

        # 8 silver corner shield rivets
        for rx_s in (-0.072, -0.032, 0.032, 0.072):
            for rz_s in (-0.056, 0.056):
                th = rx_s / max(r_front, 0.05)
                rr = r_fn(th) + 0.027
                bpy.ops.mesh.primitive_uv_sphere_add(
                    segments=10, ring_count=6, radius=0.0055,
                    location=(rr * math.sin(th), y_center - rr * math.cos(th), z_mid + rz_s),
                )
                rv = bpy.context.active_object
                rv.data.materials.append(mat_silver)
                parts.append(rv)

        # 3. Flanking glowing side plates (Left & Right)
        def side_poly(sx, sy):
            return [
                (0.0, sy), (sx * 0.78, sy * 0.94), (sx, sy * 0.65),
                (sx, -sy * 0.65), (sx * 0.78, -sy * 0.94), (0.0, -sy),
                (-sx * 0.78, -sy * 0.94), (-sx, -sy * 0.65), (-sx, sy * 0.65), (-sx * 0.78, sy * 0.94),
            ]

        for sgn, tag in ((1.0, "L"), (-1.0, "R")):
            th_s = sgn * (0.148 / max(r_front, 0.05))
            parts.append(create_curved_plate_mesh(f"Belt_SideGlow_{tag}", side_poly(0.034, 0.052), y_center, r_fn, r_front,
                                                  z_mid, th_s, 0.008, 0.017, mat_glow, n_rings=2))
            parts.append(create_curved_plate_mesh(f"Belt_SideSilver_{tag}", side_poly(0.028, 0.046), y_center, r_fn, r_front,
                                                  z_mid, th_s, 0.012, 0.022, mat_silver, n_rings=2))
            med_pts = [(0.019 * math.cos(a), 0.019 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
            parts.append(create_curved_plate_mesh(f"Belt_SideMedallion_{tag}", med_pts, y_center, r_fn, r_front,
                                                  z_mid, th_s, 0.018, 0.025, mat_glow, n_rings=2))
            core_pts = [(0.010 * math.cos(a), 0.010 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
            parts.append(create_curved_plate_mesh(f"Belt_SideCore_{tag}", core_pts, y_center, r_fn, r_front,
                                                  z_mid, th_s, 0.022, 0.028, mat_silver, n_rings=1))

    # 4. Crisp extruded & beveled 3D "BLUE" text (used in both pro3d and hybrid modes!)
    text_r_off = 0.030 if not plaque_only else 0.012
    parts.append(create_curved_blue_text(
        y_center, r_fn, r_front, z_mid, text_r_off,
        target_w=0.148, target_h=0.050,
        front_mat=mat_letter_face, rim_mat=mat_letter_rim,
    ))

    # Join all belt pieces into one crisp rigid mesh object
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    belt_obj = bpy.context.view_layer.objects.active
    belt_obj.name = "BlueFormBelt"
    belt_obj.data.name = "BlueFormBeltMesh"

    # Rigidly skin 100% of vertices to Belt bone (glTF + FBX native!)
    bname = bone_name("Belt", mixamo)
    vg = belt_obj.vertex_groups.new(name=bname)
    all_idx = list(range(len(belt_obj.data.vertices)))
    vg.add(all_idx, 1.0, "REPLACE")
    belt_obj.parent = arm_obj
    mod = belt_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True

    log(f"Built Pro 3D championship belt ({len(belt_obj.data.vertices):,} verts, mode={'plaque_only' if plaque_only else 'full_3d'}) bound rigidly to '{bname}'.")
    return belt_obj


def export_assets(mesh_objs, arm_obj, out_dir, outline_mod_enabled=False):
    os.makedirs(out_dir, exist_ok=True)
    blend_path = os.path.join(out_dir, "blue_form_belt_rigged.blend")
    glb_path = os.path.join(out_dir, "blue_form_belt_rigged.glb")
    fbx_path = os.path.join(out_dir, "blue_form_belt_rigged.fbx")

    # Pack images inside .blend and save
    try:
        bpy.ops.file.pack_all()
    except Exception as exc:
        log(f"pack_all warning: {exc}")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    log(f"Saved Blender project -> {blend_path}")

    # Disable Solidify outline for clean GLB/FBX game/animation export
    toggled = []
    for o in mesh_objs:
        sol = o.modifiers.get("ComicOutline")
        if sol:
            sol.show_viewport = False
            sol.show_render = False
            toggled.append(sol)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    gltf_kwargs = filter_op_kwargs(
        bpy.ops.export_scene.gltf,
        {
            "filepath": glb_path,
            "use_selection": True,
            "export_format": "GLB",
            "export_yup": True,
            "export_apply": False,
            "export_texcoords": True,
            "export_normals": True,
            "export_materials": "EXPORT",
            "export_skins": True,
            "export_def_bones": False,
            "export_all_influences": False,
        },
    )
    bpy.ops.export_scene.gltf(**gltf_kwargs)
    log(f"Exported rigged GLB -> {glb_path}")

    fbx_kwargs = filter_op_kwargs(
        bpy.ops.export_scene.fbx,
        {
            "filepath": fbx_path,
            "use_selection": True,
            "object_types": {"ARMATURE", "MESH"},
            "add_leaf_bones": False,
            "use_mesh_modifiers": True,
            "path_mode": "COPY",
            "embed_textures": True,
            "bake_anim": False,
            "armature_nodetype": "NULL",
        },
    )
    bpy.ops.export_scene.fbx(**fbx_kwargs)
    log(f"Exported rigged FBX -> {fbx_path}")

    if toggled and outline_mod_enabled:
        for sol in toggled:
            sol.show_viewport = True
            sol.show_render = True
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    clear_scene()

    meta_path = os.path.join(args.tex_dir, "meta.json")
    belt_meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    log(f"Importing {args.input} (belt_mode={args.belt_mode}, preserve_tex={args.preserve_existing_tex})...")
    obj = import_and_join(args.input)
    obj = keep_largest_island(obj)
    orient_and_normalize(obj, target_height=args.height, flip_front=args.flip_front)
    smooth_and_decimate(obj, smooth_iters=args.smooth_iters, target_tris=args.target_tris)

    landmarks = compute_landmarks(obj, belt_meta)
    with open(os.path.join(args.out_dir, "landmarks.json"), "w") as f:
        json.dump(landmarks, f, indent=2)

    if args.preserve_existing_tex and obj.data.materials and obj.data.uv_layers:
        log("Preserving existing imported materials/textures (e.g. Hunyuan3DPaintPipeline).")
    else:
        albedo_p, orm_p, emi_p, bmp_p = unwrap_and_bake_textures(
            obj, landmarks, args.tex_dir, args.out_dir, tex_size=args.tex_size,
            skip_bake=args.skip_bake, skip_back_strap=(args.belt_mode == "pro3d"),
        )
        apply_final_pbr_material(obj, albedo_p, orm_p, emi_p, bmp_p)

    if args.outline:
        add_comic_outline(obj)

    arm_obj = build_armature(landmarks, mixamo=args.mixamo_names, include_root=(not args.no_root))
    belt_bname = bone_name("Belt", args.mixamo_names)
    audit = bind_and_verify_weights(
        obj, arm_obj, landmarks, exclude_names={belt_bname}, force_capsule=args.force_capsule_weights
    )
    audit["belt_mode"] = args.belt_mode

    mesh_objs = [obj]
    if args.belt_mode in ("pro3d", "hybrid"):
        belt_obj = build_pro_3d_belt(
            obj, arm_obj, landmarks, mixamo=args.mixamo_names, plaque_only=(args.belt_mode == "hybrid")
        )
        mesh_objs.append(belt_obj)
        audit["belt_vertices"] = len(belt_obj.data.vertices)

    with open(os.path.join(args.out_dir, "rig_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)

    cam = setup_studio(bpy.context.scene, samples=args.samples)
    if args.render:
        render_verification_views(mesh_objs, arm_obj, cam, landmarks, args.out_dir, mixamo=args.mixamo_names)

    export_assets(mesh_objs, arm_obj, args.out_dir, outline_mod_enabled=args.outline)
    log("ALL DONE!")


if __name__ == "__main__":
    main()
