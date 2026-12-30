#!/usr/bin/env python3
"""
Blender Python script to assemble, color-map, shade, rig, light, render, and export
the Blue Form Science 3D character inside Blender (3.6+ / 4.x).

Supports both:
  - The 4-material procedural mesh (models/blue_form_character.glb)
  - A single-mesh Hunyuan3D / Mixamo .glb or .obj (auto-assigns exact Blue Form
    materials by body region: BlueSkin, CompressionShorts, ShortsBand, WristWraps)

Usage (GUI or headless CLI):
  blender --background --python scripts/build_blue_form_blender.py -- \
    --input models/blue_form_hunyuan3d.glb --style toon --outline --render \
    --out models/blue_form_hunyuan3d.blend \
    --export-glb models/blue_form_hunyuan3d_colored.glb

Options (passed after '--'):
  --input PATH       Input .glb/.gltf/.obj mesh (default: models/blue_form_character.glb)
  --style pbr|toon   Material style (default: pbr)
  --outline          Add inverted-hull comic outline (useful with --style toon)
  --no-rig           Skip creating the humanoid armature
  --render           Render a hero PNG to renders/hero.png
  --out PATH         Output .blend path (default: models/blue_form_character.blend)
  --export-glb PATH  Optional path to export a colored .glb copy
"""

import argparse
import os
import subprocess
import sys

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GLB = os.path.join(REPO_ROOT, "models", "blue_form_character.glb")
DEFAULT_OBJ = os.path.join(REPO_ROOT, "models", "blue_form_character.obj")
REF_PATH = os.path.join(REPO_ROOT, "refs", "turnaround.jpg")
GEN_SCRIPT = os.path.join(REPO_ROOT, "scripts", "generate_mesh.py")

PALETTE = {
    "BlueSkin": ("#1B6FE8", 0.40, 0.02),
    "CompressionShorts": ("#4D5158", 0.78, 0.0),
    "ShortsBand": ("#34383F", 0.74, 0.0),
    "WristWraps": ("#40444B", 0.75, 0.0),
}
MAT_ORDER = ["BlueSkin", "CompressionShorts", "ShortsBand", "WristWraps"]


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build Blue Form Science character in Blender")
    parser.add_argument("--input", default=None, help="Path to input .glb, .gltf, or .obj")
    parser.add_argument("--style", choices=["pbr", "toon"], default="pbr")
    parser.add_argument("--outline", action="store_true")
    parser.add_argument("--no-rig", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--out", default=os.path.join(REPO_ROOT, "models", "blue_form_character.blend"))
    parser.add_argument("--export-glb", default=None)
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def resolve_input_path(requested):
    if requested:
        p = requested if os.path.isabs(requested) else os.path.join(REPO_ROOT, requested)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Input mesh not found: {p}")
        return p
    if os.path.exists(DEFAULT_GLB):
        return DEFAULT_GLB
    if os.path.exists(DEFAULT_OBJ):
        return DEFAULT_OBJ
    print("[BlueForm] Mesh files missing — running scripts/generate_mesh.py...")
    subprocess.check_call([sys.executable, GEN_SCRIPT])
    return DEFAULT_GLB


def import_character(input_path):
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
    col = bpy.data.collections.new("BlueFormCharacter")
    bpy.context.scene.collection.children.link(col)

    for obj in mesh_objs:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.shade_smooth()

    # Normalize overall height to 1.82m, centered on X/Y, grounded at Z=0
    all_verts = [obj.matrix_world @ v.co for obj in mesh_objs for v in obj.data.vertices]
    if all_verts:
        z_min = min(v.z for v in all_verts)
        z_max = max(v.z for v in all_verts)
        x_center = 0.5 * (min(v.x for v in all_verts) + max(v.x for v in all_verts))
        y_center = 0.5 * (min(v.y for v in all_verts) + max(v.y for v in all_verts))
        height = max(z_max - z_min, 1e-5)
        scale = 1.82 / height

        for obj in mesh_objs:
            for v in obj.data.vertices:
                w = obj.matrix_world @ v.co
                v.co = obj.matrix_world.inverted() @ Vector((
                    (w.x - x_center) * scale,
                    (w.y - y_center) * scale,
                    (w.z - z_min) * scale,
                ))
            obj.data.update()

    return mesh_objs, col


def hex_to_linear_rgba(h: str):
    h = h.lstrip("#")
    def conv(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r = conv(int(h[0:2], 16) / 255.0)
    g = conv(int(h[2:4], 16) / 255.0)
    b = conv(int(h[4:6], 16) / 255.0)
    return (r, g, b, 1.0)


def ensure_palette_materials():
    for mat_name in MAT_ORDER:
        if bpy.data.materials.get(mat_name) is None:
            bpy.data.materials.new(mat_name)


def assign_blue_form_regions(mesh_objs):
    """
    If the imported mesh doesn't already use the 4 BlueForm palette materials
    (e.g. a single-mesh Hunyuan3D .glb/.obj), assign them automatically by
    normalized body height (Z) and lateral distance (|X|).
    """
    existing = set()
    for obj in mesh_objs:
        for slot in obj.material_slots:
            if slot.material and slot.material.name in PALETTE:
                existing.add(slot.material.name)

    if len(existing) >= 3:
        print("[BlueForm] Mesh already has BlueForm material regions — keeping them.")
        return

    print("[BlueForm] Single-mesh input detected — assigning exact BlueForm regions by Z/|X|...")
    ensure_palette_materials()

    all_verts = [obj.matrix_world @ v.co for obj in mesh_objs for v in obj.data.vertices]
    z_min = min(v.z for v in all_verts)
    z_max = max(v.z for v in all_verts)
    h = max(z_max - z_min, 1e-5)
    cx = 0.5 * (min(v.x for v in all_verts) + max(v.x for v in all_verts))

    for obj in mesh_objs:
        mesh = obj.data
        mesh.materials.clear()
        for name in MAT_ORDER:
            mesh.materials.append(bpy.data.materials[name])

        mw = obj.matrix_world
        for poly in mesh.polygons:
            c = mw @ poly.center
            yn = (c.z - z_min) / h
            ax = abs(c.x - cx) / h

            is_torso_or_leg = ax < 0.132
            if is_torso_or_leg:
                if (0.532 <= yn <= 0.555) or (0.352 <= yn <= 0.362) or (0.255 <= yn <= 0.270):
                    poly.material_index = 2  # ShortsBand
                elif 0.255 <= yn <= 0.555:
                    poly.material_index = 1  # CompressionShorts
                else:
                    poly.material_index = 0  # BlueSkin
            else:
                if 0.492 <= yn <= 0.530:
                    poly.material_index = 3  # WristWraps
                else:
                    poly.material_index = 0  # BlueSkin


def setup_materials(style: str):
    for mat_name, (hex_col, roughness, metallic) in PALETTE.items():
        mat = bpy.data.materials.get(mat_name)
        if not mat:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (500, 0)

        rgba = hex_to_linear_rgba(hex_col)

        if style == "pbr":
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (120, 0)
            bsdf.inputs["Base Color"].default_value = rgba
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Metallic"].default_value = metallic
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        else:
            # Cel / comic shader matching the turnaround sheet
            diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
            diff.location = (-260, 0)
            s2r = nt.nodes.new("ShaderNodeShaderToRGB")
            s2r.location = (-60, 0)
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            ramp.location = (160, 0)
            ramp.color_ramp.interpolation = "CONSTANT"
            dark = (rgba[0] * 0.42, rgba[1] * 0.46, rgba[2] * 0.56, 1.0)
            mid = rgba
            hi = (min(1.0, rgba[0] * 1.25), min(1.0, rgba[1] * 1.25), min(1.0, rgba[2] * 1.25), 1.0)
            elems = ramp.color_ramp.elements
            elems[0].position = 0.0
            elems[0].color = dark
            elems[1].position = 0.34
            elems[1].color = mid
            e2 = ramp.color_ramp.elements.new(0.76)
            e2.color = hi
            nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
            nt.links.new(s2r.outputs["Color"], ramp.inputs["Fac"])
            nt.links.new(ramp.outputs["Color"], out.inputs["Surface"])


def add_comic_outline(mesh_objs):
    mat = bpy.data.materials.get("ComicOutline")
    if mat is None:
        mat = bpy.data.materials.new("ComicOutline")
        mat.use_nodes = True
        mat.use_backface_culling = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.02, 0.03, 0.06, 1.0)
            bsdf.inputs["Roughness"].default_value = 1.0

    for obj in mesh_objs:
        obj.data.materials.append(mat)
        mat_idx = len(obj.data.materials) - 1
        sol = obj.modifiers.new(name="ComicOutline", type="SOLIDIFY")
        sol.thickness = 0.0045
        sol.offset = 1.0
        sol.use_flip_normals = True
        sol.material_offset = mat_idx


def create_humanoid_rig(mesh_objs, col):
    arm_data = bpy.data.armatures.new("BlueFormRig")
    arm_obj = bpy.data.objects.new("BlueFormRig", arm_data)
    col.objects.link(arm_obj)
    arm_obj.show_in_front = True

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent=None, connect=False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        return b

    add_bone("Hips",  (0.0, 0.0, 0.88), (0.0, 0.0, 1.00))
    add_bone("Spine", (0.0, 0.0, 1.00), (0.0, 0.0, 1.22), "Hips", True)
    add_bone("Chest", (0.0, 0.0, 1.22), (0.0, 0.0, 1.44), "Spine", True)
    add_bone("Neck",  (0.0, 0.0, 1.44), (0.0, 0.0, 1.56), "Chest", True)
    add_bone("Head",  (0.0, 0.0, 1.56), (0.0, 0.0, 1.82), "Neck", True)

    for suffix, s in [("L", 1.0), ("R", -1.0)]:
        add_bone(f"Clavicle.{suffix}", (s * 0.06, 0.0, 1.40), (s * 0.24, 0.0, 1.38), "Chest")
        add_bone(f"UpperArm.{suffix}", (s * 0.24, 0.0, 1.38), (s * 0.36, -0.02, 1.06), f"Clavicle.{suffix}", True)
        add_bone(f"Forearm.{suffix}",  (s * 0.36, -0.02, 1.06), (s * 0.42, -0.056, 0.80), f"UpperArm.{suffix}", True)
        add_bone(f"Hand.{suffix}",     (s * 0.42, -0.056, 0.80), (s * 0.43, -0.07, 0.65), f"Forearm.{suffix}", True)

        add_bone(f"Thigh.{suffix}", (s * 0.12, 0.0, 0.88), (s * 0.14, -0.01, 0.51), "Hips")
        add_bone(f"Shin.{suffix}",  (s * 0.14, -0.01, 0.51), (s * 0.15, 0.01, 0.07), f"Thigh.{suffix}", True)
        add_bone(f"Foot.{suffix}",  (s * 0.15, 0.01, 0.07), (s * 0.16, -0.17, 0.02), f"Shin.{suffix}", True)

    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except RuntimeError as exc:
        print(f"[BlueForm] Auto-weights fallback to empty groups: {exc}")
        bpy.ops.object.parent_set(type="ARMATURE_NAME")

    return arm_obj


def add_reference_plane():
    if not os.path.exists(REF_PATH):
        return
    bpy.ops.object.empty_add(type="IMAGE", location=(0.0, 1.6, 0.92), rotation=(1.5708, 0.0, 0.0))
    ref = bpy.context.active_object
    ref.name = "TurnaroundReference"
    ref.data = bpy.data.images.load(REF_PATH)
    ref.empty_display_size = 2.6
    ref.hide_render = True


def setup_studio():
    scene = bpy.context.scene
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    if "BLENDER_EEVEE_NEXT" in engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 24
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1920
    scene.render.film_transparent = False

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.03, 0.05, 0.10, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    def add_area(name, loc, target, energy, color, size):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    add_area("KeyLight",  (2.4, -2.6, 2.8), (0.0, 0.0, 1.0), 360.0, (1.0, 0.98, 0.94), 2.2)
    add_area("FillLight", (-2.6, -1.8, 1.7), (0.0, 0.0, 1.0), 130.0, (0.76, 0.88, 1.0), 2.8)
    add_area("RimLight",  (-0.6, 2.4, 2.2), (0.0, 0.0, 1.1), 260.0, (0.45, 0.82, 1.0), 1.8)

    cam_d = bpy.data.cameras.new("HeroCamera")
    cam_d.lens = 52.0
    cam_o = bpy.data.objects.new("HeroCamera", cam_d)
    bpy.context.scene.collection.objects.link(cam_o)
    cam_o.location = (0.45, -4.1, 1.0)
    direction = Vector((0.0, 0.0, 0.91)) - cam_o.location
    cam_o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o


def export_glb(path, mesh_objs):
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    # glTF exports standard PBR colors cleanly, so temporarily switch to PBR for export
    setup_materials("pbr")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mesh_objs:
        obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=abs_path,
        use_selection=True,
        export_format="GLB",
        export_apply=False,
    )
    print(f"[BlueForm] Exported colored GLB -> {abs_path}")


def main():
    args = parse_args()
    clear_scene()
    input_path = resolve_input_path(args.input)
    print(f"[BlueForm] Importing {input_path}...")
    mesh_objs, col = import_character(input_path)
    assign_blue_form_regions(mesh_objs)
    setup_materials(args.style)
    if args.outline:
        add_comic_outline(mesh_objs)
    if not args.no_rig:
        create_humanoid_rig(mesh_objs, col)
    add_reference_plane()
    setup_studio()

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    print(f"[BlueForm] Saved Blender file -> {out_path}")

    if args.render:
        render_dir = os.path.join(REPO_ROOT, "renders")
        os.makedirs(render_dir, exist_ok=True)
        bpy.context.scene.render.filepath = os.path.join(render_dir, "hero.png")
        bpy.ops.render.render(write_still=True)
        print(f"[BlueForm] Rendered hero PNG -> {bpy.context.scene.render.filepath}")

    if args.export_glb:
        export_glb(args.export_glb, mesh_objs)


if __name__ == "__main__":
    main()
