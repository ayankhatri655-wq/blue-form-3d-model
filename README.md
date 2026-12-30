# Blue Form Science — 3D Character Model

Procedural 3D model and Blender build pipeline for the **Blue Form Science** (`@BlueFormScience`) character turnaround sheet.

## Preview

![4-view render preview](refs/preview_4view.png)

### Reference Turnaround

![Original turnaround sheet](refs/turnaround.jpg)

## What's Inside

| Path | Description |
| --- | --- |
| `models/blue_form_character.glb` | Ready-to-import **glTF 2.0 binary** 3D mesh with PBR materials & smooth vertex normals (`1.82 m` tall, Y-up, ~490 KB) |
| `models/blue_form_character.obj` + `.mtl` | Clean **quad-dominant Wavefront OBJ** mesh grouped by body part (`Head`, `Torso`, `Arm_L`, `Arm_R`, `Leg_L`, `Leg_R`) |
| `scripts/generate_mesh.py` | Pure-Python (zero-dependency) procedural generator that builds the `.obj`, `.mtl`, and `.glb` meshes |
| `scripts/build_blue_form_blender.py` | Native **Blender Python (`bpy`)** script that imports the character, applies Subsurf + materials (PBR or cel/toon), adds a humanoid armature rig, sets up 3-point lighting & 9:16 Shorts camera, and saves `.blend` |
| `viewer/index.html` | Interactive Three.js 3D viewer (orbit, zoom, wireframe, auto-rotate) |
| `refs/turnaround.jpg` | Original character turnaround sheet |

## Mesh Stats

- **Parts**: `Head`, `Torso`, `Arm_L`, `Arm_R`, `Leg_L`, `Leg_R`
- **Vertices**: 13,180
- **Faces**: 12,572 quads + 1,088 tris (26,232 equiv. triangles)
- **Height**: `1.821 m` (`Y = 0` grounded soles)
- **Materials**:
  - `BlueSkin` (`#1B6FE8`) — muscular featureless body, calves, hands, feet
  - `CompressionShorts` (`#4D5158`) — athletic upper compression shorts
  - `ShortsBand` (`#34383F`) — waistband & knee sleeve trim
  - `WristWraps` (`#40444B`) — wrist wrap cuffs

## Quick Start in Blender

### Option 1: Direct Import (Fastest)
1. Open **Blender** (3.6+ or 4.x).
2. Go to **File → Import → glTF 2.0 (.glb/.gltf)** and choose `models/blue_form_character.glb` (or import `models/blue_form_character.obj` for quad topology).

### Option 2: Automated Build + Rig + Studio Setup
Run the included Blender Python script:

```bash
# Standard PBR setup + humanoid rig + 9:16 studio camera
blender --background --python scripts/build_blue_form_blender.py

# Comic/cel-shaded style with inverted-hull outline + hero PNG render
blender --background --python scripts/build_blue_form_blender.py -- --style toon --outline --render
```

This creates `models/blue_form_character.blend` complete with:
- Smooth shading + Subdivision Surface modifier
- `BlueFormRig` humanoid armature (`Hips`, `Spine`, `Chest`, `Neck`, `Head`, `Clavicle`, `UpperArm`, `Forearm`, `Hand`, `Thigh`, `Shin`, `Foot` L/R)
- Turnaround sheet mounted on a background reference plane (hidden from render)
- 3-point studio lighting & 1080×1920 vertical camera

### Regenerate Meshes (Zero Dependencies)

```bash
python3 scripts/generate_mesh.py
```

### Interactive Web Viewer

```bash
python3 -m http.server 8000
# Open http://localhost:8000/viewer/
```
