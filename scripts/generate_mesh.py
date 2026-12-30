#!/usr/bin/env python3
"""
Procedural 3D mesh generator for the Blue Form Science character.
Zero external dependencies (pure Python 3 stdlib).

Outputs:
  - models/blue_form_character.obj  (quad-dominant Wavefront OBJ with groups & smooth normals)
  - models/blue_form_character.mtl  (matching materials)
  - models/blue_form_character.glb  (glTF 2.0 binary with PBR materials & smooth normals)

Coordinate system: Right-handed, Y-up, meters.
  +Y = up (0.00m soles -> 1.82m crown)
  +Z = front (facing viewer)
  +X = character's left
"""

import json
import math
import os
import struct
from typing import Callable, Dict, List, Optional, Tuple

Vec3 = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# Materials (sRGB hex converted to linear for glTF 2.0)
# ---------------------------------------------------------------------------
def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_rgb(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


MATERIALS: Dict[str, dict] = {
    "BlueSkin": {
        "hex": "#1B6FE8",
        "roughness": 0.42,
        "metallic": 0.02,
    },
    "CompressionShorts": {
        "hex": "#4D5158",
        "roughness": 0.78,
        "metallic": 0.0,
    },
    "ShortsBand": {
        "hex": "#34383F",
        "roughness": 0.74,
        "metallic": 0.0,
    },
    "WristWraps": {
        "hex": "#40444B",
        "roughness": 0.75,
        "metallic": 0.0,
    },
}


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------
def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: Vec3) -> Vec3:
    length = math.sqrt(v_dot(a, a))
    if length < 1e-10:
        return (0.0, 1.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-9:
        return 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def gauss(x: float, mu: float, sigma: float) -> float:
    d = (x - mu) / sigma
    return math.exp(-0.5 * d * d)


def interp_profile(keys: List[Tuple[float, Tuple[float, ...]]], t: float) -> Tuple[float, ...]:
    """Catmull-Rom-like smoothstep piecewise interpolation across profile keys."""
    if t <= keys[0][0]:
        return keys[0][1]
    if t >= keys[-1][0]:
        return keys[-1][1]
    for i in range(len(keys) - 1):
        t0, v0 = keys[i]
        t1, v1 = keys[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0)
            s = u * u * (3.0 - 2.0 * u)
            return tuple(lerp(a, b, s) for a, b in zip(v0, v1))
    return keys[-1][1]


def superellipse_pt(theta: float, rx: float, rz: float, p: float = 2.0) -> Tuple[float, float]:
    ct = math.cos(theta)
    st = math.sin(theta)
    exp = 2.0 / p
    x = math.copysign(abs(ct) ** exp, ct) * rx
    z = math.copysign(abs(st) ** exp, st) * rz
    return x, z


# ---------------------------------------------------------------------------
# Mesh container (quad faces + per-face material)
# ---------------------------------------------------------------------------
class MeshPart:
    def __init__(self, name: str, material: str):
        self.name = name
        self.default_material = material
        self.verts: List[Vec3] = []
        self.quads: List[Tuple[int, int, int, int, str]] = []
        self.tris: List[Tuple[int, int, int, str]] = []

    def add_vert(self, p: Vec3) -> int:
        idx = len(self.verts)
        self.verts.append(p)
        return idx

    def add_quad(self, a: int, b: int, c: int, d: int, mat: Optional[str] = None):
        self.quads.append((a, b, c, d, mat or self.default_material))

    def add_tri(self, a: int, b: int, c: int, mat: Optional[str] = None):
        self.tris.append((a, b, c, mat or self.default_material))

    def compute_normals(self) -> List[Vec3]:
        acc = [(0.0, 0.0, 0.0)] * len(self.verts)

        def accum(i0: int, i1: int, i2: int):
            p0, p1, p2 = self.verts[i0], self.verts[i1], self.verts[i2]
            n = v_cross(v_sub(p1, p0), v_sub(p2, p0))
            for idx in (i0, i1, i2):
                acc[idx] = v_add(acc[idx], n)

        for a, b, c, d, _ in self.quads:
            accum(a, b, c)
            accum(a, c, d)
        for a, b, c, _ in self.tris:
            accum(a, b, c)

        return [v_norm(n) for n in acc]


def add_lofted_tube(
    part: MeshPart,
    rings: List[List[Vec3]],
    ring_mats: Optional[List[str]] = None,
    cap_start: bool = False,
    cap_end: bool = False,
    cap_start_mat: Optional[str] = None,
    cap_end_mat: Optional[str] = None,
    invert_winding: bool = False,
):
    """Connect rings (each with N verts, CCW when viewed from ring_end looking toward ring_start)."""
    n_rings = len(rings)
    n_seg = len(rings[0])
    ring_indices: List[List[int]] = []
    for ring in rings:
        ring_indices.append([part.add_vert(p) for p in ring])

    for i in range(n_rings - 1):
        mat = ring_mats[i] if ring_mats else part.default_material
        r0 = ring_indices[i]
        r1 = ring_indices[i + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            if not invert_winding:
                part.add_quad(r0[j], r0[jn], r1[jn], r1[j], mat)
            else:
                part.add_quad(r0[j], r1[j], r1[jn], r0[jn], mat)

    if cap_start:
        c = (0.0, 0.0, 0.0)
        for p in rings[0]:
            c = v_add(c, p)
        c = v_scale(c, 1.0 / n_seg)
        ci = part.add_vert(c)
        r0 = ring_indices[0]
        m = cap_start_mat or (ring_mats[0] if ring_mats else part.default_material)
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            if not invert_winding:
                part.add_tri(ci, r0[jn], r0[j], m)
            else:
                part.add_tri(ci, r0[j], r0[jn], m)

    if cap_end:
        c = (0.0, 0.0, 0.0)
        for p in rings[-1]:
            c = v_add(c, p)
        c = v_scale(c, 1.0 / n_seg)
        ci = part.add_vert(c)
        rl = ring_indices[-1]
        m = cap_end_mat or (ring_mats[-1] if ring_mats else part.default_material)
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            if not invert_winding:
                part.add_tri(ci, rl[j], rl[jn], m)
            else:
                part.add_tri(ci, rl[jn], rl[j], m)


def add_ellipsoid(
    part: MeshPart,
    center: Vec3,
    rx: float,
    ry: float,
    rz: float,
    n_lat: int = 10,
    n_lon: int = 16,
    mat: Optional[str] = None,
    deform: Optional[Callable[[float, float, float], Vec3]] = None,
):
    rings: List[List[Vec3]] = []
    for i in range(1, n_lat):
        phi = -math.pi * 0.5 + math.pi * (i / n_lat)
        cp = math.cos(phi)
        sp = math.sin(phi)
        ring: List[Vec3] = []
        for j in range(n_lon):
            th = 2.0 * math.pi * (j / n_lon)
            x = rx * cp * math.cos(th)
            y = ry * sp
            z = rz * cp * math.sin(th)
            if deform:
                x, y, z = deform(x, y, z)
            ring.append((center[0] + x, center[1] + y, center[2] + z))
        rings.append(ring)

    # Bottom pole
    bx, by, bz = (0.0, -ry, 0.0)
    if deform:
        bx, by, bz = deform(bx, by, bz)
    bot_i = part.add_vert((center[0] + bx, center[1] + by, center[2] + bz))

    # Top pole
    tx, ty, tz = (0.0, ry, 0.0)
    if deform:
        tx, ty, tz = deform(tx, ty, tz)
    top_i = part.add_vert((center[0] + tx, center[1] + ty, center[2] + tz))

    m = mat or part.default_material
    ring_idx: List[List[int]] = [[part.add_vert(p) for p in r] for r in rings]

    # Bottom cap
    r0 = ring_idx[0]
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        part.add_tri(bot_i, r0[j], r0[jn], m)

    # Middle quads
    for i in range(len(ring_idx) - 1):
        ra = ring_idx[i]
        rb = ring_idx[i + 1]
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            part.add_quad(ra[j], rb[j], rb[jn], ra[jn], m)

    # Top cap
    rl = ring_idx[-1]
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        part.add_tri(top_i, rl[jn], rl[j], m)


def build_frame(tangent: Vec3, hint_front: Vec3 = (0.0, 0.0, 1.0)) -> Tuple[Vec3, Vec3, Vec3]:
    t = v_norm(tangent)
    side = v_cross(t, hint_front)
    if math.sqrt(v_dot(side, side)) < 1e-5:
        side = v_cross(t, (1.0, 0.0, 0.0))
    side = v_norm(side)
    front = v_norm(v_cross(side, t))
    return side, front, t


def ensure_outward_normals(part: MeshPart):
    """Quick signed-volume check; flips faces if volume is negative."""
    vol = 0.0

    def tri_vol(i0: int, i1: int, i2: int) -> float:
        a, b, c = part.verts[i0], part.verts[i1], part.verts[i2]
        return v_dot(a, v_cross(b, c)) / 6.0

    for a, b, c, d, _ in part.quads:
        vol += tri_vol(a, b, c) + tri_vol(a, c, d)
    for a, b, c, _ in part.tris:
        vol += tri_vol(a, b, c)

    if vol < 0.0:
        part.quads = [(a, d, c, b, m) for (a, b, c, d, m) in part.quads]
        part.tris = [(a, c, b, m) for (a, b, c, m) in part.tris]


# ---------------------------------------------------------------------------
# Anatomy Builders
# ---------------------------------------------------------------------------
def build_head() -> MeshPart:
    """Smooth featureless athletic humanoid head (1.55m -> 1.82m)."""
    part = MeshPart("Head", "BlueSkin")
    n_seg = 40
    n_rings = 26
    y_bot, y_top = 1.545, 1.820
    # Profile: (t, rx, rz_front, rz_back, z_center, superellipse_p)
    keys = [
        (0.00, (0.042, 0.046, 0.044, 0.010, 2.0)),
        (0.10, (0.056, 0.068, 0.056, 0.012, 2.08)),
        (0.24, (0.071, 0.088, 0.074, 0.012, 2.15)),
        (0.42, (0.082, 0.095, 0.088, 0.006, 2.12)),
        (0.60, (0.086, 0.096, 0.096, 0.000, 2.05)),
        (0.76, (0.080, 0.088, 0.092, -0.004, 2.02)),
        (0.88, (0.062, 0.068, 0.072, -0.006, 2.00)),
        (0.95, (0.042, 0.046, 0.048, -0.006, 2.00)),
        (0.99, (0.018, 0.020, 0.020, -0.006, 2.00)),
        (1.00, (0.003, 0.003, 0.003, -0.006, 2.00)),
    ]
    rings: List[List[Vec3]] = []
    for i in range(n_rings + 1):
        t = i / n_rings
        rx, rzf, rzb, zc, p = interp_profile(keys, t)
        y = lerp(y_bot, y_top, t)
        ring: List[Vec3] = []
        for j in range(n_seg):
            th = 2.0 * math.pi * (j / n_seg)
            st = math.sin(th)
            ct = math.cos(th)
            rz = rzf if st >= 0.0 else rzb
            x, z = superellipse_pt(th, rx, rz, p)
            # Subtle brow & cheekbone fullness, balanced chin forward
            jaw_taper = gauss(t, 0.22, 0.12) * max(0.0, st)
            z += 0.006 * jaw_taper * (abs(st) ** 1.4)
            x *= 1.0 - 0.14 * jaw_taper * (abs(st) ** 2.0)
            # Subtle cranial back-occipital curve
            occ = gauss(t, 0.56, 0.18) * max(0.0, -st)
            z -= 0.007 * occ
            ring.append((x, y, zc + z))
        rings.append(ring)

    add_lofted_tube(part, rings, cap_start=True, cap_end=True, invert_winding=True)
    ensure_outward_normals(part)
    return part


def build_torso_and_neck() -> MeshPart:
    """
    Sculpted muscular neck, traps, chest/pecs, lats, 6-pack abs,
    spine groove, and compression shorts pelvis/waistband.
    """
    part = MeshPart("Torso", "BlueSkin")
    n_seg = 56
    n_rings = 58
    y_bot, y_top = 0.775, 1.575

    # (y, rx, rz_front, rz_back, z_off, p)
    keys = [
        (0.775, (0.148, 0.098, 0.106, -0.008, 2.30)), # pelvis lower taper inside thighs
        (0.835, (0.188, 0.108, 0.122, -0.012, 2.40)), # hip / glute lower sweep
        (0.885, (0.182, 0.108, 0.118, -0.010, 2.38)), # hip / upper glute peak
        (0.920, (0.166, 0.106, 0.108, -0.006, 2.35)), # lower waistband
        (0.955, (0.152, 0.104, 0.100, -0.002, 2.32)), # top of waistband
        (1.005, (0.144, 0.104, 0.094, 0.000, 2.30)),  # narrow athletic waist
        (1.080, (0.154, 0.112, 0.098, 0.004, 2.35)),  # obliques / mid abs
        (1.170, (0.176, 0.122, 0.108, 0.006, 2.35)),  # serratus / lower ribs
        (1.260, (0.212, 0.130, 0.118, 0.004, 2.35)),  # lats flare / lower pec
        (1.345, (0.236, 0.138, 0.124, 0.002, 2.32)),  # pec peak / wide lats
        (1.410, (0.228, 0.124, 0.116, -0.002, 2.25)), # upper chest / clavicle
        (1.455, (0.162, 0.098, 0.098, -0.004, 2.12)), # broad traps sweep
        (1.498, (0.092, 0.074, 0.076, -0.002, 2.05)), # thick neck base
        (1.545, (0.068, 0.064, 0.066, 0.002, 2.02)),  # mid neck
        (1.575, (0.062, 0.060, 0.062, 0.006, 2.00)),  # upper neck inside head
    ]

    rings: List[List[Vec3]] = []
    ys: List[float] = []
    for i in range(n_rings + 1):
        y = lerp(y_bot, y_top, i / n_rings)
        ys.append(y)
        rx, rzf, rzb, zc, p = interp_profile(keys, y)
        ring: List[Vec3] = []
        for j in range(n_seg):
            th = 2.0 * math.pi * (j / n_seg)
            ct = math.cos(th)
            st = math.sin(th)
            rz = rzf if st >= 0.0 else rzb
            x, z = superellipse_pt(th, rx, rz, p)
            abs_x = abs(ct)

            # ---- Front musculature (st > 0) ----
            if st > 0.0:
                front_w = st ** 1.2
                # Pectorals: two bold cushions separated by sternum groove
                pec_y = gauss(y, 1.325, 0.056)
                pec_x = gauss(abs_x, 0.44, 0.25)
                sternum = gauss(abs_x, 0.0, 0.10) * gauss(y, 1.315, 0.075)
                pec_under = gauss(y, 1.248, 0.018) * gauss(abs_x, 0.42, 0.28)
                z += front_w * (0.026 * pec_y * pec_x - 0.011 * sternum - 0.009 * pec_under)

                # 6-pack Rectus Abdominis
                abs_zone = smoothstep(0.955, 0.995, y) * (1.0 - smoothstep(1.195, 1.245, y))
                linea_alba = gauss(abs_x, 0.0, 0.065)
                ab_cols = gauss(abs_x, 0.22, 0.115)
                ab_rows = (
                    gauss(y, 1.015, 0.023)
                    + gauss(y, 1.080, 0.023)
                    + gauss(y, 1.148, 0.024)
                    + gauss(y, 1.208, 0.022)
                )
                z += front_w * abs_zone * (0.012 * ab_cols * ab_rows - 0.006 * linea_alba)

                # Obliques
                obl = gauss(abs_x, 0.72, 0.18) * gauss(y, 1.045, 0.070)
                x += math.copysign(0.008 * obl, ct)
                z += 0.005 * obl * front_w

                # Slight lower belly taper into waistband
                waist_cinch = gauss(y, 0.930, 0.022)
                z -= 0.004 * waist_cinch * front_w

            # ---- Back musculature (st < 0) ----
            else:
                back_w = (-st) ** 1.15
                # Spine central groove
                spine = gauss(abs_x, 0.0, 0.11) * smoothstep(0.94, 1.02, y) * (1.0 - smoothstep(1.42, 1.48, y))
                z += back_w * 0.012 * spine

                # Upper back / Scapulae & Rhomboids
                scap = gauss(abs_x, 0.42, 0.23) * gauss(y, 1.335, 0.068)
                z -= back_w * 0.022 * scap

                # Lats outward V-sweep
                lat = gauss(abs_x, 0.78, 0.20) * gauss(y, 1.270, 0.082)
                x += math.copysign(0.018 * lat, ct)
                z -= back_w * 0.012 * lat

                # Erector spinae columns
                erect = gauss(abs_x, 0.23, 0.13) * gauss(y, 1.08, 0.11)
                z -= back_w * 0.010 * erect

                # Glutes (twin athletic mounds inside compression shorts)
                glute_y = gauss(y, 0.865, 0.052)
                glute_x = gauss(abs_x, 0.36, 0.24)
                glute_cleft = gauss(abs_x, 0.0, 0.09) * gauss(y, 0.86, 0.055)
                z -= back_w * (0.028 * glute_y * glute_x - 0.016 * glute_cleft)

            # Trapezius slope bump
            trap = gauss(y, 1.462, 0.032) * gauss(abs_x, 0.55, 0.30)
            y_disp = 0.010 * trap

            ring.append((x, y + y_disp, zc + z))
        rings.append(ring)

    # Material assignment per band matching turnaround sheet
    ring_mats: List[str] = []
    for i in range(n_rings):
        y_mid = 0.5 * (ys[i] + ys[i + 1])
        if y_mid < 0.910:
            ring_mats.append("CompressionShorts")
        elif y_mid < 0.952:
            ring_mats.append("ShortsBand")
        else:
            ring_mats.append("BlueSkin")

    add_lofted_tube(
        part,
        rings,
        ring_mats=ring_mats,
        cap_start=True,
        cap_end=True,
        cap_start_mat="CompressionShorts",
        cap_end_mat="BlueSkin",
        invert_winding=True,
    )
    ensure_outward_normals(part)
    return part


def build_arm(side: int) -> MeshPart:
    """
    side = +1 (left arm, +X) or -1 (right arm, -X).
    Builds muscular deltoid cap, bicep/tricep, elbow, forearm, wrist wrap,
    palm, thumb, and 4 slightly curved fingers.
    """
    label = "Arm_L" if side > 0 else "Arm_R"
    part = MeshPart(label, "BlueSkin")

    # Centerline points from shoulder socket down through wrist in athletic A-pose
    pts: List[Tuple[float, Vec3, float, float]] = [
        # (s, center, rx_side_front, rz_front_back)
        (0.00, (side * 0.185, 1.385, -0.004), 0.086, 0.088), # deep shoulder root inside torso
        (0.09, (side * 0.252, 1.375, -0.004), 0.090, 0.088), # deltoid peak
        (0.20, (side * 0.296, 1.298, -0.002), 0.074, 0.078), # deltoid taper
        (0.32, (side * 0.324, 1.210, 0.004),  0.070, 0.076), # bicep / tricep peak
        (0.46, (side * 0.346, 1.115, 0.014),  0.059, 0.063), # lower upper-arm
        (0.54, (side * 0.358, 1.062, 0.020),  0.052, 0.054), # elbow
        (0.65, (side * 0.376, 0.992, 0.032),  0.059, 0.058), # upper forearm peak
        (0.79, (side * 0.396, 0.910, 0.044),  0.047, 0.046), # mid-lower forearm
        (0.89, (side * 0.408, 0.858, 0.050),  0.042, 0.039), # wrist wrap top
        (0.95, (side * 0.415, 0.822, 0.054),  0.041, 0.038), # wrist wrap mid
        (1.00, (side * 0.420, 0.796, 0.056),  0.038, 0.035), # wrist wrap bottom
    ]

    n_seg = 28
    n_rings = 38
    s_keys = [(p[0], (p[1][0], p[1][1], p[1][2], p[2], p[3])) for p in pts]
    rings: List[List[Vec3]] = []
    s_vals: List[float] = []

    for i in range(n_rings + 1):
        s = i / n_rings
        s_vals.append(s)
        cx, cy, cz, rx, rz = interp_profile(s_keys, s)
        # Tangent along arm centerline
        s_prev = max(0.0, s - 0.01)
        s_next = min(1.0, s + 0.01)
        p0 = interp_profile(s_keys, s_prev)[:3]
        p1 = interp_profile(s_keys, s_next)[:3]
        tangent = v_sub(p1, p0)
        u_vec, v_vec, _ = build_frame(tangent, (0.0, 0.0, 1.0))

        ring: List[Vec3] = []
        for j in range(n_seg):
            th = 2.0 * math.pi * (j / n_seg)
            ct = math.cos(th)
            st = math.sin(th)
            # Bicep front peak & tricep back horseshoe
            bicep = gauss(s, 0.33, 0.08) * max(0.0, st) ** 1.4
            tricep = gauss(s, 0.30, 0.08) * max(0.0, -st) ** 1.3
            delt = gauss(s, 0.11, 0.07) * max(0.0, side * ct + 0.25)
            # Subtle raised edge for wrist wrap cuff
            wrap_puff = 0.0045 * smoothstep(0.875, 0.895, s) * (1.0 - smoothstep(0.995, 1.005, s))
            local_rx = rx + wrap_puff + 0.010 * delt
            local_rz = rz + wrap_puff + 0.012 * bicep + 0.010 * tricep

            offset = v_add(v_scale(u_vec, ct * local_rx), v_scale(v_vec, st * local_rz))
            ring.append(v_add((cx, cy, cz), offset))
        rings.append(ring)

    ring_mats: List[str] = []
    for i in range(n_rings):
        s_mid = 0.5 * (s_vals[i] + s_vals[i + 1])
        ring_mats.append("WristWraps" if s_mid >= 0.875 else "BlueSkin")

    add_lofted_tube(
        part,
        rings,
        ring_mats=ring_mats,
        cap_start=True,
        cap_end=True,
        cap_start_mat="BlueSkin",
        cap_end_mat="WristWraps",
        invert_winding=False,
    )

    # Extra rounded deltoid cap bridging smoothly into upper chest/traps
    add_ellipsoid(
        part,
        center=(side * 0.232, 1.374, -0.004),
        rx=0.092,
        ry=0.088,
        rz=0.090,
        n_lat=14,
        n_lon=22,
        mat="BlueSkin",
    )

    # ---- Hand (palm + thumb + 4 fingers) ----
    wrist = (side * 0.420, 0.796, 0.056)
    palm_keys = [
        (0.0, (0.00, 0.000, 0.000, 0.032, 0.022)),
        (0.35, (side * 0.008, -0.034, 0.005, 0.044, 0.022)),
        (0.78, (side * 0.012, -0.074, 0.010, 0.046, 0.019)),
        (1.0, (side * 0.010, -0.092, 0.012, 0.040, 0.016)),
    ]
    palm_rings: List[List[Vec3]] = []
    for i in range(9):
        t = i / 8
        ox, oy, oz, px, pz = interp_profile(palm_keys, t)
        ring = []
        for j in range(18):
            th = 2.0 * math.pi * (j / 18)
            x, z = superellipse_pt(th, px, pz, 2.4)
            # Palms orient mostly inward (thickness along X, width along Z!)
            ring.append((wrist[0] + ox + z, wrist[1] + oy, wrist[2] + oz + x))
        palm_rings.append(ring)
    add_lofted_tube(part, palm_rings, cap_start=True, cap_end=True, invert_winding=False)

    # Thumb (pointing forward & slightly inward)
    thumb_pts = [
        (0.00, (side * 0.004, -0.032, 0.034), 0.015),
        (0.45, (side * -0.010, -0.064, 0.058), 0.013),
        (0.85, (side * -0.018, -0.090, 0.070), 0.011),
        (1.00, (side * -0.020, -0.102, 0.074), 0.008),
    ]
    t_keys = [(p[0], (p[1][0], p[1][1], p[1][2], p[2])) for p in thumb_pts]
    t_rings: List[List[Vec3]] = []
    for i in range(7):
        s = i / 6
        ox, oy, oz, r = interp_profile(t_keys, s)
        s0, s1 = max(0.0, s - 0.02), min(1.0, s + 0.02)
        p0, p1 = interp_profile(t_keys, s0)[:3], interp_profile(t_keys, s1)[:3]
        u, v, _ = build_frame(v_sub(p1, p0), (1.0, 0.0, 0.0))
        ring = []
        for j in range(10):
            th = 2.0 * math.pi * (j / 10)
            off = v_add(v_scale(u, math.cos(th) * r), v_scale(v, math.sin(th) * r))
            ring.append(v_add(wrist, v_add((ox, oy, oz), off)))
        t_rings.append(ring)
    add_lofted_tube(part, t_rings, cap_start=True, cap_end=True, invert_winding=False)

    # 4 Fingers (index -> pinky)
    finger_specs = [
        # (z_offset, length, radius, inward_curl)
        (0.027, 0.078, 0.0110, 0.018),
        (0.009, 0.086, 0.0114, 0.020),
        (-0.010, 0.080, 0.0108, 0.020),
        (-0.027, 0.064, 0.0095, 0.018),
    ]
    for fz, flen, frad, curl in finger_specs:
        f_rings: List[List[Vec3]] = []
        for i in range(7):
            s = i / 6
            fx = side * (0.012 - curl * (s ** 1.7))
            fy = -0.084 - flen * s
            fz_s = fz + 0.005 * s
            r = frad * (1.0 - 0.30 * (s ** 1.6))
            ring = []
            for j in range(10):
                th = 2.0 * math.pi * (j / 10)
                ring.append((
                    wrist[0] + fx + r * math.cos(th),
                    wrist[1] + fy,
                    wrist[2] + fz_s + r * math.sin(th),
                ))
            f_rings.append(ring)
        add_lofted_tube(part, f_rings, cap_start=True, cap_end=True, invert_winding=False)

    ensure_outward_normals(part)
    return part


def build_leg(side: int) -> MeshPart:
    """
    side = +1 (left leg, +X) or -1 (right leg, -X).
    Matches turnaround sheet:
      - Upper thigh: CompressionShorts (y = 0.61 -> 0.89)
      - Knee sleeve / lower thigh band: ShortsBand (y = 0.45 -> 0.61)
      - Bare sculpted calf & ankle & foot: BlueSkin (y = 0.00 -> 0.45)
    """
    label = "Leg_L" if side > 0 else "Leg_R"
    part = MeshPart(label, "BlueSkin")

    # (y, cx_abs, cz, rx, rz_front, rz_back, p)
    keys = [
        (0.025, (0.149, -0.004, 0.040, 0.052, 0.046, 2.05)), # ankle socket into foot
        (0.075, (0.148, -0.008, 0.042, 0.048, 0.046, 2.05)), # lower ankle
        (0.125, (0.148, -0.010, 0.042, 0.048, 0.048, 2.06)), # narrow ankle
        (0.215, (0.148, -0.013, 0.050, 0.052, 0.058, 2.12)), # lower calf taper
        (0.320, (0.146, -0.014, 0.068, 0.060, 0.072, 2.18)), # gastrocnemius calf peak
        (0.395, (0.144, -0.006, 0.066, 0.058, 0.066, 2.15)), # upper calf
        (0.455, (0.140, 0.004,  0.062, 0.062, 0.058, 2.15)), # knee sleeve bottom (blue->band)
        (0.515, (0.138, 0.010,  0.068, 0.072, 0.062, 2.20)), # knee / patella
        (0.590, (0.134, 0.006,  0.082, 0.082, 0.078, 2.22)), # lower quad sweep
        (0.625, (0.130, 0.002,  0.088, 0.088, 0.086, 2.24)), # band->shorts seam
        (0.715, (0.118, -0.002, 0.100, 0.098, 0.100, 2.28)), # mid quad peak
        (0.810, (0.100, -0.006, 0.096, 0.098, 0.106, 2.28)), # upper thigh tucked under hip
        (0.885, (0.082, -0.008, 0.076, 0.080, 0.086, 2.20)), # hip root smoothly inside pelvis
    ]

    n_seg = 36
    n_rings = 50
    y_bot, y_top = 0.025, 0.885
    rings: List[List[Vec3]] = []
    ys: List[float] = []

    for i in range(n_rings + 1):
        y = lerp(y_bot, y_top, i / n_rings)
        ys.append(y)
        cx_abs, cz, rx, rzf, rzb, p = interp_profile(keys, y)
        cx = side * cx_abs
        ring: List[Vec3] = []
        for j in range(n_seg):
            th = 2.0 * math.pi * (j / n_seg)
            ct = math.cos(th)
            st = math.sin(th)
            rz = rzf if st >= 0.0 else rzb
            x, z = superellipse_pt(th, rx, rz, p)

            # Quad sweep (outer-front)
            outer_w = max(0.0, side * ct)
            if st > 0.0:
                quad = gauss(y, 0.695, 0.085) * (st ** 1.1)
                z += 0.014 * quad
                x += side * 0.012 * quad * outer_w
                # Vastus medialis teardrop near knee
                teardrop = gauss(y, 0.565, 0.036) * max(0.0, -side * ct) * (st ** 1.1)
                x -= side * 0.008 * teardrop
                z += 0.008 * teardrop
            else:
                # Hamstring fullness
                ham = gauss(y, 0.720, 0.085) * ((-st) ** 1.2)
                z -= 0.010 * ham
                # Calf twin-head bulge
                calf_y = gauss(y, 0.325, 0.058)
                calf_split = gauss(abs(ct), 0.38, 0.26)
                z -= 0.012 * calf_y * ((-st) ** 1.3) * (0.65 + 0.55 * calf_split)

            # Slight cloth thickness step on shorts & knee sleeves
            if y >= 0.455:
                step = 0.0035 * smoothstep(0.450, 0.462, y)
                x += math.copysign(step, x) if abs(x) > 1e-4 else 0.0
                z += math.copysign(step, z) if abs(z) > 1e-4 else 0.0

            ring.append((cx + x, y, cz + z))
        rings.append(ring)

    ring_mats: List[str] = []
    for i in range(n_rings):
        y_mid = 0.5 * (ys[i] + ys[i + 1])
        if y_mid < 0.455:
            ring_mats.append("BlueSkin")
        elif y_mid < 0.618:
            ring_mats.append("ShortsBand")
        else:
            ring_mats.append("CompressionShorts")

    add_lofted_tube(
        part,
        rings,
        ring_mats=ring_mats,
        cap_start=True,
        cap_end=True,
        cap_start_mat="BlueSkin",
        cap_end_mat="CompressionShorts",
        invert_winding=True,
    )

    # ---- Sculpted Foot (grounded at y = 0.000) ----
    foot_cx = side * 0.150
    foot_yaw = side * math.radians(9.0)
    cos_y, sin_y = math.cos(foot_yaw), math.sin(foot_yaw)

    # Foot loft along Z from heel (-0.068) to toes (+0.188)
    # (z_local, y_bot, y_top, rx)
    f_keys = [
        (-0.068, (0.008, 0.036, 0.022)), # heel back
        (-0.042, (0.000, 0.064, 0.038)), # heel main
        (0.005,  (0.000, 0.072, 0.040)), # ankle base
        (0.062,  (0.006, 0.056, 0.044)), # arch
        (0.118,  (0.000, 0.042, 0.052)), # ball of foot
        (0.162,  (0.000, 0.028, 0.048)), # base of toes
        (0.186,  (0.002, 0.020, 0.034)), # toe tips
    ]
    foot_rings: List[List[Vec3]] = []
    for i in range(17):
        z_loc = lerp(-0.068, 0.186, i / 16)
        yb, yt, frx = interp_profile(f_keys, z_loc)
        yc = 0.5 * (yb + yt)
        ry = max(0.006, 0.5 * (yt - yb))
        ring = []
        for j in range(20):
            th = 2.0 * math.pi * (j / 20)
            lx, ly = superellipse_pt(th, frx, ry, 2.35)
            # Flatten bottom slightly to sit cleanly on floor plane y = 0
            py = max(0.0, yc + ly)
            # Slight asymmetry: big toe inner side slightly longer/fuller
            if z_loc > 0.10:
                lx += side * 0.004 * smoothstep(0.10, 0.18, z_loc)
            # Rotate by foot_yaw around Y
            wx = foot_cx + lx * cos_y + z_loc * sin_y
            wz = -lx * sin_y + z_loc * cos_y
            ring.append((wx, py, wz))
        foot_rings.append(ring)

    add_lofted_tube(part, foot_rings, cap_start=True, cap_end=True, invert_winding=False)

    # Subtle toe nubs for unmistakable silhouette from front/top/bottom
    toe_specs = [
        # (inner_to_outer x offset, length_z, width_x, height_y)
        (-0.031, 0.188, 0.014, 0.014),
        (-0.011, 0.193, 0.010, 0.012),
        (0.007,  0.189, 0.009, 0.011),
        (0.023,  0.181, 0.0085, 0.0105),
        (0.037,  0.171, 0.008, 0.010),
    ]
    for tx_rel, tz_loc, rx, ry in toe_specs:
        lx = side * tx_rel
        wx = foot_cx + lx * cos_y + tz_loc * sin_y
        wz = -lx * sin_y + tz_loc * cos_y
        add_ellipsoid(part, (wx, ry * 0.92, wz), rx, ry, rx * 1.45, n_lat=7, n_lon=10, mat="BlueSkin")

    ensure_outward_normals(part)
    return part


def build_all_parts() -> List[MeshPart]:
    return [
        build_head(),
        build_torso_and_neck(),
        build_arm(+1),
        build_arm(-1),
        build_leg(+1),
        build_leg(-1),
    ]


# ---------------------------------------------------------------------------
# Exporters: OBJ+MTL and glTF 2.0 binary (.glb)
# ---------------------------------------------------------------------------
def write_mtl(path: str):
    lines = ["# Blue Form Science Character Materials\n"]
    for name, props in MATERIALS.items():
        r, g, b = hex_rgb(props["hex"])
        lines.append(f"newmtl {name}")
        lines.append(f"Kd {r:.5f} {g:.5f} {b:.5f}")
        lines.append(f"Ka {r*0.18:.5f} {g*0.18:.5f} {b*0.18:.5f}")
        spec = 0.35 if props["roughness"] < 0.5 else 0.10
        lines.append(f"Ks {spec:.3f} {spec:.3f} {spec:.3f}")
        ns = (1.0 - props["roughness"]) * 120.0
        lines.append(f"Ns {ns:.2f}")
        lines.append(f"Pr {props['roughness']:.3f}")
        lines.append(f"Pm {props['metallic']:.3f}")
        lines.append("d 1.0")
        lines.append("illum 2\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_obj(parts: List[MeshPart], path: str, mtl_filename: str):
    lines = [
        "# Blue Form Science 3D Character",
        "# Generated procedurally by scripts/generate_mesh.py",
        "# Units: meters, Y-up, +Z front",
        f"mtllib {mtl_filename}\n",
    ]
    v_offset = 1
    for part in parts:
        lines.append(f"o {part.name}")
        normals = part.compute_normals()
        for v in part.verts:
            lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        for n in normals:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")

        # Group faces by material
        by_mat: Dict[str, List[Tuple[int, ...]]] = {}
        for a, b, c, d, m in part.quads:
            by_mat.setdefault(m, []).append((a, b, c, d))
        for a, b, c, m in part.tris:
            by_mat.setdefault(m, []).append((a, b, c))

        for m, faces in by_mat.items():
            lines.append(f"usemtl {m}")
            lines.append("s 1")
            for face in faces:
                refs = " ".join(f"{idx + v_offset}//{idx + v_offset}" for idx in face)
                lines.append(f"f {refs}")
        v_offset += len(part.verts)
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_glb(parts: List[MeshPart], path: str):
    """Write a valid glTF 2.0 binary (.glb) with one node per body part and PBR materials."""
    mat_names = list(MATERIALS.keys())
    mat_index_map = {name: i for i, name in enumerate(mat_names)}

    gltf_materials = []
    for name in mat_names:
        props = MATERIALS[name]
        sr, sg, sb = hex_rgb(props["hex"])
        gltf_materials.append({
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [
                    round(srgb_to_linear(sr), 6),
                    round(srgb_to_linear(sg), 6),
                    round(srgb_to_linear(sb), 6),
                    1.0,
                ],
                "metallicFactor": props["metallic"],
                "roughnessFactor": props["roughness"],
            },
        })

    bin_buf = bytearray()
    buffer_views: List[dict] = []
    accessors: List[dict] = []
    meshes: List[dict] = []
    nodes: List[dict] = []

    def append_bytes(data: bytes, target: int) -> int:
        # 4-byte alignment
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        offset = len(bin_buf)
        bin_buf.extend(data)
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
            "target": target,
        })
        return bv_idx

    for part in parts:
        normals = part.compute_normals()

        # Group triangles by material
        by_mat: Dict[str, List[Tuple[int, int, int]]] = {}
        for a, b, c, d, m in part.quads:
            by_mat.setdefault(m, []).append((a, b, c))
            by_mat.setdefault(m, []).append((a, c, d))
        for a, b, c, m in part.tris:
            by_mat.setdefault(m, []).append((a, b, c))

        primitives = []
        for mat_name, tri_list in by_mat.items():
            # Compact vertex buffer for this primitive
            remap: Dict[int, int] = {}
            pos_flat: List[float] = []
            norm_flat: List[float] = []
            idx_flat: List[int] = []
            min_p = [1e9, 1e9, 1e9]
            max_p = [-1e9, -1e9, -1e9]

            for tri in tri_list:
                for old_i in tri:
                    new_i = remap.get(old_i)
                    if new_i is None:
                        new_i = len(remap)
                        remap[old_i] = new_i
                        p = part.verts[old_i]
                        n = normals[old_i]
                        pos_flat.extend(p)
                        norm_flat.extend(n)
                        for k in range(3):
                            if p[k] < min_p[k]:
                                min_p[k] = p[k]
                            if p[k] > max_p[k]:
                                max_p[k] = p[k]
                    idx_flat.append(new_i)

            vert_count = len(remap)
            pos_bytes = struct.pack(f"<{len(pos_flat)}f", *pos_flat)
            norm_bytes = struct.pack(f"<{len(norm_flat)}f", *norm_flat)
            use_u32 = vert_count > 65535
            idx_fmt = f"<{len(idx_flat)}I" if use_u32 else f"<{len(idx_flat)}H"
            idx_bytes = struct.pack(idx_fmt, *idx_flat)

            pos_bv = append_bytes(pos_bytes, 34962)   # ARRAY_BUFFER
            norm_bv = append_bytes(norm_bytes, 34962) # ARRAY_BUFFER
            idx_bv = append_bytes(idx_bytes, 34963)   # ELEMENT_ARRAY_BUFFER

            pos_acc = len(accessors)
            accessors.append({
                "bufferView": pos_bv,
                "componentType": 5126, # FLOAT
                "count": vert_count,
                "type": "VEC3",
                "min": [round(x, 6) for x in min_p],
                "max": [round(x, 6) for x in max_p],
            })

            norm_acc = len(accessors)
            accessors.append({
                "bufferView": norm_bv,
                "componentType": 5126, # FLOAT
                "count": vert_count,
                "type": "VEC3",
            })

            idx_acc = len(accessors)
            accessors.append({
                "bufferView": idx_bv,
                "componentType": 5125 if use_u32 else 5123, # UNSIGNED_INT / UNSIGNED_SHORT
                "count": len(idx_flat),
                "type": "SCALAR",
            })

            primitives.append({
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": norm_acc,
                },
                "indices": idx_acc,
                "material": mat_index_map[mat_name],
                "mode": 4, # TRIANGLES
            })

        mesh_idx = len(meshes)
        meshes.append({"name": part.name, "primitives": primitives})
        nodes.append({"name": part.name, "mesh": mesh_idx})

    # Pad BIN to 4-byte alignment
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "BlueFormScience procedural generator (pure Python)",
        },
        "scene": 0,
        "scenes": [{"name": "BlueFormCharacter", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": gltf_materials,
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    # Pad JSON chunk with spaces (0x20) to 4-byte alignment
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len) # "glTF", v2, total length
    json_chunk_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A) # "JSON"
    bin_chunk_hdr = struct.pack("<II", len(bin_buf), 0x004E4942)     # "BIN\0"

    with open(path, "wb") as f:
        f.write(header)
        f.write(json_chunk_hdr)
        f.write(json_bytes)
        f.write(bin_chunk_hdr)
        f.write(bin_buf)


def verify_and_report(parts: List[MeshPart], obj_path: str, glb_path: str):
    total_v = sum(len(p.verts) for p in parts)
    total_q = sum(len(p.quads) for p in parts)
    total_t = sum(len(p.tris) for p in parts)
    all_pts = [v for p in parts for v in p.verts]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    zs = [p[2] for p in all_pts]

    # Sanity-check GLB container
    with open(glb_path, "rb") as f:
        data = f.read()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data), "Invalid GLB header!"
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A, "Invalid JSON chunk!"
    parsed = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    assert len(parsed["meshes"]) == len(parts), "Mesh count mismatch!"

    print(f"Generated {len(parts)} parts: {[p.name for p in parts]}")
    print(f"  Vertices : {total_v:,}")
    print(f"  Quads    : {total_q:,}   Tris: {total_t:,}   (equiv tris: {total_q*2 + total_t:,})")
    print(f"  Bounds X : [{min(xs):.3f}, {max(xs):.3f}] m  (span {max(xs)-min(xs):.3f} m)")
    print(f"  Bounds Y : [{min(ys):.3f}, {max(ys):.3f}] m  (height {max(ys)-min(ys):.3f} m)")
    print(f"  Bounds Z : [{min(zs):.3f}, {max(zs):.3f}] m  (depth {max(zs)-min(zs):.3f} m)")
    print(f"  OBJ size : {os.path.getsize(obj_path):,} bytes -> {obj_path}")
    print(f"  GLB size : {os.path.getsize(glb_path):,} bytes -> {glb_path}")
    print("  GLB structural validation: OK")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(root, "models")
    os.makedirs(models_dir, exist_ok=True)

    parts = build_all_parts()
    mtl_path = os.path.join(models_dir, "blue_form_character.mtl")
    obj_path = os.path.join(models_dir, "blue_form_character.obj")
    glb_path = os.path.join(models_dir, "blue_form_character.glb")

    write_mtl(mtl_path)
    write_obj(parts, obj_path, "blue_form_character.mtl")
    write_glb(parts, glb_path)
    verify_and_report(parts, obj_path, glb_path)


if __name__ == "__main__":
    main()
