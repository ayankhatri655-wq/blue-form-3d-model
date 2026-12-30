#!/usr/bin/env python3
"""Prepare bleed-padded front/back PBR projection textures for blender_build_and_rig_belt.py."""

import argparse
import json
import os
import numpy as np
from PIL import Image
from scipy import ndimage


def bleed_pad(arr_rgb, mask):
    idx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return arr_rgb[idx[0], idx[1]]


def strip_outer_ink_for_bleed(arr_rgb, mask, band_px=12, dark_lum=65.0):
    """
    Remove the thick dark comic outline right along the outer silhouette edge so
    bleed_pad fills side-facing 3D polygons with real blue skin / grey shorts
    instead of stretching a black stripe down the entire side profile!
    Interior muscle lines (pecs, abs, seams) stay 100% intact.
    """
    dist_in = ndimage.distance_transform_edt(mask)
    lum = (
        0.299 * arr_rgb[:, :, 0].astype(np.float32)
        + 0.587 * arr_rgb[:, :, 1].astype(np.float32)
        + 0.114 * arr_rgb[:, :, 2].astype(np.float32)
    )
    outer_band = mask & (dist_in <= band_px)
    # Remove any dark outline pixel in the outer border band (and outermost 2px rim unconditionally)
    bad = (mask & (dist_in <= 2.5)) | (outer_band & (lum < dark_lum))
    clean_mask = mask & (~bad)
    # Safety: never erase more than 35% of the silhouette
    if clean_mask.sum() < 0.65 * mask.sum():
        clean_mask = mask
    return bleed_pad(arr_rgb, clean_mask)


def cream_cut(rgb_arr, protect_belt=False, thresh=28, erode_px=1):
    h, w, _ = rgb_arr.shape
    corners = np.concatenate([
        rgb_arr[:16, :16].reshape(-1, 3),
        rgb_arr[:16, -16:].reshape(-1, 3),
        rgb_arr[-16:, :16].reshape(-1, 3),
        rgb_arr[-16:, -16:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb_arr.astype(np.float32) - bg[None, None, :], axis=2)
    mask = dist > thresh
    if protect_belt:
        yy, xx = np.mgrid[0:h, 0:w]
        torso = (np.abs(xx - w * 0.5) < w * 0.24) & (yy > h * 0.36) & (yy < h * 0.64)
        r, g, b = rgb_arr[:, :, 0].astype(np.float32), rgb_arr[:, :, 1].astype(np.float32), rgb_arr[:, :, 2].astype(np.float32)
        glow = (dist > 48) & (((g > 155) & (b > 190)) | ((r > 130) & (g > 130) & (b > 130) & (np.abs(r - b) < 40)))
        mask = mask | (torso & glow)
    lb, nl = ndimage.label(mask)
    if nl > 1:
        sz = ndimage.sum(mask, lb, range(1, nl + 1))
        mask = lb == (int(np.argmax(sz)) + 1)
    if erode_px > 0:
        eroded = ndimage.binary_erosion(mask, iterations=erode_px)
        if eroded.sum() > 0.5 * mask.sum():
            mask = eroded
    return mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--front", required=True)
    p.add_argument("--turnaround", required=True)
    p.add_argument("--belt-mode", choices=["pro3d", "projected", "hybrid"], default="pro3d")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    use_belt_front = args.belt_mode in ("projected", "hybrid")

    f_rgb = np.array(Image.open(args.front).convert("RGB"), dtype=np.uint8)
    # 1px erosion strips any cream halo leaking into narrow finger/thumb gaps!
    f_mask = cream_cut(f_rgb, protect_belt=use_belt_front, erode_px=1)
    ys, xs = np.where(f_mask)
    crop_rgb = f_rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop_m = f_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ch, cw, _ = crop_rgb.shape
    front_albedo = strip_outer_ink_for_bleed(crop_rgb, crop_m, band_px=14, dark_lum=68.0)

    cr = front_albedo[:, :, 0].astype(np.float32)
    cg = front_albedo[:, :, 1].astype(np.float32)
    cb = front_albedo[:, :, 2].astype(np.float32)
    lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
    max_c = np.maximum(np.maximum(cr, cg), cb)
    min_c = np.minimum(np.minimum(cr, cg), cb)
    sat = (max_c - min_c) / np.maximum(max_c, 1.0)
    cy, cx = np.mgrid[0:ch, 0:cw]
    v_bot = 1.0 - (cy / max(ch - 1, 1))
    u_norm = cx / max(cw - 1, 1)

    if use_belt_front:
        cz = (np.abs(u_norm - 0.5) < 0.28) & (v_bot > 0.36) & (v_bot < 0.65)
        silv = crop_m & cz & (lum > 110) & (sat < 0.45)
        cyan = crop_m & cz & (cg > 165) & (cb > 205) & ((cg - cr) > 35) & (lum > 135)
        det = silv | cyan
        if det.sum() > 200:
            by, bx = np.where(det)
            belt_v_min = float(np.percentile(1.0 - by / max(ch - 1, 1), 1.5))
            belt_v_max = float(np.percentile(1.0 - by / max(ch - 1, 1), 98.5))
            belt_half_u = float(np.percentile(np.abs(bx / max(cw - 1, 1) - 0.5), 99.0))
        else:
            belt_v_min, belt_v_max, belt_half_u = 0.44, 0.59, 0.24
    else:
        # Positioned squarely on the shorts waistband / lower abs matching front_belt.jpg
        belt_v_min, belt_v_max, belt_half_u = 0.490, 0.628, 0.235
        cyan = np.zeros((ch, cw), dtype=bool)

    belt_reg = (v_bot >= belt_v_min - 0.015) & (v_bot <= belt_v_max + 0.015) & (np.abs(u_norm - 0.5) <= belt_half_u + 0.02)
    blue_skin = (cb > 165) & ((cb - cr) > 70) & (cg < 160)
    rough = np.where(blue_skin, 0.44, 0.78).astype(np.float32)
    metal = np.where(blue_skin, 0.03, 0.0).astype(np.float32)

    if use_belt_front:
        pm = belt_reg & crop_m & (lum > 105) & (sat < 0.48)
        gm = belt_reg & crop_m & cyan
        rough = np.where(pm, 0.22, np.where(gm, 0.16, rough))
        metal = np.where(pm, 0.84, np.where(gm, 0.28, metal))
        gs = np.clip(ndimage.gaussian_filter(gm.astype(np.float32), sigma=1.8) * 1.15, 0.0, 1.0)
        front_emi = np.clip(np.stack([gs * 0.18, gs * 0.86, gs * 1.0], axis=2) * 255, 0, 255).astype(np.uint8)
        ln = lum / 255.0
        det_b = np.clip(0.5 + (ln - ndimage.gaussian_filter(ln, sigma=5.0)) * 2.2, 0.0, 1.0)
        front_bmp = np.stack([np.clip(np.where(ndimage.binary_erosion(belt_reg & crop_m, iterations=2), det_b, 0.5) * 255, 0, 255).astype(np.uint8)] * 3, axis=2)
    else:
        front_emi = np.zeros((ch, cw, 3), dtype=np.uint8)
        front_bmp = np.full((ch, cw, 3), 128, dtype=np.uint8)

    front_orm = np.stack([
        np.full((ch, cw), 255, dtype=np.uint8),
        np.clip(rough * 255, 0, 255).astype(np.uint8),
        np.clip(metal * 255, 0, 255).astype(np.uint8),
    ], axis=2)

    ta_rgb = np.array(Image.open(args.turnaround).convert("RGB"), dtype=np.uint8)
    th, tw, _ = ta_rgb.shape
    sub = ta_rgb[int(th * 0.105):int(th * 0.905), int(tw * 0.405):int(tw * 0.595)]
    bm = cream_cut(sub, protect_belt=use_belt_front, thresh=34, erode_px=1)
    bm_ys, bm_xs = np.where(bm)
    b_crop_rgb = sub[bm_ys.min():bm_ys.max() + 1, bm_xs.min():bm_xs.max() + 1]
    b_crop_m = bm[bm_ys.min():bm_ys.max() + 1, bm_xs.min():bm_xs.max() + 1]
    back_bleed = strip_outer_ink_for_bleed(b_crop_rgb, b_crop_m, band_px=14, dark_lum=68.0)
    back_body = np.array(Image.fromarray(back_bleed, "RGB").resize((cw, ch), Image.LANCZOS), dtype=np.uint8)

    back_orm = np.zeros((ch, cw, 3), dtype=np.uint8)
    back_orm[:, :, 0] = 255
    back_orm[:, :, 1] = 158
    back_orm[:, :, 2] = 5
    back_emi = np.zeros((ch, cw, 3), dtype=np.uint8)

    for fn, arr in [
        ("front_albedo.png", front_albedo),
        ("front_orm.png", front_orm),
        ("front_emission.png", front_emi),
        ("front_bump.png", front_bmp),
        ("back_albedo_nostrap.png", back_body),
        ("back_albedo.png", back_body),
        ("back_orm.png", back_orm),
        ("back_emission.png", back_emi),
    ]:
        Image.fromarray(arr, "RGB").save(os.path.join(args.out_dir, fn))

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({
            "belt_v_min": belt_v_min,
            "belt_v_max": belt_v_max,
            "belt_half_u": belt_half_u,
            "crop_size": [cw, ch],
        }, f, indent=2)
    print(f"Prepared projection textures in {args.out_dir} ({cw}x{ch}, mode={args.belt_mode})")


if __name__ == "__main__":
    main()
