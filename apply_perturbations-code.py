"""Apply level-5 perturbations to every PNG in the current directory.

Perturbation set + level-5 params (heaviest):
    color_saturation : 2.0
    color_contrast   : 1.6
    block_wise       : 32 blocks of size 16x16
    gaussian_noise   : 0.05
    gaussian_blur    : 15
    pixelate         : 8
    h.264            : CRF 45 (libx264)
    h.265            : CRF 48 (libx265)

Outputs go to ./perturbed/<perturbation>/<orig_name>.png.
"""

import math
import os
import glob
import shutil
import subprocess
import tempfile
import random as _rng_mod

import cv2
import numpy as np


SEVERITY = {
    "color_saturation": [1.0, 0.8, 1.2, 1.5, 2.0],
    "color_contrast":   [1.0, 0.85, 1.2, 1.4, 1.6],
    "block_wise":       [0, 8, 16, 24, 32],
    "gaussian_noise":   [0.0, 0.001, 0.005, 0.01, 0.05],
    "gaussian_blur":    [1, 3, 7, 11, 15],
    "pixelate":         [1, 2, 4, 6, 8],
    "h.264":            [0, 23, 30, 38, 45],
    "h.265":            [0, 25, 32, 40, 48],
}
PERTURBATIONS = list(SEVERITY.keys())


def _bgr2ycbcr(img_bgr):
    img = img_bgr.astype(np.float32) / 255.0
    M = np.array([
        [0.299,    0.587,    0.114],
        [-0.16874, -0.33126, 0.5],
        [0.5,     -0.41869, -0.08131],
    ], dtype=np.float32)
    yuv = img @ M.T
    yuv[..., 1:] += 0.5
    return yuv


def _ycbcr2bgr(ycbcr):
    yuv = ycbcr.copy()
    yuv[..., 1:] -= 0.5
    M = np.array([
        [1.0, 0.0,      1.402],
        [1.0, -0.34414, -0.71414],
        [1.0, 1.772,    0.0],
    ], dtype=np.float32)
    return np.clip(yuv @ M.T * 255.0, 0, 255)


def _apply_color_saturation(b, p):
    if abs(p - 1.0) < 1e-6:
        return b
    y = _bgr2ycbcr(b)
    y[..., 1] = 0.5 + (y[..., 1] - 0.5) * p
    y[..., 2] = 0.5 + (y[..., 2] - 0.5) * p
    return np.clip(_ycbcr2bgr(y), 0, 255).astype(np.uint8)


def _apply_color_contrast(b, p):
    if abs(p - 1.0) < 1e-6:
        return b
    return np.clip(b.astype(np.float32) * p, 0, 255).astype(np.uint8)


def _apply_block_wise(b, p, rng):
    if p <= 0:
        return b
    width = 16
    block = np.ones((width, width, 3), dtype=np.uint8) * 128
    n = max(1, min(b.shape[0], b.shape[1]) // 256 * int(p))
    out = b.copy()
    H, W = b.shape[:2]
    for _ in range(n):
        rw = rng.randint(0, W - 1 - width)
        rh = rng.randint(0, H - 1 - width)
        out[rh:rh + width, rw:rw + width, :] = block
    return out


def _apply_gaussian_noise(b, p, rng_np):
    if p <= 0:
        return b
    y = _bgr2ycbcr(b)
    h, w, c = y.shape
    noise = math.sqrt(p) * rng_np.standard_normal((h, w, c)).astype(np.float32)
    return np.clip(_ycbcr2bgr(y + noise), 0, 255).astype(np.uint8)


def _apply_gaussian_blur(b, k):
    k = int(k)
    if k <= 1:
        return b
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(b, (k, k), k / 6.0)


def _apply_pixelate(b, f):
    f = int(f)
    if f <= 1:
        return b
    h, w = b.shape[:2]
    sw, sh = max(1, w // f), max(1, h // f)
    small = cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _apply_video_codec(bgr, crf, codec):
    """Round-trip the frame through a real H.264 / H.265 encode using ffmpeg.

    codec: 'libx264' or 'libx265'. crf: 0 (lossless) .. 51 (worst).
    """
    crf = int(crf)
    if crf <= 0:
        return bgr
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; required for h.264/h.265")

    h, w = bgr.shape[:2]
    # Encoders require even dimensions for yuv420p.
    h2 = h - (h % 2)
    w2 = w - (w % 2)
    crop = bgr[:h2, :w2]

    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "in.png")
        vid_path = os.path.join(td, "out.mp4")
        dec_path = os.path.join(td, "dec.png")
        cv2.imwrite(in_path, crop)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-i", in_path,
                "-c:v", codec, "-crf", str(crf),
                "-frames:v", "1", "-pix_fmt", "yuv420p",
                vid_path,
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", vid_path, "-frames:v", "1", dec_path,
            ],
            check=True,
        )
        dec = cv2.imread(dec_path)

    if dec is None:
        return bgr
    if dec.shape[:2] != bgr.shape[:2]:
        out = bgr.copy()
        out[:dec.shape[0], :dec.shape[1]] = dec
        return out
    return dec


def perturb_bgr(bgr_uint8, perturbation, level, base_seed=42):
    param = SEVERITY[perturbation][level - 1]
    seed = (hash((base_seed, perturbation, level)) & 0xFFFFFFFF)
    py_rng = _rng_mod.Random(seed)
    np_rng = np.random.RandomState(seed)
    if perturbation == "color_saturation":
        return _apply_color_saturation(bgr_uint8, param)
    if perturbation == "color_contrast":
        return _apply_color_contrast(bgr_uint8, param)
    if perturbation == "block_wise":
        return _apply_block_wise(bgr_uint8, param, py_rng)
    if perturbation == "gaussian_noise":
        return _apply_gaussian_noise(bgr_uint8, param, np_rng)
    if perturbation == "gaussian_blur":
        return _apply_gaussian_blur(bgr_uint8, param)
    if perturbation == "pixelate":
        return _apply_pixelate(bgr_uint8, param)
    if perturbation == "h.264":
        return _apply_video_codec(bgr_uint8, param, "libx264")
    if perturbation == "h.265":
        return _apply_video_codec(bgr_uint8, param, "libx265")
    raise ValueError(perturbation)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    pngs = sorted(glob.glob(os.path.join(here, "*.png")))
    if not pngs:
        print("no png found")
        return

    out_root = os.path.join(here, "perturbed")
    for pert in PERTURBATIONS:
        os.makedirs(os.path.join(out_root, pert), exist_ok=True)

    LEVEL = 5
    print(f"applying {len(PERTURBATIONS)} perturbations at level {LEVEL} "
          f"to {len(pngs)} frames")
    for path in pngs:
        name = os.path.basename(path)
        img = cv2.imread(path)
        if img is None:
            print(f"  skip unreadable: {name}")
            continue
        for pert in PERTURBATIONS:
            out = perturb_bgr(img, pert, LEVEL)
            dst = os.path.join(out_root, pert, name)
            cv2.imwrite(dst, out)
        print(f"  done: {name}")

    print(f"\noutputs written under: {out_root}")


if __name__ == "__main__":
    main()
