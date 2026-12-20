"""Vectorised data augmentation in NumPy for NCHW float batches.

No horizontal flips: mirroring turns "keep left" into "keep right" and
"turn left" into "turn right", i.e. it changes the class."""
import numpy as np


def random_affine(x, rng, max_rot=10.0, scale=(0.9, 1.1), max_shift=2.0):
    """Random rotation, isotropic scale and translation per image, applied
    by inverse-mapping the output grid and bilinear sampling (edge pixels
    are repeated outside the image). Fully vectorised over the batch."""
    n, c, h, w = x.shape
    ang = np.deg2rad(rng.uniform(-max_rot, max_rot, n))
    s = rng.uniform(scale[0], scale[1], n)
    tx = rng.uniform(-max_shift, max_shift, n)
    ty = rng.uniform(-max_shift, max_shift, n)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(h) - cy, np.arange(w) - cx, indexing="ij")
    cos, sin = np.cos(ang)[:, None, None], np.sin(ang)[:, None, None]
    inv_s = (1.0 / s)[:, None, None]
    # inverse transform: source = R^-1 (dest - t) / s
    dx, dy = xx[None] - tx[:, None, None], yy[None] - ty[:, None, None]
    src_x = (cos * dx + sin * dy) * inv_s + cx
    src_y = (-sin * dx + cos * dy) * inv_s + cy
    src_x = np.clip(src_x, 0, w - 1)
    src_y = np.clip(src_y, 0, h - 1)
    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (src_x - x0)[:, None].astype(x.dtype)
    wy = (src_y - y0)[:, None].astype(x.dtype)
    b = np.arange(n)[:, None, None]

    def g(yi, xi):  # gather -> (n, c, h, w)
        return x[b, :, yi, xi].transpose(0, 3, 1, 2)

    top = g(y0, x0) * (1 - wx) + g(y0, x1) * wx
    bot = g(y1, x0) * (1 - wx) + g(y1, x1) * wx
    return top * (1 - wy) + bot * wy


def random_brightness_contrast(x, rng, contrast=(0.8, 1.2), brightness=0.2):
    n = x.shape[0]
    a = rng.uniform(*contrast, n).astype(x.dtype)[:, None, None, None]
    b = rng.uniform(-brightness, brightness, n).astype(x.dtype)[:, None, None, None]
    return x * a + b


def augment_batch(x, rng):
    return random_brightness_contrast(random_affine(x, rng), rng).astype(x.dtype, copy=False)
