# Task 3: Masking utilities for horizontal stripes, vertical stripes, and rectangular patches.

import numpy as np


def _choose_patch_shape(rng, target_pixels):
    # Pick random rectangular dimensions (h, w) with area close to target_pixels
    min_h = max(2, int(np.ceil(target_pixels / 28)))
    max_h = min(28, max(min_h, int(np.sqrt(target_pixels) * 1.5)))
    h = int(rng.integers(min_h, max_h + 1))
    w = int(np.clip(round(target_pixels / h), 2, 28))
    return h, w


def apply_masks(
    X_flat,
    mask_type="mixed",
    min_frac=0.15,
    max_frac=0.55,
    fixed_size=None,
    mask_value=1.0,
    seed=42,
):
    # Apply horizontal, vertical, patch, or mixed masks to flattened 28x28 images
    rng = np.random.default_rng(seed)
    n_samples = X_flat.shape[0]
    images = np.reshape(X_flat, (n_samples, 28, 28)).copy()
    mask_choices = ("horizontal", "vertical", "patch")

    for i in range(n_samples):
        mtype = mask_choices[rng.integers(0, 3)] if mask_type == "mixed" else mask_type
        frac = float(rng.uniform(min_frac, max_frac))

        if mtype == "horizontal":
            h = fixed_size if fixed_size is not None else max(1, round(frac * 28))
            h = min(28, max(1, h))
            r0 = int(rng.integers(0, 28 - h + 1))
            images[i, r0 : r0 + h, :] = mask_value
        elif mtype == "vertical":
            w = fixed_size if fixed_size is not None else max(1, round(frac * 28))
            w = min(28, max(1, w))
            c0 = int(rng.integers(0, 28 - w + 1))
            images[i, :, c0 : c0 + w] = mask_value
        elif mtype == "patch":
            if isinstance(fixed_size, tuple):
                h, w = fixed_size
            elif fixed_size is not None:
                h, w = fixed_size, fixed_size
            else:
                h, w = _choose_patch_shape(rng, frac * 784)
            h = min(28, max(1, h))
            w = min(28, max(1, w))
            r0 = int(rng.integers(0, 28 - h + 1))
            c0 = int(rng.integers(0, 28 - w + 1))
            images[i, r0 : r0 + h, c0 : c0 + w] = mask_value
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")

    return np.reshape(images, (n_samples, -1))
