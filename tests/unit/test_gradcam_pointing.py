"""Pointing test: is the saliency map's peak inside the tamper mask?"""

from __future__ import annotations

import numpy as np

from ml.image.gradcam_pointing import peak_in_mask


def test_a_peak_inside_the_mask_is_a_hit_and_outside_is_not() -> None:
    saliency = np.zeros((4, 4), dtype=np.float32)
    saliency[0, 3] = 1.0  # top-right
    mask = np.zeros((8, 8), dtype=bool)  # a different size, as for real images
    mask[:4, 4:] = True
    assert peak_in_mask(saliency, mask)
    assert not peak_in_mask(saliency, ~mask)
