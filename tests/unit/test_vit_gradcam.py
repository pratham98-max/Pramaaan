"""The image branch draws a real Grad-CAM map when a ViT is loaded, else an ELA map."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from apps.api.branches.image import ImageBranch

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_grad_cam")


def _tiny_vit(folder: Path) -> Path:
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    config = ViTConfig(
        image_size=32,
        patch_size=8,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=2,
    )
    torch.manual_seed(0)
    ViTForImageClassification(config).save_pretrained(folder)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    return folder


def _jpeg() -> bytes:
    img = Image.new("RGB", (48, 40), (40, 80, 150))
    ImageDraw.Draw(img).rectangle([5, 5, 20, 20], fill=(240, 240, 240))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def test_gradcam_comes_from_the_vit_when_one_is_loaded(tmp_path: Path) -> None:
    result = ImageBranch(model_dir=_tiny_vit(tmp_path)).explain(_jpeg())
    assert result.method == "grad-cam"
    with Image.open(BytesIO(base64.b64decode(result.png_base64))) as overlay:
        assert overlay.size == (48, 40)
    assert result.alt_text.startswith("Grad-CAM")


def test_without_a_vit_the_map_is_labelled_as_ela(tmp_path: Path) -> None:
    result = ImageBranch(model_dir=tmp_path / "missing").explain(_jpeg())
    assert result.method == "ela"
    assert result.alt_text.startswith("Error-level map")
    assert "model weighted" not in result.alt_text  # no model made this map
    assert "does not show where an edit is" in result.alt_text
