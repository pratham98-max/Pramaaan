"""Prepare CASIA v2 for training: group split by source photo, every image re-encoded as JPEG.

In CASIA v2 every authentic image is a JPEG while most tampered ones are TIFF, so a model can
score well by spotting the file format. Re-encoding everything at one JPEG quality removes that
cue (a double-compression difference remains; the evaluation reports by original format).
Tampered images are built from one or two authentic photos named in the file name; images
sharing a source photo stay in one split (see group_split).

Run: python -m ml.image.prepare_casia
"""

from __future__ import annotations

import csv
import io
import random
import re
import shutil
from pathlib import Path

PARQUET = Path("data/raw/casia_v2/data/cross_test-00000-of-00001.parquet")
OUT = Path("data/interim/casia")
JPEG_QUALITY = 90
_SOURCE_RE = re.compile(r"([a-z]{3})_?(\d{5})")


def label_of(name: str) -> int:
    """0 for an authentic image (Au_...), 1 for a tampered one (Tp_...)."""
    if name.startswith("Au_"):
        return 0
    if name.startswith("Tp_"):
        return 1
    raise ValueError(f"not a CASIA v2 name: {name}")


def source_ids(name: str) -> list[str]:
    """The source photos an image is made from, e.g. ['ani00018', 'sec00096']."""
    return [a + b for a, b in _SOURCE_RE.findall(name)]


def group_split(
    names: list[str], seed: int = 42, fractions: tuple[float, float] = (0.8, 0.9)
) -> dict[str, str]:
    """Assign each name to train/val/test so that no source photo is in two splits.

    Source photos are split 80/10/10. An image goes to the split of its source photos; a
    tampered image whose two sources fell into different splits is left out (not returned).
    Grouping whole connected sets instead fails: shared sources join almost every photo.
    """
    ids = sorted({sid for name in names for sid in (source_ids(name) or [name])})
    random.Random(seed).shuffle(ids)
    part_of = {
        sid: (
            "train"
            if i < fractions[0] * len(ids)
            else "val" if i < fractions[1] * len(ids) else "test"
        )
        for i, sid in enumerate(ids)
    }
    out = {}
    for name in names:
        parts = {part_of[sid] for sid in (source_ids(name) or [name])}
        if len(parts) == 1:
            out[name] = parts.pop()
    return out


def main() -> None:
    """Write data/interim/casia/{train,val,test}/{authentic,tampered}/*.jpg and manifest.csv."""
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.ParquetFile(PARQUET)
    names = [
        row["path"]
        for batch in table.iter_batches(batch_size=2000, columns=["image"])
        for row in batch.column("image").to_pylist()
    ]
    split = group_split(names)
    print(f"Left out {len(names) - len(split)} tampered images whose sources span two splits")
    for part in ("train", "val", "test"):  # an image from an earlier split must not linger
        shutil.rmtree(OUT / part, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "split", "label", "original_format"])
        for batch in table.iter_batches(batch_size=200, columns=["image"]):
            for row in batch.column("image").to_pylist():
                name, label = row["path"], label_of(row["path"])
                if name not in split:
                    continue
                folder = OUT / split[name] / ("tampered" if label else "authentic")
                folder.mkdir(parents=True, exist_ok=True)
                with Image.open(io.BytesIO(row["bytes"])) as img:
                    original = img.format or "unknown"
                    img.convert("RGB").save(
                        folder / (Path(name).stem + ".jpg"), "JPEG", quality=JPEG_QUALITY
                    )
                writer.writerow([name, split[name], label, original])
    print(f"Wrote {len(split)} images to {OUT}")


if __name__ == "__main__":
    main()
