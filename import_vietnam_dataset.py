"""Convert the Vietnamese YOLO dataset in archive.zip into CNN class crops."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np


GTSRB_CLASS_COUNT = 44
VN_CLASS_COUNT = 52
MERGED_CLASSES = {32: 43}  # Vietnamese "No Right Turn" fills existing class 43.


def output_class_id(vn_class_id: int) -> int:
    if vn_class_id in MERGED_CLASSES:
        return MERGED_CLASSES[vn_class_id]
    merged_before = sum(class_id < vn_class_id for class_id in MERGED_CLASSES)
    return GTSRB_CLASS_COUNT + vn_class_id - merged_before


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop YOLO boxes from archive.zip into numbered class folders."
    )
    parser.add_argument("archive", nargs="?", default="archive.zip")
    parser.add_argument("output", nargs="?", default="gtsrb")
    parser.add_argument("--padding", type=float, default=0.12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive_path, output_path = Path(args.archive), Path(args.output)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")
    if not 0 <= args.padding <= 1:
        raise ValueError("--padding must be between 0 and 1")

    for class_id in range(VN_CLASS_COUNT):
        (output_path / str(output_class_id(class_id))).mkdir(
            parents=True, exist_ok=True
        )

    written = skipped = 0
    counts = [0] * VN_CLASS_COUNT
    with ZipFile(archive_path) as archive:
        label_members = sorted(
            name for name in archive.namelist()
            if name.startswith("archive/labels/") and name.endswith(".txt")
        )
        for label_member in label_members:
            rows = archive.read(label_member).decode("utf-8").splitlines()
            if not rows:
                continue
            label_path = PurePosixPath(label_member)
            image_member = str(
                label_path.parent.parent / "images" / f"{label_path.stem}.jpg"
            )
            try:
                encoded = np.frombuffer(archive.read(image_member), dtype=np.uint8)
            except KeyError:
                skipped += len(rows)
                continue
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                skipped += len(rows)
                continue

            height, width = image.shape[:2]
            for object_index, row in enumerate(rows):
                parts = row.split()
                if len(parts) != 5:
                    skipped += 1
                    continue
                class_id = int(parts[0])
                if not 0 <= class_id < VN_CLASS_COUNT:
                    skipped += 1
                    continue
                cx, cy, box_w, box_h = map(float, parts[1:])
                half_w = box_w * width * (0.5 + args.padding)
                half_h = box_h * height * (0.5 + args.padding)
                center_x, center_y = cx * width, cy * height
                x1, y1 = max(0, int(center_x - half_w)), max(0, int(center_y - half_h))
                x2 = min(width, int(center_x + half_w + 0.5))
                y2 = min(height, int(center_y + half_h + 0.5))
                if x2 <= x1 or y2 <= y1:
                    skipped += 1
                    continue

                destination = (
                    output_path / str(output_class_id(class_id))
                    / f"vn_{label_path.stem}_{object_index:02d}.jpg"
                )
                if not cv2.imwrite(str(destination), image[y1:y2, x1:x2]):
                    skipped += 1
                    continue
                written += 1
                counts[class_id] += 1

    print(f"Wrote {written:,} Vietnamese sign crops to {output_path}.")
    print(f"Skipped {skipped:,} invalid or unreadable annotations.")
    print("Per-class counts: " + ", ".join(map(str, counts)))


if __name__ == "__main__":
    main()
