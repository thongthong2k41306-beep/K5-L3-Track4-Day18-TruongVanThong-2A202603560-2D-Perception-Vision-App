"""Validate TrashNet++ labels and convert YOLO polygons to bounding boxes."""

from __future__ import annotations

from pathlib import Path


ROOT = Path("data/trashnet-plus-plus/YOLO Formet")
SPLITS = ("train", "valid", "test")
NUM_CLASSES = 7


def polygon_to_box(values: list[float]) -> tuple[float, float, float, float]:
    xs = values[0::2]
    ys = values[1::2]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def main() -> None:
    if not ROOT.is_dir():
        raise FileNotFoundError(f"Dataset not found: {ROOT}")

    converted = 0
    for split in SPLITS:
        image_dir = ROOT / split / "images"
        label_dir = ROOT / split / "labels"
        images = [path for path in image_dir.iterdir() if path.is_file()]
        labels = list(label_dir.glob("*.txt"))

        for label_path in labels:
            output: list[str] = []
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                class_id = int(parts[0])
                values = [float(value) for value in parts[1:]]
                if not 0 <= class_id < NUM_CLASSES:
                    raise ValueError(f"Invalid class at {label_path}:{line_number}")
                if len(values) == 4:
                    box = values
                elif len(values) >= 6 and len(values) % 2 == 0:
                    box = polygon_to_box(values)
                    converted += 1
                else:
                    raise ValueError(f"Invalid row at {label_path}:{line_number}")
                if any(value < 0 or value > 1 for value in box):
                    raise ValueError(f"Coordinates outside [0, 1] at {label_path}:{line_number}")
                output.append(f"{class_id} " + " ".join(f"{value:.8f}" for value in box))
            label_path.write_text("\n".join(output) + "\n", encoding="utf-8")

        missing = sum(not (label_dir / f"{image.stem}.txt").exists() for image in images)
        print(f"{split}: images={len(images)}, labels={len(labels)}, unlabeled_images={missing}")

    print(f"Converted polygon rows to boxes: {converted}")


if __name__ == "__main__":
    main()
