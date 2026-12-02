"""TrashVision CLI: detect, count and warn about hazardous waste."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Cable", "E-waste", "Glass", "Medical Waste", "Metal", "Plastics", "Can"]
ALERT_CLASSES = {1, 3}


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and count waste in one image")
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/final.pt")
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/demo")
    args = parser.parse_args()

    detect_script = ROOT / "yolov5/detect.py"
    if not detect_script.exists():
        raise SystemExit("Missing yolov5/. Clone https://github.com/ultralytics/yolov5.git")
    if not args.source.is_file():
        raise SystemExit(f"Input image does not exist: {args.source}")
    if not args.weights.is_file():
        raise SystemExit(f"Weights do not exist: {args.weights}")

    run_name = "latest"
    command = [
        sys.executable,
        str(detect_script),
        "--weights", str(args.weights),
        "--source", str(args.source),
        "--img", "320",
        "--conf-thres", str(args.conf),
        "--device", "cpu",
        "--save-txt",
        "--save-conf",
        "--project", str(args.output),
        "--name", run_name,
        "--exist-ok",
    ]
    subprocess.run(command, cwd=ROOT, check=True)

    label_path = args.output / run_name / "labels" / f"{args.source.stem}.txt"
    counts: Counter[int] = Counter()
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1
        label_path.unlink()
        try:
            label_path.parent.rmdir()
        except OSError:
            pass

    total = sum(counts.values())
    print(f"Total detected objects: {total}")
    for class_id, count in sorted(counts.items()):
        print(f"- {NAMES[class_id]}: {count}")
    hazards = [NAMES[class_id] for class_id in counts if class_id in ALERT_CLASSES]
    print("WARNING: hazardous handling required: " + ", ".join(hazards) if hazards else "No hazardous class detected.")
    print(f"Annotated image: {args.output / run_name / args.source.name}")


if __name__ == "__main__":
    main()
