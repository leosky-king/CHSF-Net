import argparse
import json
from pathlib import Path

import yaml

from train import DEFAULT_DATA
from ultralytics import YOLO
from ultralytics.nn.autobackend import check_class_names


def evaluate(weights, data=DEFAULT_DATA, split="test", device="0", batch=16, workers=8, project=None):
    weights = Path(weights).resolve(strict=True)
    data = Path(data).resolve(strict=True)
    if weights.suffix.lower() != ".pt":
        raise ValueError("Expected a local .pt checkpoint")
    dataset = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    if not dataset.get(split):
        raise ValueError(f"Missing {split} split in {data}")

    model = YOLO(str(weights))
    if not dataset.get("names"):
        raise ValueError(f"Missing class names in {data}")
    dataset_names = check_class_names(dataset["names"])
    model_names = check_class_names(model.names)
    if model_names != dataset_names:
        raise ValueError(f"Checkpoint and dataset class mappings differ: {model_names} vs {dataset_names}")
    metrics = model.val(
        data=str(data), split=split, device=device, batch=batch, workers=workers,
        imgsz=640, rect=False, conf=0.001, iou=0.7, max_det=300, half=False, augment=False,
        plots=False, project=str(project) if project is not None else None,
        name=f"{weights.parent.parent.name}_{weights.stem}_{split}",
    )
    box = metrics.box
    p, r = float(box.mp), float(box.mr)
    report = {
        "checkpoint": weights.name, "seed": model.ckpt.get("train_args", {}).get("seed"),
        "split": split, "best_conf": metrics.best_conf, "P": p, "R": r,
        "F1": 2 * p * r / (p + r) if p + r else 0.0,
        "mAP50": float(box.map50), "mAP75": float(box.map75), "mAP": float(box.map),
        "P@0.25": metrics.p_025, "R@0.25": metrics.r_025, "F1@0.25": metrics.f1_025,
    }
    path = Path(metrics.save_dir) / "metrics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Per-run metrics saved to {path}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate one paired detector checkpoint and save full-precision per-run metrics.')
    parser.add_argument("--weights", type=Path, required=True, help="Local checkpoint from a trusted source")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path)
    evaluate(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
