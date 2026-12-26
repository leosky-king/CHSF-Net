import argparse
from pathlib import Path

import yaml

from ultralytics import YOLO
from ultralytics.data import build_yolo_dataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import de_parallel, init_seeds

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data.yaml"
PAPER_SEEDS = (42, 123, 2026)
CONFIGS = {
    "VIII": "yolo11-CHSF-Net.yaml",
    "II": "yolo11n-CHSF-Net-II.yaml",
    "V": "yolo11n-CHSF-Net-V.yaml",
    "CBAM": "yolo11n-table7-matched.yaml",
}


class CHSFTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        if mode == "train":
            return super().build_dataset(img_path, mode, batch)
        stride = max(int(de_parallel(self.model).stride.max()), 32)
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=False, stride=stride)


def model_yaml(config):
    if config == "CBAM":
        from table7_models import register_cbam

        register_cbam()
    return str(ROOT / "improve_multimodal" / "yolo11" / CONFIGS[config])


def train_one(config, seed, *, data=DEFAULT_DATA, device="0", workers=8, project=None, name=None):
    data = Path(data).resolve()
    splits = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    has_val = bool(splits.get("val"))
    if not splits.get("train") or "val" not in splits or not (has_val or splits.get("test")):
        raise ValueError("Provide train and val in the dataset YAML. For a train/test split, set val: null and supply test.")

    init_seeds(seed, deterministic=True)
    model = YOLO(model_yaml(config))
    label = "Y11n-DS-CBAM" if config == "CBAM" else f"CHSF-Net_{config}"
    model.train(
        trainer=CHSFTrainer,
        data=str(data),
        project=str(project) if project is not None else None,
        name=name or f"{label}_seed{seed}",
        seed=seed,
        deterministic=True,
        pretrained=False,
        resume=False,
        epochs=200,
        patience=0,
        val=has_val,
        split="val" if has_val else "test",
        imgsz=640,
        rect=False,
        batch=16,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.8,
        weight_decay=0.001,
        cos_lr=True,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        amp=False,
        workers=workers,
        close_mosaic=0,
        device=device,
    )
    return model.trainer.save_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train CHSF-Net or a paired RGB-IR control with the paper's three-seed protocol.")
    parser.add_argument("--config", choices=CONFIGS, default="VIII", help="VIII is the full CHSF-Net")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Paired detection dataset YAML")
    parser.add_argument("--device", default="0", help="Single GPU index or cpu")
    parser.add_argument("--workers", type=int, default=8, help="Data loader workers")
    parser.add_argument("--project", type=Path, help="Parent directory for runs")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=PAPER_SEEDS[0], help="Run one seed (default 42)")
    seeds.add_argument("--all-seeds", action="store_true", help="Run 42, 123, and 2026 independently")
    args = parser.parse_args(argv)
    for seed in PAPER_SEEDS if args.all_seeds else (args.seed,):
        train_one(args.config, seed, data=args.data, device=args.device, workers=args.workers, project=args.project)


if __name__ == "__main__":
    main()
