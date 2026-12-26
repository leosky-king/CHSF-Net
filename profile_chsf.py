import argparse

import thop
import torch

from train import CONFIGS, model_yaml
from ultralytics.nn.tasks import DetectionModel


@torch.no_grad()
def profile(config, classes=1):
    net = DetectionModel(model_yaml(config), nc=classes, verbose=False).eval()
    params = sum(p.numel() for p in net.parameters())
    macs, _ = thop.profile(net, inputs=(torch.zeros(1, 6, 640, 640),), verbose=False)
    return params, 2 * macs / 1e9


def main(argv=None):
    parser = argparse.ArgumentParser(description='Count parameters and THOP operations before batch-normalization fusion.')
    parser.add_argument("--config", choices=(*CONFIGS, "all"), default="all")
    parser.add_argument("--classes", type=int, default=1, help="Detection classes (default 1 for LLVIP)")
    args = parser.parse_args(argv)
    if args.classes < 1:
        parser.error("--classes must be positive")
    print("Config     Parameters    THOP GFLOPs")
    for config in CONFIGS if args.config == "all" else [args.config]:
        params, gflops = profile(config, args.classes)
        print(f"{config:8} {params:12,d} {gflops:14.4f}")


if __name__ == "__main__":
    main()
