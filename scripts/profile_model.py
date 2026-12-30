"""Count registered and active parameters for a single 1.5-second PCG segment."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mwaf.compact import CompactMWAFNet
from mwaf.model import MWAFNet


def measure(model, operations=False):
    model.eval()
    x = torch.randn(1, 1, 1500)
    model.zero_grad(set_to_none=True)
    y = model(x)
    if y.shape != (1, model.num_classes) or not torch.isfinite(y).all():
        raise RuntimeError("Invalid output for the profiling input")
    y.sum().backward()
    registered = sum(p.numel() for p in model.parameters())
    active = sum(p.numel() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    result = {"registered": registered, "active": active, "fp32_mib": registered * 4 / 2**20}
    if operations:
        try:
            from thop import profile
        except ImportError as exc:
            raise SystemExit("Install ultralytics-thop==2.2.7 for the Table XI operation count.") from exc
        # Use THOP's raw count. Do not double the convolution and linear MACs.
        result["thop_m"] = profile(model, inputs=(x,), verbose=False)[0] / 1e6
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=int, choices=(2, 3, 5), default=5)
    parser.add_argument("--operations", action="store_true", help="Include the THOP count in millions")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Single backbone, {args.classes} classes, 1 × 1 × 1500 input")
    print(f"{'Model':<14}{'Registered':>14}{'Active':>14}{'FP32 MiB':>12}" +
          ("      THOP (M)" if args.operations else ""))
    for name, model in (
        ("Compact R0", CompactMWAFNet(args.classes)),
        ("Compact R5", CompactMWAFNet(args.classes, no_post_fusion=True)),
        ("Enhanced", MWAFNet(args.classes)),
    ):
        data = measure(model, args.operations)
        print(f"{name:<14}{data['registered']:>14,}{data['active']:>14,}{data['fp32_mib']:>12.2f}" +
              (f"{data['thop_m']:>14.2f}" if args.operations else ""))


if __name__ == "__main__":
    main()
