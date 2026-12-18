"""Reconstruct the five 40 dB synthetic examples from Figure 4."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from eitplus import METHODS, Settings, Solver

DATA = Path(__file__).with_name("figure4.npz")


def dice(x, truth):
    """Threshold signed conductivity changes before any display normalization."""
    pred, target = x >= 0.04, truth > 0
    return 2 * np.count_nonzero(pred & target) / (pred.sum() + target.sum())


def draw(data, predictions, destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure

    rows = {"Ground truth": data["truth"], **predictions}
    n = len(rows)
    fig = Figure(figsize=(10, 0.8 + n * 1.68), dpi=160)
    FigureCanvasAgg(fig)
    axes = fig.subplots(n, 5, squeeze=False)
    fig.subplots_adjust(left=.12, right=.94, bottom=.036, top=1 - .43 / fig.get_figheight(),
                        hspace=.045, wspace=.045)
    cmap = ListedColormap(data["palette"])
    for r, (method, images) in enumerate(rows.items()):
        for c, (x, gt) in enumerate(zip(images, data["truth"])):
            ax = axes[r, c]
            scaled = x.clip(min=0) / max(float(x.max()), 1e-12)
            scaled[scaled < 0.20] = 0
            im = ax.imshow(scaled, origin="lower", cmap=cmap, vmin=0, vmax=1,
                           interpolation="nearest")
            if r:
                ax.contour((gt > 0).astype(float), levels=[.5], colors="white", linewidths=.7)
            else:
                ax.set_title(data["labels"][c], fontsize=11, fontweight="semibold")
            if c == 0:
                ax.set_ylabel(method, rotation=0, ha="right", va="center", labelpad=6, fontsize=10)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    bar = fig.colorbar(im, cax=fig.add_axes([.957, .25, .012, .5]), ticks=[0, .5, 1])
    bar.ax.tick_params(labelsize=8, length=2)
    fig.text(.53, .006, "Positive peak normalization per image    /    White outlines show true footprints",
             ha="center", va="bottom", fontsize=9, color="#343f4e")
    fig.savefig(destination, bbox_inches="tight", pad_inches=.12)


def measure(solver, frames, repeats):
    """Optional synchronized single-frame wall times with inputs on device."""
    def sync():
        if frames.is_cuda:
            torch.cuda.synchronize(frames.device)

    for _ in range(3):
        solver(frames[0])
    times = []
    for _ in range(repeats):
        for frame in frames:
            sync()
            start = perf_counter()
            result = solver(frame)
            sync()
            times.append((perf_counter() - start) * 1000)
            del result
    return float(np.median(times))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    cli.add_argument("--no-graph", action="store_true", help="Run the + variants eagerly on CUDA")
    cli.add_argument("--quick", action="store_true", help="Check installation with short fits")
    cli.add_argument("--timing", type=int, default=0, metavar="REPEATS",
                     help="Repeat the five-frame sequence for optional steady-state timing")
    cli.add_argument("--output", type=Path, default=Path("results"))
    args = cli.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    if args.timing < 0 or len(set(args.methods)) != len(args.methods):
        cli.error("Use a nonnegative repeat count and specify each solver once.")
    torch.set_num_threads(1)
    cfg = Settings()
    if args.quick:
        cfg = replace(cfg, tv_steps=30, calibration_steps=40, full_steps=40, bias_steps=15)
        print("Smoke test with reduced iteration counts.")
    with np.load(DATA, allow_pickle=False) as archive:
        data = dict(archive)
    A, y_cal, frames, weights = (
        torch.from_numpy(data[k]).to(args.device) for k in ("A", "y_cal", "y", "weights")
    )
    results = {}
    print(f"Device: {args.device}  |  Dice at 0.04  |  " + " / ".join(data["labels"]))
    for method in args.methods:
        replay = args.device == "cuda" and method.endswith("+") and not args.no_graph
        solver = Solver(method, A, y_cal, weights=weights, settings=cfg, graph=replay)
        fields = torch.stack([solver(y) for y in frames]).cpu().numpy()
        if not np.isfinite(fields).all():
            raise FloatingPointError(f"Nonfinite output from {method}")
        results[method] = fields
        scores = [dice(x, gt) for x, gt in zip(fields, data["truth"])]
        message = f"{method:10} {'graph' if replay else 'eager':6} " + "  ".join(
            f"{v:.4f}" for v in scores
        )
        if args.timing:
            message += f"    median {measure(solver, frames, args.timing):.3f} ms/frame"
        print(message, flush=True)
        del solver

    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output / "fields.npz", **results)
    draw(data, results, args.output / "comparison.png")
    print(f"Saved signed fields and comparison plot in {args.output}")


if __name__ == "__main__":
    main()
