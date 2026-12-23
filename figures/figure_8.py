import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir", nargs="?", type=Path,
        default=next(
            (p for p in (Path("cpu_core_experiment"), Path("cpu_experiment")) if p.is_dir()),
            Path("cpu_core_experiment"),
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("figures/figure_8.png"))
    args = parser.parse_args()

    workers = [1, 2, 4, 6, 8]
    samples = []
    for count in workers:
        path = args.input_dir / f"{count}_core" / "success_summary.json"
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"{path}: {error}")
        times = [
            1000 * row["elapsed_seconds"] / row["generations_used"]
            for row in rows if row["generations_used"] > 0
        ]
        if not times:
            parser.error(f"{path}: no successful searches with at least one generation")
        samples.append(times)

    medians = np.array([np.median(times) for times in samples])
    lower, upper = np.array([np.percentile(times, [25, 75]) for times in samples]).T

    fig, ax = plt.subplots(figsize=(6.1, 3.1), layout="constrained")
    ax.errorbar(
        workers, medians, yerr=[medians - lower, upper - medians],
        color="#17365b", marker="o", capsize=4, linewidth=1.3,
    )
    ax.set(
        xticks=workers, xlabel="Workers (Cores)", ylabel="Time Per Successful Trial (ms)",
        ylim=(0, 1.22 * max(upper)),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e7ed")
    ax.set_axisbelow(True)

    for count, median, times in zip(workers, medians, samples):
        ax.annotate(    
            f"{median:.1f}\n(n={len(times)})", (count, median),
            xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        )
        print(f"{count} workers: {median:.1f} ms/generation (n={len(times)})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
