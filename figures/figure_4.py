import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CONDITIONS = [
    ("all_gates", "All Logic Gates"),
    ("no_and", "Exclude AND"),
    ("no_eq", "Exclude EQ"),
    ("no_nor", "Exclude NOR"),
    ("no_or", "Exclude OR"),
    ("no_xor", "Exclude XOR"),
    ("no_logic_gates", "Single-Input Only"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path, default=Path("validation_runs"))
    parser.add_argument("--output", type=Path, default=Path("figures/figure_4.png"))
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7.2, 3.65), layout="constrained")
    positions = list(range(len(CONDITIONS)))
    largest = 0
    for batch, label, offset, shade in (
        ("validation", "Batch 1", -0.17, "#303030"),
        ("validation_2", "Batch 2", 0.17, "#bdbdbd"),
    ):
        counts = []
        for directory, _ in CONDITIONS:
            path = args.input_dir / batch / directory / "success_summary.json"
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                parser.error(f"{path}: {error}")
            if not isinstance(rows, list):
                parser.error(f"{path}: expected a list of successful trials")
            counts.append(len(rows))

        bars = ax.barh(
            [pos + offset for pos in positions], counts, height=0.29,
            color=shade, edgecolor="#303030", linewidth=0.5, label=label,
        )
        ax.bar_label(bars, padding=4, fontsize=9)
        largest = max(largest, max(counts))
        print(f"{label}: {counts}")

    ax.set_yticks(positions, [label for _, label in CONDITIONS])
    ax.invert_yaxis()
    ax.set_xlim(0, max(10, largest * 1.12))
    ax.set_xlabel("Successful Oscillator Networks")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e4e4e4")
    ax.legend(loc="upper right", ncols=2, frameon=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
