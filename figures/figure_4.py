    
import numpy as np
import matplotlib.pyplot as plt


def visualize_objective_figures():
    time = np.linspace(0, 50, 1000)

    midpoint = (30 + 5) / 2
    amplitude = (30 - 5) / 2
    oscillator = midpoint - amplitude * np.cos(
        2 * np.pi * time / 10
    )

    # Smooth switch from 5 to 30 around t = 25
    switch = 5 + 25 / (1 + np.exp(-0.8 * (time - 25)))

    # Smooth dip from 30 to 5 and back to 30
    dip = 30 - 25 * np.exp(
        -((time - 25) ** 2) / (2 * 5 ** 2)
    )

    targets = {
        "Oscillator": oscillator,
        "Switch": switch,
        "Dip": dip
    }

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15,6),
        sharex=True,
        sharey=True
    )

    for ax, (name, values) in zip(axes, targets.items()):
        ax.plot(time, values, color="#000000", linewidth=2.5)
        ax.set_title(name)
        ax.set_xlabel("Time")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 35)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Target protein concentration")

    plt.tight_layout()
    plt.savefig(
        "figures/figure_4.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

if __name__ == "__main__":
    visualize_objective_figures()