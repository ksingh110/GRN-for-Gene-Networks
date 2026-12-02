import json
import tellurium as te
from collections import defaultdict

# oscillator pattern: TARGET_PATTERN = [5.0, 30.0, 5.0, 30.0, 5.0, 30.0, 5.0, 30.0, 5.0, 30.0]
TARGET_PATTERN = [5.0, 5.0, 5.0, 5.0, 5.0, 30.0, 30.0, 30.0, 30.0, 30.0]


def build_rate_term(e):
    law = e["rate_law"]
    if law == "activation":
        S, Vf, Ks, n = e["regulator"], e["Vf"], e["Ks"], e["n"]
        return f"({Vf}*{S}^{n})/({Ks} + {S}^{n})"
    if law == "inhibition":
        S, Vf, Ks, n = e["regulator"], e["Vf"], e["Ks"], e["n"]
        return f"({Vf})/({Ks} + {S}^{n})"
    A, B = e["regulator"], e["regulator2"]
    Vf, K1, K2, K3 = e["Vf"], e["K1"], e["K2"], e["K3"]
    n1, n2 = e["n1"], e["n2"]
    A_n, B_n = f"{A}^{n1}", f"{B}^{n2}"
    if law == "AND":
        return f"{Vf}*({K1}*{K2}*{A_n}*{B_n})/(1 + {K1}*{A_n} + {K2}*{B_n} + {K1}*{K2}*{A_n}*{B_n})"
    if law == "OR":
        return f"{Vf}*({K1}*{A_n} + {K2}*{B_n})/(1 + {K1}*{A_n} + {K2}*{B_n})"
    if law == "NOR":
        return f"{Vf}*(1)/(1 + {K1}*{A_n} + {K2}*{B_n} + {K3}*{A_n}*{B_n})"
    if law == "NAND":
        return f"{Vf}*(1 + {K1}*{A_n} + {K2}*{B_n})/(1 + {K1}*{A_n} + {K2}*{B_n} + {K3}*{A_n}*{B_n})"
    if law == "XOR":
        return f"{Vf}*({K1}*{A_n} + {K2}*{B_n})/(1 + {K1}*{A_n} + {K2}*{B_n} + {K3}*{A_n}*{B_n})"
    if law == "EQ":
        return f"{Vf}*(1 + {K1}*{A_n}*{B_n})/(1 + {K1}*{A_n} + {K2}*{B_n} + {K3}*{A_n}*{B_n})"

def saveAntimony(inputPath, savingPath):
    with open(inputPath) as f:
        data = json.load(f)

    network = data["best_network"]
    genes = network["genes"]
    edges = network["edges"]
    y0 = network["y0"]
    degradation_rates = network["degradation_rates"]
    lines = ["model network"]
    for g in genes:
        lines.append(f"  {g} = {y0[g]};")
    lines.append("")
    regs_by_target = defaultdict(list)
    for e in edges:
        regs_by_target[e["target"]].append(e)
    for g in genes:
        regs = regs_by_target[g]
        if regs:
            terms = [build_rate_term(e) for e in regs]
            synth_rate = " + ".join(terms)
        else:
            synth_rate = "0"
        lines.append(f"  J_{g}_synth: -> {g}; {synth_rate};\n")
        lines.append(f"  J_{g}_deg: {g} -> ; {degradation_rates[g]}*{g};\n")
    lines.append("end")
    with open(savingPath, "w") as file:
        file.writelines(lines)

def network_to_antimony(network):
    genes = network["genes"]
    edges = network["edges"]
    y0 = network["y0"]
    degradation_rates = network["degradation_rates"]
    lines = ["model network"]
    for g in genes:
        lines.append(f"  {g} = {y0[g]};")
    lines.append("")
    regs_by_target = defaultdict(list)
    for e in edges:
        regs_by_target[e["target"]].append(e)
    for g in genes:
        regs = regs_by_target[g]
        if regs:
            terms = [build_rate_term(e) for e in regs]
            synth_rate = " + ".join(terms)
        else:
            synth_rate = "0"
        lines.append(f"  J_{g}_synth: -> {g}; {synth_rate};")
        lines.append(f"  J_{g}_deg: {g} -> ; {degradation_rates[g]}*{g};")
    lines.append("end")
    return "\n".join(lines)


def visualize_network(inputPath, savingPath):
    with open(inputPath) as f:
        data = json.load(f)

    network = data["best_network"]
    antimony_str = network_to_antimony(network)
    r = te.loada(antimony_str)
    result = r.simulate(0, 50, 100)
    r.plot(result, xlabel="time", ylabel="expression", title="Gene expression trajectories")
    import matplotlib.pyplot as plt
    plt.savefig(savingPath, dpi=300, bbox_inches="tight")
    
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
        figsize=(12, 3.5),
        sharex=True,
        sharey=True
    )

    for ax, (name, values) in zip(axes, targets.items()):
        ax.plot(time, values, color="#3568B0", linewidth=2.5)
        ax.set_title(name)
        ax.set_xlabel("Time")
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 35)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Target protein concentration")

    plt.tight_layout()
    plt.savefig(
        "target_patterns.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

if __name__ == "__main__":
    visualize_objective_figures()