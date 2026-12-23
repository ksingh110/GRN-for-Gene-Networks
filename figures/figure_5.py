"""Draw a compact, publication-ready diagram from a saved GRN result."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


def diagram_network(input_path, output_path):
    net = json.loads(Path(input_path).read_text(encoding="utf-8"))["best_network"]
    graph = nx.MultiDiGraph()
    genes = net["genes"]
    graph.add_nodes_from(genes)
    gates = {}

    for i, edge in enumerate(net["edges"]):
        source = edge["regulator"]
        other = edge.get("regulator2")
        target = edge["target"]
        law = edge["rate_law"]
        if other is None:
            repression = any(word in law.lower() for word in ("repress", "inhibit", "negative"))
            graph.add_edge(source, target, kind="repression" if repression else "activation")
        else:
            gate = f"logic_gate_{i}"
            gates[gate] = law
            graph.add_edge(source, gate, kind="input")
            graph.add_edge(other, gate, kind="input")
            graph.add_edge(gate, target, kind="output")

    positions = nx.circular_layout(genes)
    if gates:
        # Keep the gene ring fixed while arranging the gate diamonds inside it.
        positions = nx.spring_layout(
            graph, pos=positions, fixed=genes, seed=42, iterations=250,
        )
        for gate in gates:
            x, y = positions[gate]
            radius = (x * x + y * y) ** 0.5
            if radius > 0.72:
                positions[gate] *= 0.72 / radius

    fig, ax = plt.subplots(figsize=(4.6, 4.6), facecolor="white")
    ax.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))

    for source, target in dict.fromkeys(graph.edges()):
        edges = list(graph[source][target].items())
        reciprocal = source != target and graph.has_edge(target, source)
        for index, (key, attributes) in enumerate(edges):
            radius = (index - (len(edges) - 1) / 2) * 0.28
            if reciprocal:
                radius = 0.17 + index * 0.22

            kind = attributes["kind"]
            nx.draw_networkx_edges(
                graph, positions, ax=ax, edgelist=[(source, target, key)],
                node_size=680, min_source_margin=14, min_target_margin=15,
                edge_color="#707070" if kind == "input" else "#242424",
                style="dashed" if kind == "input" else "solid",
                width=1.05, arrows=True, arrowsize=11,
                arrowstyle="-[,widthB=0.42,lengthB=0" if kind == "repression" else "-|>",
                connectionstyle=f"arc3,rad={radius}",
            )

    nx.draw_networkx_nodes(
        graph, positions, ax=ax, nodelist=genes, node_size=680,
        node_color="#ededed", edgecolors="#333333", linewidths=0.9,
    )
    nx.draw_networkx_labels(
        graph, positions, ax=ax, labels={gene: gene for gene in genes},
        font_size=8, font_color="#171717",
    )
    if gates:
        nx.draw_networkx_nodes(
            graph, positions, ax=ax, nodelist=list(gates), node_size=400,
            node_shape="D", node_color="white", edgecolors="#333333", linewidths=0.9,
        )
        nx.draw_networkx_labels(
            graph, positions, ax=ax, labels=gates, font_size=7, font_color="#171717",
        )

    ax.set_axis_off()
    fig.subplots_adjust(left=0.015, right=0.985, top=0.98, bottom=0.025)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.07, facecolor="white")
    plt.close(fig)
    print(f"Saved to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default="/Users/krishaysingh/Documents/GeneNetworkAlgorithm/validation_runs/validation/all_gates/generationSuccess_6/success.json")
    parser.add_argument("output", nargs="?", default="figures/figure_5a")
    args = parser.parse_args()
    diagram_network(args.input, args.output)
