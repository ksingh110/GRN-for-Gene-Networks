# GRN for Gene Networks

[![Preprint](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.12.13.773678-b31b1b)](https://doi.org/10.64898/2026.12.13.773678)

A two-stage evolutionary algorithm that discovers gene regulatory networks (GRNs) whose simulated protein concentrations follow a target pattern over time, then simplifies them.

This is the code for the preprint:

> Krishay Singh and Herbert Sauro. **An Evolutionary Algorithm for the Discovery and Refinement of Gene Regulatory Networks.** bioRxiv, 2026. [doi:10.64898/2026.12.13.773678](https://doi.org/10.64898/2026.12.13.773678)

| | Before refinement | After refinement |
| --- | --- | --- |
| **Network** | ![Evolved network](figures/figure_4a.png) | ![Refined network](figures/figure_4b.png) |
| **Trajectory** | ![Evolved trajectory](figures/figure_4c.png) | ![Refined trajectory](figures/figure_4d.png) |

## How it works

1. **Evolve.** Each trial starts from 100 random networks. The best 10% carry over unchanged, and the rest are mutated copies of tournament winners. Fitness is the smallest sum of squared errors between any one gene's trajectory and the target, so lower is better. A trial succeeds at a fitness of 100 or below.
2. **Refine.** Each successful network seeds a second search whose fitness also penalizes the number of genes and edges. This removes unnecessary connections while keeping the behavior.

Genes are regulated by Hill-type rate laws: single-input activation and inhibition, plus two-input `AND`, `OR`, `NOR`, `NAND`, `XOR`, and `EQ` gates.

## Main results

From the preprint:

- **Regulatory logic:** single-input rate laws alone produced oscillators in 58.5% of trials, compared with 20.5% when all logic gates were available.
- **Refinement:** the median edge count fell from 12 to 8 across 291 refined networks.
- **Stability:** 390 networks went through Jacobian analysis and 150 gave a result. Of those, 138 (92%) were classified as sustained oscillators.
- **Speed:** median time per generation fell from 168.1 ms with one worker to 51.5 ms with six.

## Installation

You need Python 3.11 or later.

```bash
git clone https://github.com/ksingh110/GRN-for-Gene-Networks.git
cd GRN-for-Gene-Networks
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[Graphviz](https://graphviz.org/download/) is optional. With it, network diagrams use a hierarchical layout; without it, they use a spring layout. On macOS, run `brew install graphviz`.

## Usage

Run commands from the repository root.

Open the interactive menu:

```bash
python src/cli.py --interactive
```

Search until one network succeeds, then refine it:

```bash
python src/cli.py --successes 1
```

Run a fixed number of trials for another target, without refinement:

```bash
python src/cli.py --trials 10 --target-pattern SWITCH --no-refine
```

Use only single-input rate laws, or exclude specific gates:

```bash
python src/cli.py --trials 10 --exclude-logic-gates ALL
python src/cli.py --trials 10 --exclude-logic-gates NOR XOR
```

Refine an existing network:

```bash
python src/cli.py --mode refine_only --refine-seed examples/oscillators/generationSuccess_3/success.json
```

### Common options

| Option | Purpose |
| --- | --- |
| `--target-pattern` | `OSCILLATOR`, `SWITCH` (step-down), `DIP`, or `RANDOM` |
| `--successes N` / `--trials N` | Stop after N successes, or run exactly N trials |
| `--exclude-logic-gates` | Gates to leave out, or `ALL` / `NONE` |
| `--refine` / `--no-refine` | Turn refinement of successful networks on or off |
| `--workers N` | Number of worker processes (default: CPU cores minus one) |
| `--seed N` | Fixed random seed |

Run `python src/cli.py --help` for every option. Defaults come from `config.ini`, and command-line options override them.

A fixed seed makes every trial in a run identical, so use `--seed` with `--trials 1`. With `--successes`, a seed that fails would repeat forever.

## Outputs

Each run creates a timestamped folder inside `results_dir`, which `config.ini` sets to `cpu/`. Each successful network gets a `generationSuccess_*` folder containing:

| File | Contents |
| --- | --- |
| `success.json` | Network, settings, seed, and fitness history |
| `success_antimony.txt` | [Antimony](https://tellurium.readthedocs.io/) model |
| `success_diagram.png` | Network diagram |
| `success_visualize.png` | Simulated trajectories |

If refinement succeeds, the same folder also has matching `refine_success*` files. `success_summary.json` and `refine_summary.json` collect the results for the whole run. Networks from failed trials are not saved.

See [`examples/`](examples) for saved oscillators and step-down switches.

## Code and paper

| Paper section | Code |
| --- | --- |
| 2.1 Network model and simulation | `src/randomNetwork.py`, `src/fastsimulate.py` |
| 2.2 Evolutionary search | `src/generationCreation.py`, `src/mutateGeneration.py` |
| 2.3 Refinement | `src/refineGeneration.py`, `src/mutateGenerationFurther.py` |
| 2.4 Jacobian validation | `src/validation.py` |
| 3.1 Logic gate experiments | `logic_gate_pooling_experiments.sh` |
| 3.5 CPU worker experiments | `cpu_cores_experiments.sh` |

`src/cli.py` runs the search and refinement. `src/diagram.py` and `src/visualize.py` create the diagrams, trajectory plots, and Antimony files.

Files in `figures/` use the same numbers as the preprint. The raw run data behind Figures 3 and 7 is not included in this repository.

To check a folder of saved models for sustained oscillation:

```bash
python src/validation.py examples/oscillators
```

## Citation

```bibtex
@article{singh2026evolutionary,
  title   = {An Evolutionary Algorithm for the Discovery and Refinement of Gene Regulatory Networks},
  author  = {Singh, Krishay and Sauro, Herbert},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.13.773678}
}
```

## Acknowledgments

This work was supported by NIH Biomedical Imaging and Bioengineering award P41 EB023912 at the [Center for Reproducible Biomedical Modeling](https://reproduciblebiomodels.org/).
