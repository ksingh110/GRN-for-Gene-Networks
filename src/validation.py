import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


RATE_TOLERANCE = 1e-6
EIGENVALUE_TOLERANCE = 1e-8
ADDITIONAL_GUESSES = 8
GUESS_TIMEOUT_SECONDS = 15
RESULT_PREFIX = "JACOBIAN_RESULT "
DEFAULT_INPUT = Path("/Users/krishaysingh/Documents/GeneNetworkAlgorithm/validation_runs")


def eigenvalue_checks(eigenvalues):
    tolerance = EIGENVALUE_TOLERANCE
    pairs = [
        z for z in eigenvalues
        if z.imag > tolerance
        and any(abs(w - z.conjugate()) < tolerance for w in eigenvalues)
    ]
    return {
        "has_positive_real": any(z.real > tolerance for z in eigenvalues),
        "has_conjugate_pair": bool(pairs),
        "has_positive_conjugate_pair": any(z.real > tolerance for z in pairs),
        "eigenvalues": [
            {"real": float(z.real), "imag": float(z.imag)} for z in eigenvalues
        ],
    }


def solve_guess(input_path, guess_index):
    import tellurium as te
    from scipy.stats import qmc

    r = te.loada(input_path.read_text(encoding="utf-8"))
    species = r.model.getFloatingSpeciesIds()

    if guess_index:
        # Reproducible, space-filling guesses across a fixed concentration range.
        sampler = qmc.Halton(len(species), scramble=True, seed=0)
        if guess_index > 1:
            sampler.fast_forward(guess_index - 1)
        guess = 0.05 * (30 / 0.05) ** sampler.random(1)[0]
        for gene, concentration in zip(species, guess):
            r[f"[{gene}]"] = float(concentration)

    initial_guess = dict(zip(species, map(float, r.getFloatingSpeciesConcentrations())))
    r.setSteadyStateSolver("newton_linesearch")
    solver = r.getSteadyStateSolver()
    solver.setValue("allow_negative", False)
    solver.setValue("allow_presimulation", False)
    solver.setValue("allow_approx", False)

    for _ in range(5):
        r.steadyState()
        rates = np.asarray(r.getRatesOfChange(), dtype=float)
        if np.all(np.isfinite(rates)) and np.max(np.abs(rates)) <= RATE_TOLERANCE:
            break
    else:
        raise ValueError("Steady state unverified after 5 attempts")

    jacobian = np.asarray(r.getFullJacobian(), dtype=float)
    if not np.isfinite(jacobian).all():
        raise ValueError("Jacobian unverified: contains NaN or infinity")
    eigenvalues = r.getFullEigenValues()
    if not np.isfinite(eigenvalues).all():
        raise ValueError("Eigenvalues contain NaN or infinity")

    return {
        "guess_index": guess_index,
        "starting_guess": initial_guess,
        "equilibrium": dict(zip(species, map(float, r.getFloatingSpeciesConcentrations()))),
        "max_abs_rate": float(np.max(np.abs(rates))),
        **eigenvalue_checks(eigenvalues),
    }


def run_guess_with_timeout(input_path, guess_index):
    # A separate process lets the batch continue if native RoadRunner stalls.
    command = [sys.executable, str(Path(__file__).resolve()), str(input_path),
               "--solve-guess", str(guess_index)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=GUESS_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return {"guess_index": guess_index,
                "error": f"Solver timed out after {GUESS_TIMEOUT_SECONDS} seconds"}

    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line.removeprefix(RESULT_PREFIX))
    message = completed.stderr.strip() or f"Worker exited with code {completed.returncode}"
    return {"guess_index": guess_index, "error": message}


def mathematical_Validation(inputPath):
    equilibria, errors = [], []
    match = None
    for guess_index in range(ADDITIONAL_GUESSES + 1):
        result = run_guess_with_timeout(Path(inputPath), guess_index)
        if "error" in result:
            errors.append(result)
            continue

        equilibrium = list(result["equilibrium"].values())
        if not any(np.allclose(equilibrium, list(existing["equilibrium"].values()),
                               rtol=1e-5, atol=1e-5) for existing in equilibria):
            equilibria.append(result)
        if result["has_positive_conjugate_pair"]:
            match = result
            break

    result = {
        "status": ("positive_pair_found" if match is not None
                   else "no_positive_pair_found" if equilibria else "unverified"),
        "has_positive_conjugate_pair": (match is not None) if equilibria else None,
        "guesses_tried": guess_index + 1,
        "equilibria": equilibria,
        "guess_errors": errors,
    }
    if equilibria:
        representative = match if match is not None else equilibria[0]
        result.update({key: representative[key] for key in ("has_positive_real",
                       "has_conjugate_pair", "eigenvalues")})
    return result


def main():
    parser = argparse.ArgumentParser(description="Check GRN equilibria for positive complex eigenvalue pairs.")
    parser.add_argument("input", type=Path, nargs="?", default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, help="location of the JSON results")
    parser.add_argument("--solve-guess", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.solve_guess is not None:
        try:
            report = solve_guess(args.input, args.solve_guess)
        except (RuntimeError, OSError, ValueError) as error:
            report = {"guess_index": args.solve_guess, "error": str(error)}
        print(RESULT_PREFIX + json.dumps(report, allow_nan=False), flush=True)
        return

    if args.input.is_file():
        files = [args.input]
        folder = args.input.parent
    elif args.input.is_dir():
        folder = args.input
        files = []
        for original in sorted(folder.rglob("success_antimony.txt")):
            refined = original.with_name("refine_success_antimony.txt")
            files.append(refined if refined.is_file() else original)
    else:
        parser.error(f"input not found: {args.input}")
    if not files:
        parser.error(f"no saved models under {folder}")

    output = args.out or folder / "jacobian_multistart_results.json"
    results = {}
    for path in files:
        name = str(path.relative_to(folder))
        print(path, flush=True)
        results[name] = mathematical_Validation(path)
        output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(results[name]["status"], flush=True)
    print(f"Saved {len(results)} results to {output}")


if __name__ == "__main__":
    main()
