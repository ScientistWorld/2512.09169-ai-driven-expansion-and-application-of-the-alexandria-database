"""
Evaluation module for the Alexandria materials discovery workflow.

Computes success rates at different convex hull distance thresholds
and compares ML-filtered vs random selection results.
"""

import json
import statistics
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional

warnings.filterwarnings("ignore")

SUPPORTED_DATASET_SOURCES = {
    "official_alexandria_json_shard",
    "matched_matra_genoa_alexandria_shard",
}
GENERATED_DATASET_SOURCE = "matched_matra_genoa_alexandria_shard"
REQUIRED_GENERATED_COMPONENTS = (
    "Matra-Genoa",
    "m3gnet",
    "ALIGNN_style",
    "Alexandria_DFT",
)


def compute_success_rates(
    energies: Iterable[float],
    thresholds: List[float] = [1.0, 50.0, 100.0],
    threshold_col: str = "meV_atom",
) -> Dict:
    """
    Compute success rates at different convex hull distance thresholds.

    Args:
        energies: Array of distances to convex hull (in meV/atom)
        thresholds: List of threshold values in meV/atom
        threshold_col: Unit label for reporting

    Returns:
        Dictionary with success rates at each threshold
    """
    values = [float(x) for x in energies]
    n = len(values)
    if n == 0:
        return {}

    results = {}
    for t in thresholds:
        if t == thresholds[0]:  # First threshold is typically Ehull < 1
            key = f"ehull_lt_{int(t)}_pct"
        else:
            key = f"ehull_lt_{int(t)}_pct"

        count = sum(1 for value in values if value < t)
        pct = float(count) / n * 100.0
        results[key] = pct
        results[f"{key}_count"] = count

    results["total_validated"] = n
    return results


def evaluate_pipeline_results(
    results_file: str = "checkpoints/pipeline_results.json",
    ground_truth_file: Optional[str] = None,
) -> Dict:
    """
    Evaluate pipeline results and compute metrics.

    Args:
        results_file: Path to pipeline results JSON
        ground_truth_file: Optional ground truth energies (for evaluation)

    Returns:
        Evaluation metrics dictionary
    """
    results_file = Path(results_file)

    if not results_file.exists():
        print(f"Warning: Results file {results_file} not found.")
        return {}

    with open(results_file) as f:
        data = json.load(f)

    # Compute basic statistics
    metrics = {}

    if "selected_energies" in data:
        energies = [float(x) for x in data["selected_energies"]]

        # Compute success rates (assuming energies are in meV/atom or eV/atom)
        # If energies are in eV/atom, convert to meV/atom
        if max(abs(x) for x in energies) < 10:  # Likely in eV/atom
            energies_meV = [x * 1000.0 for x in energies]
        else:
            energies_meV = energies

        success_rates = compute_success_rates(energies_meV)
        metrics.update(success_rates)

    metrics["mean_selected_energy"] = data.get("mean_selected_energy", 0)
    metrics["min_selected_energy"] = data.get("min_selected_energy", 0)
    metrics["n_valid_candidates"] = data.get("n_valid_candidates", 0)
    metrics["n_selected"] = data.get("n_selected", 0)

    return metrics


def evaluate_baseline_comparison(
    comparison_file: str = "checkpoints/baseline_comparison.json",
) -> Dict:
    """
    Evaluate the baseline comparison results.

    Compares ML-filtered vs random selection.

    Args:
        comparison_file: Path to comparison results JSON

    Returns:
        Evaluation metrics
    """
    comparison_file = Path(comparison_file)

    if not comparison_file.exists():
        print(f"Warning: Comparison file {comparison_file} not found.")
        return {}

    with open(comparison_file) as f:
        data = json.load(f)

    metrics = {}

    # Random selection metrics
    random = data.get("random", {})
    ml_filtered = data.get("ml_filtered", {})

    metrics["random_mean_energy"] = random.get("mean_energy", 0)
    metrics["random_std_energy"] = random.get("std_energy", 0)
    metrics["random_min_energy"] = random.get("min_energy", 0)

    metrics["ml_filtered_mean_energy"] = ml_filtered.get("mean_energy", 0)
    metrics["ml_filtered_std_energy"] = ml_filtered.get("std_energy", 0)
    metrics["ml_filtered_min_energy"] = ml_filtered.get("min_energy", 0)

    # Improvement metrics
    improvement = data.get("improvement", {})
    metrics["mean_energy_improvement"] = improvement.get("mean_energy_delta", 0)
    metrics["energy_ratio"] = improvement.get("mean_energy_ratio", 0)

    return metrics


def compute_all_metrics(
    results_dir: str = "checkpoints",
) -> Dict:
    """
    Compute all metrics from available results files.

    Args:
        results_dir: Directory containing result files

    Returns:
        Combined metrics dictionary
    """
    results_dir = Path(results_dir)

    all_metrics = {}

    # Evaluate pipeline results
    pipeline_file = results_dir / "pipeline_results.json"
    if pipeline_file.exists():
        all_metrics.update(evaluate_pipeline_results(str(pipeline_file)))

    # Evaluate baseline comparison
    comparison_file = results_dir / "baseline_comparison.json"
    if comparison_file.exists():
        all_metrics.update(evaluate_baseline_comparison(str(comparison_file)))

    return all_metrics


def _rates_from_ehull_eV(values: Iterable[float]) -> Dict:
    values = [float(x) for x in values]
    if not values:
        return {}
    meV = [x * 1000.0 for x in values]
    out = compute_success_rates(meV, thresholds=[1.0, 50.0, 100.0])
    out["mean_ehull_meV_atom"] = float(statistics.fmean(meV))
    out["median_ehull_meV_atom"] = float(statistics.median(meV))
    return out


def evaluate_alexandria_filter_results(
    results_file: str = "checkpoints/alexandria_filter_results.json",
) -> Dict:
    """Evaluate method artifacts without importing or rerunning method code."""
    path = Path(results_file)
    if not path.exists():
        print(f"Warning: Results file {path} not found.")
        return {}
    with open(path) as f:
        data = json.load(f)
    source = data.get("dataset_source", "unknown")
    if source not in SUPPORTED_DATASET_SOURCES:
        raise SystemExit(
            f"Artifact {path} is stale or unsupported: dataset_source={source!r}. "
            "Regenerate it with scripts/method.sh."
        )
    if source == GENERATED_DATASET_SOURCE:
        component_text = " ".join(str(x) for x in data.get("workflow_components", []))
        missing = [
            component for component in REQUIRED_GENERATED_COMPONENTS
            if component not in component_text
        ]
        if missing:
            raise SystemExit(
                f"Generated-candidate artifact {path} is missing workflow components: {missing}"
            )
        if data.get("relax_method") != "m3gnet":
            raise SystemExit(
                f"Generated-candidate artifact {path} was not relaxed with M3GNet."
            )

    selected_true = [x["true_ehull_eV_atom"] for x in data.get("selected", [])]
    random_true = [x["true_ehull_eV_atom"] for x in data.get("random", [])]
    all_true = [float(x) for x in data.get("all_candidate_true_ehull_eV_atom", [])]
    all_pred = [float(x) for x in data.get("all_candidate_predicted_ehull_eV_atom", [])]

    metrics = {
        "selected": _rates_from_ehull_eV(selected_true),
        "random": _rates_from_ehull_eV(random_true),
        "n_selected": int(len(selected_true)),
        "candidate_samples": int(len(all_true)),
        "train_samples": int(data.get("train_samples") or 0),
        "dataset_source": source,
    }
    if all_true and all_pred:
        n = min(len(all_true), len(all_pred))
        mae = statistics.fmean(
            abs(pred - true) for pred, true in zip(all_pred[:n], all_true[:n])
        ) * 1000.0
        metrics["candidate_mae_meV_atom"] = mae
    if selected_true and random_true:
        metrics["ehull_lt_100_lift_pct_points"] = (
            metrics["selected"].get("ehull_lt_100_pct", 0.0)
            - metrics["random"].get("ehull_lt_100_pct", 0.0)
        )
        metrics["mean_ehull_improvement_meV_atom"] = (
            metrics["random"].get("mean_ehull_meV_atom", 0.0)
            - metrics["selected"].get("mean_ehull_meV_atom", 0.0)
        )
    return metrics


def format_scores_for_scoring(
    metrics: Dict,
    method_name: str = "ml_filtered",
) -> Dict:
    """
    Format metrics into the scores.json structure matching reference.json.

    Structure: {experiments: {exp_name: {results: {method: {metrics}}}}}

    Args:
        metrics: Computed metrics
        method_name: Name of the method

    Returns:
        Formatted scores dictionary
    """
    # Build results nested under experiment → results → method
    ws_results = {}
    disorder_results = {}
    grace_results = {}

    if "selected" in metrics:
        selected = metrics["selected"]
        ws_results.update({
            "ehull_lt_1_pct": selected.get("ehull_lt_1_pct", 0.0),
            "ehull_lt_50_pct": selected.get("ehull_lt_50_pct", 0.0),
            "ehull_lt_100_pct": selected.get("ehull_lt_100_pct", 0.0),
            "total_validated": metrics.get("n_selected", 0),
            "mean_energy": selected.get("mean_ehull_meV_atom", 0.0) / 1000.0,
            "mean_energy_improvement": metrics.get("mean_ehull_improvement_meV_atom", 0.0) / 1000.0,
            "ehull_lt_100_lift_pct_points": metrics.get("ehull_lt_100_lift_pct_points", 0.0),
        })
        random = metrics.get("random", {})
        random_results = {
            "ehull_lt_1_pct": random.get("ehull_lt_1_pct", 0.0),
            "ehull_lt_50_pct": random.get("ehull_lt_50_pct", 0.0),
            "ehull_lt_100_pct": random.get("ehull_lt_100_pct", 0.0),
            "total_validated": metrics.get("n_selected", 0),
            "mean_energy": random.get("mean_ehull_meV_atom", 0.0) / 1000.0,
            "mean_energy_improvement": 0.0,
            "ehull_lt_100_lift_pct_points": 0.0,
        }
        scores = {
            "experiments": {
                "workflow_success_rate": {
                    "results": {
                        method_name: ws_results,
                        "random_substitution": random_results,
                    }
                },
            }
        }
        return scores

    # workflow_success_rate metrics
    if "ehull_lt_1_pct" in metrics:
        ws_results["ehull_lt_1_pct"] = metrics["ehull_lt_1_pct"]
    if "ehull_lt_50_pct" in metrics:
        ws_results["ehull_lt_50_pct"] = metrics["ehull_lt_50_pct"]
    if "ehull_lt_100_pct" in metrics:
        ws_results["ehull_lt_100_pct"] = metrics["ehull_lt_100_pct"]
    if "total_validated" in metrics:
        ws_results["total_validated"] = metrics["total_validated"]
    if "ml_filtered_mean_energy" in metrics:
        ws_results["mean_energy"] = metrics["ml_filtered_mean_energy"]
    if "mean_energy_improvement" in metrics:
        ws_results["mean_energy_improvement"] = metrics["mean_energy_improvement"]
    if "ehull_lt_100_lift_pct_points" in metrics:
        ws_results["ehull_lt_100_lift_pct_points"] = metrics["ehull_lt_100_lift_pct_points"]

    # disorder_rate_comparison metrics
    if "disorder_rate_pct" in metrics:
        disorder_results["disorder_rate_pct"] = metrics["disorder_rate_pct"]

    # grace_finetuning metrics
    if "f1_score" in metrics:
        grace_results["f1_score"] = metrics["f1_score"]

    scores = {"experiments": {}}

    if ws_results:
        scores["experiments"]["workflow_success_rate"] = {
            "results": {method_name: ws_results}
        }
    if disorder_results:
        scores["experiments"]["disorder_rate_comparison"] = {
            "results": {method_name: disorder_results}
        }
    if grace_results:
        scores["experiments"]["grace_finetuning"] = {
            "results": {method_name: grace_results}
        }

    return scores


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate Alexandria pipeline results")
    parser.add_argument("--results-dir", default="checkpoints")
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    metrics = compute_all_metrics(args.results_dir)
    print("Computed metrics:")
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v}")

    # Format for scoring
    scores = format_scores_for_scoring(metrics)

    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nScores saved to {args.output}")
