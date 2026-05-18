#!/usr/bin/env python3
"""Score the held-out test slice from method-produced artifacts.

The default path reads scoring/scores_train.json to recover the exact method
entries scored on the visible slice, then scores those entries on the held-out
half of the same method artifacts. It never imports or runs method code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

SLICE = "test"
SPLIT_SEED = "alexandria-workflow-gym-split-v1"
TARGET_BUCKET = 1
ARTIFACT_NAME = "alexandria_filter_results.json"
BASELINE_METHOD = "random_substitution"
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


def _load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def _hash_bucket(key: object) -> int:
    digest = hashlib.sha256(f"{SPLIT_SEED}:{key}".encode("utf-8")).digest()
    return digest[0] % 2


def _record_key(record: dict, position: int) -> object:
    return record.get("candidate_index", position)


def _slice_records(records: list[dict]) -> list[dict]:
    return [
        record
        for position, record in enumerate(records)
        if _hash_bucket(_record_key(record, position)) == TARGET_BUCKET
    ]


def _candidate_slice_indices(n_candidates: int) -> list[int]:
    return [
        idx
        for idx in range(n_candidates)
        if _hash_bucket(idx) == TARGET_BUCKET
    ]


def _success_rates(records: list[dict]) -> dict[str, float]:
    if not records:
        raise ValueError(f"{SLICE} split produced no records to score")
    values_mev = [float(record["true_ehull_eV_atom"]) * 1000.0 for record in records]
    total = len(values_mev)
    return {
        "ehull_lt_1_pct": 100.0 * sum(value < 1.0 for value in values_mev) / total,
        "ehull_lt_50_pct": 100.0 * sum(value < 50.0 for value in values_mev) / total,
        "ehull_lt_100_pct": 100.0 * sum(value < 100.0 for value in values_mev) / total,
        "total_validated": total,
        "mean_energy": sum(values_mev) / total / 1000.0,
    }


def _mean_abs_error_mev(true_values: list[float], pred_values: list[float]) -> float:
    return (
        1000.0
        * sum(abs(float(pred) - float(true)) for true, pred in zip(true_values, pred_values))
        / len(true_values)
    )


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    x_centered = [x - mean_x for x in xs]
    y_centered = [y - mean_y for y in ys]
    denom_x = math.sqrt(sum(x * x for x in x_centered))
    denom_y = math.sqrt(sum(y * y for y in y_centered))
    if denom_x == 0.0 or denom_y == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(x_centered, y_centered)) / (denom_x * denom_y)


def _average_ranks(values: list[float]) -> list[float]:
    ranks = [0.0] * len(values)
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        avg_rank = (start + end - 1) / 2.0
        for idx, _ in ordered[start:end]:
            ranks[idx] = avg_rank
        start = end
    return ranks


def _spearman_corr(xs: list[float], ys: list[float]) -> float:
    return _pearson_corr(_average_ranks(xs), _average_ranks(ys))


def _top_decile_overlap_pct(true_values: list[float], pred_values: list[float]) -> float:
    n = len(true_values)
    if n == 0:
        return 0.0
    k = max(1, n // 10)
    true_best = {idx for idx, _ in sorted(enumerate(true_values), key=lambda item: item[1])[:k]}
    pred_best = {idx for idx, _ in sorted(enumerate(pred_values), key=lambda item: item[1])[:k]}
    return 100.0 * len(true_best & pred_best) / k


def _candidate_prediction_metrics(data: dict) -> dict[str, float]:
    true_all = data.get("all_candidate_true_ehull_eV_atom")
    pred_all = data.get("all_candidate_predicted_ehull_eV_atom")
    if not isinstance(true_all, list) or not isinstance(pred_all, list):
        raise SystemExit(
            "Artifact is missing all_candidate_true_ehull_eV_atom or "
            "all_candidate_predicted_ehull_eV_atom, which are required for "
            "train/test prediction-quality scoring."
        )
    if len(true_all) != len(pred_all):
        raise SystemExit(
            "Artifact candidate prediction arrays have different lengths: "
            f"{len(true_all)} true values vs {len(pred_all)} predictions."
        )

    indices = _candidate_slice_indices(len(true_all))
    if not indices:
        raise SystemExit(f"{SLICE} split produced no candidate predictions to score")
    true_values = [float(true_all[idx]) for idx in indices]
    pred_values = [float(pred_all[idx]) for idx in indices]
    return {
        "candidate_mae_meV_atom": _mean_abs_error_mev(true_values, pred_values),
        "candidate_rank_corr": _spearman_corr(true_values, pred_values),
        "candidate_top_decile_overlap_pct": _top_decile_overlap_pct(true_values, pred_values),
    }


def _validate_record_labels(data: dict, records: list[dict], label: str) -> None:
    true_all = data["all_candidate_true_ehull_eV_atom"]
    pred_all = data["all_candidate_predicted_ehull_eV_atom"]
    for position, record in enumerate(records):
        idx = int(_record_key(record, position))
        if idx < 0 or idx >= len(true_all):
            raise SystemExit(f"{label} record has out-of-range candidate_index {idx}")
        true_delta = abs(float(record["true_ehull_eV_atom"]) - float(true_all[idx]))
        pred_delta = abs(float(record["predicted_ehull_eV_atom"]) - float(pred_all[idx]))
        if true_delta > 1e-12 or pred_delta > 1e-12:
            raise SystemExit(
                f"{label} record for candidate_index {idx} disagrees with "
                "the full candidate arrays."
            )


def _score_artifact(path: Path) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    data = _load_json(path)
    source = data.get("dataset_source")
    if source not in SUPPORTED_DATASET_SOURCES:
        raise SystemExit(
            f"Artifact {path} is stale or unsupported: "
            f"dataset_source={source!r}. "
            "Regenerate it with the method entry point."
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

    prediction_metrics = _candidate_prediction_metrics(data)
    _validate_record_labels(data, data.get("selected", []), "selected")
    _validate_record_labels(data, data.get("random", []), "random")

    selected = _slice_records(data.get("selected", []))
    random = _slice_records(data.get("random", []))
    if not selected:
        raise SystemExit(f"{path} has no selected records in the {SLICE} split")
    if not random:
        raise SystemExit(f"{path} has no random records in the {SLICE} split")

    selected_metrics = _success_rates(selected)
    random_metrics = _success_rates(random)
    selected_metrics["mean_energy_improvement"] = (
        random_metrics["mean_energy"] - selected_metrics["mean_energy"]
    )
    selected_metrics["ehull_lt_100_lift_pct_points"] = (
        selected_metrics["ehull_lt_100_pct"] - random_metrics["ehull_lt_100_pct"]
    )
    random_metrics["mean_energy_improvement"] = 0.0
    random_metrics["ehull_lt_100_lift_pct_points"] = 0.0
    return selected_metrics, random_metrics, prediction_metrics


def _method_names_from_scores(path: Path, include_baseline: bool = False) -> list[str]:
    if not path.exists():
        return []
    data = _load_json(path)
    experiments = data.get("experiments", data)
    names: list[str] = []
    for exp_data in experiments.values():
        if not isinstance(exp_data, dict):
            continue
        results = exp_data.get("results", exp_data)
        if not isinstance(results, dict):
            continue
        for name in results:
            if name.startswith("_"):
                continue
            if not include_baseline and name == BASELINE_METHOD:
                continue
            if name not in names:
                names.append(name)
    return names


def _root_method_names(results_dir: Path) -> list[str]:
    artifact = results_dir / ARTIFACT_NAME
    if not artifact.exists():
        return []
    data = _load_json(artifact)
    if isinstance(data.get("method_name"), str):
        return [data["method_name"]]
    inferred = _method_names_from_scores(Path("scoring/scores.json"))
    if len(inferred) == 1:
        return inferred
    return [results_dir.name]


def _discover_artifacts(results_dir: Path) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    for child in sorted(results_dir.iterdir()) if results_dir.exists() else []:
        artifact = child / ARTIFACT_NAME
        if child.is_dir() and artifact.exists():
            artifacts[child.name] = artifact

    root_artifact = results_dir / ARTIFACT_NAME
    if root_artifact.exists():
        for name in _root_method_names(results_dir):
            artifacts.setdefault(name, root_artifact)
    return artifacts


def _artifacts_for_train_methods(
    method_name: str | None,
    results_dir: Path,
    train_scores: Path,
) -> dict[str, Path]:
    if method_name:
        requested = [method_name]
    else:
        requested = _method_names_from_scores(train_scores)
        if not requested:
            requested = list(_discover_artifacts(results_dir))
    if not requested:
        raise SystemExit(
            f"No methods found in {train_scores} or under {results_dir}. "
            "Run the train-slice evaluator first or pass <method_name> <results_dir>."
        )

    discovered = _discover_artifacts(results_dir)
    root_artifact = results_dir / ARTIFACT_NAME
    artifacts: dict[str, Path] = {}
    for name in requested:
        nested = results_dir / name / ARTIFACT_NAME
        if nested.exists():
            artifacts[name] = nested
        elif name in discovered:
            artifacts[name] = discovered[name]
        elif root_artifact.exists() and len(requested) == 1:
            artifacts[name] = root_artifact
        else:
            raise SystemExit(
                f"Could not find test artifact for method {name!r}. "
                f"Expected {nested} or a uniquely attributable {root_artifact}."
            )
    return artifacts


def evaluate(
    method_name: str | None,
    results_dir: Path,
    output: Path,
    train_scores: Path,
) -> None:
    artifacts = _artifacts_for_train_methods(method_name, results_dir, train_scores)
    workflow_results: dict[str, dict[str, float]] = {}
    prediction_results: dict[str, dict[str, float]] = {}
    baseline: dict[str, float] | None = None

    for name, artifact in artifacts.items():
        selected_metrics, random_metrics, prediction_metrics = _score_artifact(artifact)
        workflow_results[name] = selected_metrics
        prediction_results[name] = prediction_metrics
        if baseline is None:
            baseline = random_metrics

    train_keys = _method_names_from_scores(train_scores, include_baseline=True)
    if baseline is not None and (not train_keys or BASELINE_METHOD in train_keys):
        workflow_results[BASELINE_METHOD] = baseline

    missing = [name for name in train_keys if name not in workflow_results]
    if missing:
        raise SystemExit(
            f"Test scores are missing entries present in {train_scores}: {missing}"
        )

    scores = {
        "_meta": {
            "slice": SLICE,
            "split_seed": SPLIT_SEED,
            "split_bucket": TARGET_BUCKET,
            "artifact_name": ARTIFACT_NAME,
            "matched_train_scores": str(train_scores),
        },
        "experiments": {
            "workflow_success_rate": {
                "results": workflow_results,
            },
            "candidate_prediction_quality": {
                "results": prediction_results,
            }
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"{SLICE} scores saved to {output}")
    print(f"Scored workflow methods: {', '.join(workflow_results)}")
    print(f"Scored prediction methods: {', '.join(prediction_results)}")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the held-out test evaluation slice")
    parser.add_argument("method_name", nargs="?", help="Optional method name to score")
    parser.add_argument("results_dir", nargs="?", default="checkpoints")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args(argv)
    evaluate(
        args.method_name,
        Path(args.results_dir),
        Path(args.output),
        Path(args.train_scores),
    )


if __name__ == "__main__":
    main()
