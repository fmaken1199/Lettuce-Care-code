"""Auditable classification metrics and atomic, pickle-free prediction exports.

Probabilities must already represent a distribution. Only floating-point rounding
drift (row sums within 2e-4 of one) is renormalised. Every declared class must be
present in the validation labels, making all reported class averages defined.
The 15-bin ECE uses equally spaced confidence bins, including confidence one in
the final bin. Brier score is the mean *sum* of squared class-probability errors.
Seed standard deviations use ddof=1 and are never assigned to an ensemble.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, cohen_kappa_score,
    confusion_matrix, log_loss, matthews_corrcoef,
    precision_recall_fscore_support,
)


METRIC_DEFINITIONS = {
    "minority_recall": "Unweighted mean recall over the declared minority class IDs.",
    "minority_f1": "Unweighted mean F1 over the declared minority class IDs.",
    "minority_ap": "Unweighted mean one-vs-rest AP over declared minority class IDs.",
    "macro_ap": "Unweighted mean one-vs-rest average precision over all classes.",
    "brier_sum": "Mean sum of squared errors across all class probabilities.",
    "ece_15": "15 equal-width confidence bins; sample-weighted absolute accuracy-confidence gap.",
    "top2_accuracy": "True class among two highest probabilities; ties prefer lower class ID.",
    "balanced_accuracy": "Unweighted mean of per-class recall; identical to macro_recall.",
    "seed_std": "Sample standard deviation (ddof=1) across individual seed metrics.",
}


def _class_configuration(class_names: Sequence[str], minority_ids: Sequence[int]):
    names = list(class_names)
    if len(names) < 2 or any(not isinstance(s, str) or not s.strip() for s in names):
        raise ValueError("At least two nonempty string class names are required.")
    if len(set(names)) != len(names):
        raise ValueError("class_names must be unique and in the model's probability-column order.")
    minority = np.asarray(list(minority_ids))
    if minority.ndim != 1 or minority.size == 0 or minority.dtype.kind not in "iu":
        raise ValueError("minority_ids must be a nonempty sequence of integer class IDs.")
    if np.any(minority < 0) or np.any(minority >= len(names)) or len(set(minority.tolist())) != len(minority):
        raise ValueError("minority_ids must be unique valid class IDs.")
    return names, minority.astype(np.int64)


def _validate(y_true, probs, class_names, minority_ids):
    names, minority = _class_configuration(class_names, minority_ids)
    y = np.asarray(y_true)
    if y.ndim != 1 or y.size == 0 or y.dtype.kind not in "iu":
        raise ValueError("y_true must be a nonempty one-dimensional integer array.")
    y = y.astype(np.int64)
    if np.any(y < 0) or np.any(y >= len(names)):
        raise ValueError("Validation labels contain an invalid class ID.")
    if set(y.tolist()) != set(range(len(names))):
        raise ValueError("Every declared class must occur in the validation labels.")
    try:
        p = np.asarray(probs, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("probs must be a numerical probability matrix.") from exc
    if p.shape != (len(y), len(names)):
        raise ValueError("probs shape must be (number of validation images, number of classes).")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1 + 2e-4):
        raise ValueError("Probabilities must be finite values in [0, 1].")
    row_sums = p.sum(axis=1)
    if np.any(row_sums <= 0) or not np.allclose(row_sums, 1.0, atol=1e-4, rtol=1e-4):
        raise ValueError("Each probability row must sum to one within floating-point tolerance.")
    p = p / row_sums[:, None]
    return y, p, names, minority


def evaluate(y_true, probs, class_names, minority_ids) -> dict[str, Any]:
    """Compute finite, explicit metrics from aligned image labels/probabilities."""
    y, p, names, minority = _validate(y_true, probs, class_names, minority_ids)
    labels = np.arange(len(names))
    predicted = p.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=labels, zero_division=0
    )
    one_hot = np.eye(len(names), dtype=np.float64)[y]
    ap = np.asarray([average_precision_score(one_hot[:, k], p[:, k]) for k in labels])
    confidence = p.max(axis=1)
    correct = predicted == y
    bins = np.minimum((confidence * 15).astype(np.int64), 14)
    ece = sum(
        float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
        for b in range(15) if (mask := bins == b).any()
    )
    top2 = np.argsort(-p, axis=1, kind="stable")[:, :min(2, len(names))]
    metrics = {
        "n_samples": int(len(y)), "n_classes": int(len(names)),
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "minority_recall": float(recall[minority].mean()),
        "minority_f1": float(f1[minority].mean()),
        "worst_class_recall": float(recall.min()),
        "macro_ap": float(ap.mean()), "minority_ap": float(ap[minority].mean()),
        "mcc": float(matthews_corrcoef(y, predicted)),
        "cohen_kappa": float(cohen_kappa_score(y, predicted, labels=labels)),
        "log_loss": float(log_loss(y, p, labels=labels)),
        "brier_sum": float(np.mean(np.sum((p - one_hot) ** 2, axis=1))),
        "ece_15": float(ece),
        "top2_accuracy": float(np.any(top2 == y[:, None], axis=1).mean()),
    }
    if any(not math.isfinite(float(value)) for value in metrics.values()):
        raise ValueError("An undefined metric was produced; validation labels must cover all classes.")
    per_class = [
        {"class_id": int(k), "class_name": names[k], "support": int(support[k]),
         "precision": float(precision[k]), "recall": float(recall[k]),
         "f1": float(f1[k]), "average_precision": float(ap[k]),
         "is_minority": bool(k in minority)}
        for k in labels
    ]
    return {"metrics": metrics, "per_class": per_class,
            "confusion_matrix": confusion_matrix(y, predicted, labels=labels).tolist()}


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_write(path: Path, writer, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if binary else "w"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False,
                                         **({} if binary else {"encoding": "utf-8", "newline": ""})) as handle:
            temp_path = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _write_json(path, value):
    _atomic_write(Path(path), lambda h: json.dump(_jsonable(value), h, indent=2, allow_nan=False))


def _write_csv(path, frame):
    _atomic_write(Path(path), lambda h: frame.to_csv(h, index=False, float_format="%.17g"))


def _file_descriptor(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def _record_arrays(records_val, class_names):
    records = records_val.copy() if isinstance(records_val, pd.DataFrame) else pd.DataFrame(records_val)
    label_field = next((k for k in ("y_true", "class_id", "label_id", "target", "class_idx", "label", "class_name") if k in records), None)
    if label_field is None:
        raise ValueError("Validation records require y_true, class_id, label_id, target, class_idx, label, or class_name.")
    labels = records[label_field]
    if labels.dtype.kind in "iu":
        y = labels.to_numpy(dtype=np.int64)
    else:
        mapping = {name: k for k, name in enumerate(class_names)}
        if not labels.map(lambda x: isinstance(x, str) and x in mapping).all():
            raise ValueError("Validation record labels must be integer class IDs or exact class names.")
        y = labels.map(mapping).to_numpy(dtype=np.int64)
    image_field = next((k for k in ("relative_path", "image_id", "image_ids", "path") if k in records), None)
    if image_field is None:
        raise ValueError("Validation records require a stable relative_path or image_id.")
    ids = records[image_field]
    if ids.isna().any() or not ids.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Validation image IDs must be nonempty strings.")
    ids = ids.to_numpy(dtype=str)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Validation image IDs must be unique.")
    relative = records["relative_path"].fillna("").to_numpy(dtype=str) if "relative_path" in records else ids.copy()
    hashes = records["sha256"].fillna("").to_numpy(dtype=str) if "sha256" in records else np.full(len(ids), "", dtype="U1")
    group_field = next((k for k in ("group_id", "duplicate_group_id", "group") if k in records), None)
    groups = records[group_field].fillna("").astype(str).to_numpy(dtype=str) if group_field else np.full(len(ids), "", dtype="U1")
    return y, ids, relative, hashes, groups


def _plot_confusion(path, counts, class_names):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    count_array = np.asarray(counts)
    n = len(class_names)
    fig = Figure(figsize=(max(5.6, 0.68*n), max(4.8, 0.62*n)), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    image = ax.imshow(count_array, cmap="Blues", vmin=0)
    ax.set(xticks=np.arange(n), yticks=np.arange(n), xticklabels=class_names,
           yticklabels=class_names, xlabel="Predicted class", ylabel="True class",
           title="Validation confusion matrix (counts)")
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")
    cutoff = max(1, count_array.max()) / 2
    for row in range(n):
        for col in range(n):
            ax.text(col, row, str(count_array[row, col]), ha="center", va="center",
                    color="white" if count_array[row, col] > cutoff else "black", fontsize=8)
    fig.colorbar(image, ax=ax, label="Images", shrink=0.8)
    try:
        _atomic_write(Path(path), lambda h: fig.savefig(h, format="png", dpi=180), binary=True)
    finally:
        fig.clear()


def export_predictions(out_dir, records_val, probs, class_names, minority_ids, metadata) -> dict:
    """Atomically write every output; the caller commits completed.json last.

    The NPZ is loadable with allow_pickle=False. Metadata must be JSON-compatible;
    original image paths/IDs, class order and optional byte hashes/groups are kept.
    Returned SHA-256 descriptors can be included in a completion marker.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y, ids, relative, hashes, groups = _record_arrays(records_val, class_names)
    y, normalised, names, minority = _validate(y, probs, class_names, minority_ids)
    stored = normalised.astype(np.float32)
    evaluated = evaluate(y, stored, names, minority)
    # Fail before changing any files if metadata is not finite JSON data.
    clean_metadata = _jsonable(metadata)
    json.dumps(clean_metadata, allow_nan=False)
    _atomic_write(out / "predictions.npz", lambda h: np.savez_compressed(
        h, y_true=y, probs=stored, class_names=np.asarray(names, dtype=str),
        image_ids=ids, relative_path=relative, sha256=hashes, group_id=groups,
    ), binary=True)
    frame = pd.DataFrame({"image_id": ids, "relative_path": relative, "sha256": hashes,
                          "group_id": groups, "y_true": y,
                          "true_class": np.asarray(names)[y],
                          "y_pred": stored.argmax(axis=1),
                          "predicted_class": np.asarray(names)[stored.argmax(axis=1)]})
    for k, name in enumerate(names):
        frame[f"prob_{k:02d}_{name}"] = stored[:, k]
    _write_csv(out / "predictions.csv", frame)
    _write_csv(out / "per_class.csv", pd.DataFrame(evaluated["per_class"]))
    confusion = pd.DataFrame(evaluated["confusion_matrix"], columns=names)
    confusion.insert(0, "true_class", names)
    _write_csv(out / "confusion_matrix.csv", confusion)
    _write_json(out / "metrics.json", {
        "schema_version": 1, "metrics": evaluated["metrics"],
        "metadata": clean_metadata, "class_names": names,
        "minority_ids": minority.tolist(), "metric_definitions": METRIC_DEFINITIONS,
        "provenance": {"all_image_hashes_present": bool(np.all(hashes != "")),
                       "all_group_ids_present": bool(np.all(groups != ""))},
    })
    _plot_confusion(out / "confusion_matrix.png", evaluated["confusion_matrix"], names)
    return {name: _file_descriptor(out / name) for name in (
        "predictions.npz", "predictions.csv", "per_class.csv",
        "confusion_matrix.csv", "metrics.json", "confusion_matrix.png")}


def _read_completed_run(path: Path, names, minority):
    with (path / "completed.json").open(encoding="utf-8") as handle:
        completion = json.load(handle)
    if completion.get("status") not in (None, "completed", "complete"):
        raise ValueError(f"Completion marker has a non-complete status: {path}")
    # When descriptors are present, confirm that completed exports are unchanged.
    descriptors = completion.get("files", completion.get("exports", {}))
    artifact_sha256 = completion.get("artifact_sha256", {})
    if isinstance(artifact_sha256, dict):
        for filename in ("predictions.npz", "metrics.json"):
            if filename in artifact_sha256 and _file_descriptor(path / filename)["sha256"] != artifact_sha256[filename]:
                raise ValueError(f"Completed export hash mismatch: {path / filename}")
    if isinstance(descriptors, dict):
        for filename in ("predictions.npz", "metrics.json"):
            descriptor = descriptors.get(filename)
            if isinstance(descriptor, dict) and descriptor.get("sha256"):
                if _file_descriptor(path / filename)["sha256"] != descriptor["sha256"]:
                    raise ValueError(f"Completed export hash mismatch: {path / filename}")
    with np.load(path / "predictions.npz", allow_pickle=False) as loaded:
        required = {"y_true", "probs", "class_names", "image_ids", "relative_path", "sha256", "group_id"}
        if not required.issubset(loaded.files):
            raise ValueError(f"Incomplete prediction archive: {path}")
        arrays = {k: loaded[k].copy() for k in required}
    if arrays["class_names"].tolist() != names:
        raise ValueError(f"Class order differs from the study configuration: {path}")
    _validate(arrays["y_true"], arrays["probs"], names, minority)
    sample_count = len(arrays["y_true"])
    for field in ("image_ids", "relative_path", "sha256", "group_id"):
        if arrays[field].shape != (sample_count,) or arrays[field].dtype.kind not in "US":
            raise ValueError(f"Prediction identity field has an invalid shape/type: {path}, {field}")
    if np.any(arrays["image_ids"] == "") or len(set(arrays["image_ids"].tolist())) != sample_count:
        raise ValueError(f"Prediction IDs must be nonempty and unique: {path}")
    with (path / "metrics.json").open(encoding="utf-8") as handle:
        record = json.load(handle)
    if record.get("class_names") != names or record.get("minority_ids") != list(minority):
        raise ValueError(f"Metric class configuration differs from the study: {path}")
    expected = evaluate(arrays["y_true"], arrays["probs"], names, minority)["metrics"]
    metrics = record["metrics"]
    if set(metrics) != set(expected) or any(
        not math.isclose(float(metrics[key]), float(value), rel_tol=1e-9, abs_tol=1e-11)
        for key, value in expected.items()
    ):
        raise ValueError(f"Saved metrics do not match the saved probabilities: {path}")
    return arrays, metrics, record.get("metadata", {})


def aggregate_study(study_root, experiment_keys, seeds, class_names, minority_ids) -> dict:
    """Summarise completed seeds; compute an ensemble only for a complete setting.

    Partial seed summaries are labelled explicitly. A partial setting never gets
    an ensemble. Probability ensembles must have identical image order, labels,
    hashes, group IDs and class order; different orders are not silently guessed.
    """
    root = Path(study_root)
    out = root / "aggregate"
    out.mkdir(parents=True, exist_ok=True)
    names, minority = _class_configuration(class_names, minority_ids)
    keys, requested_seeds = list(experiment_keys), list(seeds)
    if not keys or len(set(keys)) != len(keys) or any(not isinstance(k, str) or not k or Path(k).name != k for k in keys):
        raise ValueError("experiment_keys must be unique, nonempty directory names.")
    if not requested_seeds or len(set(requested_seeds)) != len(requested_seeds) or any(not isinstance(s, (int, np.integer)) for s in requested_seeds):
        raise ValueError("seeds must be unique integer seeds.")
    availability, seed_rows, mean_rows, ensemble_rows = [], [], [], []
    comparison_identity = None
    for key in keys:
        # A changed requested seed set can make a previously complete setting
        # partial. Invalidate its old completion marker before any new summary.
        prior_ensemble_marker = out / "ensembles" / key / "ensemble_complete.json"
        prior_ensemble_marker.unlink(missing_ok=True)
        available = []
        for seed in requested_seeds:
            run = root / "runs" / key / f"seed_{seed}"
            complete = (run / "completed.json").is_file()
            availability.append({"experiment": key, "seed": int(seed), "status": "complete" if complete else "incomplete"})
            if not complete:
                continue
            arrays, metrics, metadata = _read_completed_run(run, names, minority)
            identity_fields = ("y_true", "image_ids", "relative_path", "sha256", "group_id", "class_names")
            if comparison_identity is None:
                comparison_identity = {field: arrays[field] for field in identity_fields}
            elif any(not np.array_equal(comparison_identity[field], arrays[field]) for field in identity_fields):
                raise ValueError(f"Validation identities/order/labels/hashes differ across completed runs: {run}")
            available.append((int(seed), arrays, metrics, metadata))
            seed_rows.append({"experiment": key, "seed": int(seed), **metrics})
        status = "complete" if len(available) == len(requested_seeds) else "partial"
        if not available:
            continue
        metric_keys = [k for k in available[0][2] if k not in ("n_samples", "n_classes")]
        for metric in metric_keys:
            values = np.asarray([entry[2][metric] for entry in available], dtype=np.float64)
            mean_rows.append({"experiment": key, "status": status, "n_seeds": len(available),
                              "expected_seeds": len(requested_seeds), "metric": metric,
                              "mean": float(values.mean()),
                              "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None})
        if status != "complete":
            continue
        ensemble = np.stack([entry[1]["probs"].astype(np.float64) for entry in available]).mean(axis=0)
        first = available[0][1]
        records = pd.DataFrame({"y_true": first["y_true"], "relative_path": first["relative_path"],
                                "sha256": first["sha256"], "group_id": first["group_id"]})
        ensemble_out = out / "ensembles" / key
        files = export_predictions(ensemble_out, records, ensemble, names, minority, {
            "aggregation": "arithmetic mean of aligned seed probability matrices",
            "experiment": key, "seeds": [entry[0] for entry in available],
            "source_run_metadata": [entry[3] for entry in available],
            "interpretation": "Ensemble point estimate, not a seed mean or standard deviation.",
        })
        with (ensemble_out / "metrics.json").open(encoding="utf-8") as handle:
            ensemble_metrics = json.load(handle)["metrics"]
        ensemble_rows.append({"experiment": key, "n_seeds": len(available), **ensemble_metrics})
        _write_json(ensemble_out / "ensemble_complete.json", {"status": "complete", "files": files})
    seed_columns = ["experiment", "seed", *[k for k in evaluate(np.arange(len(names)), np.eye(len(names)), names, minority)["metrics"]]]
    _write_csv(out / "availability.csv", pd.DataFrame(availability))
    _write_csv(out / "seed_metrics.csv", pd.DataFrame(seed_rows, columns=seed_columns))
    _write_csv(out / "mean_sd.csv", pd.DataFrame(mean_rows, columns=["experiment", "status", "n_seeds", "expected_seeds", "metric", "mean", "sample_sd"]))
    _write_csv(out / "ensemble_metrics.csv", pd.DataFrame(ensemble_rows, columns=["experiment", "n_seeds", *seed_columns[2:]]))
    partial_keys = {item["experiment"] for item in availability if item["status"] != "complete"}
    _write_csv(out / "partial_seed_metrics.csv", pd.DataFrame([r for r in seed_rows if r["experiment"] in partial_keys], columns=seed_columns))
    summary = {"schema_version": 1, "requested_experiments": keys,
               "requested_seeds": [int(s) for s in requested_seeds],
               "complete_settings": [r["experiment"] for r in ensemble_rows],
               "partial_settings": sorted(partial_keys), "availability": availability,
               "n_completed_runs": len(seed_rows), "metric_definitions": METRIC_DEFINITIONS}
    _write_json(out / "summary.json", summary)
    return summary
