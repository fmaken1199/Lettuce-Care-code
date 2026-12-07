"""Validate existing image partitions and freeze a portable, content-hashed manifest.

This module never splits, moves, fixes, or silently drops images. It depends only
on Python's standard library and Pillow. It does not inspect model predictions.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any

from PIL import Image

CLASS_NAMES = [
    "Anthracnose", "Bacterial", "Bottom_Rot", "Downy_Mildew", "Healthy",
    "Lettuce_Mosaic_Virus", "Powdery_Mildew", "Septoria_Blight", "Viral",
    "Wilt_and_Leaf_Blight",
]
EXPECTED_COUNTS = {
    "Anthracnose": (176, 38, 38), "Bacterial": (1381, 296, 296),
    "Bottom_Rot": (80, 17, 17), "Downy_Mildew": (1887, 404, 404),
    "Healthy": (1701, 365, 364), "Lettuce_Mosaic_Virus": (563, 121, 121),
    "Powdery_Mildew": (2293, 492, 491), "Septoria_Blight": (1276, 274, 273),
    "Viral": (402, 86, 86), "Wilt_and_Leaf_Blight": (549, 118, 118),
}
SPLIT_ALIASES = {"train": "train", "val": "val", "validation": "val",
                 "valid": "val", "test": "test", "reserved": "test"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RAW_HASH_COLUMNS = ("sha256", "file_sha256", "file_hash", "image_hash")
PORTABLE_FIELDS = ["relative_path", "split", "class_id", "class_name", "group_id",
                   "group_origin", "sha256", "width", "height"]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        # Persist the directory entry as well as the file on POSIX filesystems.
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"Missing or repeated CSV column names: {path}")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {reader.line_num}: {path}")
            rows.append({key: value.strip() for key, value in row.items()})
    if not rows:
        raise ValueError(f"Empty CSV manifest: {path}")
    return fields, rows


def _normalise_hash(value: str, context: str) -> str:
    result = value.strip().lower()
    if result.startswith("sha256:"):
        result = result[7:]
    if not re.fullmatch(r"[0-9a-f]{64}", result):
        raise ValueError(f"Expected a 64-character file-byte SHA-256 in {context}")
    return result


def _discover(data_root: Path, strict_counts: bool) -> tuple[list[dict], list[str], dict]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"Existing prepared dataset folder not found: {data_root}")
    split_dirs = {}
    for child in sorted(data_root.iterdir()):
        if child.is_dir() and child.name.lower() in SPLIT_ALIASES:
            split = SPLIT_ALIASES[child.name.lower()]
            if split in split_dirs:
                raise ValueError(f"Ambiguous {split} folders: {split_dirs[split]} and {child}")
            split_dirs[split] = child
    if not {"train", "val"}.issubset(split_dirs):
        raise ValueError("Existing train and val (or validation) folders are required; no new split is created.")
    class_dirs = {
        split: sorted(path.name for path in folder.iterdir()
                      if path.is_dir() and not path.name.startswith("."))
        for split, folder in split_dirs.items()
    }
    classes = list(CLASS_NAMES) if strict_counts else class_dirs["train"]
    if len(classes) < 2:
        raise ValueError("At least two class folders are required.")
    for split, names in class_dirs.items():
        if names != classes:
            raise ValueError(f"Class folders differ in {split}: expected {classes}, found {names}")
    records = []
    ignored_files = []
    for split in ("train", "val", "test"):
        if split not in split_dirs:
            continue
        for class_id, class_name in enumerate(classes):
            class_root = split_dirs[split] / class_name
            found = 0
            for path in sorted(class_root.rglob("*")):
                if not path.is_file():
                    if path.is_symlink() and not path.exists():
                        raise FileNotFoundError(f"Broken image symlink: {path}")
                    continue
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    ignored_files.append(str(path.relative_to(data_root)))
                    continue
                before = path.stat()
                digest = sha256_file(path)
                try:
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        image.load()
                        width, height = image.size
                        if width <= 0 or height <= 0:
                            raise ValueError("Image has nonpositive dimensions")
                except Exception as exc:
                    raise ValueError(f"Image cannot be fully decoded: {path}: {exc}") from exc
                after = path.stat()
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                        after.st_size, after.st_mtime_ns, after.st_ino):
                    raise ValueError(f"Image changed while being verified: {path}")
                portable = PurePosixPath(split, class_name,
                                         path.relative_to(class_root).as_posix()).as_posix()
                records.append({
                    "relative_path": portable, "split": split, "class_id": class_id,
                    "class_name": class_name, "group_id": "sha256:" + digest,
                    "group_origin": "technical_file_hash_not_biological_group",
                    "sha256": digest, "width": width, "height": height,
                    "path": str(path.resolve()), "prepared_path": str(path.resolve()),
                })
                found += 1
            if found == 0:
                raise ValueError(f"Empty image class folder: {class_root}")
            if strict_counts:
                expected = EXPECTED_COUNTS[class_name][("train", "val", "test").index(split)]
                if found != expected:
                    raise ValueError(f"Image-count mismatch for {split}/{class_name}: {found}, expected {expected}")
    records.sort(key=lambda row: row["relative_path"])
    audit = {"partition_folders": {key: str(value) for key, value in split_dirs.items()},
             "non_image_files_not_in_manifest": ignored_files,
             "reserved_partition_present": "test" in split_dirs,
             "reserved_partition_use": "identity auditing only; excluded from training and evaluation",
             "strict_published_counts_checked": bool(strict_counts)}
    return records, classes, audit


def _apply_source_manifest(records: list[dict], manifest_path: Path) -> dict:
    fields, rows = _read_csv(manifest_path)
    required = {"split", "class_name", "group_id"}
    if not required.issubset(fields):
        raise ValueError(f"Source manifest lacks columns: {sorted(required - set(fields))}")
    path_columns = [column for column in ("relative_path", "prepared_path", "path") if column in fields]
    if not path_columns:
        raise ValueError("Source manifest requires relative_path, prepared_path, or path.")
    by_relative = {row["relative_path"]: row for row in records}
    known_classes = {row["class_name"] for row in records}
    by_basename = defaultdict(list)
    for record in records:
        by_basename[(record["split"], record["class_name"],
                     PurePosixPath(record["relative_path"]).name)].append(record["relative_path"])
    used = set()
    verified_hashes = 0
    for number, source in enumerate(rows, 2):
        split = SPLIT_ALIASES.get(source["split"].lower())
        if split is None:
            raise ValueError(f"Unknown source split on row {number}: {source['split']}")
        class_name = source["class_name"]
        if not source["group_id"]:
            raise ValueError(f"Missing source group_id on row {number}")
        selected = []
        for column in path_columns:
            raw_path = source[column].replace("\\", "/")
            if not raw_path:
                continue
            parts = PurePosixPath(raw_path).parts
            exact = set()
            for index in range(len(parts) - 2):
                embedded_split = SPLIT_ALIASES.get(parts[index].lower())
                if embedded_split and parts[index + 1] in known_classes:
                    if (embedded_split, parts[index + 1]) != (split, class_name):
                        raise ValueError(f"Source path contradicts split/class assignment on row {number}: {raw_path}")
                if SPLIT_ALIASES.get(parts[index].lower()) == split and parts[index + 1] == class_name:
                    candidate = PurePosixPath(split, class_name, *parts[index + 2:]).as_posix()
                    if candidate in by_relative:
                        exact.add(candidate)
            candidates = exact or set(by_basename.get((split, class_name, parts[-1]), []))
            if len(candidates) != 1:
                raise ValueError(f"Missing or ambiguous source image on row {number}, {column}: {raw_path}")
            selected.append(next(iter(candidates)))
        if not selected or len(set(selected)) != 1:
            raise ValueError(f"Source path columns disagree or are blank on row {number}")
        relative = selected[0]
        if relative in used:
            raise ValueError(f"Duplicate source manifest assignment: {relative}")
        used.add(relative)
        record = by_relative[relative]
        declared = [source[column] for column in RAW_HASH_COLUMNS if column in source and source[column]]
        for value in declared:
            if _normalise_hash(value, f"source row {number}") != record["sha256"]:
                raise ValueError(f"Source manifest hash mismatch: {relative}")
        verified_hashes += bool(declared)
        record["group_id"] = source["group_id"]
        record["group_origin"] = "supplied_manifest_group_unverified_biological_meaning"
    if used != set(by_relative):
        missing = sorted(set(by_relative) - used)
        raise ValueError(f"Source manifest does not cover every current image ({len(missing)} missing): {missing[:3]}")
    return {"path": str(manifest_path.resolve()), "sha256": sha256_file(manifest_path),
            "rows": len(rows), "rows_with_verified_file_hash": verified_hashes,
            "rows_without_declared_file_hash": len(rows) - verified_hashes,
            "assignments_match_current_folders": True,
            "group_meaning": "Inherited; group IDs alone do not establish biological grouping."}


def _check_leakage(records: list[dict]) -> None:
    labels_by_hash = defaultdict(set)
    for record in records:
        labels_by_hash[record["sha256"]].add(record["class_name"])
    if any(len(labels) > 1 for labels in labels_by_hash.values()):
        raise ValueError("Identical image file bytes have conflicting class labels.")
    for field in ("sha256", "group_id"):
        partitions = defaultdict(set)
        for record in records:
            partitions[record[field]].add(record["split"])
        leaking = {key: sorted(value) for key, value in partitions.items() if len(value) > 1}
        if leaking:
            example = next(iter(leaking.items()))
            raise ValueError(f"Cross-partition {field} leakage ({len(leaking)} identifiers); example {example}")


def _compare_audited_manifest(records: list[dict], manifest_path: Path) -> dict:
    fields, rows = _read_csv(manifest_path)
    hash_column = next((field for field in RAW_HASH_COLUMNS if field in fields), None)
    if hash_column is None:
        raise ValueError("Audited manifest needs a file-byte hash column (sha256/file_sha256/file_hash/image_hash); pixel or perceptual hashes are not substitutes.")
    audited = Counter(_normalise_hash(row[hash_column], f"audited row {index}")
                      for index, row in enumerate(rows, 2))
    current = Counter(record["sha256"] for record in records)
    missing = audited - current
    extra = current - audited
    label_column = next((name for name in ("class_name", "canonical_class", "canonical_label", "label") if name in fields), None)
    label_disagreements = None
    if label_column:
        by_hash = defaultdict(set)
        for row in rows:
            by_hash[_normalise_hash(row[hash_column], "audited hash")].add(row[label_column])
        label_disagreements = sum(record["sha256"] in by_hash and
                                  record["class_name"] not in by_hash[record["sha256"]]
                                  for record in records)
    return {
        "path": str(manifest_path.resolve()), "manifest_sha256": sha256_file(manifest_path),
        "raw_hash_column": hash_column, "label_column": label_column,
        "audited_records": sum(audited.values()), "current_records": len(records),
        "shared_records_multiset": sum((audited & current).values()),
        "audited_records_missing_from_current": sum(missing.values()),
        "current_records_absent_from_audited": sum(extra.values()),
        "label_disagreement_records": label_disagreements,
        "file_multisets_match": current == audited,
        "file_and_label_identity_verified": current == audited and label_disagreements == 0,
        "missing_file_hashes": dict(sorted(missing.items())),
        "extra_file_hashes": dict(sorted(extra.items())),
        "scope_note": "Byte identity only; no biological grouping or split-generation history is inferred. An absent reserved folder makes a whole-release comparison incomplete.",
    }


def prepare_records(data_root, output_dir, source_manifest=None, audited_manifest=None,
                    strict_counts=True) -> dict:
    """Check existing partitions and create/recheck the frozen content manifest.

    ``strict_counts=False`` is for smoke tests and separate declared datasets;
    it infers class names from train and still requires all classes in val/test.
    ``source_manifest`` is optional but, when supplied, every row and every
    current file must map exactly. A bad provided manifest is never ignored.
    """
    data_root = Path(data_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    records, classes, audit = _discover(data_root, bool(strict_counts))
    source_audit = None
    if source_manifest is not None:
        source_audit = _apply_source_manifest(records, Path(source_manifest).expanduser())
    _check_leakage(records)
    identity_fields = [name for name in PORTABLE_FIELDS if name != "group_origin"]
    fingerprint = hashlib.sha256(_json_bytes({
        "format": "portable_content_partition_manifest_v1", "class_names": classes,
        "records": [{key: record[key] for key in identity_fields} for record in records],
    })).hexdigest()
    frozen_path = output_dir / "study_data.json"
    if frozen_path.exists():
        try:
            previous = json.loads(frozen_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Existing frozen data record is unreadable: {frozen_path}") from exc
        if previous.get("fingerprint") != fingerprint:
            raise ValueError("Dataset, partition, label, image bytes or group assignment changed since this output folder was frozen. Restore the original data or use a new study output folder; existing records were not overwritten.")
    audit["source_manifest"] = source_audit
    audit["source_manifest_provenance"] = (
        "provided assignments checked against current files" if source_audit else
        "new inventory of existing folders; original split-generation history is not established")
    audit["audited_release"] = (
        _compare_audited_manifest(records, Path(audited_manifest).expanduser())
        if audited_manifest is not None else
        {"file_and_label_identity_verified": False,
         "status": "not compared; no audited manifest supplied"})
    counts = Counter((record["split"], record["class_name"]) for record in records)
    train_counts = [counts[("train", name)] for name in classes]
    minority_ids = sorted(range(len(classes)), key=lambda index: (train_counts[index], classes[index]))[
        :max(1, math.ceil(len(classes) * 0.30))]
    audit["partition_counts"] = dict(Counter(record["split"] for record in records))
    audit["class_counts"] = {name: {split: counts[(split, name)] for split in ("train", "val", "test")}
                             for name in classes}
    audit["exact_hash_cross_partition_leaks"] = 0
    audit["group_cross_partition_leaks"] = 0
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=PORTABLE_FIELDS, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    manifest_bytes = buffer.getvalue().encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    audit["current_manifest_sha256"] = manifest_sha256
    result = {"records": records, "class_names": classes, "train_counts": train_counts,
              "minority_ids": minority_ids, "fingerprint": fingerprint, "audit": audit,
              "current_manifest_sha256": manifest_sha256}
    frozen = {key: value for key, value in result.items() if key != "records"}
    frozen.update({"format_version": 1, "data_root": str(data_root),
                   "manifest": "prepared_manifest.csv", "image_count": len(records)})
    # Freeze checks finish before any existing output is replaced. Both files
    # are atomically written; study_data.json is the final commit record.
    _atomic_write(output_dir / "prepared_manifest.csv", manifest_bytes)
    _atomic_write(frozen_path, json.dumps(frozen, indent=2, ensure_ascii=False,
                                         allow_nan=False).encode("utf-8") + b"\n")
    return result
