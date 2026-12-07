"""Decide study eligibility for one immutable, reviewed prepared dataset.

Call only with the fresh result of ``prepare_records(strict_counts=True)``.
That upstream step reads, hashes and fully decodes the files and compares the
original audit reference. This pure policy function does not read files, write
files, alter that audit, or establish pixel/perceptual uniqueness.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json


RECONCILIATION_SHA256 = "ce7067394a57a9c6cf632eaf3702b4ac3997ff9a585fd675f44265ea042461af"
_RECONCILIATION_CONTENT_SHA256 = "f49520ee65f8647b905be96e1713c71e802860f19a26b6431f7f74adc11540df"
REVIEWED_PREPARED_FINGERPRINT = "eff46ba60a6063a258dd431efde513fc4977e028267a4e69a80dd6c1bc7d2e75"
AUDITED_REFERENCE_SHA256 = "33c7a114550202b7c5319e0e665fb3cce6fcc77485f4a49716fca7eb28e3c2f5"
_IDENTITY_FIELDS = (
    "relative_path", "split", "class_id", "class_name", "group_id",
    "sha256", "width", "height",
)


def _json_sha256(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _review_document(document):
    try:
        review = json.loads(document) if isinstance(document, (str, bytes)) else document
        digest = _json_sha256(review)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("Reconciliation document is not valid JSON.") from exc
    if digest != _RECONCILIATION_CONTENT_SHA256:
        raise ValueError("Reconciliation document does not match the pinned review content.")
    return review


def _current_fingerprint(data):
    # Keep record order and class order, exactly as data_records.prepare_records
    # does. Machine paths and group_origin intentionally do not define identity.
    return _json_sha256({
        "format": "portable_content_partition_manifest_v1",
        "class_names": data["class_names"],
        "records": [{key: record[key] for key in _IDENTITY_FIELDS}
                    for record in data["records"]],
    })


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def assess_dataset_for_study(data, reconciliation_document) -> dict:
    """Accept the exact audited release or this exact historical prepared data.

    ``reconciliation_document`` may be parsed JSON, JSON text, or JSON bytes.
    Its canonical content must equal the pinned review; ``reconciliation_sha256``
    identifies the original bundled report bytes, regardless of input formatting.
    Unexpected current data returns a denied decision with a reason. A corrupt
    or substituted review document raises ValueError. Inputs are never mutated.
    """
    review = _review_document(reconciliation_document)
    result = {
        "ready_for_training": False,
        "study_dataset_id": None,
        "basis": "rejected",
        "prepared_dataset_identity_verified": False,
        "original_audited_release_identity_verified": False,
        "pixel_equivalence_to_original_verified": False,
        "reviewed_fingerprint": REVIEWED_PREPARED_FINGERPRINT,
        "current_fingerprint": None,
        "reconciliation_sha256": RECONCILIATION_SHA256,
        "scope_note": review["reporting_boundary"],
    }
    try:
        fingerprint = _current_fingerprint(data)
        result["current_fingerprint"] = fingerprint
        _require(data["fingerprint"] == fingerprint,
                 "Supplied fingerprint does not match the recomputed current records.")
        records, audit = data["records"], data["audit"]
        original = audit["audited_release"]
        _require(data["class_names"] == review["class_names"], "Class order changed.")
        _require(audit["strict_published_counts_checked"] is True,
                 "Fresh strict published-count validation is required.")
        _require(audit["reserved_partition_present"] is True,
                 "The whole release, including the reserved partition, is required.")
        _require(len(records) == review["current_records"], "Record count changed.")
        partitions = dict(Counter(record["split"] for record in records))
        _require(partitions == review["partition_counts"] == audit["partition_counts"],
                 "Partition counts changed or disagree with the current audit.")
        paths = [record["relative_path"] for record in records]
        _require(paths == sorted(set(paths)), "Portable record paths must be unique and sorted.")
        groups, hashes, labels = defaultdict(set), defaultdict(set), defaultdict(set)
        for record in records:
            class_id = record["class_id"]
            _require(type(class_id) is int and 0 <= class_id < len(data["class_names"])
                     and data["class_names"][class_id] == record["class_name"],
                     "A class ID disagrees with the class order.")
            _require(record["relative_path"].startswith(
                record["split"] + "/" + record["class_name"] + "/"),
                "A portable path disagrees with its partition or class.")
            _require(all(type(record[key]) is int and record[key] > 0
                         for key in ("width", "height")), "Invalid decoded dimensions.")
            groups[record["group_id"]].add(record["split"])
            hashes[record["sha256"]].add(record["split"])
            labels[record["sha256"]].add(record["class_name"])
        _require(all(len(values) == 1 for values in (*groups.values(), *hashes.values(),
                                                      *labels.values()))
                 and audit["exact_hash_cross_partition_leaks"] == 0
                 and audit["group_cross_partition_leaks"] == 0,
                 "Current records have hash/group leakage or conflicting labels.")
        _require(original["manifest_sha256"] == AUDITED_REFERENCE_SHA256,
                 "The current audit used an unreviewed original-release reference.")
        _require(original["audited_records"] == review["audited_original"]["records"]
                 and original["current_records"] == len(records),
                 "Original-audit record counts disagree with this release.")
        _require(original["label_disagreement_records"] == 0 and original["label_column"],
                 "Labels were not verified against the original reference.")

        if original["file_and_label_identity_verified"] is True:
            _require(original["file_multisets_match"] is True
                     and original["missing_file_hashes"] == {}
                     and original["extra_file_hashes"] == {}
                     and original["audited_records_missing_from_current"] == 0
                     and original["current_records_absent_from_audited"] == 0
                     and original["shared_records_multiset"] == len(records),
                     "Original-release identity claim conflicts with its audit evidence.")
            result.update(
                ready_for_training=True,
                study_dataset_id="original_audited_lettuce_14727",
                basis="original_audited_release_exact_match",
                original_audited_release_identity_verified=True,
                pixel_equivalence_to_original_verified=True,
                scope_note="Current file bytes and labels match the pinned original audit "
                           "reference. Biological grouping, original split-generation "
                           "history and independent perceptual uniqueness are not inferred.",
            )
            return result

        _require(fingerprint == REVIEWED_PREPARED_FINGERPRINT,
                 "Current records do not reproduce the exact reviewed prepared fingerprint.")
        reviewed_original = review["audited_original"]
        missing = dict(Counter(reviewed_original["missing_file_hashes"]))
        extra = dict(Counter(reviewed_original["extra_file_hashes"]))
        _require(original["file_and_label_identity_verified"] is False
                 and original["file_multisets_match"] is False,
                 "The reviewed prepared release must retain its original-release mismatch.")
        _require(original["missing_file_hashes"] == missing
                 and original["extra_file_hashes"] == extra
                 and original["audited_records_missing_from_current"] == sum(missing.values())
                 and original["current_records_absent_from_audited"] == sum(extra.values())
                 and original["shared_records_multiset"] == reviewed_original["shared_file_hashes"],
                 "Original-release hash differences are not the exact reviewed multiset.")
        changed = [record for record in records if record["sha256"] in extra]
        _require(dict(Counter(record["sha256"] for record in changed)) == extra
                 and dict(Counter(record["class_name"] for record in changed)) == {"Healthy": 77}
                 and {split: sum(record["split"] == split for record in changed)
                      for split in ("train", "val", "test")} == {"train": 68, "val": 9, "test": 0},
                 "Changed current records do not match the reviewed Healthy/partition evidence.")
        result.update(
            ready_for_training=True,
            study_dataset_id=review["study_dataset_id"],
            basis="reviewed_historical_prepared_release",
            prepared_dataset_identity_verified=True,
        )
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        result["reason"] = str(exc)
    return result
