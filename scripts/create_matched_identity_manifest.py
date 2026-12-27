#!/usr/bin/env python3
"""Create an auditable identity manifest for matched LOOPerSet splits."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_schedule(schedule):
    return json.dumps(
        schedule.get("transformations_list", []),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def inspect_split(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty split: {path}")

    program_names = set()
    program_schedule_digests = {}
    schedule_count = 0
    identity_count = 0
    duplicate_schedule_count = 0

    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record at {path}:{line_number}")
            try:
                program = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc

            name = program.get("program_name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"Missing program_name at {path}:{line_number}")
            if name in program_names:
                raise ValueError(f"Duplicate program identity {name!r} in {path}")
            program_names.add(name)

            schedules = program.get("schedules_list")
            if not isinstance(schedules, list) or len(schedules) < 2:
                raise ValueError(f"Program {name} has fewer than two schedules")

            keys = [_canonical_schedule(schedule) for schedule in schedules]
            unique_keys = set(keys)
            if len(unique_keys) != len(keys):
                duplicate_schedule_count += len(keys) - len(unique_keys)
                raise ValueError(f"Duplicate schedule identity in program {name}")
            identities = sum(key == "[]" for key in keys)
            if identities != 1:
                raise ValueError(
                    f"Program {name} must contain exactly one identity schedule; found {identities}"
                )

            identity_count += identities
            schedule_count += len(keys)
            per_program = hashlib.sha256()
            for key in sorted(keys):
                per_program.update(key.encode("utf-8"))
                per_program.update(b"\n")
            program_schedule_digests[name] = per_program.hexdigest()

    ordered_names = sorted(program_names)
    names_digest = hashlib.sha256("\n".join(ordered_names).encode("utf-8")).hexdigest()
    schedule_digest = hashlib.sha256()
    for name in ordered_names:
        schedule_digest.update(name.encode("utf-8"))
        schedule_digest.update(b"\0")
        schedule_digest.update(program_schedule_digests[name].encode("ascii"))
        schedule_digest.update(b"\n")

    return {
        "path": str(path),
        "file_sha256": _sha256_file(path),
        "program_count": len(program_names),
        "program_names_sha256": names_digest,
        "schedule_count": schedule_count,
        "schedule_identity_sha256": schedule_digest.hexdigest(),
        "identity_schedule_count": identity_count,
        "duplicate_schedule_count": duplicate_schedule_count,
        "program_schedule_digests": {
            name: program_schedule_digests[name] for name in ordered_names
        },
        "program_names": ordered_names,
    }


def build_manifest(train_path, tune_path, test_path, expected=(5000, 500, 500)):
    split_specs = [
        ("train", train_path, expected[0]),
        ("tune", tune_path, expected[1]),
        ("test", test_path, expected[2]),
    ]
    splits = {}
    for label, path, expected_count in split_specs:
        info = inspect_split(path)
        if info["program_count"] != expected_count:
            raise ValueError(
                f"{label} expected {expected_count} programs, found {info['program_count']}"
            )
        splits[label] = info

    names = {label: set(info["program_names"]) for label, info in splits.items()}
    overlaps = {
        "train_tune": sorted(names["train"] & names["tune"]),
        "train_test": sorted(names["train"] & names["test"]),
        "tune_test": sorted(names["tune"] & names["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"Program identities overlap across splits: {overlaps}")

    return {
        "schema_version": 1,
        "dataset_revision": "d97fc54",
        "dataset_sampling_seed": 42,
        "validation_split_seed": 314159,
        "expected_program_counts": {
            "train": expected[0], "tune": expected[1], "test": expected[2]
        },
        "overlap_counts": {key: len(value) for key, value in overlaps.items()},
        "splits": splits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--tune", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-train", type=int, default=5000)
    parser.add_argument("--expected-tune", type=int, default=500)
    parser.add_argument("--expected-test", type=int, default=500)
    args = parser.parse_args()
    expected = (args.expected_train, args.expected_tune, args.expected_test)
    if any(value < 1 for value in expected):
        parser.error("Expected program counts must be positive")
    manifest = build_manifest(args.train, args.tune, args.test, expected=expected)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "overlap_counts": manifest["overlap_counts"],
        "splits": {
            key: {
                "program_count": value["program_count"],
                "schedule_count": value["schedule_count"],
                "identity_schedule_count": value["identity_schedule_count"],
                "file_sha256": value["file_sha256"],
                "program_names_sha256": value["program_names_sha256"],
                "schedule_identity_sha256": value["schedule_identity_sha256"],
            }
            for key, value in manifest["splits"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
