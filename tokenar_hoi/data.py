"""Shared manifest reader with sequence split isolation and relative paths."""
import json
from pathlib import Path, PurePosixPath


def resolve_exported_path(value: str, relative_to: Path) -> Path:
    """Locate assets from the server export inside a relocated data directory."""
    path = Path(value)
    exported = PurePosixPath(value)
    export_root = PurePosixPath("/share/HOI/data")
    if not exported.is_relative_to(export_root) or path.exists():
        return path
    suffix = exported.relative_to(export_root)
    if ".." not in suffix.parts:
        directory = relative_to.absolute()
        for parent in (directory, *directory.parents):
            if parent.name == "data":
                candidate = parent / suffix
                if candidate.exists():
                    return candidate
    return path


def _manifest_path(value: str, parent: Path) -> str:
    path = resolve_exported_path(value, parent)
    return str(path if path.is_absolute() else parent / path)


def read_manifest(path: str | Path) -> list[dict]:
    """Resolve paths and prevent sequence leakage, including overlapping windows."""
    path = Path(path)
    records, assignments = [], {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        for field in ("path", "dataset", "sequence_id", "split", "fps"):
            if field not in entry:
                raise ValueError(f"manifest line {number} missing {field}")
        if entry["split"] not in {"train", "val", "test"}:
            raise ValueError(f"invalid split on manifest line {number}")
        key = (entry["dataset"], entry.get("source_sequence_id", entry["sequence_id"]))
        if key in assignments and assignments[key] != entry["split"]:
            raise ValueError(f"sequence split leakage: {key}")
        assignments[key] = entry["split"]
        for field in ("path", "object_mesh_path", "text_features_path"):
            if entry.get(field):
                entry[field] = _manifest_path(entry[field], path.parent)
        for variant in entry.get("text_variants", []):
            if variant.get("text_features_path"):
                variant["text_features_path"] = _manifest_path(variant["text_features_path"], path.parent)
        records.append(entry)
    return records
