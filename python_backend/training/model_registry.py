"""
Versioned model registry and safe promotion logic.

Each trained model version is stored in models/versions/<version_id>/ with its
own model artifact, tokenizer, label encoder, training history, and metadata.
The active working model is never overwritten until a new version finishes
training and passes validation checks.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import (
    ACTIVE_MODEL_META_PATH,
    LABEL_ENCODER_PATH,
    MODELS_DIR,
    TOKENIZER_PATH,
    VERSIONS_DIR,
    ensure_directories,
)


def next_version_id() -> str:
    """Return the next monotonic version identifier (v1, v2, v3, ...)."""
    ensure_directories()
    existing = []
    for p in VERSIONS_DIR.iterdir():
        if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit():
            existing.append(int(p.name[1:]))
    nxt = (max(existing) + 1) if existing else 1
    return f"v{nxt}"


def get_version_dir(version_id: str) -> Path:
    return VERSIONS_DIR / version_id


def save_version_metadata(version_id: str, metadata: Dict[str, Any]) -> Path:
    vdir = get_version_dir(version_id)
    vdir.mkdir(parents=True, exist_ok=True)
    meta_path = vdir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return meta_path


def list_versions() -> List[Dict[str, Any]]:
    """Return all saved model versions sorted newest-first."""
    ensure_directories()
    active_meta = get_active_model_metadata()
    active_id = active_meta.get("version_id") if active_meta else None
    versions: List[Dict[str, Any]] = []
    for p in VERSIONS_DIR.iterdir():
        meta_file = p / "metadata.json"
        if p.is_dir() and meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                meta["is_active"] = (meta.get("version_id") == active_id)
                versions.append(meta)
            except Exception:
                continue
    versions.sort(
        key=lambda m: int(m["version_id"][1:]) if str(m.get("version_id", "")).startswith("v") and str(m.get("version_id", ""))[1:].isdigit() else 0,
        reverse=True,
    )
    return versions


def get_active_model_metadata() -> Optional[Dict[str, Any]]:
    if not ACTIVE_MODEL_META_PATH.exists():
        return None
    try:
        with open(ACTIVE_MODEL_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def promote_version(version_id: str) -> Dict[str, Any]:
    """
    Atomically promote a validated model version to active status by copying its
    tokenizer/label encoder to models/ and updating models/active_model.json.
    """
    vdir = get_version_dir(version_id)
    meta_path = vdir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Model version '{version_id}' metadata not found.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Verify model artifact exists
    model_file = vdir / meta["model_filename"]
    tok_file = vdir / "tokenizer.pkl"
    enc_file = vdir / "label_encoder.pkl"
    for req in (model_file, tok_file, enc_file):
        if not req.exists():
            raise FileNotFoundError(f"Missing required artifact for {version_id}: {req.name}")

    # Copy tokenizer & label encoder to top-level models/ for direct compatibility
    shutil.copy2(tok_file, TOKENIZER_PATH)
    shutil.copy2(enc_file, LABEL_ENCODER_PATH)

    meta["promoted_at"] = datetime.now(timezone.utc).isoformat()
    meta["model_path"] = str(model_file.relative_to(MODELS_DIR))
    meta["is_active"] = True

    tmp = ACTIVE_MODEL_META_PATH.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    tmp.replace(ACTIVE_MODEL_META_PATH)
    return meta


def should_promote_version(
    candidate_val_acc: float,
    candidate_val_loss: float,
    force_if_no_active: bool = True,
) -> tuple[bool, str]:
    """
    Validate a newly trained model before overwriting the active model.
    """
    if candidate_val_acc < 0.45:
        return False, (
            f"Candidate validation accuracy ({candidate_val_acc*100:.1f}%) is below "
            "the 45% safety floor; keeping the existing active model."
        )
    active = get_active_model_metadata()
    if active is None:
        return (True, "First validated model version promoted to active.") if force_if_no_active else (False, "No active model.")
    prev_acc = float(active.get("best_val_accuracy", 0.0))
    # Allow promotion if validation accuracy is within 3% of active or better
    if candidate_val_acc >= prev_acc - 0.03:
        return True, (
            f"Validation check passed (candidate val_acc {candidate_val_acc*100:.2f}% "
            f"vs active {prev_acc*100:.2f}%)."
        )
    return False, (
        f"Candidate val_acc ({candidate_val_acc*100:.2f}%) dropped more than 3% below "
        f"active model ({prev_acc*100:.2f}%); saved as archived version without overwriting active model."
    )
