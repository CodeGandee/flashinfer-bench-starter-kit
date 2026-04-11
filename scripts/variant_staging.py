"""Compatibility wrapper for repo-owned mlsys-official variant staging."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent_system_dissect.backends.official.mlsys_official_variants import (  # noqa: F401
    ACTIVE_METADATA_FILENAME,
    ACTIVE_VARIANT_FILENAME,
    COLD_STORAGE_SUFFIX,
    MANIFEST_FILENAME,
    PAYLOAD_DIRNAME,
    VALID_SOURCE_EXTENSIONS,
    VARIANTS_DIRNAME,
    VariantStagingError,
    _content_sha1,
    activate_variant,
    active_metadata_path,
    active_variant_path,
    collect_live_source_files,
    collect_variant_payload,
    create_variant,
    cuda_root_for,
    ensure_inactive_variant_storage_is_safe,
    infer_create_build_config,
    list_variants,
    load_active_metadata,
    load_build_config,
    load_variant_manifest,
    remove_variant,
    sync_build_config,
    variants_root_for,
    write_variant_manifest,
)
