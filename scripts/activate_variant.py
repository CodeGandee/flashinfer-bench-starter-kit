"""Activate one stored CUDA variant into the live starter-kit surface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent_system_dissect.backends.official.mlsys_official_variants import (
    VariantStagingError,
    activate_variant,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize one stored CUDA variant into solution/cuda/."
    )
    parser.add_argument("variant_id", help="Stored variant id under solution/cuda/variants/")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite unmanaged drift in the live contest-facing CUDA surface.",
    )
    args = parser.parse_args()

    try:
        result = activate_variant(PROJECT_ROOT, args.variant_id, force=args.force)
    except VariantStagingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Activated variant: {result.active_variant}")
    for item in result.managed_files:
        print(f"  {item.payload_path} -> {item.live_path}")


if __name__ == "__main__":
    main()
