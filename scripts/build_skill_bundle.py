"""Build the Accelerator skill bundle: dist/cost-architect-simulate.zip.

Copies the engine, archetypes, and model profiles next to run_estimate.py so the
skill runs with no repo checkout. Re-run after any archetype or engine change
and re-upload; the nightly archetype refresh is otherwise only visible to the
persona through the Archetype Library Data Product (inline `archetype_yaml`).

Usage:  python scripts/build_skill_bundle.py [--out dist/cost-architect-simulate.zip]
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO / "accelerator" / "skill_simulate"
PREFIX = "cost-architect-simulate"


def bundle_files() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = [(SKILL_DIR / "run_estimate.py", "run_estimate.py")]
    skill_md = SKILL_DIR / "SKILL.md"
    if skill_md.exists():
        files.append((skill_md, "SKILL.md"))
    for folder, pattern in (("engine", "*.py"), ("archetypes", "*.yaml"), ("model_profiles", "*.yaml")):
        for path in sorted((REPO / folder).glob(pattern)):
            files.append((path, f"{folder}/{path.name}"))
    return files


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO / "dist" / f"{PREFIX}.zip")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    files = bundle_files()
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, rel in files:
            z.write(src, f"{PREFIX}/{rel}")
    print(f"wrote {args.out} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
