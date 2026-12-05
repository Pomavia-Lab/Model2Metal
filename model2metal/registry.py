"""Model2Metal model & hardware profile registry loader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from .schema import VALID_CATEGORIES, validate_meta, validate_profile


def find_repo_root(start: Optional[Path] = None) -> Path:
    here = (start or Path(__file__).resolve()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "models").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "models").is_dir():
        return cwd
    raise FileNotFoundError("Could not locate Model2Metal repository root containing models/")


@dataclass
class ModelRecord:
    slug: str
    category: str
    path: Path
    meta: dict[str, Any]
    profiles: list[dict[str, Any]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(self.meta["name"])

    @property
    def min_ram_gb(self) -> int:
        return int(self.meta["min_ram_gb"])

    def recommended_profiles(self, ram_gb: Optional[int] = None) -> list[dict[str, Any]]:
        cands = self.profiles
        if ram_gb is not None:
            cands = [p for p in cands if int(p.get("min_ram_gb", p["ram_gb"])) <= ram_gb]
        recs = [p for p in cands if p.get("recommended")]
        return recs or cands


def load_registry(root: Optional[Path] = None) -> list[ModelRecord]:
    repo = find_repo_root(root)
    models_dir = repo / "models"
    records: list[ModelRecord] = []
    for cat in ("llm", "vlm", "image", "video"):
        cdir = models_dir / cat
        if not cdir.is_dir():
            continue
        for mdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            meta_file = mdir / "meta.yaml"
            if not meta_file.is_file():
                continue
            meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
            profiles: list[dict[str, Any]] = []
            pdir = mdir / "profiles"
            if pdir.is_dir():
                for pf in sorted(pdir.glob("*.yaml")):
                    p = yaml.safe_load(pf.read_text(encoding="utf-8"))
                    p["_file"] = str(pf.relative_to(repo))
                    profiles.append(p)
            records.append(ModelRecord(slug=mdir.name, category=cat, path=mdir, meta=meta, profiles=profiles))
    return records


def validate_repository(root: Optional[Path] = None) -> tuple[list[ModelRecord], list[str]]:
    repo = find_repo_root(root)
    models_dir = repo / "models"
    errors: list[str] = []
    records: list[ModelRecord] = []
    seen_slugs: set[str] = set()

    for cat_dir in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        if cat_dir.name not in VALID_CATEGORIES:
            errors.append(f"{cat_dir}: unexpected category folder '{cat_dir.name}'")
            continue
        for mdir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
            meta_file = mdir / "meta.yaml"
            readme_file = mdir / "README.md"
            if not meta_file.is_file():
                errors.append(f"{mdir}: missing meta.yaml")
                continue
            if not readme_file.is_file():
                errors.append(f"{mdir}: missing README.md")
            meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
            errors.extend(validate_meta(meta, meta_file))
            slug = str(meta.get("slug", mdir.name))
            if slug in seen_slugs:
                errors.append(f"{meta_file}: duplicate model slug '{slug}'")
            seen_slugs.add(slug)

            pdir = mdir / "profiles"
            pfiles = sorted(pdir.glob("*.yaml")) if pdir.is_dir() else []
            if not pfiles:
                errors.append(f"{mdir}: must contain at least one profile under profiles/*.yaml")
            profiles: list[dict[str, Any]] = []
            for pf in pfiles:
                prof = yaml.safe_load(pf.read_text(encoding="utf-8"))
                errors.extend(validate_profile(prof, cat_dir.name, pf))
                prof["_file"] = str(pf.relative_to(repo))
                profiles.append(prof)
            records.append(ModelRecord(slug=slug, category=cat_dir.name, path=mdir, meta=meta, profiles=profiles))

    return records, errors
