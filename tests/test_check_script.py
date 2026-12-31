"""Unit tests for dual-track scripts/check.py, CSafeLoader parity, and zero-write validate_repo."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import yaml

from model2metal.registry import load_yaml_safe

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_yaml_safe_matches_pyyaml_safe_load() -> None:
    sample = (
        "slug: qwen4-35b-a3b\n"
        "ram_gb: 24\n"
        "metrics:\n"
        "  tg_tok_s: 119.5\n"
        "  flags: [a, true, null]\n"
    )
    assert load_yaml_safe(sample) == yaml.safe_load(sample)


def test_select_fast_targets_maps_modules_and_tests() -> None:
    check_mod = _load_script("scripts/check.py", "m2m_check_script")

    assert check_mod.select_fast_targets(["model2metal/registry.py"], REPO_ROOT) == [
        "tests/test_schema_and_registry.py",
        "tests/test_v2_registry_and_consumers.py",
    ]
    assert check_mod.select_fast_targets(["tests/test_v2_charts.py"], REPO_ROOT) == [
        "tests/test_v2_charts.py",
    ]
    assert check_mod.select_fast_targets(["scripts/check.py"], REPO_ROOT) == [
        "tests/test_check_script.py",
    ]
    assert check_mod.select_fast_targets(["unmapped.txt"], REPO_ROOT) == [
        "tests/test_schema_and_registry.py",
    ]


def test_validate_repo_syntax_check_writes_no_pyc_files(tmp_path: Path) -> None:
    vr_mod = _load_script("scripts/validate_repo.py", "m2m_validate_repo_script")

    mini_repo = tmp_path / "mini_repo"
    (mini_repo / "models" / "llm" / "demo-model" / "profiles").mkdir(parents=True)
    (mini_repo / "pyproject.toml").write_text('[project]\nname = "model2metal"\n', encoding="utf-8")
    (mini_repo / "models" / "llm" / "demo-model" / "README.md").write_text("# Demo\n", encoding="utf-8")
    (mini_repo / "models" / "llm" / "demo-model" / "meta.yaml").write_text(
        "slug: demo-model\nname: Demo\ncategory: llm\nfamily: Demo\nparams: 1B\n"
        "source_repo: org/demo\nlicense: MIT\nmin_ram_gb: 16\nsummary: Demo.\n",
        encoding="utf-8",
    )
    (mini_repo / "helper_script.py").write_text("x = 1 + 2\n", encoding="utf-8")

    _, _errs = vr_mod.validate_repo_tree(mini_repo)
    assert list(mini_repo.rglob("*.pyc")) == []
    assert list(mini_repo.rglob("__pycache__")) == []

    # Invalid syntax is still caught cleanly in-memory without writing .pyc
    (mini_repo / "broken_script.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
    _, errs_after = vr_mod.validate_repo_tree(mini_repo)
    assert any("broken_script.py: syntax error:" in e for e in errs_after)
    assert list(mini_repo.rglob("*.pyc")) == []
