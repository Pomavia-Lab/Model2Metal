"""Unit tests for v2 governance scripts, 4D challenge tracks, supply-chain locks & leaderboard rendering."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_leaderboard  # type: ignore  # noqa: E402
import sota_radar  # type: ignore  # noqa: E402
import validate_repo  # type: ignore  # noqa: E402
import verify_challenge_pr  # type: ignore  # noqa: E402


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _init_mini_repo(tmp_path: Path) -> Path:
    """Create a minimal valid Model2Metal repo root in tmp_path for isolated governance tests."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "model2metal"\nversion = "0.3.0"\n', encoding="utf-8")
    readme_tpl = "\n\n".join(
        f"<!-- M2M:{k}:START -->\nplaceholder\n<!-- M2M:{k}:END -->"
        for k in build_leaderboard.README_SECTION_KEYS
    ) + "\n"
    (tmp_path / "README.md").write_text("# Model2Metal\n\n" + readme_tpl, encoding="utf-8")
    (tmp_path / "README.zh-CN.md").write_text("# Model2Metal 中文\n\n" + readme_tpl, encoding="utf-8")

    _write_yaml(
        tmp_path / "models" / "llm" / "qwen4-35b-a3b" / "meta.yaml",
        {
            "slug": "qwen4-35b-a3b",
            "name": "Qwen4-35B-A3B",
            "category": "llm",
            "family": "Qwen4",
            "source_repo": "Qwen/Qwen4-35B-A3B",
            "license": "Apache-2.0",
            "min_ram_gb": 16,
            "summary": "35B MoE (3B active) frontier model.",
        },
    )
    _write_yaml(
        tmp_path / "models" / "image" / "flux2-klein-4b" / "meta.yaml",
        {
            "slug": "flux2-klein-4b",
            "name": "FLUX.2-klein-4B",
            "category": "image",
            "family": "FLUX.2",
            "source_repo": "black-forest-labs/FLUX.2-klein-4B",
            "license": "Apache-2.0",
            "min_ram_gb": 16,
            "summary": "4B DiT image generation model.",
        },
    )
    (tmp_path / "models" / "llm" / "qwen4-35b-a3b" / "README.md").write_text("# Qwen4-35B-A3B\n", encoding="utf-8")
    (tmp_path / "models" / "image" / "flux2-klein-4b" / "README.md").write_text("# FLUX.2-klein-4B\n", encoding="utf-8")
    return tmp_path


def _v2_llm_bench_env() -> dict[str, Any]:
    return {
        "timing_source": "client_sse_usage",
        "sampling": "temp=0.0 (greedy)",
        "tasks": ["code_py", "code_rust", "math_reason", "prose_en", "structured_json"],
        "max_tokens": 384,
        "prompt_token_tolerance_pct": 1.2,
        "cold_cache_violations": 0,
        "swapouts_delta": 0,
        "thermal_state": "nominal",
        "background_load": "idle",
    }


def test_4d_same_track_isolation_pr20_case(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    # Existing M6 16GB <2-bit sudo extreme record (120.2 tok/s) + M4 16GB 2-bit non-sudo (58.3 tok/s)
    _write_yaml(
        pdir / "m6-16g-iq1m-sudo.yaml",
        {
            "profile_id": "m6-16g-iq1m-sudo",
            "chip": "Apple M6 (12-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "requires_sudo": True,
            "precision_tier": "sub2bit",
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-IQ1_M",
            "mode": "table-offload",
            "recommended": False,
            "contributor": "@nnzbw",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-11",
            "metrics": {"pp_4k_tok_s": 880.0, "tg_peak_tok_s": 120.2, "peak_wired_gb": 13.1, "speedup_vs_baseline": 3.5},
            "quality_check": {"passed": True, "summary": "3/3 deterministic pass"},
            "recipe": {"launch_cmd": "splash serve --model demo"},
        },
    )
    _write_yaml(
        pdir / "m4-16g-iq2xxs.yaml",
        {
            "profile_id": "m4-16g-iq2xxs",
            "chip": "Apple M4 (10-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "requires_sudo": False,
            "precision_tier": "2bit",
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-IQ2_XXS",
            "mode": "table-offload",
            "recommended": False,
            "contributor": "@nnzbw",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-11",
            "metrics": {"pp_4k_tok_s": 410.0, "tg_peak_tok_s": 58.3, "peak_wired_gb": 11.8, "speedup_vs_baseline": 1.82},
            "quality_check": {"passed": True, "summary": "3/3 deterministic pass"},
            "recipe": {"launch_cmd": "splash serve --model demo"},
        },
    )

    # PR #20 scenario: Apple M1 Pro 16GB 2-bit requires_sudo=False @ 40.5 tok/s
    pr20_path = _write_yaml(
        pdir / "m1-pro-16g-unbound-2bit.yaml",
        {
            "profile_id": "m1-pro-16g-unbound-2bit",
            "chip": "Apple M1 Pro (16-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "requires_sudo": False,
            "precision_tier": "2bit",
            "engine": "llama.cpp b13171",
            "quantization": "GGUF Unbound-2bit",
            "mode": "pure-ram",
            "recommended": False,
            "contributor": "@what-name",
            "verified_by": "Pending Pomavia Lab",
            "verified_date": "2026-12-16",
            "metrics": {"pp_4k_tok_s": 465.0, "tg_peak_tok_s": 40.5, "peak_wired_gb": 12.4},
            "quality_check": {"passed": True, "summary": "3/3 deterministic pass"},
            "recipe": {"launch_cmd": "llama-server -m qwen4-unbound.gguf -c 131072"},
        },
    )

    res = verify_challenge_pr.evaluate_candidate(repo, pr20_path)
    assert res["schema_ok"] is True, res["errors"]
    assert res["track"] == {
        "chip_family": "m1-pro",
        "ram_gb": 16,
        "precision_tier": "2bit",
        "requires_sudo": False,
    }
    assert res["beats_record"] is True
    assert res["auto_merge_eligible"] is True
    assert "NEW CHIP / PRECISION TRACK UNLOCKED" in res["verdict"]
    assert verify_challenge_pr.main(["--repo", str(repo), "--profile", str(pr20_path), "--strict-record"]) == 0

    # Same chip & RAM (M6 16GB) but non-sudo or 4-bit also gets its own isolated 4D track
    m6_nonsudo = _write_yaml(
        pdir / "m6-16g-iq1m-zero-sudo.yaml",
        {
            "profile_id": "m6-16g-iq1m-zero-sudo",
            "chip": "Apple M6",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "requires_sudo": False,
            "precision_tier": "sub2bit",
            "engine": "Splash v1.8.0",
            "quantization": "GGUF UD-IQ1_M",
            "mode": "table-offload",
            "contributor": "@alice",
            "verified_by": "Pending Pomavia Lab",
            "verified_date": "2026-12-16",
            "metrics": {"pp_4k_tok_s": 820.0, "tg_peak_tok_s": 95.0, "peak_wired_gb": 11.7},
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "splash serve --model demo"},
        },
    )
    res_nonsudo = verify_challenge_pr.evaluate_candidate(repo, m6_nonsudo)
    assert res_nonsudo["beats_record"] is True
    assert "NEW CHIP / PRECISION TRACK UNLOCKED" in res_nonsudo["verdict"]

    # Same exact 4D track (M4 16GB, 2bit, requires_sudo=False) with slower speed fails strict-record
    m4_slower = _write_yaml(
        pdir / "m4-16g-slower-2bit.yaml",
        {
            "profile_id": "m4-16g-slower-2bit",
            "chip": "Apple M4",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "requires_sudo": False,
            "precision_tier": "2bit",
            "engine": "llama.cpp",
            "quantization": "GGUF Q2_K",
            "mode": "pure-ram",
            "contributor": "@bob",
            "verified_by": "Pending Pomavia Lab",
            "verified_date": "2026-12-16",
            "metrics": {"pp_4k_tok_s": 300.0, "tg_peak_tok_s": 42.0, "peak_wired_gb": 12.1},
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "llama-server -m q2.gguf"},
        },
    )
    res_slow = verify_challenge_pr.evaluate_candidate(repo, m4_slower)
    assert res_slow["beats_record"] is False
    assert res_slow["spec_upgrade_eligible"] is False
    assert "DOES NOT BEAT CURRENT RECORD" in res_slow["verdict"]
    assert verify_challenge_pr.main(["--repo", str(repo), "--profile", str(m4_slower), "--strict-record"]) == 2


def test_cross_generation_v2_vs_v1_code_py_and_spec_upgrade_eligible(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"

    # Legacy v1.0 incumbent with 2-sample Peak 70.0 tok/s
    _write_yaml(
        pdir / "m1-max-64g-v1-incumbent.yaml",
        {
            "profile_id": "m1-max-64g-v1-incumbent",
            "chip": "Apple M1 Max (32-core GPU)",
            "ram_gb": 64,
            "min_ram_gb": 64,
            "requires_sudo": False,
            "precision_tier": "4bit",
            "engine": "oMLX 0.8.6rc1",
            "quantization": "oQ4h-mtp",
            "mode": "table-offload",
            "contributor": "@nnzbw",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-12",
            "metrics": {"pp_4k_tok_s": 650.0, "tg_peak_tok_s": 70.0, "peak_wired_gb": 30.2},
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "omlx serve"},
        },
    )

    # Case 1: v2.0 5-task avg (66.1) is below v1.0 Peak (70.0), but code_py (74.2) is +6.0% (>=5%) -> WINS!
    v2_code_win = _write_yaml(
        pdir / "m1-max-64g-v2-code-win.yaml",
        {
            "profile_id": "m1-max-64g-v2-code-win",
            "bench_spec_version": "2.0",
            "evidence_tier": "standard",
            "chip": "Apple M1 Max (32-core GPU)",
            "ram_gb": 64,
            "min_ram_gb": 64,
            "requires_sudo": False,
            "precision_tier": "4bit",
            "engine": "oMLX 0.8.6rc2",
            "quantization": "oQ4h-mtp FP16",
            "mode": "table-offload",
            "contributor": "@challenger1",
            "verified_by": "Pending Pomavia Lab",
            "verified_date": "2026-12-16",
            "bench_env": _v2_llm_bench_env(),
            "metrics": {
                "pp_4k_tok_s": 694.0,
                "tg_avg_tok_s": 66.1,
                "tg_peak_tok_s": 74.2,
                "tg_by_task": {
                    "code_py": 74.2,
                    "code_rust": 70.1,
                    "math_reason": 71.8,
                    "structured_json": 65.4,
                    "prose_en": 49.0,
                },
                "peak_wired_gb": 29.8,
            },
            "quality_check": {"passed": True, "summary": "3/3 pass + 5-task zero loop"},
            "recipe": {"launch_cmd": "omlx serve"},
        },
    )
    res_win = verify_challenge_pr.evaluate_candidate(repo, v2_code_win)
    assert res_win["schema_ok"] is True, res_win["errors"]
    assert res_win["beats_record"] is True
    assert res_win["auto_merge_eligible"] is True
    assert "code_py" in res_win["verdict"]
    v2_code_win.unlink()

    # Case 2: v2.0 5-task avg (61.2) and code_py (70.5, +0.7% < 5%) -> SPEC_UPGRADE_ELIGIBLE (not false failure!)
    v2_upgrade = _write_yaml(
        pdir / "m1-max-64g-v2-spec-upgrade.yaml",
        {
            "profile_id": "m1-max-64g-v2-spec-upgrade",
            "bench_spec_version": "2.0",
            "evidence_tier": "standard",
            "chip": "Apple M1 Max (32-core GPU)",
            "ram_gb": 64,
            "min_ram_gb": 64,
            "requires_sudo": False,
            "precision_tier": "4bit",
            "engine": "oMLX 0.8.6rc2",
            "quantization": "oQ4h-mtp",
            "mode": "table-offload",
            "contributor": "@challenger2",
            "verified_by": "Pending Pomavia Lab",
            "verified_date": "2026-12-16",
            "bench_env": _v2_llm_bench_env(),
            "metrics": {
                "pp_4k_tok_s": 660.0,
                "tg_avg_tok_s": 61.2,
                "tg_peak_tok_s": 70.5,
                "tg_by_task": {
                    "code_py": 70.5,
                    "code_rust": 64.0,
                    "math_reason": 65.0,
                    "structured_json": 60.5,
                    "prose_en": 46.0,
                },
                "peak_wired_gb": 30.1,
            },
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "omlx serve"},
        },
    )
    res_up = verify_challenge_pr.evaluate_candidate(repo, v2_upgrade)
    assert res_up["schema_ok"] is True, res_up["errors"]
    assert res_up["spec_upgrade_eligible"] is True
    assert res_up["auto_merge_eligible"] is True
    assert "SPEC_UPGRADE_ELIGIBLE" in res_up["verdict"]
    assert verify_challenge_pr.main(["--repo", str(repo), "--profile", str(v2_upgrade), "--strict-record"]) == 0


def test_supply_chain_lock_patch_base_commit_and_hf_revision(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"
    patch_file = repo / "models" / "llm" / "qwen4-35b-a3b" / "patches" / "pr20_qsa.patch"
    patch_file.parent.mkdir(parents=True, exist_ok=True)
    patch_file.write_text(
        "--- a/ggml-metal.m\n+++ b/ggml-metal.m\n@@ -10,1 +10,1 @@\n-old\n+new\n",
        encoding="utf-8",
    )

    valid_sha40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    valid_hf_sha = "f0e1d2c3b4a5968778695a4b3c2d1e0f9a8b7c6d"

    base_prof: dict[str, Any] = {
        "profile_id": "m1-pro-16g-lab-patched",
        "chip": "Apple M1 Pro",
        "ram_gb": 16,
        "min_ram_gb": 16,
        "precision_tier": "2bit",
        "hf_revision": valid_hf_sha,
        "engine": "llama.cpp custom",
        "quantization": "GGUF 2-bit",
        "mode": "pure-ram",
        "contributor": "@what-name",
        "verified_by": "Pomavia Lab",
        "verified_date": "2026-12-16",
        "metrics": {"pp_4k_tok_s": 450.0, "tg_peak_tok_s": 40.5, "peak_wired_gb": 12.4},
        "quality_check": {"passed": True, "summary": "3/3 pass"},
        "recipe": {
            "launch_cmd": "llama-server -m model.gguf",
            "patches": [
                {
                    "path": "models/llm/qwen4-35b-a3b/patches/pr20_qsa.patch",
                    "kind": "git-diff",
                    "base_commit": valid_sha40,
                    "description": "Audited QSA Metal kernel diff",
                }
            ],
        },
    }

    # 1. Valid in-repo .patch + 40-char base_commit + hex hf_revision passes
    good_p = _write_yaml(pdir / "m1-pro-16g-lab-patched.yaml", base_prof)
    good_res = verify_challenge_pr.evaluate_candidate(repo, good_p)
    assert good_res["schema_ok"] is True, good_res["errors"]

    # 2. Missing or short base_commit fails supply-chain lock
    bad_short_sha = dict(
        base_prof,
        recipe={
            "launch_cmd": "llama-server -m model.gguf",
            "patches": [
                {
                    "path": "models/llm/qwen4-35b-a3b/patches/pr20_qsa.patch",
                    "kind": "git-diff",
                    "base_commit": "abc1234",
                    "description": "Short SHA",
                }
            ],
        },
    )
    _write_yaml(good_p, bad_short_sha)
    bad_res1 = verify_challenge_pr.evaluate_candidate(repo, good_p)
    assert bad_res1["schema_ok"] is False
    assert any("base_commit" in e for e in bad_res1["errors"])

    # 3. External URL patch or unpinned git clone in recipe or non-hex hf_revision fails
    bad_ext = dict(
        base_prof,
        hf_revision="main",
        recipe={
            "launch_cmd": "git clone https://github.com/someone/llama.cpp && ./llama-server",
            "patches": [
                {
                    "path": "https://github.com/someone/llama.cpp/commit/123.patch",
                    "kind": "git-diff",
                    "base_commit": valid_sha40,
                    "description": "External patch URL",
                }
            ],
        },
    )
    _write_yaml(good_p, bad_ext)
    bad_res2 = verify_challenge_pr.evaluate_candidate(repo, good_p)
    assert bad_res2["schema_ok"] is False
    assert any("git clone" in e for e in bad_res2["errors"])
    assert any("hf_revision" in e for e in bad_res2["errors"])
    assert any("in-repo relative path" in e for e in bad_res2["errors"])


def test_leaderboard_pp4k_anchoring_dual_speedup_and_superseded_contributors(tmp_path: Path) -> None:
    repo = _init_mini_repo(tmp_path)
    llm_pdir = repo / "models" / "llm" / "qwen4-35b-a3b" / "profiles"
    img_pdir = repo / "models" / "image" / "flux2-klein-4b" / "profiles"

    # 1. Verify PP@4K anchoring over PP@32K, plus explicit fallback when PP@4K is absent
    pp_str, pp_val = build_leaderboard._best_pp(
        {"metrics": {"pp_32k_tok_s": 1280.0, "pp_16k_tok_s": 960.0, "pp_4k_tok_s": 694.0}}
    )
    assert pp_val == 694.0
    assert pp_str == "**694.0** (@4K)"

    fb_str, fb_val = build_leaderboard._best_pp({"metrics": {"pp_1k_tok_s": 387.2}})
    assert fb_val == 387.2
    assert fb_str == "**387.2** (@1K)"

    # 2. Historical superseded profile by @pioneer_alice + active v2.0 champion by @champion_bob
    _write_yaml(
        llm_pdir / "m1-max-64g-old-v1.yaml",
        {
            "profile_id": "m1-max-64g-old-v1",
            "status": "superseded",
            "superseded_by": "m1-max-64g-v2-champ",
            "chip": "Apple M1 Max (32-core GPU)",
            "ram_gb": 64,
            "min_ram_gb": 64,
            "precision_tier": "4bit",
            "engine": "oMLX 0.8.5",
            "quantization": "oQ4h",
            "mode": "pure-ram",
            "contributor": "@pioneer_alice",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-10",
            "metrics": {
                "pp_4k_tok_s": 482.8,
                "tg_peak_tok_s": 44.3,
                "peak_wired_gb": 41.9,
                "speedup_vs_baseline": 1.18,
            },
            "quality_check": {"passed": True, "summary": "3/3 pass"},
            "recipe": {"launch_cmd": "omlx serve"},
        },
    )
    _write_yaml(
        llm_pdir / "m1-max-64g-v2-champ.yaml",
        {
            "profile_id": "m1-max-64g-v2-champ",
            "bench_spec_version": "2.0",
            "evidence_tier": "lab-audited",
            "status": "active",
            "chip": "Apple M1 Max (32-core GPU)",
            "ram_gb": 64,
            "min_ram_gb": 64,
            "requires_sudo": False,
            "max_zero_swap_ctx": 65536,
            "precision_tier": "4bit",
            "engine": "oMLX 0.8.6rc2",
            "quantization": "oQ4h-mtp FP16",
            "mode": "table-offload",
            "recommended": True,
            "tier_recommended": True,
            "role_tag": "daily-best",
            "contributor": "@champion_bob",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-16",
            "bottleneck_audit": "Audited across oMLX, Splash, and llama.cpp on Apple7 M1 Max.",
            "bench_env": _v2_llm_bench_env(),
            "metrics": {
                "pp_4k_tok_s": 694.0,
                "pp_32k_tok_s": 910.0,
                "tg_avg_tok_s": 66.1,
                "tg_peak_tok_s": 74.2,
                "tg_by_task": {
                    "code_py": 74.2,
                    "code_rust": 70.1,
                    "math_reason": 71.8,
                    "structured_json": 65.4,
                    "prose_en": 49.0,
                },
                "peak_wired_gb": 29.77,
                "speedup_vs_stock": 1.75,
                "speedup_vs_controlled": 1.49,
            },
            "baselines": {
                "stock": {"tg_avg_tok_s": 37.7, "pp_4k_tok_s": 491.5, "peak_wired_gb": 27.71, "source": "llama.cpp stock"},
                "controlled": {"tg_avg_tok_s": 44.3, "pp_4k_tok_s": 482.8, "peak_wired_gb": 41.97, "source": "oMLX unpatched"},
            },
            "quality_check": {"passed": True, "summary": "3/3 pass + KLD verified"},
            "recipe": {"launch_cmd": "omlx serve"},
        },
    )

    # 3. Image profiles: resident_warm vs cold_e2e timing_mode + legacy v1.0 single-baseline
    _write_yaml(
        img_pdir / "m4-max-36g-dt-i8x-warm.yaml",
        {
            "profile_id": "m4-max-36g-dt-i8x-warm",
            "bench_spec_version": "2.0",
            "precision_tier": "8bit",
            "timing_mode": "resident_warm",
            "chip": "Apple M4 Max (32-core GPU)",
            "ram_gb": 36,
            "min_ram_gb": 16,
            "requires_sudo": False,
            "engine": "Draw Things CLI",
            "quantization": "i8x",
            "mode": "pure-ram",
            "contributor": "@champion_bob",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-16",
            "bench_env": {"swapouts_delta": 0, "cold_cache_violations": 0, "prompt_token_tolerance_pct": 0.0},
            "metrics": {
                "resolution": "1024x1024",
                "steps": 4,
                "gen_s": 20.76,
                "cold_e2e_s": 26.40,
                "warm_gen_s": 20.76,
                "peak_wired_gb": 11.20,
                "speedup_vs_stock": 8.13,
                "speedup_vs_controlled": 2.05,
            },
            "baselines": {
                "stock": {"gen_s": 168.80, "timing_mode": "resident_warm", "source": "PyTorch MPS BF16"},
                "controlled": {"gen_s": 42.60, "timing_mode": "resident_warm", "source": "Draw Things BF16"},
            },
            "quality_check": {"passed": True, "summary": "Visual check passed"},
            "recipe": {"launch_cmd": "draw-things-cli"},
        },
    )
    _write_yaml(
        img_pdir / "m4-16g-2stage-cold.yaml",
        {
            "profile_id": "m4-16g-2stage-cold",
            "bench_spec_version": "1.0",
            "precision_tier": "4bit",
            "timing_mode": "cold_e2e",
            "chip": "Apple M4 (10-core GPU)",
            "ram_gb": 16,
            "min_ram_gb": 16,
            "engine": "mflux 2-stage",
            "quantization": "4-bit",
            "mode": "table-offload",
            "contributor": "@champion_bob",
            "verified_by": "Pomavia Lab",
            "verified_date": "2026-12-16",
            "metrics": {
                "resolution": "1024x1024",
                "steps": 4,
                "gen_s": 38.50,
                "peak_wired_gb": 9.80,
                "speedup_vs_baseline": 2.40,
            },
            "quality_check": {"passed": True, "summary": "Visual check passed"},
            "recipe": {"launch_cmd": "python -m model2metal.runners.dit_2stage"},
        },
    )

    assert build_leaderboard.main(["--repo", str(repo)]) == 0
    assert build_leaderboard.main(["--repo", str(repo), "--check"]) == 0

    lb_txt = (repo / "LEADERBOARD.md").read_text(encoding="utf-8")
    mx_txt = (repo / "MATRIX.md").read_text(encoding="utf-8")
    ct_txt = (repo / "CONTRIBUTORS.md").read_text(encoding="utf-8")

    # Active leaderboard uses v2.0 tg_avg_tok_s (66.1), PP@4K (694.0, not 910.0 @32K), precision badges, spec tags & dual speedup
    assert "**66.1** `v2 (5-task avg)`" in lb_txt
    assert "**694.0** (@4K)" in lb_txt
    assert "910.0" not in lb_txt
    assert "`4-bit`" in lb_txt
    assert "`8-bit`" in lb_txt
    assert "**1.75× vs Stock** · `+49% Pure Opt`" in lb_txt
    assert "**20.76s** `warm`" in lb_txt
    assert "**38.50s** `2-stage e2e`" in lb_txt
    assert "**2.40×**" in lb_txt  # v1.0 single-baseline cleanly renders X.XX×

    # Superseded profile is excluded from active LEADERBOARDbenchmark rows & MATRIX.md,
    # while @pioneer_alice retains permanent attribution in CONTRIBUTORS.md!
    assert "m1-max-64g-old-v1" not in lb_txt
    assert "m1-max-64g-old-v1" not in mx_txt
    assert "@pioneer_alice" in ct_txt
    assert "m1-max-64g-old-v1" in ct_txt
    assert "*(superseded)*" in ct_txt

    # SOTA Radar also converges on tg_avg_tok_s (66.1) rather than tg_peak_tok_s (74.2) and excludes superseded
    baselines, _ = sota_radar.build_local_baselines(repo)
    assert baselines["qwen4-35b-a3b"]["best_tg_tok_s"] == 66.1

    # validate_repo checks .patch integrity and machines/*.yaml ledger validation
    _, clean_errs = validate_repo.validate_repo_tree(repo)
    assert clean_errs == [], clean_errs

    bad_patch = repo / "models" / "llm" / "qwen4-35b-a3b" / "patches" / "corrupt.patch"
    bad_patch.parent.mkdir(parents=True, exist_ok=True)
    bad_patch.write_text("not a valid unified diff\n", encoding="utf-8")
    _, patch_errs = validate_repo.validate_repo_tree(repo)
    assert any("corrupt.patch" in e for e in patch_errs)
    bad_patch.unlink()

    bad_machine = _write_yaml(repo / "machines" / "m1-max-64g.yaml", {"machine_id": "invalid"})
    _, machine_errs = validate_repo.validate_repo_tree(repo)
    assert len(machine_errs) >= 1
    bad_machine.unlink()
