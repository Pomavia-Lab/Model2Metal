"""Comprehensive unit, negative-tamper, and real-corpus tests for `scripts/sanitize_evidence.py`."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model2metal.certify import _HOST_PATH_LEAK_RE  # noqa: E402
from model2metal.schema import FORBIDDEN_INTERNAL_TERMS, HEX_SHA256_RE  # noqa: E402
from scripts import sanitize_evidence as se  # noqa: E402


def test_regex_parity_and_pure_stdlib_imports() -> None:
    """Ensure `HOST_PATH_LEAK_RE` matches `certify._HOST_PATH_LEAK_RE` and script uses pure stdlib."""
    assert se.HOST_PATH_LEAK_RE.pattern == _HOST_PATH_LEAK_RE.pattern

    script_path = REPO_ROOT / "scripts" / "sanitize_evidence.py"
    this_test_path = Path(__file__).resolve()
    for p in (script_path, this_test_path):
        src = p.read_text(encoding="utf-8")
        assert _HOST_PATH_LEAK_RE.findall(src) == [], f"{p.name} contains host path literal"
        low = src.lower()
        for term in FORBIDDEN_INTERNAL_TERMS:
            assert term.lower() not in low, f"{p.name} contains forbidden literal {term!r}"

    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    third_party_banned = {"yaml", "requests", "httpx", "numpy", "pandas", "pydantic"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in third_party_banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in third_party_banned


def test_sanitize_text_strips_paths_hosts_ips_and_forbidden_terms() -> None:
    mac_user_a = "/" + "Users" + "/chuzu/m2m_work/models/qwen4.gguf"
    mac_user_b = "/private/" + "Users" + "/tenant/bin/splash"
    mac_trunc = "/" + "Users" + "/chuz"
    linux_home = "/" + "home" + "/runner/work/llama.cpp/src/llama.cpp:42"
    owner_tok = "z" + "bw"

    raw = (
        f"cmd={mac_user_a} bin={mac_user_b} trunc={mac_trunc} src={linux_home} "
        f"host1=studio13deMac-Studio host2=studio15deMac-Studio.local "
        f"host3=M6-16G-G01.lan-ec627e ssh1=chuzu@Mac-Studio.local-446a5d "
        f"ssh2=tenant@Mac-mini.local user={owner_tok} "
        f"lan1=http://10.18.4.99:8000/v1 lan2=192.168.31.205 lan3=172.20.1.8 "
        f"loopback=http://127.0.0.1:8000/v1 metric=10.25 timer=0.00.052.835 "
        f"internal0={FORBIDDEN_INTERNAL_TERMS[0]} internal1={FORBIDDEN_INTERNAL_TERMS[1]} "
        f"internal2={FORBIDDEN_INTERNAL_TERMS[2]}"
    )

    cleaned = se.sanitize_text(raw, extra_home="/" + "Users" + "/custom_box")

    assert se.scan_text_for_leaks(cleaned, "unit_sample") == []
    assert "<M2M_WORK>/m2m_work/models/qwen4.gguf" in cleaned
    assert "<M2M_WORK>/bin/splash" in cleaned
    assert "trunc=<M2M_WORK> " in cleaned
    assert "<M2M_WORK>/work/llama.cpp/src/llama.cpp:42" in cleaned
    assert "lan1=http://<M2M_LAN_IP>:8000/v1" in cleaned
    assert "lan2=<M2M_LAN_IP>" in cleaned
    assert "lan3=<M2M_LAN_IP>" in cleaned
    # Loopback and numeric benchmark metrics must remain completely untouched.
    assert "loopback=http://127.0.0.1:8000/v1" in cleaned
    assert "metric=10.25" in cleaned
    assert "timer=0.00.052.835" in cleaned


def test_sanitize_json_preserves_exact_numbers_across_heterogeneous_schemas(tmp_path: Path) -> None:
    u_tenant = "/" + "Users" + "/tenant"
    u_chuzu = "/" + "Users" + "/chuzu"

    # E-006 nested `data.code_c1` / `data.ctx` + oMLX `admin_bench` + E-008..E-010 top-level `c1`
    records = [
        {
            "ts": "2026-12-10T18:48:27",
            "slug": "qwen4-35b-a3b",
            "tag": "splash_iq2xxs_ple256",
            "engine": "Splash 1.8.0",
            "data": {
                "model_path": f"{u_tenant}/m2m_work/models/qwen4.gguf",
                "code_c1": [
                    {"tg_tok_s": 88.41, "ttft_s": 0.412, "tokens": 384},
                    {"tg_tok_s": 91.07, "ttft_s": 0.398, "tokens": 384},
                ],
                "ctx": {
                    "4096": {"pp_tok_s": 1620.55, "tg_tok_s": 77.78, "ttft_s": 2.52},
                },
                "swapouts_delta": 0,
                "zero_swap": True,
            },
        },
        {
            "kind": "admin_bench",
            "model_id": "gemma4-mixed-e2a4",
            "label": "gemma4_mix_e2a4_dflash_q4_tq8_c1",
            "error": f"Warning from {u_chuzu}/env_omlx/cli.py on studio15deMac-Studio (192.168.1.42)",
            "top2_mean_decode_tps": 50.86,
            "peak_wired_gb": 13.4,
            "all_passed": True,
        },
    ]

    src_jsonl = tmp_path / "e006_wave1c_sample.jsonl"
    src_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    dst_jsonl = tmp_path / "e006_wave1c_sample.sanitized.jsonl"

    meta = se.sanitize_single_file(src_jsonl, dst_jsonl)
    assert meta["format"] == "jsonl"
    assert meta["record_count"] == 2
    assert meta["model_slugs"] == ["gemma-4-26b-a4b", "qwen4-35b-a3b"]
    assert HEX_SHA256_RE.match(meta["sha256"])

    parsed_lines = [json.loads(ln) for ln in dst_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(parsed_lines) == 2
    assert parsed_lines[0]["data"]["model_path"] == "<M2M_WORK>/m2m_work/models/qwen4.gguf"
    assert parsed_lines[0]["data"]["code_c1"][0]["tg_tok_s"] == 88.41
    assert parsed_lines[0]["data"]["code_c1"][1]["tg_tok_s"] == 91.07
    assert parsed_lines[0]["data"]["ctx"]["4096"]["pp_tok_s"] == 1620.55
    assert parsed_lines[0]["data"]["swapouts_delta"] == 0
    assert parsed_lines[0]["data"]["zero_swap"] is True
    assert "<M2M_WORK>/env_omlx/cli.py" in parsed_lines[1]["error"]
    assert "<M2M_HOST>" in parsed_lines[1]["error"]
    assert "<M2M_LAN_IP>" in parsed_lines[1]["error"]
    assert parsed_lines[1]["top2_mean_decode_tps"] == 50.86


def _populate_synthetic_tools_dir(tools_dir: Path) -> None:
    u_leak = "/" + "Users" + "/chuzu"
    for idx, (exp_id, subdir, _) in enumerate(se.BATCH_EXPERIMENTS, start=6):
        cdir = tools_dir / subdir
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / f"e00{idx}_c_class_bounds.json").write_text(
            json.dumps(
                {
                    "experiment": exp_id,
                    "host_note": f"audited on studio13deMac-Studio at {u_leak}/m2m_work",
                    "ram_gb": 16 if idx in (6, 7) else 32,
                }
            ),
            encoding="utf-8",
        )
        (cdir / f"e00{idx}_parsed_summary.txt").write_text(
            f"{exp_id} summary (m6-16g-g01.lan-ec627e / 10.0.5.{idx})\n"
            f"[00] qwen4-35b-a3b | splash_opt | wlim=0 | Q=3/3 | C1=[60.2, 62.4] | W=11.9 | sw=0\n"
            f"[01] flux2-klein-4b | m2m_2stage | wlim=0 | cold=15.4 | warm=15.1 | W=6.2 | sw=0\n",
            encoding="utf-8",
        )
        if exp_id == "E-007":
            (cdir / "e007_m6_roofline.json").write_text(
                json.dumps({"chip": "Apple M6", "dram_bw_gbs": 133.01, "log": f"{u_leak}/probe.log"}),
                encoding="utf-8",
            )
        else:
            rdir = cdir / "raw_results"
            rdir.mkdir(parents=True, exist_ok=True)
            rec = {
                "ts": "2026-12-15T12:00:00",
                "slug": "qwen4-35b-a3b",
                "tag": "omlx_opt_tag",
                "model_id": f"{u_leak}/models/qwen4.gguf",
                "c1": [{"tg_tok_s": 65.5, "ttft_s": 0.45}, {"tg_tok_s": 67.5, "ttft_s": 0.43}],
                "swapouts_delta": 0,
            }
            (rdir / f"e00{idx}_wave1_qwen4.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")


def test_cli_batch_and_verify_detects_tampering_and_leaks(tmp_path: Path) -> None:
    tools_dir = tmp_path / "tools"
    out_dir = tmp_path / "releases"
    _populate_synthetic_tools_dir(tools_dir)

    rc = se.main(
        [
            "--batch-e006-e010",
            "--tools-dir",
            str(tools_dir),
            "--out-dir",
            str(out_dir),
            "--verify",
        ]
    )
    assert rc == 0

    # Standalone --verify mode
    assert se.main(["--verify", "--out-dir", str(out_dir)]) == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_files"] == 15
    e008_model = manifest["experiments"]["E-008"]["models"]["qwen4-35b-a3b"]
    assert e008_model["evidence_ref"] == "release:evidence-e008/e008_wave1_qwen4.sanitized.jsonl"
    assert HEX_SHA256_RE.match(e008_model["sha256"])
    assert not _HOST_PATH_LEAK_RE.search(e008_model["evidence_ref"])
    assert e008_model["by_tag"]["omlx_opt_tag"]["sha256"] == e008_model["sha256"]

    e007_model = manifest["experiments"]["E-007"]["models"]["qwen4-35b-a3b"]
    assert e007_model["sanitized_file"] == "e007_parsed_summary.sanitized.txt"
    assert e007_model["record_count"] == 2

    # 1. Inject post-hoc leak + hash mismatch -> --verify MUST fail
    target_file = out_dir / "evidence-e008" / "e008_wave1_qwen4.sanitized.jsonl"
    orig_bytes = target_file.read_bytes()
    leaked_line = json.dumps({"slug": "qwen4-35b-a3b", "leak": "/" + "Users" + "/tenant/secret"}) + "\n"
    target_file.write_bytes(orig_bytes + leaked_line.encode("utf-8"))

    ok, errs, _ = se.verify_release_bundles(out_dir)
    assert not ok
    assert any("sha256 mismatch" in e.lower() for e in errs)
    assert any("HOST_PATH_LEAK_RE" in e for e in errs)

    # Restore file, then test unlisted stray file detection
    target_file.write_bytes(orig_bytes)
    stray = out_dir / "evidence-e008" / "stray.sanitized.txt"
    stray.write_text("clean text\n", encoding="utf-8")
    ok2, errs2, _ = se.verify_release_bundles(out_dir)
    assert not ok2
    assert any("missing from SHA256SUMS.txt" in e for e in errs2)
    stray.unlink()

    # Confirm clean state passes again
    ok3, errs3, _ = se.verify_release_bundles(out_dir)
    assert ok3 and errs3 == []


def test_verify_detects_corrupt_json_nonfinite_nan_and_private_ip_leaks(tmp_path: Path) -> None:
    tools_dir = tmp_path / "tools"
    out_dir = tmp_path / "releases"
    _populate_synthetic_tools_dir(tools_dir)
    assert se.main(["--batch-e006-e010", "--tools-dir", str(tools_dir), "--out-dir", str(out_dir)]) == 0

    # 1. Corrupt JSONL syntax + private IP leak
    target_jsonl = out_dir / "evidence-e009" / "e009_wave1_qwen4.sanitized.jsonl"
    orig_jsonl = target_jsonl.read_bytes()
    target_jsonl.write_text('{"bad": NaN, "ip": "192.168.10.55"}\n', encoding="utf-8")
    ok, errs, _ = se.verify_release_bundles(out_dir)
    assert not ok
    assert any("invalid JSONL line" in e for e in errs)
    assert any("private LAN IPv4 leak" in e for e in errs)
    target_jsonl.write_bytes(orig_jsonl)

    # 2. Forbidden internal term injected into manifest.json
    manifest_p = out_dir / "manifest.json"
    orig_manifest = manifest_p.read_bytes()
    mdata = json.loads(orig_manifest.decode("utf-8"))
    mdata["leaked_note"] = FORBIDDEN_INTERNAL_TERMS[0]
    manifest_p.write_text(json.dumps(mdata), encoding="utf-8")
    assert se.main(["--verify", "--out-dir", str(out_dir)]) == 1
    manifest_p.write_bytes(orig_manifest)
    assert se.main(["--verify", "--out-dir", str(out_dir)]) == 0


def test_numeric_and_structural_parity_guard_rejects_any_number_drift() -> None:
    orig = {"metrics": {"tg": 66.1, "tokens": 384, "ok": True, "err": None}, "runs": [1.5, 2.5]}
    se.assert_numeric_and_structural_parity(orig, json.loads(json.dumps(orig)))

    with pytest.raises(ValueError, match="float changed"):
        se.assert_numeric_and_structural_parity(
            orig,
            {"metrics": {"tg": 66.2, "tokens": 384, "ok": True, "err": None}, "runs": [1.5, 2.5]},
        )
    with pytest.raises(ValueError, match="int changed"):
        se.assert_numeric_and_structural_parity(
            orig,
            {"metrics": {"tg": 66.1, "tokens": 385, "ok": True, "err": None}, "runs": [1.5, 2.5]},
        )
    with pytest.raises(ValueError, match="boolean changed"):
        se.assert_numeric_and_structural_parity(
            orig,
            {"metrics": {"tg": 66.1, "tokens": 384, "ok": False, "err": None}, "runs": [1.5, 2.5]},
        )


def test_sanitized_filename_idempotence_and_cli_error_handling(tmp_path: Path) -> None:
    assert se.sanitized_filename_for("run.jsonl") == "run.sanitized.jsonl"
    assert se.sanitized_filename_for("run.sanitized.jsonl") == "run.sanitized.jsonl"
    assert se.sanitized_filename_for("bounds.json") == "bounds.sanitized.json"
    assert se.sanitized_filename_for("summary.txt") == "summary.sanitized.txt"

    # Missing tools-dir returns exit code 2
    rc = se.main(["--batch-e006-e010", "--tools-dir", str(tmp_path / "nonexistent"), "--out-dir", str(tmp_path / "out")])
    assert rc == 2
    # Missing manifest on --verify returns exit code 1
    assert se.main(["--verify", "--out-dir", str(tmp_path / "empty_out")]) == 1


def test_real_e006_to_e010_corpus_end_to_end_verification(tmp_path: Path) -> None:
    """Verify full E-006..E-010 real raw corpus sanitization when local `code/tools` is available."""
    tools_dir = se._default_tools_dir()
    if tools_dir is None:
        pytest.skip("Local code/tools raw corpus is outside public repo checkout")

    # Capture original hashes of raw files to guarantee read-only non-mutation!
    before_hashes: dict[str, str] = {}
    for _, subdir, _ in se.BATCH_EXPERIMENTS:
        for rel_src, src_p in se.discover_experiment_evidence_files(tools_dir / subdir):
            before_hashes[f"{subdir}/{rel_src}"] = hashlib.sha256(src_p.read_bytes()).hexdigest()

    out_dir = tmp_path / "real_releases"
    manifest = se.build_batch_e006_e010(tools_dir, out_dir)
    ok, errs, stats = se.verify_release_bundles(out_dir)
    assert ok, f"Real corpus verification failed: {errs}"
    assert stats["verified_releases"] == 5
    assert stats["verified_files"] == 85
    assert stats["verified_jsonl_records"] == 665

    expected_model_counts = {
        "E-006": 10,
        "E-007": 10,
        "E-008": 11,
        "E-009": 13,
        "E-010": 12,
    }
    for exp_id, exp_cnt in expected_model_counts.items():
        models_blk = manifest["experiments"][exp_id]["models"]
        assert len(models_blk) == exp_cnt, f"{exp_id} expected {exp_cnt} models, got {sorted(models_blk.keys())}"

    assert manifest["experiments"]["E-007"]["summary_evidence"]["record_count"] == 152

    # Verify original raw corpus was 100% untouched (read-only guarantee)
    for _, subdir, _ in se.BATCH_EXPERIMENTS:
        for rel_src, src_p in se.discover_experiment_evidence_files(tools_dir / subdir):
            assert hashlib.sha256(src_p.read_bytes()).hexdigest() == before_hashes[f"{subdir}/{rel_src}"]
