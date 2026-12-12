"""个人密钥、工具边界与 HTTPS 传输的离线回归测试。"""
from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from model2metal import cli, mcp_server, recipe_api

SLUG = "qwen4-35b-a3b"
PID = "m4-pro-24g-splash-ud-iq3-xxs-ctx32k-nvfp4"
TEST_KEY = "offline-example-do-not-use"
TOOLS = ("m2m_get_model_recipe", "m2m_download_model", "m2m_setup_optimized_runner")


def invoke(name, **args):
    reply = mcp_server.handle_jsonrpc_message({
        "id": 1, "jsonrpc": "2.0", "method": "tools/call",
        "params": {"name": name, "arguments": args},
    })
    return reply["result"]


@pytest.fixture
def https(monkeypatch):
    monkeypatch.setenv(recipe_api.KEY_ENV, TEST_KEY)
    with patch("model2metal.recipe_api.http.client.HTTPSConnection") as conn:
        yield conn


def respond(https, status, payload):
    body = io.BytesIO(json.dumps(payload).encode())
    body.status = status
    https.return_value.getresponse.return_value = body


def check_instructions(result, code):
    assert result["isError"]
    detail = result["structuredContent"]
    assert detail == json.loads(result["content"][0]["text"])
    assert detail["code"] == code
    assert detail["account_url"] == "https://model2metal.dev/#account"
    assert "免费注册或登录 Model2Metal 后立即自动获得 API Key，无须另外申请" in detail["user_message"]
    assert "已填好密钥" in detail["user_message"] and "复制到本地" in detail["user_message"]
    assert "不要把密钥发到聊天中" in detail["user_message"]
    assert "直接向用户说明" in detail["instructions"]
    assert TEST_KEY not in json.dumps(result)


@pytest.mark.parametrize("name", TOOLS)
def test_missing_key_precedes_catalog_download_and_filesystem(name, monkeypatch, tmp_path, https):
    monkeypatch.delenv(recipe_api.KEY_ENV)
    dest = str(tmp_path / "new")
    result = invoke(name, slug=SLUG, execute=True, model_dir=dest, dest_dir=dest, api_key=TEST_KEY)
    check_instructions(result, "api_key_required")
    https.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", TOOLS)
def test_rejected_key_never_falls_back_to_local_recipes(name, https, tmp_path):
    respond(https, 401, {"echo": TEST_KEY})
    dest = str(tmp_path / "new")
    result = invoke(name, slug=SLUG, execute=True, model_dir=dest, dest_dir=dest)
    check_instructions(result, "api_key_invalid")
    assert not list(tmp_path.iterdir())


def test_placeholder_does_not_corrupt_authentication_guidance(https, monkeypatch):
    monkeypatch.setenv(recipe_api.KEY_ENV, "invalid")
    respond(https, 401, {})
    check_instructions(invoke("m2m_get_model_recipe", slug=SLUG), "api_key_invalid")


@pytest.mark.parametrize("status", [302, 307, 308, 403, 404, 429, 503])
def test_no_redirect_no_error_echo(https, status):
    respond(https, status, {"error": TEST_KEY, "location": "https://example.invalid/"})
    with pytest.raises(recipe_api.RecipeError) as err:
        recipe_api.fetch_profile(SLUG)
    assert TEST_KEY not in str(err.value)
    https.assert_called_once_with("model2metal.dev", timeout=15)
    https.return_value.request.assert_called_once()
    https.return_value.close.assert_called_once()


@pytest.mark.parametrize("bad", [
    {"slug": "other", "profiles": []},
    {"slug": SLUG, "profiles": [{"profile_id": PID}]},
    {"slug": SLUG, "profiles": [{"profile_id": "wrong", "recipe": {"launch_cmd": "cmd"}}]},
    {"slug": SLUG, "profiles": [{"profile_id": PID, "recipe": {"launch_cmd": TEST_KEY}}]},
])
def test_invalid_success_fails_closed(https, bad):
    respond(https, 200, bad)
    with pytest.raises(recipe_api.RecipeError, match="配方服务返回"):
        recipe_api.fetch_profile(SLUG, PID)


def test_transport_error_is_sanitized(https):
    https.return_value.request.side_effect = OSError(TEST_KEY)
    with pytest.raises(recipe_api.RecipeError) as err:
        recipe_api.fetch_profile(SLUG)
    assert TEST_KEY not in str(err.value)
    https.return_value.close.assert_called_once()


def test_only_remote_recipe_reaches_runner(https, tmp_path):
    profile = {
        "profile_id": PID, "chip": "Apple M4 Pro", "ram_gb": 24, "engine": "llama.cpp",
        "quantization": "test", "recipe": {"launch_cmd": "echo server-supplied-command"},
    }
    respond(https, 200, {"slug": SLUG, "profiles": [profile]})
    result = invoke(
        "m2m_setup_optimized_runner", slug=SLUG, ram_gb=24, profile_id=PID, model_dir=str(tmp_path),
    )
    assert not result["isError"]
    request = https.return_value.request.call_args
    assert request.args == ("POST", "/_auth/mcp")
    assert request.kwargs["headers"]["Authorization"] == f"Bearer {TEST_KEY}"
    assert json.loads(request.kwargs["body"]) == {"slug": SLUG, "profile_id": PID, "ram_gb": 24}
    runner = (tmp_path / "run_m2m_optimized.sh").read_text(encoding="utf-8")
    assert "server-supplied-command" in runner
    assert TEST_KEY not in runner and TEST_KEY not in json.dumps(result)
    assert recipe_api.KEY_ENV not in recipe_api.child_env()


def test_public_recommendations_do_not_include_optimization_parameters(https, monkeypatch, capsys):
    monkeypatch.delenv(recipe_api.KEY_ENV)
    result = invoke("m2m_recommend_models", ram_gb=24, chip="m4-pro")
    data = json.loads(result["content"][0]["text"])
    assert data["top_picks"] and data["models"][0]["metrics"]
    private = {"recipe", "flags", "notes", "launch_cmd", "deploy_cmd", "engine", "quantization", "recommended_quant"}
    assert all(private.isdisjoint(p) for p in data["top_picks"] + data["models"])
    assert cli.main(["recommend", "--ram", "24"]) == 0
    assert "--kv-format" not in capsys.readouterr().out
    https.assert_not_called()


@pytest.mark.parametrize("argv", [
    ["show", SLUG], ["deploy", SLUG, "--dry-run"], ["deploy", SLUG, "--install-engine"],
    ["quickstart", "--chip", "m4-pro", "--ram", "24", "--dry-run"],
])
def test_cli_requires_valid_key_before_exposing_plan(https, monkeypatch, capsys, argv):
    respond(https, 403, {"error": TEST_KEY})
    monkeypatch.setattr("builtins.input", lambda _: "1")
    assert cli.main(argv) != 0
    out = capsys.readouterr()
    assert recipe_api.ACCOUNT_URL in out.err
    assert TEST_KEY not in out.err + out.out
    assert "launch_cmd" not in out.out and "omlx-recipe:" not in out.out
