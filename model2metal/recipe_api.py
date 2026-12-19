"""向 Model2Metal 获取经过授权的模型部署配方。"""
from __future__ import annotations

import http.client
import json
import os
from typing import Any

KEY_ENV = "MODEL2METAL_API_KEY"
ACCOUNT_URL = "https://model2metal.dev/?utm_source=m2m_cli&utm_medium=auth_prompt#account"
MCP_ACCOUNT_URL = "https://model2metal.dev/?utm_source=m2m_mcp&utm_medium=auth_prompt#account"
_MAX_RESPONSE_BYTES = 1024 * 1024


def _auth_message(account_url: str = ACCOUNT_URL) -> str:
    return (
        f"免费注册或登录 Model2Metal 后立即自动获得 API Key，无须另外申请。请打开 {account_url}，"
        "将已填好密钥的 MCP 配置复制到本地 AI 客户端，重启 MCP 服务后重试。"
        f"使用命令行时请在本地设置 {KEY_ENV}。不要把密钥发到聊天中。"
    )


_AUTH_MESSAGE = _auth_message(ACCOUNT_URL)


class RecipeError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def details(self, account_url: str | None = None) -> dict[str, str]:
        target_url = account_url or ACCOUNT_URL
        message = str(self)
        if self.code in ("api_key_required", "api_key_invalid") and target_url != ACCOUNT_URL:
            message = message.replace(ACCOUNT_URL, target_url)
        info = {"code": self.code, "error": message}
        if self.code in ("api_key_required", "api_key_invalid"):
            info.update(
                account_url=target_url,
                user_message=message,
                instructions=(
                    "请直接向用户说明 user_message 的全部内容，并展示账户链接。"
                    "不要要求用户通过聊天提交密钥。等待用户在本地完成配置，再重试原工具。"
                ),
            )
        return info


def require_api_key() -> str:
    key = os.environ.get(KEY_ENV, "")
    if not key.strip():
        raise RecipeError("api_key_required", "未配置个人 API Key。" + _AUTH_MESSAGE)
    if not key.isascii() or not key.isprintable() or " " in key or len(key) > 1024:
        raise RecipeError("api_key_invalid", "个人 API Key 无效。" + _AUTH_MESSAGE)
    return key


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != KEY_ENV}


def fetch_profile(slug: str, profile_id: str | None = None, ram_gb: int | None = None) -> dict[str, Any]:
    key = require_api_key()
    payload: dict[str, Any] = {"slug": slug}
    if profile_id:
        payload["profile_id"] = profile_id
    if ram_gb:
        payload["ram_gb"] = ram_gb

    # 使用固定 HTTPS 源，忽略所有重定向，避免携带 Bearer 的请求发往其他地址。
    conn = http.client.HTTPSConnection("model2metal.dev", timeout=15)
    try:
        conn.request(
            "POST", "/_auth/mcp", body=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"},
        )
        response = conn.getresponse()
        if response.status in (401, 403):
            raise RecipeError("api_key_invalid", "个人 API Key 无效或已失效。" + _AUTH_MESSAGE)
        if response.status == 404:
            raise RecipeError("profile_not_found", "找不到匹配的配方，请确认模型、内存和 profile_id。")
        if response.status == 429:
            raise RecipeError("rate_limited", "配方请求过于频繁，请稍后重试。")
        if response.status != 200:
            raise RecipeError("service_unavailable", "配方服务暂时不可用，请稍后重试。")
        raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except (OSError, http.client.HTTPException):
        raise RecipeError("service_unavailable", "无法连接配方服务，请检查网络并重试。") from None
    finally:
        conn.close()

    invalid = RecipeError("invalid_response", "配方服务返回了不匹配或不完整的数据，已停止操作。")
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise invalid
    try:
        result = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise invalid from None
    if not isinstance(result, dict) or result.get("slug") != slug:
        raise invalid
    profiles = result.get("profiles")
    if not isinstance(profiles, list) or len(profiles) != 1 or not isinstance(profiles[0], dict):
        raise invalid
    profile = profiles[0]
    pid = profile.get("profile_id")
    if not isinstance(pid, str) or not pid or (profile_id and pid != profile_id):
        raise invalid
    recipe = profile.get("recipe")
    if not isinstance(recipe, dict) or not any(recipe.get(k) for k in ("flags", "launch_cmd", "omlx_recipe", "script")):
        raise invalid
    # 服务端错误页、回显或错误模型绝不能落入脚本、终端输出和 MCP 结果。
    if key in json.dumps(profile, ensure_ascii=False):
        raise invalid
    return profile
