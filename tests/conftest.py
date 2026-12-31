"""部署相关旧用例均显式使用离线配方服务。"""
from __future__ import annotations

import copy
import io
import json

import pytest

from model2metal import recipe_api
from model2metal.registry import load_registry


@pytest.fixture(scope="session")
def _offline_registry_catalog():
    """Load the read-only Model2Metal registry once per pytest session."""
    return {r.slug: r for r in load_registry()}


@pytest.fixture
def recipe_service(monkeypatch, _offline_registry_catalog):
    catalog = _offline_registry_catalog
    monkeypatch.setenv(recipe_api.KEY_ENV, "offline-fixture-only")

    class OfflineConnection:
        def __init__(self, host, timeout):
            assert host == "model2metal.dev"

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/_auth/mcp"
            assert headers["Authorization"] == "Bearer offline-fixture-only"
            self.query = json.loads(body)

        def getresponse(self):
            rec = catalog[self.query["slug"]]
            pid = self.query.get("profile_id")
            profile = next(p for p in rec.profiles if p["profile_id"] == pid) if pid else (
                rec.recommended_profiles(ram_gb=self.query.get("ram_gb"))[0]
            )
            data = {"slug": rec.slug, "profiles": [copy.deepcopy(profile)]}
            result = io.BytesIO(json.dumps(data, default=str).encode())
            result.status = 200
            return result

        def close(self):
            pass

    monkeypatch.setattr(recipe_api.http.client, "HTTPSConnection", OfflineConnection)
