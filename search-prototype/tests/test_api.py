"""HTTP-level TestClient checks; skipped cleanly when FastAPI/TestClient are unavailable."""

from __future__ import annotations

import unittest

from tests.support import (INDEX_VERSION, MODEL_VERSION, TOKENIZER_VERSION, TempDataCase,
                           make_service)

try:
    from fastapi.testclient import TestClient
    from search_app.api import create_app
    from search_app.config import Settings
    FASTAPI_IMPORT_ERROR = None
except Exception as exc:  # optional test extras: fastapi + httpx/starlette/pydantic
    TestClient = create_app = Settings = None
    FASTAPI_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


@unittest.skipIf(TestClient is None, f"FastAPI TestClient unavailable ({FASTAPI_IMPORT_ERROR})")
class ApiTests(TempDataCase):
    def setUp(self) -> None:
        super().setUp()
        # Exercise encoder dependency injection through the real application factory.
        settings = Settings(data_dir=self.data_dir, index_version=INDEX_VERSION, admin_token=None)
        self.app = create_app(encoder=self.encoder, settings=settings)
        self.service, self.client = self.app.state.service, TestClient(self.app)
        self.addCleanup(self.client.close)

    def _put(self, client_id: str, asset_id: str, **fields):
        return self.client.put(f"/v1/assets/{asset_id}", headers={"X-Client-ID": client_id}, json=fields)

    def _search(self, client_id: str, query: str, *, headers=None, client=None, **body):
        return (client or self.client).post("/v1/search", headers={"X-Client-ID": client_id, **(headers or {})},
                                            json={"query": query, **body})

    def _ids(self, response) -> list[str]:
        return [item["asset_id"] for item in response.json()["results"]]

    def test_search_identity_top5_isolation_and_version_headers(self) -> None:
        health = self.client.get("/health")
        self.assertEqual((health.status_code, health.json()["status"], health.json()["index_version"]),
                         (200, "ok", INDEX_VERSION))
        text = "amber policy draft"
        for i in range(7):
            response = self._put("alpha", f"a-{i}", description=text)
            self.assertEqual((response.status_code, response.json()["asset"]["version"]), (200, 1))
        self.assertEqual(self._put("beta", "b-0", description=text).status_code, 200)

        body = self._search("alpha", text).json()
        self.assertEqual((body["top_k"], len(body["results"]), body["model_version"], body["tokenizer_version"],
                          body["index_version"]), (5, 5, MODEL_VERSION, TOKENIZER_VERSION, INDEX_VERSION))
        self.assertTrue(all(r["client_id"] == "alpha" and abs(r["score"] - 1.0) < 1e-6 for r in body["results"]))
        self.assertNotIn("b-0", self._ids(self._search("alpha", text)))

        by_query = self.client.post("/v1/search?client_id=beta", json={"query": text, "top_k": 50})
        self.assertEqual(self._ids(by_query), ["b-0"])
        both = self.client.post("/v1/search?client_id=beta", headers={"X-Client-ID": "beta"}, json={"query": text})
        self.assertEqual(self._ids(both), ["b-0"])
        self.assertEqual(self.client.post("/v1/search?client_id=beta", headers={"X-Client-ID": "alpha"},
                                          json={"query": text}).status_code, 400)
        missing = self.client.post("/v1/search", json={"query": text})
        self.assertEqual((missing.status_code, missing.json()["code"]), (400, "invalid_input"))
        blank = self._search("alpha", "  ")
        self.assertEqual((blank.status_code, blank.json()["code"]), (400, "invalid_input"))

        shared = self._put("alpha", "s-shared", description="joint amber protocol", allowed_clients=["alpha", "beta"])
        self.assertEqual(shared.json()["asset"]["allowed_clients"], ["alpha", "beta"])
        beta_ids = set(self._ids(self._search("beta", "joint amber protocol")))
        self.assertIn("s-shared", beta_ids)
        self.assertTrue(beta_ids <= {"s-shared", "b-0"})  # never alpha's private assets
        self.assertFalse(any(asset_id.startswith("a-") for asset_id in beta_ids))

        for header, bad_value, field in (("X-Model-Version", "other-model", "model_version"),
                                         ("X-Tokenizer-Version", "other-tokenizer", "tokenizer_version"),
                                         ("X-Index-Version", "other-index", "index_version")):
            with self.subTest(header=header):
                rejected = self._search("alpha", text, headers={header: bad_value})
                self.assertEqual((rejected.status_code, rejected.json()["code"]), (409, "version_mismatch"))
                self.assertIn(field, rejected.json()["detail"])
        matching = self._search("alpha", text, headers={"X-Model-Version": MODEL_VERSION,
                               "X-Tokenizer-Version": TOKENIZER_VERSION, "X-Index-Version": INDEX_VERSION})
        self.assertEqual((matching.status_code, len(matching.json()["results"])), (200, 5))

    def test_api_upsert_delete_rebuild_and_restart_persistence(self) -> None:
        created = self._put("alpha", "doc-a", description="cascade lantern procedure")
        self.assertEqual((created.status_code, created.json()["asset"]["version"], created.json()["index"]["active_assets"]),
                         (200, 1, 1))
        updated = self._put("alpha", "doc-a", description="cascade lantern procedure v2")
        self.assertEqual((updated.status_code, updated.json()["asset"]["version"]), (200, 2))
        self.assertEqual(self._put("beta", "doc-b", description="cascade lantern procedure").status_code, 200)
        self.assertEqual(self._ids(self._search("alpha", "cascade lantern procedure")), ["doc-a"])

        wrong_delete = self.client.delete("/v1/assets/doc-a", headers={"X-Client-ID": "beta"})
        self.assertEqual((wrong_delete.status_code, wrong_delete.json()["code"]), (404, "asset_not_found"))
        self.assertEqual(self._ids(self._search("alpha", "cascade lantern procedure")), ["doc-a"])
        deleted = self.client.delete("/v1/assets/doc-a", headers={"X-Client-ID": "alpha"})
        self.assertEqual((deleted.status_code, deleted.json()["deleted"], deleted.json()["index"]["active_assets"]),
                         (200, True, 1))
        self.assertNotIn("doc-a", self._ids(self._search("alpha", "cascade lantern procedure")))
        self.assertEqual(self._ids(self._search("beta", "cascade lantern procedure")), ["doc-b"])
        self.assertEqual(self.client.delete("/v1/assets/doc-a", headers={"X-Client-ID": "alpha"}).status_code, 404)

        before = self.client.get("/v1/index/status").json()
        rebuilt = self.client.post("/v1/index/rebuild")
        self.assertEqual(rebuilt.status_code, 200)
        rebuilt_body = rebuilt.json()
        self.assertEqual((rebuilt_body["build_reason"], rebuilt_body["state_revision"], rebuilt_body["active_assets"]),
                         ("manual_reembed", before["state_revision"] + 1, 1))
        self.assertIsInstance(rebuilt_body["build_duration_ms"], float)
        self.assertGreaterEqual(rebuilt_body["build_duration_ms"], 0.0)

        restarted = make_service(self.data_dir, self.encoder)
        restarted_app = create_app(service=restarted, settings=Settings(admin_token=None))
        with TestClient(restarted_app) as second:
            status = second.get("/v1/index/status").json()
            self.assertEqual((status["built_at"], status["build_reason"]), (rebuilt_body["built_at"], "manual_reembed"))
            self.assertNotIn("doc-a", self._ids(self._search("alpha", "cascade lantern procedure", client=second)))
            self.assertEqual(self._ids(self._search("beta", "cascade lantern procedure", client=second)), ["doc-b"])

    def test_optional_admin_token_protects_rebuild(self) -> None:
        protected_app = create_app(service=self.service, settings=Settings(admin_token="test-admin-token"))
        with TestClient(protected_app) as protected:
            missing = protected.post("/v1/index/rebuild")
            self.assertEqual((missing.status_code, missing.json()["code"]), (403, "forbidden"))
            self.assertEqual(protected.post("/v1/index/rebuild", headers={"X-Admin-Token": "wrong"}).status_code, 403)
            allowed = protected.post("/v1/index/rebuild", headers={"X-Admin-Token": "test-admin-token"})
            self.assertEqual((allowed.status_code, allowed.json()["build_reason"]), (200, "manual_reembed"))


if __name__ == "__main__":
    unittest.main()
