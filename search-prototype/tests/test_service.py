"""Storage, access-control, versioning and persistence tests using synthetic fixtures only."""

from __future__ import annotations

import json, sqlite3, unittest
from contextlib import closing

import numpy as np

from search_app import vector_index
from search_app.encoder import HashingEncoder, OnnxEncoder
from search_app.errors import (AssetNotFoundError, ConfigError, EncoderError, InvalidInputError,
                               VersionMismatchError)
from tests.support import DIM, INDEX_VERSION, TempDataCase, make_encoder, make_service

QUERY = "alpha beta gamma delta"


class SearchServiceTests(TempDataCase):
    def _seed(self) -> None:
        docs = ["alpha beta gamma delta", "alpha beta gamma", "alpha beta delta", "alpha gamma",
                "beta gamma delta", "alpha epsilon", "zeta eta theta"]
        for i, text in enumerate(docs):
            self.service.upsert_asset("client-a", f"doc-{i}", text)

    def _search(self, service, client: str, text: str, top_k: int = 5) -> list[dict]:
        return service.search(client, text, top_k=top_k)["results"]

    def _assert_missing(self, service, client: str, asset_id: str) -> None:
        with self.assertRaises(AssetNotFoundError): service.get_asset(client, asset_id)
        with self.assertRaises(AssetNotFoundError): service.delete_asset(client, asset_id)

    def test_save_reload_top5_and_restart_consistency(self) -> None:
        self._seed()
        before, before_status = self._search(self.service, "client-a", QUERY), self.service.status()
        ids, scores = [r["asset_id"] for r in before], [r["score"] for r in before]
        self.assertEqual((len(ids), ids[0]), (5, "doc-0"))
        self.assertAlmostEqual(scores[0], 1.0, places=6)
        self.assertEqual(scores, sorted(scores, reverse=True))

        manifest = json.loads(self.service.manifest_path.read_text(encoding="utf-8"))
        for key in ("schema_version", "index_format_version", "index_version", "model_version",
                    "tokenizer_version", "embedding_dim", "state_revision", "build_duration_ms"):
            self.assertIn(key, manifest)
        self.assertEqual(len(list((self.service.generations_dir / manifest["generation"]).iterdir())), 1)
        with closing(sqlite3.connect(self.service.db_path)) as connection:
            blobs = [row[0] for row in connection.execute("SELECT embedding FROM assets")]
        self.assertEqual(len(blobs), 7)
        np.testing.assert_allclose([np.linalg.norm(np.frombuffer(b, np.float32)) for b in blobs], 1.0, atol=1e-5)

        reloaded = make_service(self.data_dir, self.encoder)
        after, after_status = self._search(reloaded, "client-a", QUERY), reloaded.status()
        self.assertEqual([r["asset_id"] for r in after], ids)
        self.assertEqual([r["score"] for r in after], scores)
        for field in ("state_revision", "built_at", "build_duration_ms", "build_reason", "backend"):
            self.assertEqual(after_status[field], before_status[field], field)
        self.assertEqual(after_status["build_reason"], "upsert")  # reloaded, not rebuilt

        reloaded.manifest_path.unlink()  # manifest loss: SQLite remains canonical
        recovered = make_service(self.data_dir, self.encoder)
        self.assertEqual(self._search(recovered, "client-a", QUERY), before)
        self.assertEqual(recovered.status()["build_reason"], "startup_rebuild")
        self.assertTrue(recovered.manifest_path.is_file())

    def test_rebuild_records_duration_and_persists(self) -> None:
        self._seed()
        before, old = self._search(self.service, "client-a", QUERY), self.service.status()
        rebuilt = self.service.rebuild()
        self.assertEqual((rebuilt["build_reason"], rebuilt["state_revision"], rebuilt["active_assets"],
                          rebuilt["indexed_vectors"]), ("manual_reembed", old["state_revision"] + 1, 7, 7))
        self.assertIsInstance(rebuilt["build_duration_ms"], float)
        self.assertGreaterEqual(rebuilt["build_duration_ms"], 0.0)
        after = self._search(self.service, "client-a", QUERY)
        self.assertEqual([(r["asset_id"], r["score"]) for r in after], [(r["asset_id"], r["score"]) for r in before])
        manifest = json.loads(self.service.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual((manifest["build_duration_ms"], manifest["build_reason"]),
                         (rebuilt["build_duration_ms"], "manual_reembed"))
        reloaded = make_service(self.data_dir, self.encoder)
        self.assertEqual(reloaded.status()["built_at"], rebuilt["built_at"])
        self.assertEqual(self._search(reloaded, "client-a", QUERY), after)

    def test_delete_removes_asset_results_and_persists(self) -> None:
        self.service.upsert_asset("client-a", "target", "cobalt lantern protocol")
        self.service.upsert_asset("client-a", "keep", "cobalt lantern notes")
        self.service.upsert_asset("client-b", "b-target", "cobalt lantern protocol")
        before = self.service.status()
        self.assertIn("target", [r["asset_id"] for r in self._search(self.service, "client-a", "cobalt lantern protocol")])
        with self.assertRaises(AssetNotFoundError): self.service.delete_asset("client-b", "target")  # not the owner
        self.assertEqual(self.service.get_asset("client-a", "target")["version"], 1)

        self.assertTrue(self.service.delete_asset("client-a", "target"))
        self._assert_missing(self.service, "client-a", "target")
        ids = [r["asset_id"] for r in self._search(self.service, "client-a", "cobalt lantern protocol")]
        self.assertNotIn("target", ids)
        self.assertIn("keep", ids)
        self.assertEqual([r["asset_id"] for r in self._search(self.service, "client-b", "cobalt lantern protocol")],
                         ["b-target"])
        status = self.service.status()
        self.assertEqual((status["active_assets"], status["state_revision"]),
                         (before["active_assets"] - 1, before["state_revision"] + 1))
        with closing(sqlite3.connect(self.service.db_path)) as connection:
            count = connection.execute("SELECT COUNT(*) FROM assets WHERE client_id='client-a' AND asset_id='target'").fetchone()[0]
        self.assertEqual(count, 0)

        reloaded = make_service(self.data_dir, self.encoder)
        self.assertEqual((reloaded.status()["built_at"], reloaded.status()["build_reason"]),
                         (status["built_at"], "delete"))
        reloaded_ids = [r["asset_id"] for r in self._search(reloaded, "client-a", "cobalt lantern protocol")]
        self.assertNotIn("target", reloaded_ids)
        self.assertIn("keep", reloaded_ids)
        self._assert_missing(reloaded, "client-a", "target")

    def test_client_isolation_at_candidate_level_and_shared_scope(self) -> None:
        text = "confidential quarterly roadmap"
        # client-b owns eight identical vectors with lower row IDs. A global top-5 + post-filter
        # would miss client-a's later vector; the per-client candidate partition must return it.
        for i in range(8): self.service.upsert_asset("client-b", f"b-{i}", text)
        self.service.upsert_asset("client-a", "a-only", text)
        self.service.upsert_asset("client-a", "a-extra", "unrelated gardening notes")
        for service in (self.service, make_service(self.data_dir, self.encoder)):
            a_results = self._search(service, "client-a", text)
            self.assertEqual((a_results[0]["asset_id"], round(a_results[0]["score"], 6)), ("a-only", 1.0))
            self.assertTrue(all(r["client_id"] == "client-a" for r in a_results))
            self.assertFalse(any(r["asset_id"].startswith("b-") for r in a_results))
            b_results = self._search(service, "client-b", text)
            self.assertEqual(len(b_results), 5)
            self.assertTrue(all(r["client_id"] == "client-b" for r in b_results))
            self.assertFalse(any(r["asset_id"].startswith("a-") for r in b_results))
            self.assertEqual(self._search(service, "client-c", text), [])

        self.service.upsert_asset("client-a", "shared", "joint integration memo", allowed_clients=["client-b", "client-a"])
        self.assertEqual((self.service.status()["active_assets"], self.service.status()["indexed_vectors"]), (11, 12))
        for client in ("client-a", "client-b"):
            first = self._search(self.service, client, "joint integration memo")[0]
            self.assertEqual((first["asset_id"], first["client_id"], first["allowed_clients"]),
                             ("shared", "client-a", ["client-a", "client-b"]))
        self.assertEqual(self._search(self.service, "client-c", "joint integration memo"), [])

    def test_upsert_versions_scope_and_archived_state(self) -> None:
        created = self.service.upsert_asset("client-a", "note", "original alpha wording")
        self.assertEqual((created["version"], created["allowed_clients"]), (1, ["client-a"]))
        updated = self.service.upsert_asset("client-a", "note", "revised beta wording")
        self.assertEqual(updated["version"], 2)
        self.assertEqual(updated["created_at"], created["created_at"])
        self.assertNotEqual(updated["updated_at"], created["updated_at"])
        self.assertEqual(self._search(self.service, "client-a", "revised beta wording")[0]["description"], "revised beta wording")

        shared = self.service.upsert_asset("client-a", "shared", "shared gamma wording",
                                           allowed_clients=["client-b", "client-a", "client-a"])
        self.assertEqual(shared["allowed_clients"], ["client-a", "client-b"])
        self.assertEqual(self._search(self.service, "client-b", "shared gamma wording")[0]["asset_id"], "shared")
        archived = self.service.upsert_asset("client-a", "note", "revised beta wording", state="archived")
        self.assertEqual(archived["version"], 3)
        reloaded = make_service(self.data_dir, self.encoder)
        for service in (self.service, reloaded):
            self.assertNotIn("note", [r["asset_id"] for r in self._search(service, "client-a", "revised beta wording")])
        self.assertEqual(reloaded.get_asset("client-a", "note")["state"], "archived")

        for options in ({"description": "   "}, {"description": "ok", "state": "deleted"},
                        {"description": "ok", "allowed_clients": []},
                        {"description": "ok", "allowed_clients": ["client-b"]},
                        {"description": "ok", "allowed_clients": "client-a"}):
            with self.subTest(options=options), self.assertRaises(InvalidInputError):
                self.service.upsert_asset("client-a", "bad", **options)
        for bad_client in ("", "bad/client", "../escape", " with-space"):
            with self.subTest(bad_client=bad_client), self.assertRaises(InvalidInputError):
                self.service.upsert_asset(bad_client, "note", "x")
        with self.assertRaises(InvalidInputError): self.service.search("client-a", "x", top_k=0)
        with self.assertRaises(InvalidInputError): self.service.search("client-a", "   ")

    def test_model_tokenizer_and_index_version_mismatch_rejected(self) -> None:
        self.service.upsert_asset("client-a", "a1", "versioned canoe blueprint")
        baseline, baseline_status = self._search(self.service, "client-a", "versioned canoe blueprint"), self.service.status()
        variants = [
            ("model_version", make_encoder(model_version="test-hash-model-v2"), INDEX_VERSION),
            ("tokenizer_version", make_encoder(tokenizer_version="test-hash-tokenizer-v2"), INDEX_VERSION),
            ("index_version", self.encoder, "test-index-v2"),
            ("embedding_dim", make_encoder(embedding_dim=DIM + 8), INDEX_VERSION),
            ("max_length", make_encoder(max_length=32), INDEX_VERSION),
        ]
        for field, encoder, index_version in variants:
            with self.subTest(field=field), self.assertRaises(VersionMismatchError) as caught:
                make_service(self.data_dir, encoder, index_version=index_version)
            self.assertIn(field, str(caught.exception))
            self.assertIn("Refusing to mix", str(caught.exception))
        still_valid = make_service(self.data_dir, self.encoder)
        self.assertEqual((self._search(still_valid, "client-a", "versioned canoe blueprint"),
                          still_valid.status()["built_at"]), (baseline, baseline_status["built_at"]))

        for field, kwargs in (("model_version", {"model_version": "query-model-v2"}),
                              ("tokenizer_version", {"tokenizer_version": "query-tokenizer-v2"}),
                              ("index_version", {"index_version": "query-index-v2"})):
            with self.subTest(query_field=field), self.assertRaises(VersionMismatchError) as caught:
                still_valid.search("client-a", "versioned canoe blueprint", **kwargs)
            self.assertIn(field, str(caught.exception))
        self.assertEqual(self._search(still_valid, "client-a", "versioned canoe blueprint"), baseline)

    def test_encoder_fallbacks_errors_and_hashing_determinism(self) -> None:
        expected_backend = "faiss" if vector_index.faiss is not None else "numpy"
        self.assertEqual((self.service.backend, self.service.status()["backend"]), (expected_backend, expected_backend))
        with self.assertRaises(ConfigError): vector_index.resolve_backend("numpy")  # fallback is automatic
        if vector_index.faiss is None:
            with self.assertRaises(ConfigError) as caught: vector_index.resolve_backend("faiss")
            self.assertIn("faiss-cpu", str(caught.exception))
            self.assertEqual(self.service.status()["index_class"], "numpy-exact-ip-fallback")

        with self.assertRaises(EncoderError) as missing:
            OnnxEncoder(self.data_dir / "missing.onnx", self.data_dir / "tokenizer.json", quantization="int8")
        self.assertIn("weights are not bundled", str(missing.exception))
        for options in ({"pooling": "max"}, {"quantization": "int4"}):
            with self.subTest(options=options), self.assertRaises(EncoderError):
                OnnxEncoder("a.onnx", "tokenizer.json", **options)

        first, second = self.encoder.encode(["amber lantern", "amber lantern", ""]), self.encoder.encode(["amber lantern", "amber lantern", ""])
        np.testing.assert_array_equal(first, second)
        self.assertEqual((first.shape, first.dtype), ((3, DIM), np.float32))
        np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all(np.isfinite(first)))
        self.assertFalse(np.allclose(first[0], make_encoder(model_version="other-model").encode(["amber lantern"])[0]))
        self.assertEqual(HashingEncoder(DIM + 4).encode(["amber lantern"]).shape, (1, DIM + 4))


if __name__ == "__main__":
    unittest.main()
