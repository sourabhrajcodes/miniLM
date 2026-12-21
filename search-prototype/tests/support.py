"""Shared synthetic TEST_ONLY fixtures. No PlixMedia or production data is used."""

from __future__ import annotations

import atexit, shutil, unittest, uuid
from pathlib import Path

from search_app.encoder import HashingEncoder
from search_app.service import SearchService

TEST_TMP_ROOT = Path(__file__).resolve().parent / "_artifacts"
DIM, INDEX_VERSION = 32, "test-index-v1"
MODEL_VERSION, TOKENIZER_VERSION = "test-hash-model-v1", "test-hash-tokenizer-v1"


def make_encoder(**overrides) -> HashingEncoder:
    options = {"embedding_dim": DIM, "model_version": MODEL_VERSION, "tokenizer_version": TOKENIZER_VERSION, "max_length": 64}
    options.update(overrides)
    return HashingEncoder(**options)


def make_service(data_dir: Path, encoder=None, *, index_version: str = INDEX_VERSION) -> SearchService:
    return SearchService(data_dir, encoder or make_encoder(), index_version=index_version)


def _remove_tmp_root() -> None:
    try:
        TEST_TMP_ROOT.rmdir()
    except OSError:
        pass


atexit.register(_remove_tmp_root)


class TempDataCase(unittest.TestCase):
    """Each test gets a disposable in-project data directory (not tempfile.mkdtemp: its
    owner-only Windows DACL can block restricted-token test runners)."""

    def setUp(self) -> None:
        TEST_TMP_ROOT.mkdir(exist_ok=True)
        self._case_dir = TEST_TMP_ROOT / f"case-{uuid.uuid4().hex[:12]}"
        self._case_dir.mkdir()
        self.addCleanup(shutil.rmtree, self._case_dir, True)
        self.data_dir = self._case_dir / "data"
        self.encoder = make_encoder()
        self.service = make_service(self.data_dir, self.encoder)
