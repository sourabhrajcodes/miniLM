# Test results — 2026-12-21

Environment: workspace Windows Python 3.12, NumPy available; FastAPI, httpx, FAISS, tokenizers and Streamlit were not available in this sandbox. Dependency installation was attempted but made no progress and was cancelled.

```text
python -m unittest discover -s tests -t . -v
Ran 10 tests in 1.893s
OK (skipped=3)
```

Seven service-level tests passed: candidate-level client isolation and shared scope; delete removes asset results and persists; encoder fallback/errors and hashing determinism; model/tokenizer/index version mismatch rejection; rebuild duration persistence; save/reload top-5 and restart consistency; upsert versions/scope/archived state.

Three API-level tests were skipped (`FastAPI TestClient unavailable`): CRUD/search/version headers/restart persistence, identity precedence and top-5 default, optional admin token. They remain unverified until FastAPI/httpx/Starlette are installed in a runnable environment. No real ONNX model was exercised through `OnnxEncoder` because the model/tokenizer were not bundled; the notebook's ONNX export/INT8 validation is separate evidence of the model artifact, not of this API integration.

This is prototype scaffolding, not a production-readiness claim.
