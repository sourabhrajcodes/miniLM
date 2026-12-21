"""Continue the Qwen CPU batch-one probe from 700 to 1,000 measured calls.

Run in the SAME live Kaggle kernel immediately after qwen_cpu_batch1_probe.py.
It uses the still-loaded Qwen model, small 128-doc index and `lat` list.
"""
from pathlib import Path
import json, time
import numpy as np

OUT = Path("/kaggle/working")
res = json.loads((OUT / "qwen_cpu_batch1_probe.json").read_text(encoding="utf-8"))
assert len(lat) == res["measured_calls"] == 700, (len(lat), res["measured_calls"])
t_cont = time.time()
for i in range(len(lat), 1000):
    ms, ids = timed_call(all_queries[i])
    lat.append(ms)
    if (i + 1) % 25 == 0:
        print("continued query", i + 1, "latency_ms", round(ms, 1),
              "elapsed", round(time.time() - t_cont, 1), "s", flush=True)

a = np.asarray(lat, dtype=np.float64)
assert len(a) == 1000
res.update({"measured_calls": 1000, "distinct_queries": 1000, "threads": THREADS,
            "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "mean_ms": float(a.mean()), "min_ms": float(a.min()), "max_ms": float(a.max()),
            "throughput_qps": float(1000 / (a.sum() / 1000.0)),
            "continuation_seconds": float(time.time() - t_cont),
            "note": "First 700 measured in the first cell before a soft 300-second cap; remaining queries 700-999 measured immediately in this same live kernel/process. Combined: 1,000 distinct batch-one calls after 20 warmups.",
            "scope": "batch-one only, small 128-document real index; not directly comparable to the 5,000-doc MiniLM table. Load/index build excluded from query latency; exact top-5 search over 128 docs included."})
(OUT / "qwen_cpu_batch1_probe.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))

# Small archive and clickable link.
import zipfile
try:
    from IPython.display import FileLink, display
    display(FileLink(str(OUT / "qwen_cpu_batch1_probe.json"), result_html_prefix="QWEN CPU PROBE JSON: "))
except Exception:
    pass
zp = OUT / "qwen-cpu-batch1-probe.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(OUT / "qwen_cpu_batch1_probe.json", arcname="qwen_cpu_batch1_probe.json")
print("wrote", zp, zp.stat().st_size)
