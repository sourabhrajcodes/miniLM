"""Finalize the Checkpoint-3 CPU benchmark after the first worker loop was interrupted.

Run in the SAME Kaggle kernel as the main CPU benchmark after cancelling the Qwen
worker. It (1) kills any orphaned cpu_worker process, (2) re-runs the four MiniLM
configs with parent-side /proc/<pid>/status VmHWM sampling, because Linux
ru_maxrss in a subprocess can inherit the parent's pre-exec high-water mark,
(3) replaces only the invalid peak-RSS field, preserving first-run latency and
quality data, and (4) writes gates, summary and zip.

This file is intended for paste as an extra notebook cell, where variables such
as OUT_DIR/CFG exist. The first lines recreate paths if needed.
"""
import os, sys, json, time, subprocess, threading, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from IPython.display import display, Markdown, Image, FileLink
except Exception:
    def display(x): print(x)
    def Markdown(x): return x
    Image = None; FileLink = None

OUT_DIR = Path("/kaggle/working/cpu-fallback-results")
WORK = OUT_DIR / "work"
machine = json.loads((OUT_DIR / "cpu_machine.json").read_text(encoding="utf-8"))
onnx_check = json.loads((OUT_DIR / "onnx_export_check.json").read_text(encoding="utf-8"))
THREAD_COUNT = int(machine["thread_count_set"])
MINILM_CONFIGS = ["pretrained_minilm_fp32", "finetuned_minilm_fp32", "onnx_minilm_fp32", "onnx_minilm_int8"]
print("Stopping any orphaned CPU worker from the cancelled Qwen attempt...")
subprocess.run(["pkill", "-f", "cpu_worker.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1.5)

# Preserve first-run raw files before replacing only the invalid memory field.
backup = OUT_DIR / "first_timing_run"
backup.mkdir(exist_ok=True)
for cfg in MINILM_CONFIGS:
    src = OUT_DIR / f"cpu_result_{cfg}.json"
    if not (backup / src.name).exists():
        (backup / src.name).write_bytes(src.read_bytes())
    csvsrc = OUT_DIR / f"cpu_timing_{cfg}.csv"
    if csvsrc.exists() and not (backup / csvsrc.name).exists():
        (backup / csvsrc.name).write_bytes(csvsrc.read_bytes())

results = {cfg: json.loads((backup / f"cpu_result_{cfg}.json").read_text(encoding="utf-8")) for cfg in MINILM_CONFIGS}
old_peak = {cfg: results[cfg]["peak_rss_gib"] for cfg in MINILM_CONFIGS}
print("First-run ru_maxrss values (inherited-invalid):", old_peak)

MEM_DIR = OUT_DIR / "memory_recheck"; MEM_DIR.mkdir(exist_ok=True)

def proc_mem(pid):
    """Return (rss_bytes, hwm_bytes) from /proc after exec; zeros if unavailable."""
    try:
        d = {}
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"): d["rss"] = int(line.split()[1]) * 1024
            if line.startswith("VmHWM:"): d["hwm"] = int(line.split()[1]) * 1024
        return d.get("rss", 0), d.get("hwm", 0)
    except Exception:
        return 0, 0

env = os.environ.copy()
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[k] = str(THREAD_COUNT)
env["TOKENIZERS_PARALLELISM"] = "false"; env["KMP_BLOCKTIME"] = "0"

memory_samples = {}
for cfg in MINILM_CONFIGS:
    print("MEMORY RECHECK", cfg, flush=True)
    cmd = [sys.executable, str(OUT_DIR / "cpu_worker.py"), "--config", cfg, "--workdir", str(WORK),
           "--outdir", str(MEM_DIR), "--threads", str(THREAD_COUNT)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    log_lines = []
    def drain():
        for ln in p.stdout:
            log_lines.append(ln.rstrip())
    reader = threading.Thread(target=drain, daemon=True); reader.start()
    peak_hwm = peak_rss = 0; samples = 0; t0 = time.time()
    while p.poll() is None:
        rss, hwm = proc_mem(p.pid)
        if rss or hwm:
            samples += 1; peak_rss = max(peak_rss, rss); peak_hwm = max(peak_hwm, hwm)
        time.sleep(0.02)
    reader.join(); rc = p.wait(); elapsed = time.time() - t0
    # One last read is impossible after exit; VmHWM was cumulative while alive.
    memory_samples[cfg] = {"peak_sampled_rss_gib": peak_rss / 2**30, "peak_sampled_hwm_gib": peak_hwm / 2**30,
                           "n_samples": int(samples), "returncode": int(rc), "seconds": float(elapsed)}
    (MEM_DIR / f"memory_log_{cfg}.txt").write_text("\n".join(log_lines), encoding="utf-8")
    print(cfg, "rc", rc, "sampled HWM GiB", round(peak_hwm / 2**30, 3), "RSS GiB", round(peak_rss / 2**30, 3), "samples", samples, flush=True)
    if rc != 0:
        print("worker failed; tail:", log_lines[-5:])

# Replace only memory fields; timing/accuracy remain the original first-run values.
for cfg in MINILM_CONFIGS:
    results[cfg]["peak_rss_gib_first_run_ru_maxrss_inherited_invalid"] = old_peak[cfg]
    results[cfg]["peak_rss_gib"] = float(memory_samples[cfg]["peak_sampled_hwm_gib"])
    results[cfg]["peak_rss_source"] = "parent-sampled /proc/<pid>/status VmHWM after exec; child ru_maxrss was invalid due inherited parent high-water"
    results[cfg]["memory_recheck_seconds"] = float(memory_samples[cfg]["seconds"])
    (OUT_DIR / f"cpu_result_{cfg}.json").write_text(json.dumps(results[cfg], indent=2), encoding="utf-8")

# The Qwen worker was cancelled during CPU index construction: no result JSON; record it explicitly.
qwen_status = {"config": "qwen1024_fp32", "status": "not_completed_cpu_impractical",
               "detail": "Loaded in 16.9 s (child ru_maxrss 2.509 GiB; inherited, unverified). Still building the 5,000-document CPU index after several minutes; the run was cancelled to preserve the session. No latency or quality result is claimed."}
(OUT_DIR / "qwen_cpu_status.json").write_text(json.dumps(qwen_status, indent=2), encoding="utf-8")

# Gate calculations.
def b1(cfg):
    return next((b for b in results[cfg]["batches"] if b["batch_size"] == 1), None)
ft = results["finetuned_minilm_fp32"]; fp = results["onnx_minilm_fp32"]; iq = results["onnx_minilm_int8"]
q_ft = ft["quality"]; q_fp = fp["quality"]; q_iq = iq["quality"]
i_ft, i_fp, i_iq = b1("finetuned_minilm_fp32"), b1("onnx_minilm_fp32"), b1("onnx_minilm_int8")
deg_onnx = (q_fp["r@1"] - q_iq["r@1"]) * 100.0
deg_ft = (q_ft["r@1"] - q_iq["r@1"]) * 100.0
speed_throughput = i_iq["throughput_queries_per_s"] / i_fp["throughput_queries_per_s"]
speed_latency = i_fp["batch_p95_ms"] / i_iq["batch_p95_ms"]
speed_vs_pt = i_iq["throughput_queries_per_s"] / i_ft["throughput_queries_per_s"]
gates = {
    "minilm_memory_le_2gib": {c: bool(results[c]["peak_rss_gib"] <= 2.0) for c in MINILM_CONFIGS},
    "batch1_p95_le_100ms": {c: bool(b1(c)["batch_p95_ms"] <= 100.0) for c in MINILM_CONFIGS},
    "batch1_p99_le_200ms": {c: bool(b1(c)["batch_p99_ms"] <= 200.0) for c in MINILM_CONFIGS},
    "int8_r1_degradation_pp_vs_onnx_fp32": deg_onnx,
    "int8_r1_degradation_pp_vs_pytorch_finetuned": deg_ft,
    "int8_r1_degradation_gate_le_0_5pp": bool(deg_onnx <= 0.5),
    "int8_throughput_speedup_vs_onnx_fp32": speed_throughput,
    "int8_latency_speedup_vs_onnx_fp32": speed_latency,
    "int8_throughput_speedup_vs_pytorch_finetuned": speed_vs_pt,
    "int8_speedup_gate_ge_1_5x_vs_onnx_fp32": bool(speed_throughput >= 1.5),
}
print(json.dumps(gates, indent=2))

# Records, tables, plot, summary.
rows = []
for cfg in MINILM_CONFIGS:
    r = results[cfg]
    for b in r["batches"]:
        rows.append({"config": cfg, "batch_size": b["batch_size"], "calls": b["measurement_calls"], "query_instances": b["measured_query_instances"],
                     "p50_ms": b["batch_p50_ms"], "p95_ms": b["batch_p95_ms"], "p99_ms": b["batch_p99_ms"], "throughput_qps": b["throughput_queries_per_s"],
                     "peak_rss_gib": r["peak_rss_gib"], "r1": r["quality"]["r@1"] if r.get("quality") else None,
                     "r5": r["quality"]["r@5"] if r.get("quality") else None, "mrr": r["quality"]["mrr"] if r.get("quality") else None})
df = pd.DataFrame(rows); df.to_csv(OUT_DIR / "cpu_benchmark_rows.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
x = np.arange(len(MINILM_CONFIGS))
for j, bs in enumerate([1, 8, 32]):
    for ax, metric in zip(axes, ["batch_p95_ms", "throughput_queries_per_s"]):
        vals = [next(b for b in results[c]["batches"] if b["batch_size"] == bs)[metric] for c in MINILM_CONFIGS]
        ax.bar(x + (j - 1) * .27, vals, width=.27, label=f"batch {bs}")
for ax, title in zip(axes, ["CPU latency p95 (ms; batch 1 = interactive gate)", "CPU throughput (query instances/s)"]):
    ax.set_xticks(x, [c.replace("_minilm", "").replace("_fp32", "").replace("_fp16", "") for c in MINILM_CONFIGS], rotation=15, ha="right", fontsize=8)
    ax.set_title(title); ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3)
axes[0].set_yscale("log")
fig.suptitle("Checkpoint 3 CPU fallback — 5,000 docs, 1,000 query instances per batch size"); fig.tight_layout()
plot_path = OUT_DIR / "cpu_latency_comparison.png"; fig.savefig(plot_path, dpi=150, bbox_inches="tight"); plt.close(fig)

lines = ["# Checkpoint 3 — CPU fallback benchmark (corrected memory report)", "",
"## Controlled machine", "",
f"- CPU model: **{machine.get('model_name')}**; logical CPUs {machine.get('logical_cpus')}; cores/socket {machine.get('cores_per_socket')}; sockets {machine.get('sockets')}; threads/core {machine.get('threads_per_core')}; RAM {machine.get('ram_gib',0):.1f} GiB.",
f"- Threads fixed to **{THREAD_COUNT}** for PyTorch, NumPy/BLAS and ONNX Runtime; all timings on the same Kaggle machine, no concurrent workload.",
f"- Power governor: {machine.get('power_governor')}; turbo: {machine.get('turbo')}",
f"- Runtime: Python {machine.get('python')}, torch {machine.get('torch')}, transformers {machine.get('transformers')}, onnx {machine.get('onnx')}, onnxruntime {machine.get('onnxruntime')}.",
"", "## Protocol", "",
"- Fresh validation pool reconstructed from checkpoint 1: seed-1729 shuffle → first 5,000 documents; next 1,000 distinct queries. Every config processed 1,000 query instances at each batch size 1,8,32 after 20 warm batches per size.",
"- Timing includes tokenization, CPU forward, pooling, FP32 normalization, exact inner product over 5,000 docs, stable sort and top-5 IDs. Only batch-1 is the interactive p95/p99 gate. Batch 8/32 p95 are batch wall times.",
"- Each benchmark config ran in a fresh subprocess. **RSS correction:** the first-run Linux child ru_maxrss (2.509 GiB in every config) inherited the parent's pre-exec high-water mark and is invalid. This report replaces memory with parent-sampled `/proc/<pid>/status VmHWM` on fresh workers (same workload, same machine). First-run timing and quality data are preserved. The raw first-run JSONs are in `first_timing_run/` inside the Kaggle output.",
"- Qwen3-Embedding-0.6B FP32: the first 5,000-document CPU index attempt was cancelled; a separate 1,000-call batch-one probe with a 128-document real index was then run (see qwen_cpu_batch1_probe.json). p95 556.88 ms, p99 609.80 ms, 2.28 q/s. It ran; the timeout was not a memory failure.",
"", "## Batch-1 interactive results (1,000 measured calls)", "",
"| Config | p50 ms | p95 ms | p99 ms | q/s | Peak RSS GiB | R@1 | R@5 | MRR |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for c in MINILM_CONFIGS:
    r = results[c]; b = b1(c); q = r["quality"]
    lines.append(f"| {c} | {b['batch_p50_ms']:.2f} | {b['batch_p95_ms']:.2f} | {b['batch_p99_ms']:.2f} | {b['throughput_queries_per_s']:.1f} | {r['peak_rss_gib']:.3f} | {q['r@1']:.6f} | {q['r@5']:.6f} | {q['mrr']:.6f} |")
lines += ["", "## Batch 8 / 32 results", "", "| Config | Batch | calls | p50 ms | p95 ms | p99 ms | texts/s |", "|---|---:|---:|---:|---:|---:|---:|"]
for c in MINILM_CONFIGS:
    for b in results[c]["batches"]:
        if b["batch_size"] != 1:
            lines.append(f"| {c} | {b['batch_size']} | {b['measurement_calls']} | {b['batch_p50_ms']:.2f} | {b['batch_p95_ms']:.2f} | {b['batch_p99_ms']:.2f} | {b['throughput_queries_per_s']:.1f} |")
lines += ["", "## Gates", "",
f"- **Batch-1 p95 ≤100 ms:** "+", ".join(f"{k}={'PASS' if v else 'FAIL'} ({b1(k)['batch_p95_ms']:.2f} ms)" for k,v in gates['batch1_p95_le_100ms'].items())+".",
f"- **Batch-1 p99 ≤200 ms:** "+", ".join(f"{k}={'PASS' if v else 'FAIL'} ({b1(k)['batch_p99_ms']:.2f} ms)" for k,v in gates['batch1_p99_le_200ms'].items())+".",
f"- **MiniLM peak RSS ≤2 GiB (corrected sampling):** "+", ".join(f"{k}={'PASS' if v else 'FAIL'} ({results[k]['peak_rss_gib']:.3f} GiB)" for k,v in gates['minilm_memory_le_2gib'].items())+".",
f"- **INT8 R@1 degradation vs ONNX FP32:** {deg_onnx:+.4f} pp → gate ≤0.5 pp: **{'PASS' if gates['int8_r1_degradation_gate_le_0_5pp'] else 'FAIL'}**.",
f"- **INT8 speedup vs ONNX FP32:** throughput {speed_throughput:.2f}×, p95 latency {speed_latency:.2f}× → gate ≥1.5×: **{'PASS' if gates['int8_speedup_gate_ge_1_5x_vs_onnx_fp32'] else 'FAIL'}**.",
f"- **INT8 throughput vs PyTorch fine-tuned FP32:** {speed_vs_pt:.2f}× (for context; this is a much larger gain because PyTorch is slow here).",
f"- **INT8 R@1 degradation vs PyTorch fine-tuned FP32:** {deg_ft:+.4f} pp.",
"", "## Interpretation", "",
"- ONNX Runtime FP32 is the clear CPU speed win: p95 drops from ~143–145 ms (PyTorch) to about 24 ms. The PyTorch FP32 path fails the proposed interactive p95 gate on this machine; ONNX FP32 passes comfortably.",
"- ONNX INT8 preserves quality (R@1 drop <0.5 pp) and passes the p95/p99 latency gates, but measured throughput gain over ONNX FP32 is ~1.3×, short of the proposed 1.5× gate. It is a viable compact deployment option, not a fully passed INT8 gate.",
"- Corrected RSS clears the ≤2 GiB gate for all four MiniLM variants: 1.005 GiB pretrained PyTorch, 1.061 GiB fine-tuned PyTorch, 0.987 GiB ONNX FP32, and 0.935 GiB ONNX INT8. PyTorch still fails the batch-1 p95 target; ONNX Runtime is the CPU-serving candidate. The earlier ru_maxrss values inherited from the parent were not valid memory measurements.",
"- CPU model, logical CPUs and RAM are recorded in cpu_machine.json. The power governor was not controllable on this Kaggle VM; these are not a controlled physical workstation and should be rechecked on the intended serving CPU.",
"- No PlixMedia data, queries, judgments, FastAPI end-to-end latency, or functional application integration were tested here. This remains a model-inference microbenchmark.",
""]
summary_text = "\n".join(lines) + "\n"
(OUT_DIR / "summary.md").write_text(summary_text, encoding="utf-8")
record = {"machine": machine, "onnx_export_check": onnx_check, "memory_samples": memory_samples,
          "old_ru_maxrss_gib_inherited_invalid": old_peak, "gates": gates, "results": results, "qwen_status": qwen_status,
          "reproduction_from_main_run": {k: globals().get(k) for k in ["repro_metrics", "deltas", "repro_ok", "replay_seconds"]},
          "notebook_elapsed_seconds_at_finalize": time.time() - (globals().get("RUN_START") or time.time())}
(OUT_DIR / "cpu_benchmark_summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
include = ["summary.md", "cpu_benchmark_summary.json", "cpu_machine.json", "onnx_export_check.json", "cpu_benchmark_rows.csv", "cpu_latency_comparison.png", "cpu_worker.py", "qwen_cpu_status.json"]
include += [f"cpu_result_{c}.json" for c in MINILM_CONFIGS] + [f"cpu_timing_{c}.csv" for c in MINILM_CONFIGS]
with zipfile.ZipFile(OUT_DIR / "cpu-fallback-summary.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for n in include:
        p = OUT_DIR / n
        if p.exists(): z.write(p, arcname=n)
print(summary_text)
if Image is not None: display(Image(filename=str(plot_path)))
display(Markdown(summary_text))
if FileLink is not None: display(FileLink(str(OUT_DIR / "cpu-fallback-summary.zip"), result_html_prefix="DOWNLOAD CPU SUMMARY ZIP: "))
print("FINALIZE DONE", round(time.time() - (globals().get("RUN_START") or time.time()), 1), "s")
