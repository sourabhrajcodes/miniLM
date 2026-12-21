# Train and verify MiniLM

For a standalone run, open [Train-MiniLM-Full-T4.ipynb](Train-MiniLM-Full-T4.ipynb) in Colab, choose a T4 GPU and run all cells. For inference without training, follow the [published model guide](models/seed-42/README.md).

This is fine-tuning a pretrained text encoder. Training and the historical benchmarks used a CUDA GPU. The saved encoder can run on a CPU. The CPU benchmark notebook itself begins with GPU training.

## 1. Set up a working copy

Use a Linux CUDA machine or a hosted T4 notebook with internet access. The archived timing run used Python 3.13.16, PyTorch 2.11.0+cu130 and a Tesla T4. These are recorded versions, not a guarantee of identical results across devices. The dependency list pins the main research libraries, not all transitive packages.

```bash
git clone https://github.com/sourabhrajcodes/miniLM.git
cd miniLM
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-train.txt
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Use a PyTorch build compatible with your driver if the historical build is unavailable. Record any differences. For CPU-only exploration use the README demo instead. On Windows activate a venv with `.venv\Scripts\Activate.ps1`. GPU reproduction is targeted at Linux.

The scripts download [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and [COCO captions](https://huggingface.co/datasets/sentence-transformers/coco-captions) at `bd2601822b9af9a41656d678ffbd5c80d81e276a`, pair configuration, train split. Image groups remain disjoint across project splits. Prior pretraining included COCO, so this is not evidence of generalization to unseen domains.

## 2. Check the pipeline

On Colab select a T4 and run [the small follow-up notebook](text-jepa-followup-smoke.ipynb) from top to bottom. Verify the executable setting `QUICK_RUN = True`. It exercises just 12 steps per arm. For the full original comparison use [the main notebook](text-jepa-followup.ipynb) with the flag false. Restart the runtime between experiments. Preserve outputs before the runtime shuts down.

## 3. Produce the seed-42 model

From the repository root in your CUDA environment run

```bash
python tools/text_jepa_latency_benchmark.py --train-only
```

This option in the Python script exits after replay, evaluation and export, before loading Qwen. The historical notebook continues to the full comparison. The recipe selects 40,000 training groups, draws 128 groups with two captions each per step, and fine-tunes only the top two transformer layers. It uses symmetric InfoNCE, 1,000 steps, maximum length 64, AdamW, learning rate 3e-6, weight decay 0.01 and 10% warmup. Masked mean pooling and L2 normalization produce 384-dimensional vectors.

Look in `retrieval-latency-results/` under the working directory, or under `/kaggle/working` or `/content` when present. Copy this directory before repeating a run.

| Output | Purpose |
|---|---|
| reproduction_check.json | Observed metrics, reference scores and differences |
| minilm_seed42_encoder_state_dict.pt | Complete encoder parameters for the demo |
| minilm_seed42_top2_state_dict.pt | Updated layers only, requires the correct base |
| minilm_tokenizer/ | Tokenizer files to keep with the model |
| minilm_checkpoint_manifest.json | Model identity, state hash and reload check |

The strict replay check targets R@1 0.470075, R@5 0.69889167 and MRR 0.57607626 within 0.000005 on 9,997 captions. The script stops before saving weights if it misses. Inspect the reproduction JSON, pinned inputs, GPU and library versions. Report divergences separately. Do not claim a successful replay by relaxing the tolerance. The reload check expects a maximum embedding difference below 0.000001.

## 4. Compare the two encoders on CPU

```bash
python tools/demo_search.py "a train over water"
python tools/demo_search.py "a train over water" --checkpoint retrieval-latency-results
```

Substitute the actual output directory on hosted runtimes. Both commands load the pinned base architecture from Hugging Face or cache. Cache the base and tokenizer first if working offline. Use only trusted weights. An example ranking is a sanity check, not a replacement for gallery evaluation.

## 5. Reproduce individual experiments

| Question | Entry point | Saved evidence |
|---|---|---|
| Why did predictive training fail? | [JEPA experiment](text-jepa-mini.ipynb) | [One epoch](artifacts/one-epoch-run/extracted/summary.md) and [three epochs](artifacts/text-jepa-mini-results/extracted/summary.md) |
| Does JEPA improve contrastive training? | [Matched follow-up](text-jepa-followup.ipynb) | [Comparison](artifacts/text-jepa-followup-results/extracted/summary.md) |
| Does the gain replicate? | [Three seeds and Qwen](text-jepa-roadmap-checkpoint1.ipynb) | [Fresh evaluation](artifacts/roadmap-checkpoint1/extracted/summary.md) |
| What is GPU latency? | [Full replay and timing](text-jepa-latency-benchmark.ipynb) | [GPU results](artifacts/roadmap-checkpoint2a-latency/extracted/summary.md) |
| Does BM25 fusion help? | [Hybrid experiment](text-jepa-hybrid-eval.ipynb) | [Fusion results](artifacts/roadmap-checkpoint2b-hybrid/extracted/summary.md) |
| How fast is CPU inference? | [CPU benchmark](text-jepa-cpu-benchmark.ipynb) | [Corrected memory and CPU results](artifacts/checkpoint3-cpu-fallback/extracted/summary.md) |

Run notebooks in separate clean sessions. For CPU export install `onnx` and `onnxruntime`. Review [the memory recheck](tools/cpu_memory_recheck.py) before interpreting the initial inherited memory readings. The separate [experimental packaging script](tools/checkpoint4_package_onnx.py) targets Kaggle GPU and writes `/kaggle/working/checkpoint4-minilm-seed42-onnx-fp32.zip`. Packaging and live API compatibility remain unverified. Follow the [prototype guide](search-prototype/README.md) in a separate environment.

## 6. Test and contribute

```bash
python -m unittest discover -s tests
(cd retrieval-sprint/kit && python -m unittest test_kit)
(cd search-prototype && python -m unittest discover -s tests -t .)
```

Install the prototype requirements for API tests. Check for skips. Keep private data, caches, credentials and model binaries out of commits. Record seed, software versions, hardware, gallery, timing boundaries and failed runs alongside successful results.

The PDF layout uses ReportLab and Windows Segoe UI fonts. Run `python build.py` from reports/ against the supplied Markdown structure. Its paragraph positions and chart values are curated for this release. Recheck them if the report changes. README graphics use Pillow and the same fonts via `python docs/visuals/draw.py`.
