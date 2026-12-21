# MiniLM · Local semantic search

Find a clip by describing it in your own words. This project studies how a small text encoder can rank existing captions, what went wrong during training, and how to run retrieval efficiently on a CPU or GPU.

[Read the illustrated report](reports/MiniLM-report.pdf) · [Browse the results](reports/MiniLM-report.md) · [Train the model](TRAINING.md) · [Explore the prototype](search-prototype/README.md)

![Keyword search matches words, MiniLM ranks related captions, and a generative assistant writes new text. The examples are illustrative.](docs/visuals/compare.png)

## Try a search

With Python 3.13 and a compatible PyTorch installation, run the following from a fresh environment. The first run downloads pretrained MiniLM. The four example captions are synthetic.

```bash
python -m pip install torch transformers==5.20.2
python tools/demo_search.py "Find a child running by the sea."
```

Change the query to “someone enjoying a story” and watch the ranking change. The numbers are cosine similarities, not probabilities. [Training instructions](TRAINING.md) show how to compare your own checkpoint with the pretrained model.

## What changed

![Original R@1 fell from 45.79% to 39.38% with JEPA, then reached 47.25% with contrastive training. CPU p95 fell from 143.17 ms to 24.08 ms with ONNX FP32.](docs/visuals/results.png)

- **Training.** Predicting another caption's embedding hurt ranking. Contrastive learning taught MiniLM to choose the relevant caption among distractors. The net improvement over pretrained was **1.46 percentage points** on the original gallery.
- **Replication.** Three seeds improved on a fresh gallery by **0.954 points on average**, missing our 1.00-point minimum. [Seed results](artifacts/roadmap-checkpoint1/extracted/summary.md)
- **Serving.** ONNX FP32 preserved measured recall and reduced CPU p95 by **83.2%** on a four-thread Xeon with 5,000 documents. INT8 was faster but lost top-five recall. [CPU measurements](artifacts/checkpoint3-cpu-fallback/extracted/summary.md)

### Compared with other search methods

Fresh COCO gallery, 9,997 captions. R@1 means the first result describes the same image. R@5 means at least one of the first five does. The timing column comes from a separate single-query T4 benchmark.

| Search method | R@1 | R@5 | GPU p95 |
|---|---:|---:|---:|
| BM25 keyword ranking | 31.65% | 53.32% | Unmeasured |
| Pretrained MiniLM | 46.07% | 68.68% | Unmeasured |
| Contrastive MiniLM, seed 42 | 47.01% | **69.89%** | **22.42 ms** |
| Qwen3-Embedding-0.6B, 1,024 dimensions | **47.62%** | 69.66% | 106.07 ms |

[Quality](artifacts/roadmap-checkpoint1/extracted/summary.md) · [GPU benchmark](artifacts/roadmap-checkpoint2a-latency/extracted/summary.md) · [Why keyword fusion failed](artifacts/roadmap-checkpoint2b-hybrid/extracted/summary.md)

Qwen here is an embedding model. These results measure retrieval and cannot establish chatbot intelligence, reasoning ability or text generation speed.

## Where this could go

![A future local pipeline would retrieve evidence with MiniLM, generate an answer with another model and verify its citations. Only retrieval has been benchmarked.](docs/visuals/roadmap.png)

**My long-term goal is to build a production-grade language model that runs locally on a GPU or CPU and aspires to the capabilities I associate with “GPT 6.3 Astra.”** This is an ambition. No capability parity has been tested or established.

The first application is searching captioned footage. Other possible uses include finding passages in local documents or retrieving evidence for a separate generative model. Raw video needs its own transcription, captioning or visual processing. The next experiment should compare a local generator with and without retrieval on the same questions, measuring correctness, citations, memory and response time. [Read the evaluation plan](reports/MiniLM-report.md#long-term-goal--a-local-generative-assistant).

## Repository map

| Location | What to explore |
|---|---|
| [TRAINING.md](TRAINING.md) | Environment, model and data revisions, training commands and verification |
| [Root notebooks](text-jepa-followup.ipynb) | Interactive experiments, including small smoke runs |
| [tools](tools/) | Training scripts, CPU demo, evaluation, ONNX export and diagnostics |
| [artifacts](artifacts/) | Extracted run records, plots, logs, metrics, manifests and executed notebook |
| [reports](reports/) | 13-page PDF, HTML, Markdown and PDF layout script |
| [docs](docs/) | Research design, original plans and README illustrations |
| [tests](tests/) | Domain evaluation and ONNX helper tests |
| [search-prototype](search-prototype/) | Experimental API, storage, UI and service tests |
| [retrieval-sprint](retrieval-sprint/) | Evaluation rules, empty templates and private pilot procedure |

**Scope.** Research prototype. No trained weights or customer records are bundled. The original encoder and COCO data are fetched from their upstream repositories. Check upstream terms before reuse. Keep real editor material outside Git. The app still needs end-to-end validation with the exported model and human evaluation.

[Explore the research decisions and proposed experiments](docs/research-notes.md)
