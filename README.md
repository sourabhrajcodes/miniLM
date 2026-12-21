# MiniLM · Local semantic search

Find a clip by describing it in your own words. This project studies how a small text encoder can rank existing captions, what went wrong during training, and how to run retrieval efficiently on a CPU or GPU.

[Read the illustrated report](reports/MiniLM-report.pdf) · [Browse the results](reports/MiniLM-report.md) · [Train the model](TRAINING.md) · [Explore the prototype](search-prototype/README.md)

![Keyword search matches words, MiniLM ranks related captions, and a generative assistant writes new text. The examples are illustrative.](docs/visuals/compare.png)

## Run the trained model

[Full T4 notebook](Train-MiniLM-Full-T4.ipynb) · [Trained SafeTensors weights](models/seed-42/backbone/model.safetensors) · [ONNX FP32 graph](models/seed-42/MiniLM-FP32.onnx) · [Tokenizer](models/seed-42/tokenizer.json) · [Model guide and checksums](models/seed-42/README.md)

Open the notebook in Colab with a T4 GPU and select **Run all** to retrain. To search immediately with the published weights, run these commands from the repository root.

```bash
python -m pip install -r models/seed-42/requirements.txt
python models/seed-42/search.py "A child running by the sea"
```

The [full training run](artifacts/full-t4/metrics.json) reproduced the archived seed-42 retrieval scores after 1,000 steps. On the T4 gallery, R@1 improved from 46.07% to 47.01% and R@5 from 68.68% to 69.89%.

## Local CPU results on Snapdragon X

Native ONNX FP32 served **207.6 queries/s**, up from 53.7 for PyTorch x64. Peak process memory fell **55.2%**. Every backend returned the same ordered top five for all 9,997 evaluation captions.

![Three CPU backends compared on latency, throughput and peak memory](docs/visuals/snapdragon.png)

| CPU runtime | Median | p95 | p99 | Queries/s | Peak working set |
|---|---:|---:|---:|---:|---:|
| PyTorch x64 | 18.28 ms | 22.61 ms | 26.98 ms | 53.7 | 593.0 MiB |
| ONNX FP32 x64 | 5.82 ms | 8.00 ms | **9.31 ms** | 165.3 | 295.9 MiB |
| ONNX FP32 ARM64 | **4.43 ms** | **7.23 ms** | 9.88 ms | **207.6** | **265.8 MiB** |

**Matched comparison.** Both x64 runs used Windows emulation. Switching to ONNX within x64 cut p95 by 64.6%. The native result also reflects a change in architecture and runtime version. All three scored 46.9975% R@1, 69.8792% R@5 and 0.576040 MRR on CPU.

Timing used 1,000 single queries against 5,000 indexed captions with four inference threads. It excluded startup and indexing. The earlier Xeon benchmark below used different hardware. [Local measurements](artifacts/snapdragon/comparison.json) · [Method and raw timings](artifacts/snapdragon/README.md)

## Compare with the pretrained model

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

## How MiniLM could power a ChatGPT-like local assistant

![A future local pipeline would retrieve evidence with MiniLM, generate an answer with another model and verify its citations. Only retrieval has been benchmarked.](docs/visuals/roadmap.png)

MiniLM can help a local assistant answer questions about your files. It finds relevant text. A separate generative model writes the answer. More retrieval training alone cannot turn this encoder into a chatbot.

| If the system adds… | It could… | How to test it |
|---|---|---|
| Time-stamped captions and transcripts | Find the moment a speaker discusses a topic, even when the wording differs | Ask editors to verify the clip and timestamp |
| A local language model that reads MiniLM’s top results | Answer questions and link each claim to a source | Compare the same generator with and without retrieval |
| Conversation history and a fresh search for each follow-up | Handle “Show me the earlier take” without losing track of the scene | Test follow-ups, corrections and topic changes |
| Source checks and a way to decline unsupported requests | Flag missing evidence instead of inventing a clip | Include questions with no matching footage |
| A runtime tuned for a specific CPU or GPU | Run privately on a local machine | Disconnect the network and measure memory, time to first token and full response time |

**Could it match ChatGPT on a specific task?** Test both systems on the same unseen questions with the same source access. Have editors score answers without knowing which system produced them. A comparable score on clip search would support a claim about clip search alone. General reasoning, writing and coding require separate evaluations.

[Read the evaluation plan](reports/MiniLM-report.md#how-minilm-could-support-a-local-assistant).

## Repository map

| Location | What to explore |
|---|---|
| [TRAINING.md](TRAINING.md) | Environment, model and data revisions, training commands and verification |
| [Root notebooks](text-jepa-followup.ipynb) | Interactive experiments, including small smoke runs |
| [tools](tools/) | Training scripts, CPU demo, evaluation, ONNX export and diagnostics |
| [artifacts](artifacts/) | Extracted run records, plots, logs, metrics, manifests and executed notebook |
| [reports](reports/) | 14-page PDF, HTML, Markdown and PDF layout script |
| [docs](docs/) | Research design, original plans and README illustrations |
| [tests](tests/) | Domain evaluation and ONNX helper tests |
| [search-prototype](search-prototype/) | Experimental API, storage, UI and service tests |
| [retrieval-sprint](retrieval-sprint/) | Evaluation rules, empty templates and private pilot procedure |

**Scope.** Research prototype. The trained encoder is included. No customer records are bundled. Retraining downloads the original encoder and COCO data. Check upstream terms before reuse. Keep real editor material outside Git. The app still needs end-to-end validation with the exported model and human evaluation.

[Explore the research decisions and proposed experiments](docs/research-notes.md)
