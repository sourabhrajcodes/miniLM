# MiniLM on Snapdragon X X1-26-100

Input checkpoint minilm-full-15144c5c, seed 42. The ONNX graph uses FP32, opset 17, dynamic batch and sequence dimensions, masked mean pooling and L2 normalization. The tokenizer runs outside the graph. Each output has 384 components.

## Local CPU results

| CPU runtime | Median ms | p95 ms | p99 ms | Queries/s | Median MiB | Peak MiB | R@1 | R@5 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch x64 2.8.0+cpu | 18.276 | 22.610 | 26.975 | 53.7 | 571.7 | 593.0 | 46.9975% | 69.8792% | 0.576040 |
| ONNX x64 1.31.0 | 5.818 | 7.997 | 9.313 | 165.3 | 276.0 | 295.9 | 46.9975% | 69.8792% | 0.576040 |
| ONNX ARM64 1.32.0 | 4.431 | 7.232 | 9.885 | 207.6 | 245.3 | 265.8 | 46.9975% | 69.8792% | 0.576040 |

ONNX x64 reduced p95 by 64.6% relative to PyTorch x64. Both ran under Windows x64 emulation with the same tokenizer and NumPy. Native ONNX changed architecture and library versions as well. Its 3.13× p95 speed ratio includes those changes.

## Accuracy checks

The same 9,997 COCO captions from 2,000 held-out image groups were embedded independently by each runtime, in batches of 32 with a 64-token limit. Each caption searches all others. The query itself is excluded. Results are averaged within image groups first. The same NumPy ranking code scores every backend. Near ties can change individual results even when rounded metrics agree.

Compared with PyTorch, x64 ONNX matched the first ID for 9,997 queries and the full ordered top five for 9,997. ARM64 matched the first ID for 9,997 queries and the full ordered top five for 9,997. The largest absolute differences in embedding components were 1.96e-07 and 2.46e-07, respectively.

## Timing and memory

One sequential pass per backend in a fresh process, four inference threads, CPU only. The separate validation pool uses seed 1729, 5,000 indexed captions and the next 1,000 for individual queries. The first 20 queries also warmed the runtime. Measured time includes tokenization (128-token cap), encoding, exact dot products, stable sorting and top-five selection. It excludes startup, index construction, storage and network. Throughput is the reciprocal of mean latency. The p95 is the 95th percentile. Background load and power settings were uncontrolled.

Median working set sampled every 25 queries. Peak is the Windows process high-water mark up through the last timed query, including imports, model load and indexing, before gallery evaluation. The PyTorch process includes Transformers. These are whole-process figures, not model-only allocations. One MiB is 1,048,576 bytes.

[Model and offline demo](../../models/seed-42/) · [PyTorch timings](torch-ms.csv) · [ONNX x64 timings](ort-ms.csv) · [ONNX ARM64 timings](native-ms.csv)
