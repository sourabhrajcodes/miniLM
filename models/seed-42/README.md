# MiniLM seed 42 · Caption retrieval

Fine-tuned from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) under [Apache 2.0](LICENSE). The project modified the top two transformer layers using 1,000 contrastive training steps on COCO caption pairs. The ONNX version also embeds the pooling and normalization operations. See the [training record](../../artifacts/full-t4/metrics.json) and [file hashes](SHA256SUMS).

## Offline CPU search

From this directory install dependencies once, then use the local graph and tokenizer. No network access is required for inference.

```bash
python -m pip install -r requirements.txt
python search.py "A child running by the sea"
python search.py "A train crossing a bridge" --file captions.txt
```

Use UTF-8 with one caption per line. The script builds an in-memory index for each invocation. The demo truncates inputs to 64 tokens. Scores are cosine similarities. The model processes English text, not raw video.

## PyTorch embeddings

Install PyTorch, Transformers and SafeTensors. Run the following from this directory. The raw backbone needs attention-mask-aware mean pooling and L2 normalization. The ONNX output already includes both.

```python
import torch
from tokenizers import Tokenizer
from transformers import AutoModel

tok = Tokenizer.from_file("tokenizer.json")
tok.enable_padding()
tok.enable_truncation(max_length=64)
model = AutoModel.from_pretrained("backbone", local_files_only=True).eval()
items = tok.encode_batch(["a child at the coast", "a kid on a beach"])
ids = torch.tensor([t.ids for t in items])
mask = torch.tensor([t.attention_mask for t in items])
with torch.inference_mode():
    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
    weights = mask.unsqueeze(-1).float()
    pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)
    vectors = torch.nn.functional.normalize(pooled, dim=1)
print(vectors.shape, float(vectors[0] @ vectors[1]))
```

The [export script](export_onnx.py) recreates MiniLM-FP32.onnx in the current directory using opset 17. Run in a scratch copy to preserve the published graph. The original export used torch 2.8.0+cpu, transformers 4.57.6 and onnx 1.19.1. Inputs are int64 input_ids and attention_mask with dynamic batch and length. Output shape is batch × 384. No optimizer state or private data is included.
