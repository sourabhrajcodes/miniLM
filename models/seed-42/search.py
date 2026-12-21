"""Offline semantic search with the trained MiniLM FP32 graph."""
from pathlib import Path
import argparse
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="a child running by the sea")
    parser.add_argument("--file", type=Path, help="UTF-8 text file with one caption per line")
    args = parser.parse_args()
    texts = (args.file.read_text(encoding="utf-8-sig").splitlines() if args.file else
             ["A train passes through a tunnel.", "A kid jogs on a beach.",
              "A child reads a book indoors.", "Waves break against rocks."])
    texts = [t.strip() for t in texts if t.strip()]
    if not texts:
        parser.error("The file has no captions.")
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ROOT / "MiniLM-FP32.onnx"), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    def encode(lines):
        enc = tok.encode_batch(lines)
        return session.run(None, {
            "input_ids": np.asarray([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in enc], dtype=np.int64)
        })[0]
    index = np.vstack([encode(texts[i:i+32]) for i in range(0, len(texts), 32)])
    scores = index @ encode([args.query])[0]
    for i in np.argsort(-scores, kind="stable")[:5]:
        print(f"{scores[i]:.4f}  {texts[i]}")

if __name__ == "__main__":
    main()
