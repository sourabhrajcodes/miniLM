"""Rank synthetic captions on CPU using the original or locally trained MiniLM."""
import argparse
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query', nargs='?', default='Find a child running by the sea.')
    parser.add_argument('--checkpoint', type=Path, help='Directory created by --train-only')
    args = parser.parse_args()
    model_id = 'sentence-transformers/all-MiniLM-L6-v2'
    rev = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    model = AutoModel.from_pretrained(model_id, revision=rev).eval()
    if args.checkpoint:
        tok = AutoTokenizer.from_pretrained(args.checkpoint / 'minilm_tokenizer')
        state = torch.load(args.checkpoint / 'minilm_seed42_encoder_state_dict.pt',
                           map_location='cpu', weights_only=True)
        model.load_state_dict({k.removeprefix('backbone.'): v for k,v in state.items()})
    captions = ['A kid jogs on a beach.', 'A train crosses a bridge.',
                'A child reads a book indoors.', 'Waves break against rocks.']
    batch = tok([args.query]+captions, padding=True, truncation=True,
                max_length=64, return_tensors='pt')
    with torch.inference_mode():
        mask = batch.attention_mask.unsqueeze(-1).float()
        hidden = model(**batch).last_hidden_state.float()
        vectors = torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1), dim=1)
        scores = vectors[1:] @ vectors[0]
    print('Fine-tuned' if args.checkpoint else 'Pretrained', '|', args.query)
    for i in scores.argsort(descending=True).tolist():
        print(f'{scores[i].item():.4f}  {captions[i]}')

if __name__ == '__main__':
    main()
