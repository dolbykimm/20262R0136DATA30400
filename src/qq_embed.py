import argparse

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from common import OUT_DIR, load_all

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--q_len", type=int, default=512)
args = ap.parse_args()

catalog, train, test = load_all()
tok = AutoTokenizer.from_pretrained(args.ckpt)
model = AutoModel.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16).to("cuda").eval()


def review_text(q):
    rs = [r["text"] for r in q["reviews"]]
    per = max(200, 2400 // len(rs))
    return " [SEP] ".join(t[:per] for t in rs)


@torch.no_grad()
def embed(texts, bs=64):
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), np.float16)
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]
        b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=args.q_len, return_tensors="pt").to("cuda")
        h = model(**b).last_hidden_state.float()
        m = b["attention_mask"].unsqueeze(-1).float()
        out[idx] = F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy().astype(np.float16)
    return out


np.save(OUT_DIR / f"{args.tag}_qemb_train.npy", embed([review_text(q) for q in train]))
print("train done", flush=True)
np.save(OUT_DIR / f"{args.tag}_qemb_test.npy", embed([review_text(q) for q in test]))
print("test done", flush=True)
