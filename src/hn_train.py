import argparse
import os
import math
import pickle
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import OUT_DIR, SEED, item_text, load_all, recall_at_k, set_seed, split_train, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="answerdotai/ModernBERT-base")
ap.add_argument("--tag", default="dense")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--temp", type=float, default=0.05)
ap.add_argument("--q_len", type=int, default=512)
ap.add_argument("--d_len", type=int, default=384)
ap.add_argument("--hard_negs", type=int, default=1)
ap.add_argument("--depth", type=int, default=200)
ap.add_argument("--neg_run", default=None, help="prefix of OUT_DIR/<neg_run>_train_cands.pkl used for hard negatives (default: BM25)")
ap.add_argument("--neg_lo", type=int, default=5)
ap.add_argument("--neg_hi", type=int, default=50)
ap.add_argument("--dump_train_cands", action="store_true", help="after training, save top-depth candidates for all train queries")
ap.add_argument("--full_train", action="store_true", help="train on all 20k (no validation) for the final model")
ap.add_argument("--grad_ckpt", action="store_true")
ap.add_argument("--expand_p", type=float, default=0.0,
                help="review expansion: docs of items that have a train record get '<title . store> reviews: ...' appended; "
                     "in training a query keeps 2-3 of its reviews and the rest expand its positive doc with this probability")
ap.add_argument("--rev_chars", type=int, default=240, help="chars per review inside an expanded doc")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--chunk", type=int, default=8, help="gradient-cache chunk size")
ap.add_argument("--skip_test", action="store_true")
ap.add_argument("--max_steps", type=int, default=0, help="timing run: stop after this many steps, no eval/save")
args = ap.parse_args()

set_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.75)
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

catalog, train, test = load_all()
if args.smoke:
    catalog = catalog[:3000]
    keep = {it["item_id"] for it in catalog}
    train = [q for q in train if q["item_id"] in keep][:600]
    test = test[:50]
    args.epochs, args.depth = 1, 50
cat_ids = np.array([it["item_id"] for it in catalog])
id2idx = {c: i for i, c in enumerate(cat_ids)}
docs = [item_text(it) for it in catalog]


def exp_doc(idx, revs):
    it = catalog[idx]
    head = " . ".join(p for p in [it.get("title") or "", it.get("store") or ""] if p)
    tail = " . ".join(p for p in [it.get("features") or "", (it.get("description") or "")[:600]] if p)
    return f"{head} . reviews: " + " | ".join(t[:args.rev_chars] for t in revs) + f" . {tail}"
tr, va = (train, []) if args.full_train else split_train(train, n_val=min(2000, len(train) // 5))

import bm25s, Stemmer

stem = Stemmer.Stemmer("english")
tok = lambda t: bm25s.tokenize(t, stopwords="en", stemmer=stem, show_progress=False)
bm = bm25s.BM25()
bm.index(tok(docs), show_progress=False)
cand, _ = bm.retrieve(tok([" ".join(r["text"] for r in q["reviews"]) for q in tr]), k=min(30, len(docs)),
                      show_progress=False, n_threads=4)
hard = [[c for c in row if c != id2idx[q["item_id"]]][:20] for row, q in zip(cand, tr)]
if args.neg_run:
    with open(OUT_DIR / f"{args.neg_run}_train_cands.pkl", "rb") as f:
        nr = pickle.load(f)
    nr_row = {qid: i for i, qid in enumerate(nr["query_ids"])}
    n_run = 0
    for k, q in enumerate(tr):
        if q["query_id"] not in nr_row:
            continue
        g = id2idx[q["item_id"]]
        row = [int(c) for c in nr["cand"][nr_row[q["query_id"]]][args.neg_lo:args.neg_hi + 1] if c != g and c < len(docs)]
        if row:
            hard[k] = row
            n_run += 1
    print(f"hard negatives from {args.neg_run}: {n_run}/{len(tr)} queries (rest BM25)", flush=True)

tokzr = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(dev)
if args.grad_ckpt:
    model.gradient_checkpointing_enable()


def encode(texts, max_len):
    b = tokzr(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
    with torch.autocast(dev, dtype=amp_dtype, enabled=dev == "cuda"):
        h = model(**b).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
    return F.normalize((h * m).sum(1) / m.sum(1), dim=-1).float()


def review_text(q, train_mode):
    rs = [r["text"] for r in q["reviews"]]
    if train_mode:
        rs = random.sample(rs, k=random.randint(3, 5))
    per = max(200, 2400 // len(rs))
    return " [SEP] ".join(t[:per] for t in rs)


tr_revs = {id2idx[q["item_id"]]: [r["text"] for r in q["reviews"]] for q in tr}


def rev_join(rs):
    per = max(200, 2400 // len(rs))
    return " [SEP] ".join(t[:per] for t in rs)


class TrainSet(Dataset):
    def __len__(self):
        return len(tr)

    def __getitem__(self, i):
        q = tr[i]
        negs = random.sample(hard[i], k=min(args.hard_negs, len(hard[i])))
        g = id2idx[q["item_id"]]
        if args.expand_p > 0 and random.random() < args.expand_p:
            rs = [r["text"] for r in q["reviews"]]
            random.shuffle(rs)
            kq = random.choice([2, 3])
            qtxt, pos = rev_join(rs[:kq]), exp_doc(g, rs[kq:])
        else:
            qtxt, pos = review_text(q, True), docs[g]
        nd = []
        for n in negs:
            if args.expand_p > 0 and n in tr_revs and random.random() < args.expand_p:
                nd.append(exp_doc(n, random.sample(tr_revs[n], k=random.choice([2, 3]))))
            else:
                nd.append(docs[n])
        return qtxt, pos, nd


def collate(b):
    return [x[0] for x in b], [x[1] for x in b], [n for x in b for n in x[2]]


@torch.no_grad()
def embed_all(texts, max_len, bs=128):
    model.eval()
    out = []
    order = np.argsort([len(t) for t in texts])
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]
        out.append(encode([texts[i] for i in idx], max_len).cpu())
    emb = torch.cat(out)
    res = torch.empty_like(emb)
    res[torch.as_tensor(order)] = emb
    model.train()
    return res


def retrieve(qemb, demb, mask=None, k=200):
    scores = qemb.to(dev) @ demb.to(dev).T
    if mask is not None:
        scores[:, ~torch.as_tensor(mask, device=dev)] = -1e4
    s, i = scores.topk(min(k, scores.shape[1]), dim=1)
    return i.cpu().numpy(), s.cpu().numpy()


def evaluate(tag):
    if not va:
        return None
    vdocs = [exp_doc(i, tr_revs[i]) if (args.expand_p > 0 and i in tr_revs) else d for i, d in enumerate(docs)]
    demb = embed_all(vdocs, args.d_len)
    qemb = embed_all([review_text(q, False) for q in va], args.q_len)
    gold = [q["item_id"] for q in va]
    if args.expand_p > 0:
        vi = [id2idx[q["item_id"]] for q in va]
        pd = embed_all([exp_doc(i, [r["text"] for r in q["reviews"][3:]]) for i, q in zip(vi, va)], args.d_len)
        demb2 = demb.clone(); demb2[torch.as_tensor(vi)] = pd
        q3 = embed_all([rev_join([r["text"] for r in q["reviews"][:3]]) for q in va], args.q_len)
        i3, _ = retrieve(q3, demb2, None, 200)
        r3 = [list(cat_ids[r]) for r in i3]
        demb3 = demb.clone()
        i0, _ = retrieve(q3, demb3, None, 200)
        r0 = [list(cat_ids[r]) for r in i0]
        print(f"[{tag}] pseudo-seen (3-review query) R@10 expanded {recall_at_k(r3, gold, 10):.4f} vs plain {recall_at_k(r0, gold, 10):.4f}"
              f" | R@100 {recall_at_k(r3, gold, 100):.4f} vs {recall_at_k(r0, gold, 100):.4f}", flush=True)
    torch.save({"doc": demb, "val": qemb, "val_query_ids": [q["query_id"] for q in va]}, OUT_DIR / f"{args.tag}_val_emb.pt")
    seen = np.zeros(len(cat_ids), bool)
    seen[[id2idx[q["item_id"]] for q in tr]] = True
    res = {}
    for pool, mask in (("full", None), ("unseen", ~seen)):
        i, s = retrieve(qemb, demb, mask, args.depth)
        ranked = [list(cat_ids[r]) for r in i]
        res[pool] = {f"R@{k}": round(recall_at_k(ranked, gold, k), 4) for k in (1, 10, 50, 100, 200)}
        with open(OUT_DIR / f"{args.tag}_val_{pool}.pkl", "wb") as f:
            pickle.dump({"query_ids": [q["query_id"] for q in va], "cand": i, "score": s}, f)
    print(f"[{tag}] {res}", flush=True)
    return res


loader = DataLoader(TrainSet(), batch_size=args.bs, shuffle=True, collate_fn=collate, drop_last=True,
                    generator=torch.Generator().manual_seed(SEED))
import bitsandbytes as bnb

opt = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
total = args.epochs * len(loader)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16 and dev == "cuda")

print(f"device={dev} model={args.model} train={len(tr)} val={len(va)} steps={total}", flush=True)
model.train()
t0 = time.time()
for ep in range(args.epochs):
    for step, (qs, pos, negs) in enumerate(loader):
        ds, C = pos + negs, args.chunk
        with torch.no_grad():
            q = torch.cat([encode(qs[i:i + C], args.q_len) for i in range(0, len(qs), C)])
            d = torch.cat([encode(ds[i:i + C], args.d_len) for i in range(0, len(ds), C)])
        q.requires_grad_(True)
        d.requires_grad_(True)
        logits = q @ d.T / args.temp
        loss = F.cross_entropy(logits, torch.arange(len(qs), device=dev))
        opt.zero_grad()
        loss.backward()
        for texts, reps, L in ((qs, q, args.q_len), (ds, d, args.d_len)):
            for i in range(0, len(texts), C):
                (encode(texts[i:i + C], L) * reps.grad[i:i + C]).sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0 or (args.max_steps and step < 20):
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0
            print(f"ep{ep} step{step}/{len(loader)} loss={loss.item():.4f} {time.time() - t0:.0f}s peak {mem:.2f}GB", flush=True)
        if args.max_steps and step + 1 >= args.max_steps:
            print(f"timing: {(time.time() - t0) / args.max_steps:.2f}s/step incl. warm-up; 1 epoch = {len(loader)} steps", flush=True)
            os._exit(0)
    if ep == args.epochs - 1:
        evaluate(f"epoch{ep}")
    model.save_pretrained(OUT_DIR / f"{args.tag}_ckpt")
    tokzr.save_pretrained(OUT_DIR / f"{args.tag}_ckpt")

if args.skip_test:
    print("done (no test encoding)", f"{time.time() - t0:.0f}s", flush=True)
    os._exit(0)
all_revs = {id2idx[q["item_id"]]: [r["text"] for r in q["reviews"]] for q in train if q["item_id"] in id2idx}
demb = embed_all([exp_doc(i, all_revs[i]) if (args.expand_p > 0 and i in all_revs) else d for i, d in enumerate(docs)], args.d_len)
qemb = embed_all([review_text(q, False) for q in test], args.q_len)
seen_all = np.zeros(len(cat_ids), bool)
seen_all[[id2idx[q["item_id"]] for q in train if q["item_id"] in id2idx]] = True
torch.save({"doc": demb, "test": qemb}, OUT_DIR / f"{args.tag}_emb.pt")
for pool, mask in (("full", None), ("unseen", ~seen_all)):
    i, s = retrieve(qemb, demb, mask, args.depth)
    with open(OUT_DIR / f"{args.tag}_test_{pool}.pkl", "wb") as f:
        pickle.dump({"query_ids": [q["query_id"] for q in test], "cand": i, "score": s}, f)
    if not args.smoke:
        write_submission(OUT_DIR / f"sub_{args.tag}_{pool}.csv", [q["query_id"] for q in test],
                         [list(cat_ids[r[:10]]) for r in i], cat_ids)
if args.dump_train_cands:
    qemb_tr = embed_all([review_text(q, False) for q in train], args.q_len)
    i, s = retrieve(qemb_tr, demb, None, args.depth)
    with open(OUT_DIR / f"{args.tag}_train_cands.pkl", "wb") as f:
        pickle.dump({"query_ids": [q["query_id"] for q in train], "cand": i, "score": s}, f)
print("done", f"{time.time() - t0:.0f}s")
os._exit(0)
