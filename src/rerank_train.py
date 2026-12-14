import argparse
import pickle
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import OUT_DIR, SEED, item_text, load_all, recall_at_k, set_seed, split_train, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="answerdotai/ModernBERT-base")
ap.add_argument("--tag", default="rerank_v1")
ap.add_argument("--cands", required=True, help="prefix of first-stage pkl files in OUT_DIR")
ap.add_argument("--pool", default="unseen")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--group", type=int, default=8)
ap.add_argument("--bs", type=int, default=4, help="queries per step (bs*group pairs)")
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--rerank_n", type=int, default=50)
ap.add_argument("--infer_bs", type=int, default=128)
ap.add_argument("--train_negs", default=None, help="prefix of OUT_DIR/<train_negs>_train_cands.pkl used as negative pool (default: BM25)")
ap.add_argument("--depths", nargs="+", type=int, default=None, help="also report val R@10 when only the top-d candidates are reranked")
ap.add_argument("--init_ckpt", default=None, help="start from this checkpoint (with --epochs 0: inference only)")
ap.add_argument("--reuse_ce", default=None, help="tag of an earlier *_ce.pkl (same pool, same checkpoint): copy its pair scores, score only new pairs")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
_skip = OUT_DIR / "skip_tags.txt"
if _skip.exists() and args.tag in _skip.read_text().split():
    print(f"skip: tag {args.tag} listed in {_skip}")
    raise SystemExit(0)

set_seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog])
id2idx = {c: i for i, c in enumerate(cat_ids)}
docs = [item_text(it, max_desc=1000) for it in catalog]
tr, va = split_train(train)
gold = {q["query_id"]: q["item_id"] for q in train}
qmap = {q["query_id"]: q for q in train + test}

import bm25s, Stemmer

stem = Stemmer.Stemmer("english")
tok = lambda t: bm25s.tokenize(t, stopwords="en", stemmer=stem, show_progress=False)
bm = bm25s.BM25()
bm.index(tok(docs), show_progress=False)
if args.smoke:
    tr = tr[:400]
neg_c, _ = bm.retrieve(tok([" ".join(r["text"] for r in q["reviews"]) for q in tr]), k=50, show_progress=False, n_threads=-1)

if args.train_negs:
    with open(OUT_DIR / f"{args.train_negs}_train_cands.pkl", "rb") as f:
        tn = pickle.load(f)
    tn_row = {qid: i for i, qid in enumerate(tn["query_ids"])}
    n_run = 0
    neg_c = list(neg_c)
    for k, q in enumerate(tr):
        if q["query_id"] not in tn_row:
            continue
        pos = id2idx[q["item_id"]]
        row = [int(c) for c in tn["cand"][tn_row[q["query_id"]]][:30] if c != pos and c < len(docs)]
        if len(row) >= args.group - 1:
            neg_c[k] = row
            n_run += 1
    print(f"train negatives from {args.train_negs}: {n_run}/{len(tr)} queries (rest BM25)", flush=True)

src_model = args.init_ckpt or args.model
tokzr = AutoTokenizer.from_pretrained(src_model)
model = AutoModelForSequenceClassification.from_pretrained(src_model, num_labels=1).to(dev)


def qtext(q, train_mode=False):
    rs = [r["text"] for r in q["reviews"]]
    if train_mode:
        random.shuffle(rs)
    return " | ".join(t[:300] for t in rs)


def score_pairs(qs, ds):
    b = tokzr(qs, ds, padding=True, truncation="longest_first", max_length=args.max_len, return_tensors="pt").to(dev)
    with torch.autocast(dev, dtype=amp, enabled=dev == "cuda"):
        return model(**b).logits.squeeze(-1).float()


opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = args.epochs * (len(tr) // args.bs) // args.accum
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), max(steps, 1))
model.train()
t0 = time.time()
for ep in range(args.epochs):
    order = list(range(len(tr)))
    random.shuffle(order)
    for s in range(0, len(order) - args.bs + 1, args.bs):
        qs, ds = [], []
        for i in order[s:s + args.bs]:
            q = tr[i]
            pos = id2idx[q["item_id"]]
            negs = [c for c in neg_c[i] if c != pos]
            negs = random.sample(negs[:30], args.group - 1)
            qt = qtext(q, True)
            for d in [pos] + negs:
                qs.append(qt); ds.append(docs[d])
        logits = score_pairs(qs, ds).view(args.bs, args.group)
        loss = F.cross_entropy(logits, torch.zeros(args.bs, dtype=torch.long, device=dev)) / args.accum
        loss.backward()
        if (s // args.bs + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        if (s // args.bs) % 200 == 0:
            print(f"ep{ep} {s}/{len(order)} loss={loss.item() * args.accum:.4f} {time.time() - t0:.0f}s", flush=True)
if args.epochs > 0:
    model.save_pretrained(OUT_DIR / f"{args.tag}_ckpt"); tokzr.save_pretrained(OUT_DIR / f"{args.tag}_ckpt")
if dev == "cuda":
    model.to(torch.bfloat16 if amp == torch.bfloat16 else torch.float16)


@torch.no_grad()
def rerank(split):
    model.eval()
    run = pickle.load(open(OUT_DIR / f"{args.cands}_{split}_{args.pool}.pkl", "rb"))
    qids, cand = run["query_ids"], run["cand"]
    if args.smoke:
        qids, cand = qids[:50], cand[:50]
    n = min(args.rerank_n, cand.shape[1])
    qtexts = [qtext(qmap[q]) for q in qids]
    pairs = [(qi, j) for qi in range(len(qids)) for j in range(n)]
    pairs.sort(key=lambda p: len(qtexts[p[0]]) + len(docs[cand[p[0]][p[1]]]))
    scores = np.zeros((len(qids), n), np.float32)
    if args.reuse_ce:
        old = pickle.load(open(OUT_DIR / f"{args.reuse_ce}_{split}_{args.pool}_ce.pkl", "rb"))
        orow = {q: i for i, q in enumerate(old["query_ids"])}
        known = {}
        for qi, q in enumerate(qids):
            ri = orow.get(q)
            if ri is None:
                continue
            m = {int(c): float(v) for c, v in zip(old["cand"][ri], old["ce"][ri])}
            for j in range(n):
                v = m.get(int(cand[qi][j]))
                if v is not None:
                    known[(qi, j)] = v
        for (qi, j), v in known.items():
            scores[qi, j] = v
        pairs = [p for p in pairs if p not in known]
        print(f"  reuse {args.reuse_ce}: copied {len(known)} pair scores, {len(pairs)} new pairs to score", flush=True)
    for s in range(0, len(pairs), args.infer_bs):
        chunk = pairs[s:s + args.infer_bs]
        out = score_pairs([qtexts[qi] for qi, _ in chunk], [docs[cand[qi][j]] for qi, j in chunk]).cpu().numpy()
        for (qi, j), v in zip(chunk, out):
            scores[qi, j] = v
        if s % (args.infer_bs * 500) == 0:
            print(f"  rerank {split} {s}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
    pickle.dump({"query_ids": qids, "cand": cand[:, :n], "ce": scores}, open(OUT_DIR / f"{args.tag}_{split}_{args.pool}_ce.pkl", "wb"))
    return qids, cand[:, :n], scores


def combine(cand, ce, alpha):
    z = (ce - ce.mean(1, keepdims=True)) / (ce.std(1, keepdims=True) + 1e-6)
    prior = 1.0 / (np.arange(cand.shape[1]) + 10.0)
    prior = (prior - prior.mean()) / prior.std()
    final = z + alpha * prior
    order = np.argsort(-final, axis=1)
    return np.take_along_axis(cand, order, 1)


qids, cand, ce = rerank("val")
g = [gold[q] for q in qids]
best = (None, -1)
for a in (0.0, 0.25, 0.5, 1.0, 2.0):
    r = recall_at_k([list(cat_ids[c]) for c in combine(cand, ce, a)], g)
    print(f"[val] alpha={a} R@10={r:.4f}")
    if r > best[1]:
        best = (a, r)
for d in args.depths or []:
    if d > cand.shape[1]:
        continue
    for a in (0.0, 0.25, 0.5, 1.0, 2.0):
        head = combine(cand[:, :d], ce[:, :d], a)
        full = np.concatenate([head, cand[:, d:]], axis=1)
        print(f"[val] depth={d} alpha={a} R@10={recall_at_k([list(cat_ids[c]) for c in full], g):.4f}")
print("first-stage R@10:", round(recall_at_k([list(cat_ids[c]) for c in cand], g), 4), "best:", best)
if not args.smoke:
    qids, cand, ce = rerank("test")
    write_submission(OUT_DIR / f"sub_{args.tag}_{args.pool}.csv", qids,
                     [list(cat_ids[c[:10]]) for c in combine(cand, ce, best[0])], cat_ids)
print("done", f"{time.time() - t0:.0f}s")
