import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pickle
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import OUT_DIR, SEED, item_text, load_all, set_seed, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="answerdotai/ModernBERT-large")
ap.add_argument("--tag", default="cel")
ap.add_argument("--negs", default="mbl_v3", help="OUT_DIR/<negs>_train_cands.pkl")
ap.add_argument("--neg_depth", type=int, default=50)
ap.add_argument("--rank_run", default="stack_full5")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--group", type=int, default=8)
ap.add_argument("--bs", type=int, default=2, help="queries per micro-batch")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--optim", default="adamw8bit", choices=["adamw", "fused", "adamw8bit"], help="adamw8bit: bitsandbytes 8-bit states (fits a 12GB card without spilling)")
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--infer_bs", type=int, default=64)
ap.add_argument("--save_every", type=int, default=1500, help="micro-steps between resumable checkpoints")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--skip_train", action="store_true", help="load {tag}_ckpt and only rerank")
ap.add_argument("--splits", nargs="+", default=["val", "test"])
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--log_every", type=int, default=100)
ap.add_argument("--init_from", default=None, help="start training from OUT_DIR/<tag>_ckpt (second epoch)")
ap.add_argument("--p_null", type=float, default=0.5, help="share of training groups with the positive removed; target = an extra null logit fixed at 0")
ap.add_argument("--max_steps", type=int, default=0, help="stop after this many micro-steps (pilot); resume continues the same plan")
ap.add_argument("--plan_seed", type=int, default=0, help="offset for the training-plan RNG (new negatives/order)")
ap.add_argument("--warmup", type=float, default=0.06)
ap.add_argument("--max_queries", type=int, default=0, help="train on a random subset of this many training queries (time budget)")
ap.add_argument("--rev_chars", type=int, default=300, help="chars kept per review in the query text")
ap.add_argument("--rev_order", default="orig", choices=["orig", "rev", "rot2"], help="inference review order (TTA view)")
ap.add_argument("--out_tag", default=None, help="tag for the *_unseen_ce.pkl outputs (default --tag)")
args = ap.parse_args()

set_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.85)
catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}
docs = [item_text(it, max_desc=1000) for it in catalog]
tr, va = split_train(train)
sv = np.zeros(len(cat_ids), bool); sv[[id2idx[q["item_id"]] for q in tr]] = True
st = np.zeros(len(cat_ids), bool); st[[id2idx[q["item_id"]] for q in train]] = True
gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
qmap = {q["query_id"]: q for q in train + test}
if args.smoke:
    tr = tr[:256]; args.save_every = 10 ** 9
if args.max_queries and args.max_queries < len(tr):
    tr = random.Random(SEED + 7 + args.plan_seed).sample(tr, args.max_queries)
OTAG = args.out_tag or args.tag


def qtext(q, shuffle=False):
    rs = [r["text"] for r in q["reviews"]]
    if shuffle:
        random.shuffle(rs)
    elif args.rev_order == "rev":
        rs = rs[::-1]
    elif args.rev_order == "rot2":
        rs = rs[2:] + rs[:2]
    return " | ".join(t[:args.rev_chars] for t in rs)


tn = pickle.load(open(OUT_DIR / f"{args.negs}_train_cands.pkl", "rb"))
tn_row = {q: i for i, q in enumerate(tn["query_ids"])}
neg_pool = []
for q in tr:
    pos = id2idx[q["item_id"]]
    neg_pool.append([int(c) for c in tn["cand"][tn_row[q["query_id"]]][:args.neg_depth] if int(c) != pos])

ckdir = OUT_DIR / f"{args.tag}_ckpt"
state_path = OUT_DIR / f"{args.tag}_state.pt"
src = str(ckdir) if (args.skip_train or (args.resume and state_path.exists())) else (str(OUT_DIR / f"{args.init_from}_ckpt") if args.init_from else args.model)
tok = AutoTokenizer.from_pretrained(src)
_mk = dict(attn_implementation="sdpa") if os.environ.get("CE_SAFE_ATTN") else {}
model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1, **_mk).to(dev)
print("model config attn", getattr(model.config, "_attn_implementation", None), "compile", getattr(model.config, "reference_compile", None), flush=True)


def score(qs, ds):
    b = tok(qs, ds, padding=True, truncation="longest_first", max_length=args.max_len, return_tensors="pt").to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**b).logits.squeeze(-1).float()


t0 = time.time()
if not args.skip_train and args.epochs > 0:
    model.gradient_checkpointing_enable()
    model.train()
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=args.optim == "fused")
    n_micro = args.epochs * (len(tr) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * n_micro / args.accum), max(1, n_micro // args.accum))
    rng = random.Random(SEED + 1000 * args.plan_seed)
    plan = []
    for ep in range(args.epochs):
        order = list(range(len(tr))); rng.shuffle(order)
        for s in range(0, len(order) - args.bs + 1, args.bs):
            mb = []
            for i in order[s:s + args.bs]:
                is_null = rng.random() < args.p_null
                mb.append((i, rng.sample(neg_pool[i], args.group - (0 if is_null else 1)), rng.random(), is_null))
            plan.append(mb)
    start = 0
    if args.resume and state_path.exists():
        stt = torch.load(state_path, weights_only=False)
        opt.load_state_dict(stt["opt"]); sched.load_state_dict(stt["sched"]); start = stt["step"]
        print(f"resumed at micro-step {start}/{len(plan)}", flush=True)
    run_loss = []
    for m in range(start, len(plan)):
        qs, ds = [], []
        tgt = []
        for i, negs, r, is_null in plan[m]:
            random.seed(SEED * 1000003 + m + 7919 * args.plan_seed)
            qt = qtext(tr[i], True)
            for d in ([] if is_null else [id2idx[tr[i]["item_id"]]]) + negs:
                qs.append(qt); ds.append(docs[d])
            tgt.append(args.group if is_null else 0)
        logits = score(qs, ds).view(len(plan[m]), args.group)
        logits = torch.cat([logits, torch.zeros(len(plan[m]), 1, device=dev)], 1)
        loss = F.cross_entropy(logits, torch.tensor(tgt, dtype=torch.long, device=dev)) / args.accum
        loss.backward(); run_loss.append(loss.item() * args.accum)
        if (m + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (m + 1) % args.log_every == 0:
            el = time.time() - t0
            print(f"step {m + 1}/{len(plan)} loss {np.mean(run_loss[-args.log_every:]):.4f} {el:.0f}s "
                  f"(eta {(len(plan) - m - 1) * el / (m + 1 - start) / 3600:.2f}h) mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        if (m + 1) % args.save_every == 0 and (m + 1) % args.accum == 0:
            model.save_pretrained(ckdir); tok.save_pretrained(ckdir)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": m + 1}, state_path)
            print(f"checkpoint at {m + 1}", flush=True)
        if args.max_steps and m + 1 >= args.max_steps and (m + 1) % args.accum == 0:
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": m + 1}, state_path)
            print(f"pilot stop at {m + 1}", flush=True); break
    model.save_pretrained(ckdir); tok.save_pretrained(ckdir)
    del opt
    torch.cuda.empty_cache()
model.eval(); model.to(torch.bfloat16)


def zs(a):
    a = np.asarray(a, np.float64); return (a - a.mean()) / (a.std() + 1e-9)


def ukey(b, c, cc, beta):
    v = cc >= 0; out = np.full(len(cc), -1e9)
    out[v] = (0 if beta >= 1e5 else zs(b[v])) + (1 if beta >= 1e5 else beta) * zs(c[v])
    return out


@torch.no_grad()
def rerank(split):
    run = pickle.load(open(OUT_DIR / f"{args.rank_run}_{split}_full.pkl", "rb"))
    mask = sv if split == "val" else st
    qids = list(run["query_ids"])
    if args.smoke:
        qids = qids[:40]
    cand = np.full((len(qids), args.n), -1, np.int64); base = np.zeros((len(qids), args.n), np.float32)
    for k in range(len(qids)):
        c = np.asarray(run["cand"][k]); s = np.asarray(run["score"][k], np.float32)
        keep = ~mask[c]
        cu, su = c[keep][:args.n], s[keep][:args.n]
        cand[k, :len(cu)], base[k, :len(cu)] = cu, su
    part = OUT_DIR / f"{OTAG}_{split}_partial.pkl"
    ce = np.full((len(qids), args.n), np.nan, np.float32)
    if part.exists() and not args.smoke:
        old = pickle.load(open(part, "rb"))
        if old["query_ids"] == qids:
            ce = old["ce"]; print(f"  {split}: resumed {np.isfinite(ce).all(1).sum()} queries", flush=True)
    qt = [qtext(qmap[q]) for q in qids]
    ce[cand < 0] = -1e4
    pairs = [(a, j) for a in range(len(qids)) for j in range(args.n) if not np.isfinite(ce[a, j])]
    pairs.sort(key=lambda p: len(qt[p[0]]) + len(docs[cand[p]]))
    for s in range(0, len(pairs), args.infer_bs):
        ch = pairs[s:s + args.infer_bs]
        out = score([qt[a] for a, _ in ch], [docs[cand[a, j]] for a, j in ch]).cpu().numpy()
        for (a, j), v in zip(ch, out):
            ce[a, j] = v
        if (s // args.infer_bs) % 300 == 0:
            print(f"  {split} {s}/{len(pairs)} pairs {time.time() - t0:.0f}s", flush=True)
            if not args.smoke:
                pickle.dump({"query_ids": qids, "ce": ce}, open(part, "wb"))
    out = {"query_ids": qids, "cand": cand, "base": base, "ce": ce}
    pickle.dump(out, open(OUT_DIR / f"{OTAG}_{split}_unseen_ce.pkl", "wb"))
    return out


for split in args.splits:
    r = rerank(split)
    if split != "val":
        continue
    g = np.array([gold[q] for q in r["query_ids"]])
    hit = r["cand"] == g[:, None]
    print(f"val: answer inside unseen top-{args.n}: {hit.any(1).mean():.4f}")
    for beta in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 1e6):
        key = np.array([ukey(b, c, cc, beta) for b, c, cc in zip(r["base"], r["ce"], r["cand"])])
        order = np.argsort(-key, 1, kind="stable")
        rk = np.take_along_axis(hit, order, 1)
        msg = " ".join(f"R@{k} {rk[:, :k].any(1).mean():.4f}" for k in (1, 3, 5, 10))
        print(f"  beta {'ce-only' if beta > 1e5 else beta}: {msg}", flush=True)
print("done", f"{time.time() - t0:.0f}s")
