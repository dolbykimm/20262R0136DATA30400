import argparse
import hashlib
import os
import pickle
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import OUT_DIR, SEED, item_text, load_all, set_seed, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="answerdotai/ModernBERT-large")
ap.add_argument("--tag", default="sce")
ap.add_argument("--seen_run", default="stack_full3")
ap.add_argument("--doc", default="meta_rev", choices=["meta_rev", "rev"], help="document = metadata + reviews, or reviews only")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--group", type=int, default=8)
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--accum", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--optim", default="adamw8bit", choices=["adamw", "fused", "adamw8bit"])
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--side_chars", type=int, default=900, help="character budget per review side (split evenly over its reviews)")
ap.add_argument("--meta_chars", type=int, default=300)
ap.add_argument("--neg_depth", type=int, default=30)
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--extra_qq", type=int, default=0, help="also score the top-N review-BM25 training-item neighbours not already in the --seen_run top-k")
ap.add_argument("--reuse", default=None, help="tag of an earlier *_seen_ce.pkl from the same checkpoint: copy its pair scores")
ap.add_argument("--out_tag", default=None, help="output tag (default --tag)")
ap.add_argument("--infer_bs", type=int, default=64)
ap.add_argument("--log_every", type=int, default=500)
ap.add_argument("--save_every", type=int, default=3200)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--skip_train", action="store_true")
ap.add_argument("--splits", nargs="+", default=["proxy", "val", "test"])
ap.add_argument("--mem_frac", type=float, default=0.85)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--init_from", default=None, help="start training from this tag's checkpoint (e.g. a second epoch)")
ap.add_argument("--p_null", type=float, default=0.5, help="share of training groups with the positive removed; target = an extra null logit fixed at 0")
ap.add_argument("--max_steps", type=int, default=0, help="stop after this many micro-steps (pilot); resume continues the same plan")
ap.add_argument("--plan_seed", type=int, default=0, help="offset for the training-plan RNG (different review splits/negatives)")
ap.add_argument("--part_every", type=int, default=300, help="scoring batches between partial-pkl saves (crash resume)")
args = ap.parse_args()
_TDEV = os.environ.get("SCE_TEST_DEV", "cuda"); _TN = int(os.environ.get("SCE_TEST_N", "0") or 0)
_CRASH_B = int(os.environ.get("SCE_TEST_CRASH_BATCH", "0") or 0); _CRASH_S = int(os.environ.get("SCE_TEST_CRASH_STEP", "0") or 0)
_CRASH_SAVE = int(os.environ.get("SCE_TEST_CRASH_SAVE", "0") or 0); _NO_RENAME = os.environ.get("SCE_TEST_NO_RENAME", "") == "1"

set_seed(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
dev = _TDEV
if args.mem_frac < 1 and dev == "cuda":
    torch.cuda.set_per_process_memory_fraction(args.mem_frac)
catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}
meta = [item_text(it, max_desc=args.meta_chars)[:args.meta_chars] for it in catalog]
tr, va = split_train(train)
sv = np.zeros(len(cat_ids), bool); sv[[id2idx[q["item_id"]] for q in tr]] = True
st = np.zeros(len(cat_ids), bool); st[[id2idx[q["item_id"]] for q in train]] = True
rec = {id2idx[q["item_id"]]: [r["text"] for r in q["reviews"]] for q in train}
qmap = {q["query_id"]: q for q in train + test}
gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
qq = pickle.load(open(OUT_DIR / "qq_bm25.pkl", "rb"))


def side(texts):
    per = max(80, args.side_chars // max(1, len(texts)))
    return " | ".join(t[:per] for t in texts)


def doc(item, texts):
    return side(texts) if args.doc == "rev" else meta[item] + " || " + side(texts)


def neighbours(qid, own, mask, depth):
    d = qq.get(qid, {})
    return [i for i, _ in sorted(d.items(), key=lambda kv: -kv[1]) if mask[i] and i != own][:depth]


tr_items = [id2idx[q["item_id"]] for q in tr]
neg_pool = [neighbours(q["query_id"], it, sv, args.neg_depth) for q, it in zip(tr, tr_items)]
if args.smoke:
    tr = tr[:256]; tr_items = tr_items[:256]; neg_pool = neg_pool[:256]; args.save_every = 10 ** 9; args.log_every = 20
if _TN:
    tr = tr[:_TN]; tr_items = tr_items[:_TN]; neg_pool = neg_pool[:_TN]
print(f"train items {len(tr)}, neg pool median {int(np.median([len(n) for n in neg_pool]))}", flush=True)

ckdir = OUT_DIR / f"{args.tag}_ckpt"
state_path = OUT_DIR / f"{args.tag}_state.pt"
ck_new = OUT_DIR / f"{args.tag}_ckpt.new"; ck_old = OUT_DIR / f"{args.tag}_ckpt.old"
MARK = "ckpt_step.txt"


def replace_file(tmp, dst):
    for i in range(5):
        try:
            os.replace(tmp, dst); return
        except PermissionError:
            time.sleep(1 + i)
    os.replace(tmp, dst)


def rename_dir(a, b):
    if _NO_RENAME:
        raise PermissionError("SCE_TEST_NO_RENAME")
    for i in range(6):
        try:
            os.rename(a, b); return
        except PermissionError:
            time.sleep(1 + i)
    os.rename(a, b)


def state_tmp(step):
    return state_path.with_name(f"{state_path.name}.s{step}.tmp")


def ckpt_step(d):
    try:
        return int((d / MARK).read_text())
    except (OSError, ValueError):
        return None


def finish_swap(step):
    shutil.rmtree(ck_old, ignore_errors=True)
    try:
        if ckdir.exists():
            rename_dir(ckdir, ck_old)
        rename_dir(ck_new, ckdir)
    except PermissionError as e:
        print(f"WARN checkpoint dir rename failed ({e}) -> in-place copy", flush=True)
        ckdir.mkdir(exist_ok=True); (ckdir / MARK).unlink(missing_ok=True)
        for f in ck_new.iterdir():
            if f.name != MARK:
                shutil.copyfile(f, ckdir / f.name)
        (ckdir / MARK).write_text(str(step))
        shutil.rmtree(ck_new, ignore_errors=True)
    replace_file(state_tmp(step), state_path)
    shutil.rmtree(ck_old, ignore_errors=True)


def ckpt_recover():
    n, c = ckpt_step(ck_new), ckpt_step(ckdir)
    if n is not None and state_tmp(n).exists() and (c is None or n > c):
        print(f"ckpt recover: finishing the interrupted save of micro-step {n}", flush=True); finish_swap(n)
    elif not ckdir.exists() and ck_old.exists():
        print("ckpt recover: old checkpoint dir moved back", flush=True); rename_dir(ck_old, ckdir)
    c = ckpt_step(ckdir)
    if c is not None and state_tmp(c).exists():
        print(f"ckpt recover: state of micro-step {c} moved in", flush=True); replace_file(state_tmp(c), state_path)
    for f in state_path.parent.glob(state_path.name + ".s*.tmp"):
        f.unlink(missing_ok=True)
    if ckdir.exists():
        shutil.rmtree(ck_new, ignore_errors=True); shutil.rmtree(ck_old, ignore_errors=True)


if args.resume and not args.skip_train:
    ckpt_recover()
src = str(ckdir) if (args.skip_train or (args.resume and state_path.exists())) else (str(OUT_DIR / f"{args.init_from}_ckpt") if args.init_from else args.model)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=1).to(dev)


def score(qs, ds):
    b = tok(qs, ds, padding=True, truncation="longest_first", max_length=args.max_len, return_tensors="pt").to(dev)
    with torch.autocast(dev, dtype=torch.bfloat16):
        return model(**b).logits.squeeze(-1).float()


def dump_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    replace_file(tmp, path)


t0 = time.time()
if not args.skip_train and args.epochs > 0:
    model.gradient_checkpointing_enable()
    model.train()
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=args.optim == "fused")
    rng = random.Random(SEED + args.plan_seed)
    plan = []
    for ep in range(args.epochs):
        order = list(range(len(tr))); rng.shuffle(order)
        for s in range(0, len(order) - args.bs + 1, args.bs):
            mb = []
            for i in order[s:s + args.bs]:
                kq = rng.choice([2, 3])
                perm = list(range(5)); rng.shuffle(perm)
                pool = neg_pool[i] if len(neg_pool[i]) >= args.group else neg_pool[i] + rng.sample([x for x in tr_items if x != tr_items[i]], args.group)
                is_null = rng.random() < args.p_null
                negs = rng.sample(pool[:max(args.neg_depth, args.group)], args.group - (0 if is_null else 1))
                neg_sub = [rng.sample(range(5), 5 - kq) for _ in negs]
                mb.append((i, perm[:kq], perm[kq:], negs, neg_sub, is_null))
            plan.append(mb)
    n_upd = len(plan) // args.accum
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * n_upd), max(1, n_upd))
    start = 0; resumed = False
    if args.resume and state_path.exists():
        stt = torch.load(state_path, weights_only=False)
        mk = ckpt_step(ckdir)
        if mk is not None and mk != stt["step"]:
            raise RuntimeError(f"{ckdir.name} holds micro-step {mk} but {state_path.name} micro-step {stt['step']}: inconsistent checkpoint, not resumed")
        opt.load_state_dict(stt["opt"]); sched.load_state_dict(stt["sched"]); start = stt["step"]; resumed = True
        print(f"resumed at micro-step {start}/{len(plan)}", flush=True)
        del stt
    saved_at = start if resumed else None

    def save_ckpt(step):
        global saved_at
        if step == saved_at:
            return
        shutil.rmtree(ck_new, ignore_errors=True); (ck_new / MARK).unlink(missing_ok=True)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, state_tmp(step))
        model.save_pretrained(ck_new); tok.save_pretrained(ck_new)
        (ck_new / (MARK + ".tmp")).write_text(str(step)); replace_file(ck_new / (MARK + ".tmp"), ck_new / MARK)
        if _CRASH_SAVE and step == _CRASH_SAVE:
            raise RuntimeError(f"SCE_TEST_CRASH_SAVE after the new checkpoint dir of micro-step {step}")
        finish_swap(step)
        saved_at = step

    run_loss = []
    done = start
    stop = start if (args.max_steps and start >= args.max_steps) else len(plan)
    if args.max_steps and stop == start:
        print(f"pilot stop at {start} (resumed after the stop: no training steps)", flush=True)
    for m in range(start, stop):
        if _CRASH_S and m == _CRASH_S:
            raise RuntimeError(f"SCE_TEST_CRASH_STEP at micro-step {m}")
        qs, ds = [], []
        tgt = []
        for i, qi, di, negs, neg_sub, is_null in plan[m]:
            it = tr_items[i]; R = rec[it]
            qt = side([R[j] for j in qi])
            if not is_null:
                qs.append(qt); ds.append(doc(it, [R[j] for j in di]))
            for n, sub in zip(negs, neg_sub):
                qs.append(qt); ds.append(doc(n, [rec[n][j] for j in sub]))
            tgt.append(args.group if is_null else 0)
        logits = score(qs, ds).view(len(plan[m]), args.group)
        if args.p_null > 0:
            logits = torch.cat([logits, torch.zeros(len(plan[m]), 1, device=dev)], 1)
        loss = F.cross_entropy(logits, torch.tensor(tgt, dtype=torch.long, device=dev)) / args.accum
        loss.backward(); run_loss.append(loss.item() * args.accum)
        if (m + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        done = m + 1
        if (m + 1) % args.log_every == 0:
            el = time.time() - t0
            print(f"step {m + 1}/{len(plan)} loss {np.mean(run_loss[-args.log_every:]):.4f} {el:.0f}s "
                  f"(eta {(len(plan) - m - 1) * el / (m + 1 - start) / 3600:.2f}h) mem {(torch.cuda.max_memory_allocated() if dev == 'cuda' else 0) / 2**30:.1f}G", flush=True)
        if (m + 1) % args.save_every == 0 and (m + 1) % args.accum == 0:
            save_ckpt(m + 1)
            print(f"checkpoint at {m + 1}", flush=True)
        if args.max_steps and m + 1 >= args.max_steps and (m + 1) % args.accum == 0:
            print(f"pilot stop at {m + 1}", flush=True); break
    save_ckpt(done)
    del opt, sched
    torch.cuda.empty_cache()
model.eval(); model.to(torch.bfloat16)


_wsig = None
_nbatch = 0


def weights_sig():
    global _wsig
    if _wsig is None:
        h = hashlib.md5()
        with torch.no_grad():
            for n, p in model.named_parameters():
                h.update(n.encode()); h.update(p.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
        _wsig = h.hexdigest()
    return _wsig


def drop_partial(part):
    try:
        part.unlink()
    except OSError:
        pass


@torch.no_grad()
def score_pairs(pairs, label, part=None, ctx=""):
    global _nbatch
    order = sorted(range(len(pairs)), key=lambda p: len(pairs[p][0]) + len(pairs[p][1]))
    out = np.zeros(len(pairs), np.float32)
    s0 = 0; sig = None
    if part is not None:
        h = hashlib.md5(f"{label}|{len(pairs)}|{args.max_len}|{args.doc}|{args.side_chars}|{args.meta_chars}|{ctx}|{weights_sig()}".encode())
        h.update(np.array([(len(a), len(b)) for a, b in pairs], np.int64).tobytes())
        sig = h.hexdigest()
        if part.exists():
            try:
                old = pickle.load(open(part, "rb"))
            except Exception as e:
                old = None; print(f"  {label}: partial unreadable ({type(e).__name__}) -> ignored", flush=True)
            if old is not None and old.get("sig") == sig and len(old["out"]) == len(pairs):
                s0, out = old["next"], old["out"]
                print(f"  {label}: resumed {s0}/{len(pairs)} pairs from partial (saved at infer_bs {old.get('bs', '?')}, now {args.infer_bs})", flush=True)
            elif old is not None:
                print(f"  {label}: partial signature differs (other weights/pairs/text flags) -> ignored", flush=True)
            del old
    nb = 0
    for s in range(s0, len(order), args.infer_bs):
        ch = order[s:s + args.infer_bs]
        out[ch] = score([pairs[p][0] for p in ch], [pairs[p][1] for p in ch]).cpu().numpy()
        if (s // args.infer_bs) % 500 == 0:
            print(f"  {label} {s}/{len(pairs)} pairs {time.time() - t0:.0f}s", flush=True)
        nb += 1
        if part is not None and nb % args.part_every == 0 and s + args.infer_bs < len(order):
            try:
                dump_atomic({"sig": sig, "next": s + args.infer_bs, "bs": args.infer_bs, "out": out}, part)
            except OSError as e:
                print(f"  {label}: partial save failed ({e}) -> continuing", flush=True)
        _nbatch += 1
        if _CRASH_B and _nbatch >= _CRASH_B:
            raise RuntimeError(f"SCE_TEST_CRASH_BATCH after {_nbatch} batches")
    return out


def run_proxy():
    rng = random.Random(SEED + 1)
    rows, pairs = [], []
    for q in (va[:60] if args.smoke else va)[:_TN or None]:
        it = id2idx[q["item_id"]]; R = rec[it]
        perm = list(range(5)); rng.shuffle(perm)
        negs = neighbours(q["query_id"], it, sv, 19)
        cands = [it] + negs
        qt = side([R[j] for j in perm[:3]])
        for c in cands:
            texts = [R[j] for j in perm[3:]] if c == it else [rec[c][j] for j in rng.sample(range(5), 2)]
            pairs.append((qt, doc(c, texts)))
        rows.append((q["query_id"], cands))
    part = OUT_DIR / f"{args.tag}_proxy_partial.pkl"
    sc = score_pairs(pairs, "proxy", part, hashlib.md5(repr(rows).encode()).hexdigest())
    k = 0; ranks, out = [], []
    for qid, cands in rows:
        s = sc[k:k + len(cands)]; k += len(cands)
        ranks.append(int((s > s[0]).sum())); out.append((qid, cands, s))
    ranks = np.array(ranks)
    print(f"proxy-seen (val items, 1 positive + 19 BM25 neighbours): CE R@1 {np.mean(ranks == 0):.4f} R@3 {np.mean(ranks < 3):.4f} "
          f"MRR {np.mean(1 / (ranks + 1)):.4f}; BM25 order R@1 = share of positives ranked first by BM25 is n/a (positive not in BM25 list)", flush=True)
    dump_atomic(out, OUT_DIR / f"{args.tag}_proxy.pkl"); drop_partial(part)
    return out


def run_split(split):
    run = pickle.load(open(OUT_DIR / f"{args.seen_run}_{split}_full.pkl", "rb"))
    mask = sv if split == "val" else st
    qids = list(run["query_ids"])
    if args.smoke:
        qids = qids[:40]
    if _TN:
        qids = qids[:_TN]
    W = args.k + args.extra_qq
    cand = np.full((len(qids), W), -1, np.int64)
    known = {}
    if args.reuse:
        old = pickle.load(open(OUT_DIR / f"{args.reuse}_{split}_seen_ce.pkl", "rb"))
        for q, c, e in zip(old["query_ids"], old["cand"], old["ce"]):
            for x, v in zip(c, e):
                if x >= 0:
                    known[(q, int(x))] = float(v)
    pairs, where = [], []
    ce = np.full((len(qids), W), -1e4, np.float32)
    n_new = 0
    dmemo = {}
    for a, q in enumerate(qids):
        c = [int(x) for x in run["cand"][a] if mask[x]][:args.k]
        if args.extra_qq:
            cs = set(c)
            c += [x for x in neighbours(q, -1, mask, 3 * args.extra_qq) if x not in cs][:args.extra_qq]
        cand[a, :len(c)] = c
        qt = side([r["text"] for r in qmap[q]["reviews"]])
        for j, x in enumerate(c):
            if (q, x) in known:
                ce[a, j] = known[(q, x)]
            else:
                d = dmemo.get(x)
                if d is None:
                    d = dmemo[x] = doc(x, rec[x])
                pairs.append((qt, d)); where.append((a, j)); n_new += 1
    print(f"{split}: {n_new} new pairs, {len(known)} reused", flush=True)
    part = OUT_DIR / f"{args.out_tag or args.tag}_{split}_seen_partial.pkl"
    ctx = hashlib.md5(("|".join(map(str, qids)) + f"|{args.seen_run}|{args.k}|{args.extra_qq}|{args.reuse}").encode() + cand.tobytes()
                      + np.array(where, np.int64).tobytes()).hexdigest()
    sc = score_pairs(pairs, split, part, ctx) if pairs else []
    for (a, j), v in zip(where, sc):
        ce[a, j] = v
    dump_atomic({"query_ids": qids, "cand": cand, "ce": ce}, OUT_DIR / f"{args.out_tag or args.tag}_{split}_seen_ce.pkl"); drop_partial(part)
    top = ce.max(1); top = top[top > -1e3]
    print(f"{split}: {len(qids)} queries, max seen-CE score quantiles 10/50/90 = "
          + " ".join(f"{np.percentile(top, p):.2f}" for p in (10, 50, 90)), flush=True)


proxy = None
for split in args.splits:
    if split == "proxy":
        proxy = run_proxy()
    else:
        run_split(split)
if proxy is not None:
    pos = np.array([s[0] for _, _, s in proxy]); neg = np.concatenate([s[1:] for _, _, s in proxy])
    print(f"proxy positive score quantiles 10/50/90 = {np.percentile(pos, 10):.2f} {np.percentile(pos, 50):.2f} {np.percentile(pos, 90):.2f}; "
          f"negatives 50/90/99 = {np.percentile(neg, 50):.2f} {np.percentile(neg, 90):.2f} {np.percentile(neg, 99):.2f}")
print("done", f"{time.time() - t0:.0f}s")
