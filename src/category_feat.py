import argparse
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from common import DATA_DIR, OUT_DIR, item_text, load_all, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="v1")
ap.add_argument("--full_train", action="store_true")
ap.add_argument("--max_features", type=int, default=300000)
ap.add_argument("--alpha", type=float, default=2e-6)
ap.add_argument("--q_alpha", type=float, default=2e-5)
ap.add_argument("--max_q_chars", type=int, default=20000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
t0 = time.time()

catalog, train, test = load_all()
cat_ids = [it["item_id"] for it in catalog]
id2idx = {c: i for i, c in enumerate(cat_ids)}
with open(DATA_DIR / "category_taxonomy.txt", encoding="utf-8") as f:
    leaves = [l.strip() for l in f if l.strip()]
leaf_idx = {l: i for i, l in enumerate(leaves)}
tops = sorted({l.split(" > ")[0] for l in leaves})
top_idx = {t: i for i, t in enumerate(tops)}
leaf2top = np.array([top_idx[l.split(" > ")[0]] for l in leaves])
print(f"{len(leaves)} leaves, {len(tops)} top-level categories")

if args.full_train:
    tr_q, va_q = train, []
else:
    tr_q, va_q = split_train(train)


def qtext(q):
    return " ".join(r["text"] for r in q["reviews"])[:args.max_q_chars]


def fit_proba(Xtr, ylab, n_cls, alpha):
    clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=15, tol=None, n_jobs=-1, random_state=args.seed)
    clf.fit(Xtr, ylab)
    cols = clf.classes_

    def pred(X, bs=5000):
        out = np.zeros((X.shape[0], n_cls), np.float32)
        for s in range(0, X.shape[0], bs):
            p = clf.predict_proba(X[s:s + bs])
            p = p / np.maximum(p.sum(1, keepdims=True), 1e-9)
            out[s:s + bs][:, cols] = p
        return out
    return pred


def topk_acc(P, y, k):
    top = np.argsort(-P, 1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


def top_from_leaf(Pl):
    out = np.zeros((Pl.shape[0], len(tops)), np.float32)
    for t in range(len(tops)):
        out[:, t] = Pl[:, leaf2top == t].sum(1)
    return out


gold_items = {}
for q in tr_q:
    gold_items[q["item_id"]] = q["category_path"]
gi = list(gold_items)
y_leaf = np.array([leaf_idx[gold_items[i]] for i in gi])
y_top = leaf2top[y_leaf]
print(f"item classifier: {len(gi)} unique gold items from {len(tr_q)} training queries")
texts_all = [item_text(it) for it in catalog]
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=args.max_features, dtype=np.float32)
vec.fit([texts_all[id2idx[i]] for i in gi])
Xall = vec.transform(texts_all)
Xtr = Xall[[id2idx[i] for i in gi]]
print(f"item tfidf {Xall.shape} ({time.time() - t0:.0f}s)")
pred_l = fit_proba(Xtr, y_leaf, len(leaves), args.alpha)
item_leaf = pred_l(Xall)
item_top = top_from_leaf(item_leaf)
pred_t = fit_proba(Xtr, y_top, len(tops), args.alpha)
item_top_direct = pred_t(Xall)
print(f"item classifiers trained ({time.time() - t0:.0f}s)")

qvec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_features=args.max_features, dtype=np.float32)
Xq_tr = qvec.fit_transform([qtext(q) for q in tr_q])
yq_leaf = np.array([leaf_idx[q["category_path"]] for q in tr_q])
yq_top = leaf2top[yq_leaf]
qpl = fit_proba(Xq_tr, yq_leaf, len(leaves), args.q_alpha)
qpt = fit_proba(Xq_tr, yq_top, len(tops), args.q_alpha)
print(f"query classifiers trained ({time.time() - t0:.0f}s)")


def qpredict(qs):
    X = qvec.transform([qtext(q) for q in qs])
    return qpl(X), qpt(X)


va_leaf, va_top = qpredict(va_q) if va_q else (np.zeros((0, len(leaves)), np.float32), np.zeros((0, len(tops)), np.float32))
te_leaf, te_top = qpredict(test)

if va_q:
    vy_leaf = np.array([leaf_idx[q["category_path"]] for q in va_q])
    vy_top = leaf2top[vy_leaf]
    seen = {q["item_id"] for q in tr_q}
    mask = np.array([q["item_id"] not in seen for q in va_q])
    vi = np.array([id2idx[q["item_id"]] for q in va_q])
    print(f"\n=== val (2,000 queries; {int(mask.sum())} with gold item not in train-gold set) ===")
    for nm, m in (("all val gold items", np.ones(len(va_q), bool)), ("unseen val gold items", mask)):
        Pl, Pt = item_leaf[vi][m], item_top_direct[vi][m]
        print(f"item clf [{nm}, n={int(m.sum())}]: top-level top1 {topk_acc(Pt, vy_top[m], 1):.4f} top5 {topk_acc(Pt, vy_top[m], 5):.4f} | "
              f"leaf top1 {topk_acc(Pl, vy_leaf[m], 1):.4f} top5 {topk_acc(Pl, vy_leaf[m], 5):.4f}  "
              f"(top via leaf-sum top1 {topk_acc(item_top[vi][m], vy_top[m], 1):.4f})")
    print(f"query clf: top-level top1 {topk_acc(va_top, vy_top, 1):.4f} top5 {topk_acc(va_top, vy_top, 5):.4f} | "
          f"leaf top1 {topk_acc(va_leaf, vy_leaf, 1):.4f} top5 {topk_acc(va_leaf, vy_leaf, 5):.4f}")
    qa = (va_leaf.argmax(1)[mask] == vy_leaf[mask])
    print(f"agreement of query leaf argmax with item clf leaf argmax on gold (unseen): "
          f"{float((va_leaf.argmax(1)[mask] == item_leaf[vi][mask].argmax(1)).mean()):.4f}")

out = OUT_DIR / f"cat_{args.tag}.npz"
np.savez_compressed(
    out,
    item_ids=np.array(cat_ids), item_leaf_p=item_leaf.astype(np.float16), item_top_p=item_top_direct.astype(np.float16),
    val_query_ids=np.array([q["query_id"] for q in va_q], dtype=str), val_query_leaf_p=va_leaf.astype(np.float16),
    val_query_top_p=va_top.astype(np.float16),
    test_query_ids=np.array([q["query_id"] for q in test]), test_query_leaf_p=te_leaf.astype(np.float16),
    test_query_top_p=te_top.astype(np.float16),
    leaf_classes=np.array(leaves), top_classes=np.array(tops), full_train=np.array(args.full_train),
)
print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB); total {time.time() - t0:.0f}s")
