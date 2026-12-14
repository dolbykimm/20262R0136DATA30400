import argparse, os, pickle, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize
from common import OUT_DIR, load_all, split_train

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="cel2kf")
ap.add_argument("--base_beta", type=float, default=1.0)
ap.add_argument("--tag", required=True)
ap.add_argument("--w_scale", type=float, default=1.0)
ap.add_argument("--zmode", default="f64", choices=["f64", "chain"])
a = ap.parse_args()
if a.w_scale not in (0.0, 1.0): sys.exit("only w_scale 0 or 1")
R12 = OUT_DIR / "wild" / "r12" / "era_llr"; RD = OUT_DIR / "wild" / "r13" / "era"; RD.mkdir(parents=True, exist_ok=True)
for sp in ("val", "test"):
    if (OUT_DIR / f"{a.tag}_{sp}_unseen_ce.pkl").exists(): sys.exit(f"ABORT: outputs/{a.tag}_{sp}_unseen_ce.pkl exists")
BB = a.base_beta

catalog, train, test = load_all()
ids = [it["item_id"] for it in catalog]; id2 = {c: i for i, c in enumerate(ids)}
del catalog
tr, va = split_train(train)
yr = lambda t: t / 1000 / 86400 / 365.25 + 1970


def qfe(q):
    ts = np.sort(yr(np.array([r["timestamp"] for r in q["reviews"]], float)))
    return [ts[0], ts[2], ts[4]]


def load_ridge(name):
    z = np.load(R12 / f"ridge_{name}.npz"); return z["P"], z["Ci"]


def llr(P, Ci, Q, cand):
    v = cand >= 0; cs = np.where(v, cand, 0); d = Q[:, None, :] - P[cs]
    L = -0.5 * np.einsum("nki,ij,nkj->nk", d, Ci, d); L = np.where(v, L, -1e9)
    return np.where(v, L - L.max(1, keepdims=True), -1e9)


def zrow(x, v):
    out = np.zeros(x.shape, dtype=np.float64)
    for i in range(len(x)):
        r = x[i][v[i]]; y = np.asarray(r, np.float64)
        out[i][v[i]] = (y - np.mean(r)) / (np.std(r) + 1e-9) if a.zmode == "chain" else (y - y.mean()) / (y.std() + 1e-9)
    return out


rv = pickle.load(open(OUT_DIR / f"{a.base}_val_unseen_ce.pkl", "rb"))
qm = {q["query_id"]: q for q in va}
cand = rv["cand"]; v = cand >= 0
g = np.array([id2[qm[q]["item_id"]] for q in rv["query_ids"]]); hit = cand == g[:, None]
Qv = np.array([qfe(qm[q]) for q in rv["query_ids"]])
zb, zc = zrow(rv["base"], v), zrow(rv["ce"], v); key0 = np.where(v, zb + BB * zc, -1e9)


def nll(p, idx, L):
    s = np.where(v[idx], p[0] * key0[idx] + p[1] * L[idx], -1e9); s = s - s.max(1, keepdims=True)
    lp = s - np.log(np.exp(s).sum(1, keepdims=True)); hh = hit[idx]
    return -(lp[hh].sum()) / hh.any(1).sum()


def crossfit(L, seed):
    fold = np.random.RandomState(seed).randint(0, 5, len(g)); wr = np.zeros(len(g)); ws = []
    for f in range(5):
        tr_ = np.where(fold != f)[0]; te_ = np.where(fold == f)[0]
        p = minimize(nll, [1.0, 0.3], args=(tr_, L), method="Nelder-Mead").x; ws.append(p[1] / p[0]); wr[te_] = p[1] / p[0]
    return wr, ws


def rk(key, k):
    return np.take_along_axis(hit, np.argsort(-key, 1, kind="stable"), 1)[:, :k].any(1).mean()


log = open(RD / "build_stats.txt", "a")
def out(s):
    print(s, flush=True); log.write(s + "\n"); log.flush()


Ptr, Citr = load_ridge("tr"); Pal, Cial = load_ridge("all")
Ltr = llr(Ptr, Citr, Qv, cand)
wr, ws = crossfit(Ltr, 0)
p = minimize(nll, [1.0, 0.3], args=(np.arange(len(g)), Ltr), method="Nelder-Mead").x; wf = p[1] / p[0] * a.w_scale
wr = wr * a.w_scale
cep = np.where(v, zc + (wr / BB)[:, None] * np.where(v, Ltr, 0.0) if a.w_scale else zc, -1e4)
key1 = np.where(v, zb + BB * cep, -1e9)
out(f"build {a.tag} (base {a.base} b {BB}): val cross-fit w/temp {np.round(ws, 3).tolist()} full-val w/temp {wf:.4f} (scale {a.w_scale}) "
    f"val R@1/5/10 base {rk(key0,1):.4f}/{rk(key0,5):.4f}/{rk(key0,10):.4f} new {rk(key1,1):.4f}/{rk(key1,5):.4f}/{rk(key1,10):.4f}")
pickle.dump({"query_ids": rv["query_ids"], "cand": cand, "base": rv["base"], "ce": cep.astype(np.float64)},
            open(OUT_DIR / f"{a.tag}_val_unseen_ce.pkl", "xb"))
pt = pickle.load(open(OUT_DIR / f"{a.base}_test_unseen_ce.pkl", "rb")); tq = {q["query_id"]: q for q in test}
ct = pt["cand"]; vt = ct >= 0; Qt = np.array([qfe(tq[q]) for q in pt["query_ids"]])
Lt = llr(Pal, Cial, Qt, ct); zct = zrow(pt["ce"], vt)
cet = np.where(vt, zct + ((wf / BB) * np.where(vt, Lt, 0.0) if a.w_scale else 0.0), -1e4).astype(np.float64)
o = dict(pt); o["ce"] = cet; pickle.dump(o, open(OUT_DIR / f"{a.tag}_test_unseen_ce.pkl", "xb"))
kb = np.where(vt, zrow(pt["base"], vt) + BB * zct, -1e9); kn = np.where(vt, zrow(pt["base"], vt) + BB * zrow(cet, vt), -1e9)
out(f"build {a.tag}: test rows {len(ct)} written (float64); chain-key top1 changed vs base {(kn.argmax(1) != kb.argmax(1)).mean():.4f}; "
    f"max|z(ce') - z(ce_base)| {np.abs(zrow(cet, vt) - zct)[vt].max():.3e}")
