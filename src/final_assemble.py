import argparse, csv, os, pickle, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize
from common import OUT_DIR, load_all, split_train, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--post", required=True)
ap.add_argument("--U", required=True)
ap.add_argument("--beta", type=float, required=True)
ap.add_argument("--S", nargs="+", default=["sceL"])
ap.add_argument("--c", type=float, default=1.0)
ap.add_argument("--out", default=str(OUT_DIR / "safe"))
ap.add_argument("--name", default=None)
A_ = ap.parse_args()
U, BETA, S, C = A_.U, A_.beta, list(A_.S), A_.c
TAG = A_.name or f"{U}_b{BETA:g}_S{'+'.join(S)}_c{C:g}"
T0 = time.time(); SRC = Path(__file__).resolve().parent
OD = Path(A_.out).resolve(); OD.mkdir(parents=True, exist_ok=True)
WD = OD / f"work_{TAG}"; P_SUB = OD / f"sub_{TAG}.csv"
for p in (WD, P_SUB):
    if p.exists(): sys.exit(f"ABORT: {p} exists (never overwritten)")
for f in [f"{U}_val_unseen_ce.pkl", f"{U}_test_unseen_ce.pkl", A_.post] + [f"{s}_test_seen_ce.pkl" for s in S]:
    if not (OUT_DIR / f).exists(): sys.exit(f"ABORT: outputs/{f} missing")
WD.mkdir()
LOG = open(WD / "final_assemble.log", "x", encoding="utf-8")


def log(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


el = lambda: f"({time.time() - T0:.0f}s)"
log(f"final_assemble U={U} beta={BETA} S={S} c={C} post={A_.post}; work dir {WD}")

SINK = ["--post", A_.post, "--pi_c", "0.3", "--alpha", "0.25", "--lr_model", "gbdt", "--qq", "mbl_v3", "--qq_bm25",
        "--check_run", "mbl_x", "--unseen_ce", U, "--beta", repr(BETA), "--seen_ce", *S, "--gamma", "0.5", "--sink_alloc",
        "--sink_unseen", "4.0", "--sink_tau", "1.0", "--rs10", "0.80", "--post_sharp", "0.7"]
D_SKL, D_META, D_AC, D_B = WD / "skL", WD / "meta", WD / "ac", WD / "build"
F_SKL, F_META = D_SKL / f"dump_skL_{U}.pkl", D_META / f"dump_meta_{U}.pkl"
F_AC, F_B = D_AC / f"ac6_ks_{U}.pkl", D_B / f"sub_sr_meta_{U}.csv"
STEPS = [("skL", "seen_rank_sink.py", D_SKL, SINK + ["--out", f"skL{U}", "--dump", F_SKL.name], F_SKL),
         ("meta", "seen_rank_sink.py", D_META, SINK[:11] + ["--meta"] + SINK[11:] + ["--out", f"meta{U}", "--dump", F_META.name], F_META),
         ("ac", "seen_rank_ac6x.py", D_AC, [str(F_SKL), U, repr(BETA), U, repr(C)], F_AC),
         ("build", "seen_rank_build2.py", D_B, [str(F_AC), str(F_SKL), str(F_META), f"sr_meta_{U}"], F_B)]
for nm, script, d, args, outf in STEPS:
    d.mkdir(); t = time.time()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=str(SRC), SCR_DIR=str(d))
    log(f"step {nm}: {script} {' '.join(args)}")
    with open(WD / f"{nm}.log", "x", encoding="utf-8") as fo:
        r = subprocess.run([sys.executable, "-u", str(SRC / script)] + args, cwd=str(SRC), env=env, stdout=fo, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not outf.exists():
        log(f"ABORT: step {nm} failed (rc {r.returncode}); see {WD / f'{nm}.log'}"); sys.exit(1)
    log(f"step {nm}: ok in {time.time() - t:.0f}s {el()}")
for nm, keys in (("skL", ("val unseen R@", "alpha 0.25 gamma")), ("meta", ("alpha 0.25 gamma",)), ("ac", ("ac6x ",)), ("build", ("format ok",))):
    for l in open(WD / f"{nm}.log", encoding="utf-8").read().splitlines():
        if any(k in l for k in keys): log(f"   [{nm}] {l.strip()}")

N = 20; STAU = 1.0; SU = 4.0; UOUT = 0.1; ITERS = 60
catalog, train, test = load_all()
cat_ids = np.array([it["item_id"] for it in catalog]); id2idx = {c: i for i, c in enumerate(cat_ids)}; NI = len(cat_ids)
del catalog
tr, va = split_train(train)
sv = np.zeros(NI, bool); sv[[id2idx[q["item_id"]] for q in tr]] = True
st = np.zeros(NI, bool); st[[id2idx[q["item_id"]] for q in train]] = True
gold = {q["query_id"]: id2idx[q["item_id"]] for q in train}
test_ids = {q["query_id"] for q in test}
del train, test, tr, va

Cs = pickle.load(open(D_SKL / ("comp_" + F_SKL.name), "rb")); Ds = pickle.load(open(F_SKL, "rb"))
Cm = pickle.load(open(D_META / ("comp_" + F_META.name), "rb")); Dm = pickle.load(open(F_META, "rb"))
AC = pickle.load(open(F_AC, "rb"))
qids = list(Ds["qids"]); assert list(Dm["qids"]) == qids and list(AC["qids"]) == qids
NQ = len(qids); rs, ru = Ds["rs"], Ds["ru"]
assert set(qids) == test_ids and Ds["beta"] == BETA and Dm["beta"] == BETA and AC["c"] == C
PN = pickle.load(open(D_SKL / "pnew_s1.0.pkl", "rb")); P0 = np.array([PN["p0"][q] for q in qids])
_post = np.load(OUT_DIR / A_.post); assert len(_post) == NQ
_lp = np.log(np.clip(_post, 1e-6, 1 - 1e-6) / np.clip(1 - _post, 1e-6, 1)); assert np.abs(P0 - 1 / (1 + np.exp(-0.7 * _lp))).max() < 1e-12


def zs(s):
    s = np.asarray(s, float); return (s - s.mean()) / (s.std() + 1e-9)


SC, K0s, K0m = [], [], []
for q in qids:
    a, b = Cs["comp"][q], Cm["comp"][q]
    assert (a["sc"] == b["sc"]).all() and (a["z"] == b["z"]).all() and (a["sce"] == b["sce"]).all()
    SC.append(a["sc"].astype(int))
    K0s.append(Cs["best_tau"] * a["z"] + Cs["alpha"] * a["llr"] + Cs["gamma"] * a["sce"])
    K0m.append(Cm["best_tau"] * b["z"] + Cm["alpha"] * b["llr"] + Cm["gamma"] * b["sce"])
_u = pickle.load(open(OUT_DIR / f"{U}_test_unseen_ce.pkl", "rb"))
UCE = {q: (c[c >= 0].astype(int), zs(b[c >= 0]) + BETA * zs(e[c >= 0])) for q, c, b, e in zip(_u["query_ids"], _u["cand"], _u["base"], _u["ce"])}
UC, KU0, TAIL = [], [], []
for q in qids:
    uc, ku = UCE.get(q, (np.zeros(0, int), np.zeros(0)))
    UC.append(uc); KU0.append(ku); TAIL.append([int(x) for x in Ds["q"][q]["u_list"][len(uc):]])
HASU = np.array([q in UCE for q in qids])
log(f"test {NQ} queries, mean seen cands {np.mean([len(s) for s in SC]):.1f}, CE unseen lists {HASU.sum()}, mean P0 {P0.mean():.4f} {el()}")
_ui, _uj, _ue = [], [], []
for qi in range(NQ):
    if HASU[qi]:
        l = SU * (KU0[qi] - KU0[qi].max()); e = np.exp(l); e /= e.sum()
        _ui.append(np.full(len(e), qi)); _uj.append(UC[qi]); _ue.append(e)
UI, UJ, UE = np.concatenate(_ui), np.concatenate(_uj), np.concatenate(_ue)


def flat_seen(K):
    fi, fj, fe = [], [], []
    for qi in range(NQ):
        k = K[qi]
        if len(k):
            l = STAU * (k - k.max()); e = np.exp(l); e /= e.sum()
            fi.append(np.full(len(e), qi)); fj.append(SC[qi]); fe.append(e)
    return np.concatenate(fi), np.concatenate(fj), np.concatenate(fe)


def sinkhorn(SF, P, iters=ITERS):
    si, sj, se = SF
    fi = np.r_[si, UI]; fj = np.r_[sj, UJ]; fp = np.r_[se * P[si], UE * (1 - P[UI]) * (1 - UOUT)]
    dummy = (1 - P) * np.where(HASU, UOUT, 1.0)
    cf = np.ones(NI)
    for _ in range(iters):
        a = fp * cf[fj]
        rsum = np.bincount(fi, a, minlength=NQ) + dummy
        a = a / rsum[fi]
        cs = np.bincount(fj, a, minlength=NI)
        cf = np.minimum(1.0, cf * np.minimum(1.0, 1.0 / np.maximum(cs, 1e-12)))
    a = fp * cf[fj]; iss = st[fj]
    smass = np.bincount(fi[iss], a[iss], minlength=NQ)
    rsum = np.bincount(fi, a, minlength=NQ) + dummy
    return cf, smass / rsum


def seen_lists(K, cf):
    return [[int(x) for x in SC[qi][np.argsort(-(K[qi] + np.log(cf[SC[qi]]) / STAU), kind="stable")]] for qi in range(NQ)]


def unseen_lists(cf):
    U_, KUF = [], []
    for qi in range(NQ):
        if HASU[qi]:
            ku = KU0[qi] + np.log(cf[UC[qi]]) / SU; o = np.argsort(-ku, kind="stable")
            U_.append([int(UC[qi][j]) for j in o] + TAIL[qi]); KUF.append(ku[o])
        else:
            U_.append(list(TAIL[qi])); KUF.append(None)
    return U_, KUF


SFs, SFm = flat_seen(K0s), flat_seen(K0m)
cf_s, pq = sinkhorn(SFs, P0); cf_m, pq_m = sinkhorn(SFm, P0)
pq_ds = np.array([Ds["q"][q]["pq"] for q in qids]); pq_dm = np.array([Dm["q"][q]["pq"] for q in qids])
S_s, S_m = seen_lists(K0s, cf_s), seen_lists(K0m, cf_m)
U_s, KUF_s = unseen_lists(cf_s)
ok = dict(pq_s=np.abs(pq - pq_ds).max() < 1e-5, pq_m=np.abs(pq_m - pq_dm).max() < 1e-5, cf_s=np.array_equal(cf_s, Cs["cf"]), cf_m=np.array_equal(cf_m, Cm["cf"]),
          seen_s=all(S_s[i][:26] == [int(x) for x in Ds["q"][q]["s_list"][:26]] for i, q in enumerate(qids)),
          seen_m=all(S_m[i][:26] == [int(x) for x in Dm["q"][q]["s_list"][:26]] for i, q in enumerate(qids)),
          unseen=all(U_s[i][:20] == [int(x) for x in Ds["q"][q]["u_list"][:20]] for i, q in enumerate(qids)))
log(f"reproduction of the step dumps (Sinkhorn mass, column factors, lists): {ok}")
if not all(ok.values()):
    log("ABORT: reproduction failed"); sys.exit(1)

rv = pickle.load(open(OUT_DIR / "stack_full5_val_full.pkl", "rb"))
_v = pickle.load(open(OUT_DIR / f"{U}_val_unseen_ce.pkl", "rb"))
vm = {q: (c[c >= 0], b[c >= 0], e[c >= 0]) for q, c, b, e in zip(_v["query_ids"], _v["cand"], _v["base"], _v["ce"])}


def pad(k):
    return np.r_[k, np.full(N - len(k), k.min() - 30.0)] if len(k) < N else k[:N]


KU, Y = [], []
for q, c in zip(rv["query_ids"], rv["cand"]):
    vl = [int(x) for x in c if not sv[x]]
    uc, ub, ue = vm[q]
    _us = set(int(x) for x in uc); assert len(_us) == len(uc)
    ku = zs(ub) + BETA * zs(ue); o = np.argsort(-ku, kind="stable")
    lst = [int(uc[j]) for j in o] + [x for x in vl if x not in _us]
    KU.append(pad(ku[o])); g = gold[q]
    Y.append(min(lst.index(g), N) if g in lst[:len(uc)] else N)
KU = np.array(KU); Y = np.array(Y)


def feats(ku):
    d = ku - ku[:, :1]
    p = np.exp(4.0 * d); p /= p.sum(1, keepdims=True)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    g1, g9 = ku[:, 0] - ku[:, 1], np.minimum(ku[:, 0] - ku[:, 9], 30.0)
    return np.c_[np.ones(len(ku)), ku[:, 0], g1, ku[:, 0] - ku[:, 4], g9, ent, ent ** 2, ku[:, 0] ** 2, g1 ** 2], np.maximum(d, -30.0)


def logp(th, H, D):
    T, w, a = th[0], th[1:N + 1], th[N + 1:N + 1 + H.shape[1]]
    L = np.c_[T * D + w[None, :], H @ a]
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def nll(th, H, D, y):
    lp = logp(th, H, D); w, a = th[1:N + 1], th[N + 1:N + 1 + H.shape[1]]
    return -lp[np.arange(len(y)), y].mean() + 1e-3 * (np.sum(np.diff(w) ** 2) + np.sum(a[1:] ** 2))


def fit(H, D, y):
    th0 = np.zeros(1 + N + H.shape[1]); th0[0] = 1.0
    th0[N + 1] = np.log(np.mean(y == N) / max(1e-3, np.mean(y == 0)))
    return minimize(nll, th0, args=(H, D, y), method="L-BFGS-B").x


TH = fit(*feats(KU), Y)
log(f"val unseen curve ({U} b{BETA}): {len(Y)} queries, R@1 {np.mean(Y < 1):.4f} R@5 {np.mean(Y < 5):.4f} R@10 {np.mean(Y < 10):.4f} {el()}")
has = np.array([i for i in range(NQ) if KUF_s[i] is not None]); assert np.array_equal(has, np.where(HASU)[0])
UQ = np.tile(ru, (NQ, 1)); UQ[has] = np.c_[np.zeros(len(has)), np.cumsum(np.exp(logp(TH, *feats(np.array([pad(KUF_s[i]) for i in has]))))[:, :10], 1)]
K11 = np.arange(11)
ks = np.argmax(pq[:, None] * C * rs[None, :] + (1 - pq[:, None]) * UQ[:, 10 - K11], 1)
log(f"slot rule c {C}: ks identical to step ac {np.array_equal(ks, AC['ks'])}, mean ks {ks.mean():.3f}, dist {np.bincount(ks, minlength=11).tolist()}, mean pq {pq.mean():.4f}")
if not np.array_equal(ks, AC["ks"]):
    log("ABORT: ks reproduction failed"); sys.exit(1)


def rows_of(S_, U_, ks_):
    R = []
    for qi in range(NQ):
        k = int(ks_[qi]); pick = S_[qi][:k] + U_[qi][:10 - k]
        for x in S_[qi][k:] + U_[qi][10 - k:]:
            if len(pick) >= 10: break
            pick.append(x)
        R.append(pick[:10])
    return R


def csv_bytes(p, R):
    write_submission(p, qids, [list(cat_ids[r]) for r in R], cat_ids); return p.read_bytes()


REFB = F_B.read_bytes()
b = csv_bytes(WD / "check_rows_step4.csv", rows_of(S_m, U_s, ks))
log(f"rows rebuilt from the dumps == build/{F_B.name} bytes: {b == REFB}")
if b != REFB:
    log("ABORT: build csv reproduction failed"); sys.exit(1)

LEN = np.array([len(UC[i]) for i in range(NQ)])
OR = [np.argsort(-KU0[i], kind="stable") for i in range(NQ)]
PT = np.exp(logp(TH, *feats(np.array([pad(KU0[i][OR[i]]) for i in has]))))
assert PT.shape == (len(has), N + 1) and np.all(np.isfinite(PT)) and np.allclose(PT.sum(1), 1.0)
remap = np.full(NQ, -1); remap[has] = np.arange(len(has))
RR = np.concatenate([np.argsort(OR[i], kind="stable") for i in has])
assert len(RR) == len(UI) and np.array_equal(UI, np.repeat(has, LEN[has]))
ROWP = remap[UI]; inN = RR < N
WU = np.where(inN, PT[ROWP, np.minimum(RR, N - 1)], 0.0) * (1 - P0[UI])
PMISS = np.ones(NQ); PMISS[has] = PT[:, N]
DUM = (1 - P0) * np.where(HASU, PMISS, 1.0)
si, sj, se = SFs
FS = se * P0[si]
fi = np.r_[si, UI]; fj = np.r_[sj, UJ]; fp = np.r_[FS, WU]; nS = len(si)
log(f"BP problem: seen edges {nS} (mass {FS.sum():.1f}), unseen edges {len(WU)} (mass {WU.sum():.1f}), dummy mass {DUM.sum():.1f}")


def bp(fp, d, its=200, damp=0.5):
    lc = np.zeros(len(fp)); hist = []
    for it in range(its):
        wc = fp * np.exp(lc); tot = np.bincount(fi, wc, minlength=NQ) + d
        r = fp / np.maximum(tot[fi] - wc, 1e-12); R = np.bincount(fj, r, minlength=NI)
        ln = -np.log1p(np.maximum(R[fj] - r, 0.0)); delta = np.abs(ln - lc).max(); lc = damp * lc + (1 - damp) * ln
        if it + 1 in (1, 10, 50, 100, its): hist.append(f"it{it + 1} {delta:.2e}")
    return lc, delta, hist


lc, delta, hist = bp(fp, DUM)
log(f"BP convergence max|dlc|: {', '.join(hist)} -> converged {delta < 1e-6} {el()}")
lcU = lc[nS:]
CM = np.minimum.accumulate(np.log(PT[:, :N]), axis=1)
CME = np.where(inN, CM[ROWP, np.minimum(RR, N - 1)], -np.inf)
STARTS = np.r_[0, np.cumsum(LEN[has])]


def cal_lists(lcu):
    o = np.lexsort((RR, -(CME + lcu), UI)); assert np.array_equal(UI[o], UI)
    U_, j = [], 0
    for qi in range(NQ):
        if HASU[qi]:
            seg = o[STARTS[j]:STARTS[j + 1]]; U_.append([int(x) for x in UJ[seg]] + TAIL[qi]); j += 1
        else:
            U_.append(list(TAIL[qi]))
    return U_


def soft_lists(lcu):
    U_, j = [], 0
    for qi in range(NQ):
        if HASU[qi]:
            ku = KU0[qi] + lcu[STARTS[j]:STARTS[j + 1]] / SU; o = np.argsort(-ku, kind="stable"); j += 1
            U_.append([int(UC[qi][k]) for k in o] + TAIL[qi])
        else:
            U_.append(list(TAIL[qi]))
    return U_


Ua = soft_lists(np.log(cf_s[UJ]))
b = csv_bytes(WD / "check_offA.csv", rows_of(S_m, Ua, ks))
URAW = [([int(UC[i][k]) for k in OR[i]] + TAIL[i]) if HASU[i] else list(TAIL[i]) for i in range(NQ)]
Ub = cal_lists(np.zeros(len(UI)))
okA, okB = b == REFB, all(Ub[i] == URAW[i] for i in range(NQ))
log(f"OFF (a) lc = log cf_s reproduces the step-4 csv bytes {okA}; OFF (b) lc = 0 reproduces the raw unseen order {okB}")
if not (okA and okB):
    log("ABORT: OFF checks failed"); sys.exit(1)

UN = cal_lists(lcU)
ROWS = rows_of(S_m, UN, ks)
b = csv_bytes(P_SUB, ROWS)
sw = np.array([len(set(UN[i][:10 - int(ks[i])]) - set(U_s[i][:10 - int(ks[i])])) if HASU[i] else 0 for i in range(NQ)])
log(f"BP unseen reorder vs step-4 lists: rows changed {int((sw > 0).sum())}, swapped unseen slots {int(sw.sum())}")
R = list(csv.reader(open(P_SUB, encoding="utf-8"))); catset = set(cat_ids.tolist())
fmt = dict(rows=len(R) - 1, header=R[0] == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)], ids=[r[0] for r in R[1:]] == qids,
           ten_unique=all(len(r) == 11 and len(set(r[1:])) == 10 and set(r[1:]) <= catset for r in R[1:]))
log(f"FORMAT {P_SUB.name}: {fmt}")
assert fmt["rows"] == NQ and fmt["header"] and fmt["ids"] and fmt["ten_unique"]
with open(WD / "arrays.npz", "xb") as fh:
    np.savez(fh, qids=np.array(qids), P0=P0, pq=pq, ks=ks, cf_s=cf_s, cf_m=cf_m, lcU=lcU, UI=UI, UJ=UJ, RR=RR)
log(f"done -> {P_SUB} {el()}"); LOG.close()
