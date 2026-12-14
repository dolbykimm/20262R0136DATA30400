import numpy as np

DAY = 86400e3
NAMES = ["d_rating_mean", "d_rating_std", "rating_hist_l1", "d_helpful_mean", "d_helpful_logsum", "d_helpful_max",
         "d_helpful_zero", "d_verified", "d_len_mean", "d_len_std", "sameday_samerating", "n_sameday_samerating",
         "min_gap_samerating", "sameday_samehelpful"]


def summ(reviews):
    r = np.array([x["rating"] for x in reviews], float)
    h = np.array([x["helpful_vote"] for x in reviews], float)
    return dict(r=r, h=h, lh=np.log1p(h), v=np.array([bool(x["verified_purchase"]) for x in reviews], float),
                ll=np.array([np.log1p(len(x["text"])) for x in reviews], float),
                t=np.array([x["timestamp"] for x in reviews], float) / DAY,
                hist=np.bincount(np.clip(np.round(r).astype(int), 1, 5) - 1, minlength=5) / len(r))


def meta2(A, B):
    dt = np.abs(A["t"][:, None] - B["t"][None, :])
    sr = A["r"][:, None] == B["r"][None, :]
    sh = A["h"][:, None] == B["h"][None, :]
    g_sr = dt[sr].min() if sr.any() else 1e5
    return [abs(A["r"].mean() - B["r"].mean()), abs(A["r"].std() - B["r"].std()), np.abs(A["hist"] - B["hist"]).sum(),
            abs(A["lh"].mean() - B["lh"].mean()), abs(np.log1p(A["h"].sum()) - np.log1p(B["h"].sum())),
            abs(A["lh"].max() - B["lh"].max()), abs(np.mean(A["h"] == 0) - np.mean(B["h"] == 0)),
            abs(A["v"].mean() - B["v"].mean()), abs(A["ll"].mean() - B["ll"].mean()), abs(A["ll"].std() - B["ll"].std()),
            float(((dt < 1) & sr).any()), float(((dt < 1) & sr).sum()), np.log1p(g_sr), float(((dt < 1) & sh).any())]
