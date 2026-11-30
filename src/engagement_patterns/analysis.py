"""Unsupervised pattern discovery, within-person consistency, and shift detection.

Everything here is unsupervised except the *evaluation* helpers, which compare
detected shifts against two reference signals (see evaluate_shifts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .features import FEATURES, FEATURE_LABELS


# ---------------------------------------------------------------- clustering

def kmeans(X: np.ndarray, k: int, seed: int = 0) -> KMeans:
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)


def select_k(X: np.ndarray, ks=range(2, 7), seed: int = 0):
    """Silhouette for each k. Returns (table, best_k) with best_k chosen among k>=3.

    k=2 is reported but not selected: two groups are rarely enough to describe
    distinct carer-facing patterns, and it tends to split the data by one feature.
    """
    table = {}
    for k in ks:
        km = kmeans(X, k, seed)
        sizes = np.bincount(km.labels_)
        table[int(k)] = {
            "silhouette": float(silhouette_score(X, km.labels_)),
            "min_cluster_share": float(sizes.min() / sizes.sum()),
            "inertia": float(km.inertia_),
        }
    eligible = {k: v for k, v in table.items() if k >= 3 and v["min_cluster_share"] >= 0.05}
    best_k = max(eligible, key=lambda k: eligible[k]["silhouette"])
    return table, best_k


def bootstrap_stability(X: np.ndarray, ref_labels: np.ndarray, k: int, n_boot: int = 50,
                        frac: float = 0.8, seed: int = 0) -> dict:
    """Refit on random 80% subsamples, assign everything, compare to the reference partition."""
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(1e9))).fit(X[idx])
        aris.append(adjusted_rand_score(ref_labels, km.predict(X)))
    return {"ari_mean": float(np.mean(aris)), "ari_sd": float(np.std(aris)), "n_boot": n_boot}


def ward_agreement(X: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Robustness: does a different clustering family find the same partition?"""
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    return float(adjusted_rand_score(labels, ward))


def icc1(values: np.ndarray, groups: np.ndarray) -> float:
    """One-way ICC(1): share of variance that is stable between people."""
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    grp = df.groupby("g")["v"]
    k = grp.size()
    n_groups, n_total = len(k), len(df)
    ssb = (k * (grp.mean() - df["v"].mean()) ** 2).sum()
    ssw = ((df["v"] - grp.transform("mean")) ** 2).sum()
    msb = ssb / (n_groups - 1)
    msw = ssw / (n_total - n_groups)
    k0 = (n_total - (k ** 2).sum() / n_total) / (n_groups - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


_PHRASE = {
    "accuracy": ("accurate", "less accurate"),
    "speed": ("quick", "slow and deliberate"),
    "effort": ("many attempts", "efficient"),
    "pacing": ("uneven pace", "steady pace"),
}


def describe_centroid(z: np.ndarray, features: list[str], thr: float = 0.35) -> tuple[str, list[str]]:
    """Plain-language label from the most distinctive features of a cluster centroid."""
    order = np.argsort(-np.abs(z))
    bits = []
    for i in order[:3]:
        if abs(z[i]) < thr:
            break
        hi, lo = _PHRASE[features[i]]
        bits.append(hi if z[i] > 0 else lo)
    if not bits:
        return "Typical play", []
    name = " & ".join(bits[:2])
    return name[0].upper() + name[1:], bits


# ---------------------------------------------------------------- consistency

def reference_threshold(profiles: pd.DataFrame, col: str = "help", multiple: float = 2.0) -> float:
    """Gap that is unlikely to be noise: `multiple` x the within-person SD of the 2-vs-2 visit gap.

    Under no real change, the gap between two 2-visit means has SD = sqrt(2 * (s^2/2)) = s,
    so the within-person SD s is the noise scale. A pre-registered multiple (default 2) is used
    rather than a threshold tuned on the outcome.
    """
    resid = profiles.groupby("user")[col].transform(lambda v: v - v.mean())
    s = float(np.sqrt(np.nanmean(resid ** 2)))
    return multiple * s


def adjacent_agreement(labels_by_user: dict[str, np.ndarray]) -> tuple[float, int]:
    """Share of consecutive visit pairs (same participant) that share a label."""
    same = total = 0
    for seq in labels_by_user.values():
        for a, b in zip(seq[:-1], seq[1:]):
            total += 1
            same += int(a == b)
    return (same / total if total else np.nan), total


def consistency_with_null(labels_by_user: dict[str, np.ndarray], n_perm: int = 500, seed: int = 0) -> dict:
    """Observed within-person agreement, against a null that shuffles each person's visit order.

    The null matters: a label that is common across the population agrees with itself
    by chance. ratio > 1 means a person's visits agree more than order-free chance.
    """
    obs, n_pairs = adjacent_agreement(labels_by_user)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        shuffled = {u: rng.permutation(seq) for u, seq in labels_by_user.items()}
        null.append(adjacent_agreement(shuffled)[0])
    null_mean = float(np.nanmean(null))
    return {"observed": float(obs), "null_mean": null_mean,
            "ratio": float(obs / null_mean) if null_mean else np.nan, "n_pairs": int(n_pairs)}


# ---------------------------------------------------------------- shift detection

def _best_split(X: np.ndarray, scale: np.ndarray, min_seg: int):
    T = len(X)
    best_t, best_s = None, -np.inf
    for t in range(min_seg, T - min_seg + 1):
        d = X[:t].mean(axis=0) - X[t:].mean(axis=0)
        s = float(np.sum((d / scale) ** 2)) * t * (T - t) / T
        if s > best_s:
            best_t, best_s = t, s
    return best_t, best_s


def detect_shifts(X: np.ndarray, scale: np.ndarray, *, min_seg: int = 3, alpha: float = 0.05,
                  n_perm: int = 300, max_cp: int = 2, seed: int = 0) -> list[int]:
    """Binary segmentation for mean shifts with a permutation test at each split.

    Returns boundary indices b meaning "a shift happens between visit b-1 and visit b".
    Each candidate split is tested against the maximum split statistic obtained when
    visit order within that segment is shuffled (a max-statistic test, so the chance
    of a spurious split is controlled per segment).
    """
    rng = np.random.default_rng(seed)
    found: list[int] = []
    queue = [(0, len(X))]
    while queue and len(found) < max_cp:
        lo, hi = queue.pop(0)
        seg = X[lo:hi]
        if len(seg) < 2 * min_seg:
            continue
        t, s = _best_split(seg, scale, min_seg)
        if t is None:
            continue
        null = np.array([
            _best_split(seg[rng.permutation(len(seg))], scale, min_seg)[1] for _ in range(n_perm)
        ])
        p = (np.sum(null >= s) + 1) / (n_perm + 1)
        if p < alpha:
            b = lo + t
            found.append(b)
            queue += [(lo, b), (b, hi)]
    return sorted(found)


# ---------------------------------------------------------------- evaluation

def boundary_truth_from_help(help_series: np.ndarray, min_shift: float = 0.5) -> list[int]:
    """Reference shifts from clinician-rated help level (independent of game score).

    At each candidate boundary b we compare the mean help over the 2 visits after b with
    the 2 visits before b. A boundary is labelled when that gap is >= min_shift and is the
    local peak within +-1 visit, so one change is not counted several times.
    """
    h = np.asarray(help_series, dtype=float)
    T = len(h)
    gap = np.full(T, np.nan)
    for b in range(2, T - 1):
        before = h[max(0, b - 2):b]
        after = h[b:min(T, b + 2)]
        if np.isfinite(before).any() and np.isfinite(after).any():
            gap[b] = abs(np.nanmean(after) - np.nanmean(before))
    truth = []
    for b in range(2, T - 1):
        if np.isfinite(gap[b]) and gap[b] >= min_shift:
            window = gap[max(0, b - 1):min(T, b + 2)]
            if gap[b] >= np.nanmax(window):
                truth.append(b)
    return truth


def match_counts(detected: list[int], truth: list[int], tol: int = 1):
    """Return (detected_matched, n_detected, truth_matched, n_truth) for one series."""
    det_ok = sum(any(abs(d - g) <= tol for g in truth) for d in detected)
    tru_ok = sum(any(abs(d - g) <= tol for d in detected) for g in truth)
    return det_ok, len(detected), tru_ok, len(truth)


def prf(counts: np.ndarray) -> dict:
    det_ok, n_det, tru_ok, n_tru = counts
    precision = det_ok / n_det if n_det else np.nan
    recall = tru_ok / n_tru if n_tru else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if n_det and n_tru and (precision + recall) > 0 else np.nan)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "detected": int(n_det), "true_shifts": int(n_tru)}


def drift_summary(profiles: pd.DataFrame, scale: np.ndarray, cols: list[str]) -> pd.Series:
    """Pattern drift per participant: distance between their first and last three visits."""
    out = {}
    for u, p in profiles.groupby("user"):
        p = p.sort_values("session")
        first = p[cols].iloc[:3].mean().to_numpy()
        last = p[cols].iloc[-3:].mean().to_numpy()
        out[u] = float(np.sqrt(np.sum(((last - first) / scale) ** 2)))
    return pd.Series(out)


def moca_association(drift: pd.Series, moca: pd.DataFrame) -> dict:
    """Spearman correlation of pattern drift with MoCA change, per arm. Small n: read with care."""
    res = {}
    for arm, m in moca.groupby("arm"):
        d = m.set_index("user")["moca_change"]
        common = drift.index.intersection(d.index)
        rho, p = stats.spearmanr(drift.loc[common], d.loc[common])
        res[arm] = {"rho": float(rho), "p": float(p), "n": int(len(common))}
    return res
