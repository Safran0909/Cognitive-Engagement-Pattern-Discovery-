"""Run the full pipeline: load -> features -> clustering -> profiles -> shifts -> evaluation.

Usage:
    python run_pipeline.py --data "path/to/Multidimensional Dataset on Cognitive Stimulation"

Writes everything under ./results/. The dashboard is built from results/summary.json
by build_dashboard.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, str(Path(__file__).parent / "src"))

from engagement_patterns import analysis as A  # noqa: E402
from engagement_patterns.data import load_moca, load_trials  # noqa: E402
from engagement_patterns.features import (  # noqa: E402
    AUX_FEATURES, FEATURE_LABELS, FEATURES, build_blocks, clusterable,
    standardise_within_game, visit_profiles,
)

SEED = 42
N_SYNTH = 200          # simulated shift experiments per scenario
N_PERM_REAL = 300      # permutations per real series
N_PERM_SYNTH = 200     # permutations per simulated series (speed)
REF_MULTIPLES = [1.0, 1.5, 2.0, 3.0]   # sensitivity sweep for the clinician reference; 2.0 is primary


def to_native(o):
    if isinstance(o, dict):
        return {str(k): to_native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_native(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def cluster_block_set(blocks: pd.DataFrame, features: list[str], label: str):
    """Fit k-means on one block set. Returns dict with labels, centroids (ordered), k-table, k."""
    X = blocks[features].to_numpy(dtype=float)
    k_table, best_k = A.select_k(X, seed=SEED)
    km = A.kmeans(X, best_k, seed=SEED)
    raw = km.labels_
    centroids_raw = np.array([X[raw == c].mean(axis=0) for c in range(best_k)])
    # Order clusters by accuracy so id 0 is the most accurate pattern: stable, readable ids.
    acc = features.index("accuracy")
    order = np.argsort(-centroids_raw[:, acc])
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[l] for l in raw])
    centroids = centroids_raw[order]
    return {"label": label, "X": X, "labels": labels, "centroids": centroids,
            "k_table": k_table, "k": best_k, "features": features}


def name_clusters(centroids: np.ndarray, features: list[str], labels: np.ndarray):
    names, seen, info = [], {}, []
    for c in range(len(centroids)):
        name, traits = A.describe_centroid(centroids[c], features)
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
        info.append({
            "id": c,
            "name": names[-1],
            "traits": traits,
            "n_blocks": int((labels == c).sum()),
            "share": float((labels == c).mean()),
            "centroid": {f: float(centroids[c][i]) for i, f in enumerate(features)},
        })
    return names, info


def main(data_dir: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Load and clean ------------------------------------------------------
    trials, quality = load_trials(data_dir)
    moca = load_moca(data_dir)

    # 2. Block features ------------------------------------------------------
    blocks_all = standardise_within_game(build_blocks(trials))
    blocks = clusterable(blocks_all)
    quality["blocks"] = {"total": int(len(blocks_all)), "clustered": int(len(blocks))}

    # 3. Primary model: pool all blocks, shared features -------------------
    primary = cluster_block_set(blocks, FEATURES, "primary")
    labels, X, best_k = primary["labels"], primary["X"], primary["k"]
    names, cluster_info = name_clusters(primary["centroids"], FEATURES, labels)
    blocks = blocks.assign(cluster=labels)

    # 4. Silhouette: pattern clusters vs score-only baseline (same space) --
    sil_pattern = float(silhouette_score(X, labels))
    score_z = ((blocks["score_raw"] - blocks["score_raw"].mean()) / blocks["score_raw"].std()).to_numpy()
    score_labels = KMeans(n_clusters=best_k, n_init=20, random_state=SEED).fit_predict(score_z.reshape(-1, 1))
    sil_score = float(silhouette_score(X, score_labels))

    # 5. Robustness and identity checks ------------------------------------
    stability = A.bootstrap_stability(X, labels, best_k, seed=SEED)
    ward_ari = A.ward_agreement(X, labels, best_k)
    identity_ari = float(adjusted_rand_score(blocks["user"], labels))
    max_single_share = {int(c): float(blocks.loc[blocks.cluster == c, "user"].value_counts(normalize=True).iloc[0])
                        for c in range(best_k)}
    icc = {f: A.icc1(blocks[f].to_numpy(), blocks["user"].to_numpy()) for f in FEATURES}
    feature_corr = blocks[FEATURES].corr().round(3).to_dict()

    # 6. Ablation: does steadiness (pacing) add a distinct pattern? ---------
    # Only measurable where a block has >=2 trials, i.e. Cards and Flags.
    abl_src = blocks_all[(blocks_all["n_trials"] >= 2) & blocks_all[FEATURES + AUX_FEATURES].notna().all(axis=1)]
    abl_src = abl_src[abl_src["game"].isin(["Cards", "Flags"])]
    abl = cluster_block_set(abl_src, FEATURES + AUX_FEATURES, "ablation_with_steadiness")
    ablation = {
        "blocks": int(len(abl_src)),
        "chosen_k": int(abl["k"]),
        "silhouette_with_steadiness": float(silhouette_score(abl["X"], abl["labels"])),
        "silhouette_same_blocks_without_steadiness": None,
        "k_table": abl["k_table"],
        "note": "Cards and Flags only. Words has one trial per block, so steadiness cannot be measured there.",
    }
    base_same = cluster_block_set(abl_src, FEATURES, "ablation_base")
    ablation["silhouette_same_blocks_without_steadiness"] = float(silhouette_score(base_same["X"], base_same["labels"]))
    ablation["chosen_k_without_steadiness"] = int(base_same["k"])

    # 7. Visit-level profiles and dominant pattern per visit ---------------
    profiles = visit_profiles(blocks)
    help_all = blocks_all.groupby(["user", "session"])["help"].mean().rename("help_all").reset_index()
    profiles = profiles.drop(columns=["help"]).merge(help_all, on=["user", "session"], how="left")
    profiles = profiles.rename(columns={"help_all": "help"})

    dom = (blocks.groupby(["user", "session", "cluster"])["n_steps"].sum().reset_index()
           .sort_values("n_steps", ascending=False).drop_duplicates(["user", "session"])
           .rename(columns={"cluster": "dominant_cluster"}))
    profiles = profiles.merge(dom[["user", "session", "dominant_cluster"]], on=["user", "session"], how="left")
    profiles["score_tertile"] = pd.qcut(profiles["score_raw"].rank(method="first"), 3, labels=False).astype(int)
    users = sorted(profiles["user"].unique())

    # 8. Within-person consistency ------------------------------------------
    def seqs(col):
        return {u: profiles.loc[profiles.user == u].sort_values("session")[col].to_numpy(dtype=int) for u in users}

    consistency = {
        "pattern_clusters": A.consistency_with_null(seqs("dominant_cluster"), n_perm=500, seed=SEED),
        "score_tertiles": A.consistency_with_null(seqs("score_tertile"), n_perm=500, seed=SEED),
    }

    # 9. Shift detection: pattern profile vs score-only baseline -----------
    prof_scale = profiles[FEATURES].std(ddof=1).to_numpy()
    score_scale = np.array([profiles["score_raw"].std(ddof=1)])

    detected_pattern, detected_score = {}, {}
    series = {}
    for u in users:
        p = profiles[profiles.user == u].sort_values("session").reset_index(drop=True)
        series[u] = p
        detected_pattern[u] = A.detect_shifts(p[FEATURES].to_numpy(float), prof_scale,
                                              n_perm=N_PERM_REAL, seed=SEED)
        detected_score[u] = A.detect_shifts(p["score_raw"].to_numpy(float).reshape(-1, 1), score_scale,
                                            n_perm=N_PERM_REAL, seed=SEED)

    # 10. Real-data reference: clinician help level --------------------------
    # The threshold is set from within-person noise (not tuned on the outcome). A sweep shows
    # how sensitive the reference is to that choice.
    ref_sd_gap = A.reference_threshold(profiles, multiple=1.0)
    reference = {"within_person_sd_of_help": ref_sd_gap, "sweep": {}}

    def eval_real(thr_multiple: float):
        thr = thr_multiple * ref_sd_gap
        truth = {u: A.boundary_truth_from_help(series[u]["help"].to_numpy(float), min_shift=thr) for u in users}
        def agg(det):
            c = np.zeros(4, dtype=int)
            for u in users:
                c += np.array(A.match_counts(det[u], truth[u]))
            return A.prf(c)
        return {"threshold": round(float(thr), 3), "true_shifts": int(sum(len(v) for v in truth.values())),
                "pattern": agg(detected_pattern), "score_baseline": agg(detected_score)}

    for m in REF_MULTIPLES:
        reference["sweep"][str(m)] = eval_real(m)
    reference["primary_multiple"] = 2.0
    reference["primary"] = reference["sweep"]["2.0"]
    reference["visits_with_help"] = int(profiles["help"].notna().sum())

    # 11. Controlled injection: a known shift at a known visit --------------
    # Behavioural shift: slower pace and more attempts, accuracy unchanged. Score unchanged.
    # Score shift:       accuracy and total score both drop. Each by 1 SD of visit-level variation.
    long_users = [u for u in users if len(series[u]) >= 8]
    scen = {k: {"pattern": np.zeros(4, int), "score": np.zeros(4, int)}
            for k in ["behavioural_only", "score_visible"]}
    for _ in range(N_SYNTH):
        u = long_users[rng.integers(len(long_users))]
        p = series[u]
        Xu = p[FEATURES].to_numpy(float)
        su = p["score_raw"].to_numpy(float)
        T = len(Xu)
        b = int(rng.integers(4, T - 3))  # >=3 visits either side

        Xa = Xu.copy()
        Xa[b:, FEATURES.index("speed")] -= prof_scale[FEATURES.index("speed")]
        Xa[b:, FEATURES.index("effort")] += prof_scale[FEATURES.index("effort")]
        dp = A.detect_shifts(Xa, prof_scale, n_perm=N_PERM_SYNTH, seed=int(rng.integers(1e9)))
        ds = A.detect_shifts(su.reshape(-1, 1), score_scale, n_perm=N_PERM_SYNTH, seed=int(rng.integers(1e9)))
        scen["behavioural_only"]["pattern"] += np.array(A.match_counts(dp, [b]))
        scen["behavioural_only"]["score"] += np.array(A.match_counts(ds, [b]))

        Xb, sb = Xu.copy(), su.copy()
        Xb[b:, FEATURES.index("accuracy")] -= prof_scale[FEATURES.index("accuracy")]
        sb[b:] -= score_scale[0]
        dp = A.detect_shifts(Xb, prof_scale, n_perm=N_PERM_SYNTH, seed=int(rng.integers(1e9)))
        ds = A.detect_shifts(sb.reshape(-1, 1), score_scale, n_perm=N_PERM_SYNTH, seed=int(rng.integers(1e9)))
        scen["score_visible"]["pattern"] += np.array(A.match_counts(dp, [b]))
        scen["score_visible"]["score"] += np.array(A.match_counts(ds, [b]))

    synth_eval = {k: {"pattern": A.prf(v["pattern"]), "score_baseline": A.prf(v["score"]),
                      "n_simulations": N_SYNTH} for k, v in scen.items()}

    # 12. Shift details for carers ----------------------------------------
    shift_detail = {}
    for u in users:
        p = series[u]
        shift_detail[u] = []
        for b in detected_pattern[u]:
            before = p[FEATURES].iloc[max(0, b - 3):b].mean()
            after = p[FEATURES].iloc[b:b + 3].mean()
            delta = (after - before) / prof_scale
            top = delta.abs().sort_values(ascending=False).index[:2]
            shift_detail[u].append({
                "between_sessions": [int(p.session.iloc[b - 1]), int(p.session.iloc[b])],
                "changed": [{"feature": f, "label": FEATURE_LABELS[f],
                             "direction": "up" if delta[f] > 0 else "down",
                             "size": round(float(abs(delta[f])), 2)} for f in top],
            })

    # 13. External check against MoCA --------------------------------------
    drift = A.drift_summary(profiles, prof_scale, FEATURES)
    score_drift = pd.Series({
        u: float(series[u]["score_raw"].iloc[-3:].mean() - series[u]["score_raw"].iloc[:3].mean())
        for u in users
    })
    moca_check = {
        "pattern_drift_vs_moca_change": A.moca_association(drift, moca),
        "score_drift_vs_moca_change": A.moca_association(score_drift, moca),
        "note": "18 participants per arm. Exploratory only; intervals are wide.",
    }

    # 14. Assemble dashboard summary ---------------------------------------
    demo = trials.groupby("user").agg(age=("age", "first"), education=("education", "first"))
    moca_wide = moca.pivot(index="user", columns="arm", values=["pre", "post"])

    participants = []
    for u in users:
        p = series[u]
        shift_at = set(detected_pattern[u])
        vis = []
        for i, r in p.iterrows():
            device_rows = blocks_all[(blocks_all.user == u) & (blocks_all.session == r.session)]
            devs = []
            for _, d in device_rows.iterrows():
                cl = blocks.loc[(blocks.user == u) & (blocks.session == r.session) &
                                (blocks.medio == d.medio) & (blocks.game == d.game), "cluster"]
                devs.append({
                    "game": d.game, "medio": d.medio, "n_trials": int(d.n_trials),
                    "score": round(float(d.score_raw), 3) if pd.notna(d.score_raw) else None,
                    "cluster": int(cl.iloc[0]) if len(cl) else None,
                })
            vis.append({
                "session": int(r.session),
                "dominant_cluster": int(r.dominant_cluster) if pd.notna(r.dominant_cluster) else None,
                "shift_before": bool(i in shift_at),
                "profile": {f: round(float(r[f]), 3) for f in FEATURES},
                "score": round(float(r.score_raw), 3),
                "help": round(float(r.help), 2) if pd.notna(r.help) else None,
                "devices": devs,
            })
        m = moca_wide.loc[u] if u in moca_wide.index else None
        participants.append({
            "id": u,
            "age": int(demo.loc[u, "age"]) if pd.notna(demo.loc[u, "age"]) else None,
            "education": demo.loc[u, "education"],
            "moca": {
                "tv": {"pre": float(m[("pre", "TV")]), "post": float(m[("post", "TV")])} if m is not None else None,
                "paper": {"pre": float(m[("pre", "Paper")]), "post": float(m[("post", "Paper")])} if m is not None else None,
            },
            "visits": vis,
            "shifts": shift_detail[u],
            "drift": round(float(drift[u]), 3),
        })

    metrics = {
        "primary_model": {
            "features": FEATURES,
            "blocks": int(len(blocks)),
            "k_selection": primary["k_table"],
            "chosen_k": int(best_k),
            "silhouette": {"pattern_clusters": sil_pattern, "score_only_baseline_same_space": sil_score},
            "stability_bootstrap": stability,
            "ward_agreement_ari": ward_ari,
            "identity_ari": identity_ari,
            "max_single_participant_share_per_cluster": max_single_share,
            "icc_by_feature": icc,
            "feature_correlations": feature_corr,
        },
        "ablation_steadiness": ablation,
        "consistency": consistency,
        "shift_detection_clinician_reference": reference,
        "shift_detection_injected": synth_eval,
        "moca_check": moca_check,
    }

    summary = {
        "generated_by": "run_pipeline.py",
        "seed": SEED,
        "meta": {
            "participants": len(users),
            "games": ["Cards", "Flags", "Words"],
            "devices": ["TV", "Tablet", "Celular", "Papel"],
            "trials": int(len(trials)),
            "blocks": int(len(blocks)),
            "visits": int(len(profiles)),
            "chosen_k": int(best_k),
        },
        "data_quality": quality,
        "features": [{"key": f, "label": FEATURE_LABELS[f]} for f in FEATURES],
        "clusters": cluster_info,
        "participants": participants,
        "metrics": metrics,
    }

    (out_dir / "summary.json").write_text(json.dumps(to_native(summary), indent=1, ensure_ascii=False))
    (out_dir / "metrics.json").write_text(json.dumps(to_native(metrics), indent=1, ensure_ascii=False))
    (out_dir / "data_quality.json").write_text(json.dumps(to_native(quality), indent=1, ensure_ascii=False, default=str))
    blocks.to_csv(out_dir / "blocks.csv", index=False)
    profiles.to_csv(out_dir / "visit_profiles.csv", index=False)

    print(f"Participants {len(users)} | trials {len(trials)} | blocks {len(blocks)} | visits {len(profiles)}")
    print(f"k_table={ {k: round(v['silhouette'], 3) for k, v in primary['k_table'].items()} }")
    print(f"Chosen k={best_k}  silhouette={sil_pattern:.3f}  score-only baseline (same space)={sil_score:.3f}")
    print(f"Bootstrap ARI {stability['ari_mean']:.2f}±{stability['ari_sd']:.2f} | Ward ARI {ward_ari:.2f} | identity ARI {identity_ari:.3f}")
    print("Consistency pattern:", consistency["pattern_clusters"])
    print("Consistency score  :", consistency["score_tertiles"])
    print("Ablation:", {k: v for k, v in ablation.items() if k != "k_table"})
    print("Clinician reference sweep:")
    for m, r in reference["sweep"].items():
        print(f"  x{m} thr={r['threshold']} true={r['true_shifts']} | pattern P={r['pattern']['precision']} R={r['pattern']['recall']} det={r['pattern']['detected']} | score P={r['score_baseline']['precision']} R={r['score_baseline']['recall']} det={r['score_baseline']['detected']}")
    print("Injected:")
    for k, v in synth_eval.items():
        print(f"  {k}: pattern P={v['pattern']['precision']:.2f} R={v['pattern']['recall']:.2f} F1={v['pattern']['f1']:.2f} | score P={v['score_baseline']['precision']:.2f} R={v['score_baseline']['recall']:.2f} F1={v['score_baseline']['f1']:.2f}")
    print("MoCA:", json.dumps(moca_check, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Folder containing the unzipped dataset")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    a = ap.parse_args()
    main(a.data, Path(a.out))
