"""Turn trial rows into play blocks, then into per-visit profiles.

A *play block* is one (game, participant, visit, device) combination: the unit we
cluster. A *visit* is one participant's session number, which can contain several
blocks on different devices.

Primary features are measurable for every block in all three games, and every one is
difficulty-adjusted (so a 16-card board is not scored as worse than a 4-card board):

  accuracy  "getting it right"     share of correct outcomes vs. typical for that board size
  speed     "pace of play"         higher = quicker per step (negative log time per step)
  effort    "attempts needed"      higher = more attempts per step than typical for that board size

Auxiliary (ablation only, not measurable for Words, which has one trial per block):
  pacing    "steadiness"           variability of pace within the block

Note: the error rate is exactly 1 - accuracy for every game, so it is not a separate feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["accuracy", "speed", "effort"]
AUX_FEATURES = ["pacing"]
FEATURE_LABELS = {
    "accuracy": "Getting it right",
    "speed": "Pace of play",
    "effort": "Attempts needed",
    "pacing": "Steadiness",
}
GROUP = ["game", "user", "session", "medio"]


def build_blocks(trials: pd.DataFrame) -> pd.DataFrame:
    g = trials.groupby(GROUP, sort=True)
    blocks = g.agg(
        n_trials=("accuracy", "size"),
        n_steps=("steps", "sum"),
        correct_sum=("correct", "sum"),
        wrong_sum=("wrong", "sum"),
        accuracy=("accuracy_adj", "mean"),
        effort=("log_steps_adj", "mean"),
        log_tps_adj_mean=("log_tps_adj", "mean"),
        pacing=("log_tps_adj", lambda s: s.std(ddof=1) if len(s) > 1 else np.nan),
        help=("help", "mean"),
        fatigue=("fatigue", "mean"),
        difficulty=("difficulty", "mean"),
    ).reset_index()

    # Raw pooled score: what a conventional game score would show for this block.
    blocks["score_raw"] = blocks["correct_sum"] / (blocks["correct_sum"] + blocks["wrong_sum"])
    blocks["speed"] = -blocks["log_tps_adj_mean"]
    blocks["n_trials_log"] = np.log(blocks["n_trials"])
    return blocks.drop(columns=["log_tps_adj_mean"])


def standardise_within_game(blocks: pd.DataFrame) -> pd.DataFrame:
    """z-score each feature within its game so Cards, Flags and Words share one scale."""
    out = blocks.copy()
    for f in FEATURES + AUX_FEATURES:
        grp = out.groupby("game")[f]
        out[f] = (out[f] - grp.transform("mean")) / grp.transform("std")
    return out


def clusterable(blocks: pd.DataFrame) -> pd.DataFrame:
    """Every block with all primary features defined (all blocks, in practice)."""
    mask = blocks[FEATURES].notna().all(axis=1)
    return blocks[mask].reset_index(drop=True)


def visit_profiles(blocks: pd.DataFrame) -> pd.DataFrame:
    """Per (participant, session): step-weighted mean of block features, plus pooled score."""
    rows = []
    for (user, session), b in blocks.groupby(["user", "session"]):
        w = b["n_steps"].to_numpy(dtype=float)
        row = {"user": user, "session": int(session), "n_blocks": len(b)}
        for f in FEATURES:
            row[f] = float(np.average(b[f].to_numpy(dtype=float), weights=w))
        row["score_raw"] = float(b["correct_sum"].sum() / (b["correct_sum"].sum() + b["wrong_sum"].sum()))
        row["help"] = float(np.nanmean(b["help"])) if b["help"].notna().any() else np.nan
        row["fatigue"] = float(np.nanmean(b["fatigue"])) if b["fatigue"].notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["user", "session"]).reset_index(drop=True)
