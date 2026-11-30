"""Invariant checks on the cleaned data. Run: python tests/test_data.py --data <dataset folder>"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engagement_patterns.data import load_moca, load_trials  # noqa: E402
from engagement_patterns.features import FEATURES, build_blocks, standardise_within_game  # noqa: E402


def check(data_dir):
    trials, log = load_trials(data_dir)
    assert trials["user"].nunique() == 18, "expected 18 participants present in all three games"
    assert trials["session"].between(1, 12).all(), "session outside 1-12 survived cleaning"
    assert set(trials["medio"].unique()) <= {"TV", "Tablet", "Celular", "Papel"}, "unmapped device label"
    assert np.allclose(trials["accuracy"] + trials["error_rate"], 1.0), "accuracy and error rate must be complementary"
    assert log["tasa_reproducibility"]["Words"] < 0.5, "expected the Words Tasa column to be flagged as unreliable"

    blocks = standardise_within_game(build_blocks(trials))
    assert blocks[FEATURES].notna().all().all(), "primary features must be defined for every block"
    for f in FEATURES:
        assert abs(blocks.groupby("game")[f].mean().abs().max()) < 1e-9, f"{f} not centred within game"

    moca = load_moca(data_dir)
    assert len(moca) == 36 and moca.groupby("arm").size().eq(18).all(), "MoCA should hold 18 people per arm"
    print("all data checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    check(ap.parse_args().data)
