# Engagement patterns in cognitive games for dementia care

Unsupervised discovery of interaction patterns in cognitive-game play, with a carer dashboard.
The goal is to show behavioural change in how someone plays, rather than only a total score.

**Headline, stated first:** the discovered patterns are stable and separate play better than the total score does. Detecting *clinician-rated* change is not yet demonstrated on this data, because the reference labels are too sparse. Read the results section before using any number here.

---

## What is in this folder

| Path | What it is |
|---|---|
| `dashboard/index.html` | Carer dashboard. Single self-contained file, works offline. |
| `run_pipeline.py` | Runs everything: cleaning, features, clustering, shift detection, evaluation. |
| `build_dashboard.py` | Injects `results/summary.json` into the dashboard. |
| `src/engagement_patterns/data.py` | Loads and cleans the three game logs and the MoCA workbook. |
| `src/engagement_patterns/features.py` | Builds play blocks and per-visit profiles. |
| `src/engagement_patterns/analysis.py` | Clustering, consistency, shift detection, evaluation helpers. |
| `tests/test_data.py` | Invariant checks on the cleaned data. |
| `results/metrics.json` | Every number reported below. |
| `results/data_quality.json` | Every exclusion and correction, with counts. |
| `results/summary.json` | Data behind the dashboard. |
| `results/blocks.csv`, `results/visit_profiles.csv` | Block- and visit-level features with cluster labels. |

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py --data "path/to/Multidimensional Dataset on Cognitive Stimulation"
python build_dashboard.py
python tests/test_data.py --data "path/to/Multidimensional Dataset on Cognitive Stimulation"
```

Open `dashboard/index.html` in any browser. Runs are deterministic (seed 42).

---

## Data

Three game logs for the 18 participants who appear in all three games and in the MoCA sheet:

- **Cards** (memory match, board sizes 4/8/16/32), 3,338 trials
- **Flags** (visual recognition), 1,846 trials
- **Words** (word search), 1,231 trials

Each is recorded across up to 12 visits, on four devices (TV, Tablet, Phone, Paper). Clinical MoCA scores (pre and post) are included for context and an external check.

The source README says the MoCA data has 24 participants. The sheet holds **18**, and those are the same 18 who appear in the games. The README figure has been treated as an error.

### Cleaning (all logged in `results/data_quality.json`)

- Decimal commas (`31,74`) parsed as decimals.
- Stray whitespace in participant IDs (`gre20tj `) normalised; 231 rows affected.
- `PAPEL` (upper case) mapped to `Papel`; 25 rows.
- Flags session `77` (1 row) excluded as a data-entry error.
- Cards board size `7` (1 row) excluded; only 4, 8, 16, 32 are valid.
- Flags `Confianza = 0` (1 row) kept; confidence is not used in the model.
- Words `nivel_ayuda` missing (1 row) kept; help is descriptive only.
- **Accuracy is recomputed** as correct / (correct + wrong) for every game. The published `Tasa_aciertos` column matches that recomputation for 98% of Cards rows, 98% of Flags rows, and only **5% of Words rows**. The Words column should not be used.

---

## Method

**1. Play blocks.** The clustered unit is a *block*: one game, one participant, one visit, one device. A visit can contain several blocks. There are 2,438 blocks.

**2. Features.** Three features are measurable for every block in all three games. Each is difficulty-adjusted, so a 16-card board is not scored as worse than a 4-card board. Each is z-scored within its game.

| Feature | Meaning | Note |
|---|---|---|
| `accuracy` | Getting it right | Correct share, relative to the typical value for that board size |
| `speed` | Pace of play | Negative log time per step, difficulty-adjusted |
| `effort` | Attempts needed | Log of steps per trial, difficulty-adjusted |

Features that were considered and removed:

- **Error rate.** Exactly `1 − accuracy` for every game, so it counted accuracy twice.
- **Raw volume (steps).** Correlated 0.78 with board size in Cards, so it mostly measured difficulty.
- **Steadiness** (pace variability). Only measurable where a block has at least two trials, which excludes Words (one trial per block). Tested as an ablation on Cards and Flags; it did not improve separation (silhouette 0.24 with it, 0.27 without), so it is not in the main model.

**3. Clustering.** K-means on the three features, with k chosen by silhouette among k ≥ 3 and a minimum cluster size of 5%. k = 2 scored slightly higher (0.27 vs 0.26), but two groups is too coarse to describe carer-facing patterns, so it was not selected. The clusters are named automatically from their centroids.

**4. Visit profiles.** Each visit gets a step-weighted profile across its blocks, and the dominant cluster for that visit.

**5. Shift detection.** Binary segmentation of each participant's visit-by-visit profile. A candidate split is accepted only if it beats the maximum split statistic from shuffled visit order (permutation test, α = 0.05). A shift needs at least three visits on each side. The same algorithm is run on the total score as the baseline.

**6. Within-person consistency.** The share of consecutive visits sharing the same dominant pattern, compared against a null that shuffles each person's visit order. The same measure is computed for score tertiles as the baseline.

---

## Results

### Clustering

| Measure | Pattern clusters | Score-only baseline (same space) |
|---|---|---|
| Silhouette | **0.26** | −0.01 |
| Bootstrap stability (ARI, 50 resamples of 80%) | **0.91 ± 0.09** | not computed |
| Identity ARI (are clusters just people?) | **0.02** | not computed |
| Ward agreement (ARI, other method) | 0.32 | not computed |

Silhouette is computed in the same feature space for both labellings. The score-only baseline is k-means on score alone with the same k. The silhouette of 0.26 indicates weak-to-moderate structure, not strong separation. The partition is stable across resamples, but it depends somewhat on method (Ward agreement 0.32), so exact cluster boundaries are provisional.

The four patterns are:

| Pattern | Share of blocks | Looks like |
|---|---|---|
| Efficient & accurate | 11% | high accuracy, few attempts, slower pace |
| Quick & accurate | 27% | high accuracy, quick pace |
| Slow and deliberate | 35% | slower pace, typical accuracy and attempts |
| Less accurate & many attempts | 27% | lower accuracy, more attempts per round |

The clusters span all three games and all four devices, so they are not just game or device artefacts. There is a device signal: 58% of paper blocks fall in "slow and deliberate", against 22% on TV. That is descriptive, not evidence that paper causes slower play.

Individual differences are low. The between-person share of variance (ICC) is 0.09 for accuracy, 0.14 for speed and 0.04 for effort. Most of the variation is within people across visits, which is what change detection needs.

### Within-person consistency

| Measure | Observed | Chance (shuffled) | Ratio |
|---|---|---|---|
| Pattern label | 0.58 | 0.53 | 1.09× |
| Total score (tertile baseline) | 0.71 | 0.60 | 1.18× |

**Pattern labels are not more consistent than the total score.** The pattern label flips more between neighbouring visits. That is the most important negative finding here. The likely fix is smoothing (for example a hidden-state model over visits), which has not been done.

### Shift detection

**A. Controlled test (planted changes in real data).** 200 simulated changes per scenario, each at a random visit with at least three visits on either side.

| Scenario | Pattern P / R / F1 | Total score P / R / F1 |
|---|---|---|
| Behavioural change (slower, more attempts, accuracy and score unchanged) | **0.73 / 0.73 / 0.73** | 0.38 / 0.15 / 0.22 |
| Score-visible change (accuracy and score both drop) | 0.44 / 0.21 / 0.28 | **0.90 / 0.32 / 0.47** |

This shows the detector can see changes in how play looks that the score cannot. It also shows the detector is *less* sensitive to changes the score already shows, because accuracy is one of three features. The dashboard should be read alongside the score, not in place of it.

These are simulated shifts in real data. They say nothing about how often such shifts occur in practice.

**B. Real data, against clinician-rated help level.** The reference labels a shift when the mean help rating over the two visits after a boundary differs from the two before by more than a threshold. The threshold is set from within-person noise (the SD of help ratings, 0.17), not tuned on the outcome. A sweep is shown because the result depends on it.

| Threshold | Gap | True shifts | Pattern P / R | Score P / R |
|---|---|---|---|---|
| 1.0× noise | 0.17 | 34 | 0.73 / 0.24 | 0.83 / 0.18 |
| 1.5× noise | 0.25 | 21 | 0.27 / 0.14 | 0.50 / 0.19 |
| **2.0× noise (primary)** | 0.33 | **6** | 0.09 / 0.17 | 0.00 / 0.00 |
| 3.0× noise | 0.50 | 1 | 0.09 / 1.00 | 0.00 / 0.00 |

**There are too few real labelled shifts to evaluate detection on real data.** At the primary threshold there are 6 labelled shifts across 18 people. None of these precision or recall figures is reliable. The real-data test is therefore inconclusive, not a win or a loss for either approach.

### External check against MoCA

Spearman correlation of change in MoCA with pattern drift (distance between first and last three visits) and with score drift. n = 18 per arm.

| Measure | Cogni-TV arm | Paper arm |
|---|---|---|
| Pattern drift | ρ = 0.29, p = 0.24 | ρ = −0.36, p = 0.15 |
| Score drift | ρ = 0.18, p = 0.49 | ρ = 0.02, p = 0.93 |

No association is significant. With 18 people, a moderate correlation could easily be missed, so this is not evidence of no relationship.

---

## Limitations

1. **Small sample.** 18 people, 12 visits at most. The clustering is stable across resamples, but the evaluation is underpowered.
2. **No real change labels.** The only real-data reference is clinician help ratings, and there are too few shifts to evaluate on. The controlled test is the strongest evidence, and it is by construction.
3. **Pattern labels flip.** Within-person consistency is no better than the score baseline. Smoothing is the obvious next step.
4. **Recent changes are invisible to the detector.** A shift needs three visits on each side, so changes in the last two visits cannot be confirmed. The dashboard shows a "watch" note for this case instead of ignoring it.
5. **Words is a weaker game for this method.** It has one trial per block, so steadiness cannot be measured there, and its published accuracy column is unreliable (recomputed for all games).
6. **Cluster boundaries are provisional.** Ward and k-means agree only moderately.
7. **The MoCA check is exploratory.** It is not a validation of the patterns.
8. **Carer-facing wording.** Patterns describe how play looks. They are not a measure of progress or decline. The dashboard says so, but users may still read them that way.

## What would make the next version stronger

- Prospective labels: carers or clinicians recording a change at each visit, independent of the game. This is the single biggest gap.
- A smoothed pattern model (for example a hidden Markov model over visits), tested against the same consistency and shift metrics.
- Enough participants to estimate shift-detection precision on real data with usable confidence intervals.

---

## Not for

- Clinical diagnosis or treatment decisions on its own.
- Ranking or comparing individual people.
- Concluding that a device or intervention causes a pattern. The device differences are descriptive.
