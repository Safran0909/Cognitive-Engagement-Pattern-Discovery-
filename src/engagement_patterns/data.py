"""Load, clean and harmonise the three game logs into one trial-level table.

Cleaning rules are logged rather than silently applied, so the carer report
can say exactly what was excluded and why. See results/data_quality.json.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GAME_FILES = {
    "Cards": "CARDS GAME- EXPERIMENTAL GROUP.csv",
    "Flags": "FLAGS GAME- EXPERIMENTAL GROUP.csv",
    "Words": "WORDS GAME - EXPERIMENTAL GROUP.csv",
}
MEDIO_CANON = {"tv": "TV", "tablet": "Tablet", "celular": "Celular", "papel": "Papel"}
ORDINAL = {"bajo": 1, "medio": 2, "alto": 3}
YES_NO = {"si": 1, "no": 0}
VALID_SESSIONS = set(range(1, 13))  # protocol: sessions 1..12
VALID_CARDS = {4, 8, 16, 32}        # board sizes in the Cards game
VALID_WORD_LEN = {4, 5, 6}          # word lengths in the Words game


def _read_raw(path: Path):
    """Semicolon-delimited, all text, with headers and values stripped.

    Returns (df, n_padded_ids): the second value counts participant IDs that
    carried stray whitespace, so the quality log can report it.
    """
    df = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    n_padded_ids = int((df["USUARIO"] != df["USUARIO"].str.strip()).sum())
    for c in df.columns:
        df[c] = df[c].str.strip().replace("", np.nan)
    return df, n_padded_ids


def _num(s: pd.Series) -> pd.Series:
    """Spanish-locale decimals ("31,74") and plain numbers to float."""
    return pd.to_numeric(s.str.replace(",", ".", regex=False), errors="coerce")


def _ord(s: pd.Series) -> pd.Series:
    return s.str.lower().map(ORDINAL)


def _to_trials(game: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Map each game's own columns onto one shared schema.

    Shared schema:
      correct / wrong : positive and negative outcome counts for the trial
      steps           : the game's natural unit of play (pair flips for Cards,
                        word attempts for Words, answers for Flags)
      time_s          : total active time recorded for the row
      difficulty      : board size / word length (1 when the game has none)
      help, fatigue   : clinician-observed ordinal scales (NaN where absent)
    """
    n = len(raw)
    nan = pd.Series(np.nan, index=raw.index)
    base = {
        "game": game,
        "user": raw["USUARIO"],
        "session": _num(raw["SESION"]),
        "medio": raw["MEDIO"].str.lower().map(MEDIO_CANON),
        "age": _num(raw["EDAD"]),
        "education": raw["NIVEL_ESTUDIO"].str.lower().str.capitalize(),
        "time_s": _num(raw["Tiempo"]),
    }
    if game == "Cards":
        base.update(
            difficulty=_num(raw["Numero_cartas"]),
            correct=_num(raw["Numero_Aciertos"]),
            wrong=_num(raw["Numero_Errores"]),
            steps=_num(raw["Numero_intentos"]),
            help=_ord(raw["nivel_ayuda"]),
            fatigue=_ord(raw["nivel_fatiga"]),
            understood=raw["comprension"].str.lower().map(YES_NO),
            improved=raw["mejora"].str.lower().map(YES_NO),
        )
    elif game == "Flags":
        correct = _num(raw["respuestas_correctas"])
        wrong = _num(raw["respuestas_incorrectas"])
        base.update(
            difficulty=pd.Series(1.0, index=raw.index),
            correct=correct,
            wrong=wrong,
            steps=correct + wrong,
            help=nan,
            fatigue=nan,
            understood=_ord(raw["Comprension"]),
            improved=nan,
        )
    elif game == "Words":
        base.update(
            difficulty=_num(raw["Numero_letras"]),
            correct=_num(raw["letras_posicion_correcta"]),
            wrong=_num(raw["letras_posicion_incorrecta"]) + _num(raw["sin_coincidencia"]),
            steps=_num(raw["intentos"]),
            help=_ord(raw["nivel_ayuda"]),
            fatigue=_ord(raw["nivel_fatiga"]),
            understood=nan,
            improved=raw["mejora"].str.lower().map(YES_NO),
        )
    else:  # pragma: no cover
        raise ValueError(game)
    out = pd.DataFrame(base)
    assert len(out) == n
    return out


def load_trials(data_dir: str | Path):
    """Return (trials_df, quality_log). One row per logged trial."""
    data_dir = Path(data_dir)
    log: dict = {"files": {}, "rows": {}, "excluded": {}, "notes": []}
    frames = []

    for game, fname in GAME_FILES.items():
        raw, n_padded = _read_raw(data_dir / fname)
        log["files"][game] = fname
        if n_padded:
            log["notes"].append(
                f"{game}: {n_padded} row(s) had a participant ID with stray whitespace; IDs were normalised."
            )
        log["rows"][game] = {"raw": int(len(raw))}
        df = _to_trials(game, raw)
        excl = log["excluded"].setdefault(game, {})

        bad = ~df["session"].isin(VALID_SESSIONS)
        if bad.any():
            excl["session outside 1-12"] = int(bad.sum())
            log["notes"].append(
                f"{game}: {int(bad.sum())} row(s) with session outside 1-12 "
                f"(value {sorted(set(df.loc[bad, 'session'].dropna().astype(int)))}) excluded; "
                "most likely a data-entry error."
            )
        df = df[~bad]

        if game == "Cards":
            bad = ~df["difficulty"].isin(VALID_CARDS)
            if bad.any():
                excl["board size not in {4,8,16,32}"] = int(bad.sum())
            df = df[~bad]
        if game == "Words":
            bad = ~df["difficulty"].isin(VALID_WORD_LEN)
            if bad.any():
                excl["word length not in {4,5,6}"] = int(bad.sum())
            df = df[~bad]

        denom = df["correct"] + df["wrong"]
        bad = denom.isna() | (denom <= 0) | df["time_s"].isna() | (df["time_s"] <= 0)
        if bad.any():
            excl["missing or zero outcome/time"] = int(bad.sum())
        df = df[~bad]

        if game == "Flags":
            n_bad = int(raw["Confianza"].eq("0").sum())
            if n_bad:
                log["notes"].append(
                    f"Flags: {n_bad} row(s) with Confianza='0' (not a valid level). "
                    "Confidence is not used in clustering, so these rows are kept."
                )
            n_case = int((raw["MEDIO"].str.upper() == "PAPEL").sum() - (raw["MEDIO"] == "Papel").sum())
            if n_case > 0:
                log["notes"].append(f"Flags: {n_case} row(s) with MEDIO='PAPEL' mapped to 'Papel'.")

        if game in ("Cards", "Words"):
            n_help = int(df["help"].isna().sum())
            if n_help:
                log["notes"].append(f"{game}: {n_help} row(s) with missing nivel_ayuda; help left blank.")

        log["rows"][game]["kept"] = int(len(df))
        # How often the published Tasa_aciertos equals correct/(correct+wrong), within rounding.
        recomputed = df["correct"] / (df["correct"] + df["wrong"])
        published = _num(raw.loc[df.index, "Tasa_aciertos"])
        match = ((recomputed - published).abs() <= 0.011).mean()
        log.setdefault("tasa_reproducibility", {})[game] = round(float(match), 3)
        frames.append(df)

    trials = pd.concat(frames, ignore_index=True)
    trials["user"] = trials["user"].str.strip()
    trials["session"] = trials["session"].astype(int)

    rates = log["tasa_reproducibility"]
    log["notes"].append(
        "Accuracy is recomputed as correct / (correct + wrong) for every game, rather than taken from the "
        "published Tasa_aciertos column. That column matches the recomputed value for "
        f"Cards {rates['Cards']:.0%}, Flags {rates['Flags']:.0%} and Words {rates['Words']:.0%} of rows, "
        "so the Words column is unreliable."
    )

    trials["accuracy"] = trials["correct"] / (trials["correct"] + trials["wrong"])
    trials["error_rate"] = trials["wrong"] / (trials["correct"] + trials["wrong"])
    trials["time_per_step"] = trials["time_s"] / trials["steps"]
    trials = trials[trials["time_per_step"] > 0].copy()
    trials["log_tps"] = np.log(trials["time_per_step"])
    trials["log_steps"] = np.log(trials["steps"])

    # Difficulty adjustment: centre each outcome on what is typical for that
    # game at that board size, so a 16-card board is not scored as "worse".
    for col in ["accuracy", "error_rate", "log_tps", "log_steps"]:
        trials[f"{col}_adj"] = trials[col] - trials.groupby(["game", "difficulty"])[col].transform("mean")

    log["rows"]["total_kept"] = int(len(trials))
    log["rows"]["participants"] = int(trials["user"].nunique())
    return trials.reset_index(drop=True), log


def load_moca(data_dir: str | Path) -> pd.DataFrame:
    """Pre/post MoCA for the Cogni-TV arm and the paper arm (same 18 people)."""
    path = Path(data_dir) / "MOCA TEST - EXPERIMENTAL GROUP.xlsx"
    rows = []
    for sheet, arm in [(0, "TV"), (1, "Paper")]:
        d = pd.read_excel(path, sheet_name=sheet, header=None)
        d = d[d[1].astype(str).str.match(r"^gre\w+$", na=False)]
        for _, r in d.iterrows():
            rows.append({"user": str(r[1]).strip(), "arm": arm,
                         "age": float(r[2]), "pre": float(r[3]), "post": float(r[4])})
    out = pd.DataFrame(rows)
    out["moca_change"] = out["post"] - out["pre"]
    return out
