"""Construction du dataset H-24 vs clôture labellisé CLV."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from foot_clv.proxies import LIGUE_NOMS, cote_band, h_abs_band, tier_ligue

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "backtest_data.db"
DEFAULT_OUT = ROOT / "foot_clv" / "data" / "clv_samples.parquet"
DEFAULT_CSV = ROOT / "foot_clv" / "data" / "clv_samples.csv"


def _partner_key(market: str, outcome: str, h_val: float) -> tuple | None:
    """Clé du côté partenaire pour marge 2-way (approximatif)."""
    if market == "totals":
        other = "Under" if str(outcome).lower() == "over" else "Over"
        if str(outcome).lower() not in ("over", "under"):
            return None
        return (market, other, float(h_val))
    if market == "spreads":
        # Partenaire = autre équipe, ligne opposée — outcome inconnu ici ;
        # on matche plus tard via groupby fixture+market+h_opp
        return None
    return None


def build_clv_dataset(db_path: Path | str = DEFAULT_DB) -> pd.DataFrame:
    """
    Joint bt_odds_h24 ↔ bt_odds_cloture sur (fixture, market, outcome, h_val).
    Label : clv = cote_h24 / cote_close - 1
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"DB absente : {db_path}")

    con = sqlite3.connect(str(db_path))
    h24 = pd.read_sql_query(
        "SELECT fixture_id, market, outcome, h_val, cote AS cote_h24 FROM bt_odds_h24 "
        "WHERE cote > 1.01",
        con,
    )
    close = pd.read_sql_query(
        "SELECT fixture_id, market, outcome, h_val, cote AS cote_close FROM bt_odds_cloture "
        "WHERE cote > 1.01",
        con,
    )
    fx = pd.read_sql_query(
        "SELECT id AS fixture_id, ligue_id, saison, date_utc, home_name, away_name "
        "FROM bt_fixtures WHERE gh IS NOT NULL",
        con,
    )
    con.close()

    # Align h_val floats
    for df in (h24, close):
        df["h_val"] = pd.to_numeric(df["h_val"], errors="coerce").round(3)
        df["outcome"] = df["outcome"].astype(str)

    merged = h24.merge(
        close, on=["fixture_id", "market", "outcome", "h_val"], how="inner"
    )
    merged = merged.merge(fx, on="fixture_id", how="inner")
    merged["cote_h24"] = pd.to_numeric(merged["cote_h24"], errors="coerce")
    merged["cote_close"] = pd.to_numeric(merged["cote_close"], errors="coerce")
    merged = merged.dropna(subset=["cote_h24", "cote_close"])
    merged = merged[(merged["cote_h24"] > 1.01) & (merged["cote_close"] > 1.01)]

    merged["clv"] = merged["cote_h24"] / merged["cote_close"] - 1.0
    merged["clv_pos"] = (merged["clv"] > 0).astype(int)
    merged["h_abs"] = merged["h_val"].abs()
    merged["cote_band"] = merged["cote_h24"].map(cote_band)
    merged["h_band"] = merged["h_abs"].map(h_abs_band)
    merged["tier"] = merged["ligue_id"].map(tier_ligue)
    merged["ligue"] = merged["ligue_id"].map(lambda i: LIGUE_NOMS.get(int(i), str(i)))
    merged["implied_p"] = 1.0 / merged["cote_h24"]

    dt = pd.to_datetime(merged["date_utc"], errors="coerce", utc=True)
    merged["dow"] = dt.dt.dayofweek
    merged["date"] = dt.dt.tz_convert(None)

    # Marge 2-way (proxy liquidité / sharpness locale)
    merged["partner_vig"] = np.nan
    tot = merged[merged["market"] == "totals"].copy()
    if not tot.empty:
        tot["_side"] = tot["outcome"].str.lower()
        piv = tot.pivot_table(
            index=["fixture_id", "h_val"],
            columns="_side",
            values="cote_h24",
            aggfunc="first",
        )
        if "over" in piv.columns and "under" in piv.columns:
            piv = piv.dropna(subset=["over", "under"])
            piv["partner_vig"] = (1.0 / piv["over"] + 1.0 / piv["under"]) - 1.0
            tot_vig = piv["partner_vig"].rename("partner_vig").reset_index()
            merged = merged.merge(
                tot_vig, on=["fixture_id", "h_val"], how="left", suffixes=("", "_t")
            )
            merged["partner_vig"] = merged["partner_vig"].fillna(merged.get("partner_vig_t"))
            if "partner_vig_t" in merged.columns:
                merged = merged.drop(columns=["partner_vig_t"])

    # Spreads : cote partenaire sur ligne opposée (-h)
    spr = merged.loc[merged["market"] == "spreads", ["fixture_id", "h_val", "cote_h24"]].copy()
    if not spr.empty:
        by_line = {
            (int(r.fixture_id), round(float(r.h_val), 3)): float(r.cote_h24)
            for r in spr.itertuples()
        }
        vigs = []
        idxs = merged.index[merged["market"] == "spreads"]
        for idx in idxs:
            fid = int(merged.at[idx, "fixture_id"])
            h = round(float(merged.at[idx, "h_val"]), 3)
            cote = float(merged.at[idx, "cote_h24"])
            partner = by_line.get((fid, round(-h, 3)))
            if partner and partner > 1.0 and cote > 1.0:
                vigs.append((1.0 / cote + 1.0 / partner) - 1.0)
            else:
                vigs.append(np.nan)
        merged.loc[idxs, "partner_vig"] = vigs

    cols = [
        "fixture_id", "ligue_id", "ligue", "tier", "saison", "date", "dow",
        "home_name", "away_name", "market", "outcome", "h_val", "h_abs", "h_band",
        "cote_h24", "cote_close", "cote_band", "implied_p", "partner_vig",
        "clv", "clv_pos",
    ]
    return merged[cols].sort_values(["date", "fixture_id"]).reset_index(drop=True)


def save_dataset(df: pd.DataFrame, out_parquet: Path = DEFAULT_OUT, out_csv: Path = DEFAULT_CSV) -> None:
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(out_parquet, index=False)
    except Exception:
        # pyarrow optionnel
        pass
    # CSV échantillon / full (peut être lourd) — full ok ~150k rows
    df.to_csv(out_csv, index=False, encoding="utf-8")


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path) if path else DEFAULT_CSV
    if path.suffix == ".parquet" and path.is_file():
        return pd.read_parquet(path)
    if DEFAULT_OUT.is_file():
        try:
            return pd.read_parquet(DEFAULT_OUT)
        except Exception:
            pass
    csv_path = path if path.suffix == ".csv" else DEFAULT_CSV
    return pd.read_csv(csv_path, parse_dates=["date"])
