"""
Analyse de stratégie commune à tous les sports (foot, foot CLV, NHL, NBA, MLB, tennis).

Trois questions, dans cet ordre :
  1. CLV — bat-on la cote de clôture Pinnacle ? (signal rapide, peu bruité)
  2. Résultats réels — ROI, drawdown, et écart au résultat « attendu » par la CLV
  3. Simulateur de variance — le résultat observé est-il compatible avec l'edge supposé ?
     Combien de paris faut-il pour conclure ?

Chaque journal est d'abord ramené à un format standard par `normaliser(df, sport)` :
  date, segment, marche, cote, mise, profit, regle (bool), mult (gain/mise : 1.2, −1, 0, ±0.5…),
  clv (fraction, NaN si non tracké), clv_novig, edge (fraction), prob.

Limite : le simulateur tire des issues binaires (gagné/perdu). Les demi-résultats AH
(quarts de ligne) ont une variance un peu plus faible : la simulation est légèrement prudente.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SPORTS = ("foot", "foot_clv", "nhl", "nba", "mlb", "tennis")
_MLB_TAG = os.environ.get("MLB_SAISON_TAG", "SEC2027").strip() or "SEC2027"

# Pas de conclusion de direction avant ce nombre de CLV / CLEV.
N_CLV_DIRECTION = 200

# Marge Pinnacle typique à la clôture (overround 2 issues) — sert à convertir CLV brute en ROI attendu
MARGE_CLOTURE_DEFAUT = {
    "foot": 0.025, "foot_clv": 0.025, "nhl": 0.030, "nba": 0.030, "mlb": 0.030, "tennis": 0.040,
}

# Fichiers journaux (nom local ; dossier PA /home/chienblanc/data ou répertoire du script)
FICHIERS_SPORT = {
    "foot": ["historique_sniper.csv"],
    "foot_clv": ["historique_clv.csv"],
    "nhl": ["journal_trading_nhl_SEC2026xOmG.csv", "journal_trading_nhl.csv"],
    "nba": ["journal_trading_nba.csv"],
    "mlb": [f"sniper_history_{_MLB_TAG}.csv", f"sniper_history_f5_{_MLB_TAG}.csv"],
    "tennis": ["journal_trading_tennis.csv"],
}
URLS_SPORT = {
    "foot": ["https://chienblanc.pythonanywhere.com/data/historique_sniper.csv"],
    "nhl": ["https://chienblanc.pythonanywhere.com/data/journal_trading_nhl_SEC2026xOmG.csv"],
    "nba": ["https://chienblanc.pythonanywhere.com/data/journal_trading_nba.csv"],
    "mlb": [f"https://chienblanc.pythonanywhere.com/data/sniper_history_{_MLB_TAG}.csv",
            f"https://chienblanc.pythonanywhere.com/data/sniper_history_f5_{_MLB_TAG}.csv"],
    "tennis": ["https://chienblanc.pythonanywhere.com/data/journal_trading_tennis.csv"],
}
PA_DATA_DIR = "/home/chienblanc/data"
_ROOT = os.path.dirname(os.path.abspath(__file__))


# ──────────────────────────────────────────────────────────────
# Normalisation
# ──────────────────────────────────────────────────────────────
def code_resultat(statut) -> str | None:
    """'W', 'HW', 'V', 'HL', 'L' ou None (en attente / inconnu), tous formats de journal confondus."""
    s = str(statut or "").upper().strip()
    if not s or s in ("NAN", "NONE"):
        return None
    if "HALF-WON" in s or "DEMI-GAGN" in s or "HALF_WON" in s:
        return "HW"
    if "HALF-LOST" in s or "DEMI-PERD" in s or "HALF_LOST" in s:
        return "HL"
    if any(k in s for k in ("VOID", "REMB", "PUSH", "ANNUL")):
        return "V"
    if any(k in s for k in ("GAGN", "WON", "WIN", "✅")) or s == "W":
        return "W"
    if any(k in s for k in ("PERDU", "LOST", "LOSS", "❌")) or s == "L":
        return "L"
    return None


def _mult_depuis_code(code, cote) -> float:
    if code == "W":
        return cote - 1.0
    if code == "HW":
        return (cote - 1.0) / 2.0
    if code == "V":
        return 0.0
    if code == "HL":
        return -0.5
    if code == "L":
        return -1.0
    return np.nan


def _num(s) -> pd.Series:
    if s is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce",
    )


def _col(df, *noms):
    for n in noms:
        if n in df.columns:
            return df[n]
    return pd.Series(np.nan, index=df.index)


def _clv_depuis_close(cote, close):
    m = (cote > 1) & (close > 1)
    out = pd.Series(np.nan, index=cote.index)
    out[m] = cote[m] / close[m] - 1.0
    return out


def normaliser(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    """Journal brut (ou déjà enrichi par le dashboard) → format standard."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "segment", "marche", "cote", "mise", "profit",
                                     "regle", "mult", "clv", "clv_novig", "edge", "prob"])
    d = df.copy()
    out = pd.DataFrame(index=d.index)
    clv_ok = None

    if sport == "foot":
        out["date"] = _col(d, "Date")
        out["segment"] = _col(d, "Nom_Ligue", "Ligue").astype(str).str.split(" [", regex=False).str[0]
        mk = _col(d, "Marche")
        out["marche"] = mk.where(mk.notna(), _col(d, "Ligue").astype(str).map(
            lambda x: "totals" if "[totals]" in x.lower() else "spreads"))
        out["cote"] = _num(_col(d, "Cote_Prise"))
        out["mise"] = _num(_col(d, "Mise"))
        statut = _col(d, "Statut")
        profit = _num(_col(d, "Profit_Unites"))
        out["clv"] = _num(_col(d, "CLV"))
        out["clv_novig"] = _num(_col(d, "CLV_Novig"))
        out["edge"] = _num(_col(d, "Edge"))
        out["prob"] = _num(_col(d, "Prob_Modele"))
    elif sport == "foot_clv":
        out["date"] = _col(d, "created_at", "kickoff")
        out["segment"] = _col(d, "ligue", "sport_key").astype(str)
        out["marche"] = _col(d, "market").astype(str)
        out["cote"] = _num(_col(d, "cote_prise", "cote"))
        out["mise"] = _num(_col(d, "mise")).fillna(1.0)
        statut = pd.Series(None, index=d.index)
        profit = pd.Series(np.nan, index=d.index)
        close = _num(_col(d, "cote_cloture"))
        out["clv"] = _num(_col(d, "clv")).where(close > 1)
        out["clv_novig"] = np.nan
        out["edge"] = _num(_col(d, "score"))
        out["prob"] = np.nan
    elif sport in ("nhl", "nba"):
        out["date"] = _col(d, "Date")
        out["segment"] = _col(d, "Type_Marche", "Pari").astype(str)
        out["marche"] = out["segment"]
        out["cote"] = _num(_col(d, "Cote_Prise"))
        out["mise"] = _num(_col(d, "Mise_€", "Mise"))
        statut = _col(d, "Statut")
        profit = _num(_col(d, "P&L"))
        close = _num(_col(d, "Cote_CLV"))
        out["clv"] = _clv_depuis_close(out["cote"], close)
        if "CLV_OK" in d.columns:
            clv_ok = d["CLV_OK"].astype(str).str.upper().str.strip().eq("OUI")
        out["clv_novig"] = np.nan
        out["edge"] = _num(_col(d, "Edge(%)")) / 100.0
        out["prob"] = np.nan
    elif sport == "mlb":
        out["date"] = _col(d, "Date")
        pari = _col(d, "Pari").astype(str)
        out["segment"] = pari.map(lambda p: "F5" if p.upper().startswith("F5") else "Full Game")
        out["marche"] = pari.map(lambda p: "Totaux" if re.search(r"OVER|UNDER", p.upper()) else "Moneyline")
        out["cote"] = _num(_col(d, "Cote"))
        out["mise"] = _num(_col(d, "Mise"))
        statut = _col(d, "Result")
        profit = _num(_col(d, "Profit", "P&L"))
        clv_pct = _num(_col(d, "CLV_Fermeture"))
        close = _num(_col(d, "Cote_Fermeture"))
        out["clv"] = (clv_pct / 100.0).where(close > 1)
        out["clv_novig"] = _num(_col(d, "CLV_Novig")) / 100.0
        out["edge"] = _num(_col(d, "Edge")) / 100.0
        out["prob"] = _num(_col(d, "P_Modele"))
        if "CLV_OK" in d.columns:
            clv_ok = d["CLV_OK"].astype(str).str.upper().str.strip().eq("OUI")
            out.loc[~clv_ok, "clv_novig"] = np.nan
    elif sport == "tennis":
        out["date"] = _col(d, "Date")
        out["segment"] = _col(d, "Surface").astype(str)
        out["marche"] = _col(d, "Marche").astype(str).str.split("_").str[0]
        out["cote"] = _num(_col(d, "Cote"))
        out["mise"] = _num(_col(d, "Mise"))
        st_raw = _col(d, "Statut").astype(str).str.upper()
        res = _col(d, "Resultat").astype(str).str.upper().str.strip().replace({"P": "PUSH"})
        statut = st_raw.where(st_raw.isin(["GAGNÉ", "PERDU", "REMBOURSÉ", "PUSH"]),
                              res.where(st_raw.eq("REGLE")))
        profit = _num(_col(d, "PnL"))
        close = _num(_col(d, "CoteClose"))
        out["clv"] = _clv_depuis_close(out["cote"], close)
        if "CLV_OK" in d.columns:
            clv_ok = d["CLV_OK"].astype(str).str.upper().str.strip().eq("OUI")
        out["clv_novig"] = np.nan
        edge = _num(_col(d, "Edge"))
        out["edge"] = edge / 100.0 if edge.abs().median(skipna=True) > 1 else edge
        out["prob"] = _num(_col(d, "ProbaFinal", "ProbaModele"))
    else:
        raise ValueError(f"sport inconnu : {sport}")

    codes = statut.map(code_resultat)
    out["regle"] = codes.notna()
    out["mult"] = [_mult_depuis_code(c, k) if pd.notna(k) else np.nan for c, k in zip(codes, out["cote"])]
    out["profit"] = profit.where(profit.notna() & out["regle"], out["mult"] * out["mise"])
    out.loc[~out["regle"], "profit"] = np.nan

    if clv_ok is not None:
        out.loc[~clv_ok, "clv"] = np.nan
    else:
        out.loc[out["clv"] == 0, "clv"] = np.nan  # 0 exact = close non capturée (placeholder = cote prise)
    out["date"] = pd.to_datetime(out["date"], errors="coerce", utc=True, format="mixed").dt.tz_convert(None)
    if "Version_Modele" in d.columns:
        out["version"] = d["Version_Modele"].fillna("").astype(str).str.strip()
        out.loc[out["version"].isin(["nan", "None", "—"]), "version"] = ""
    else:
        out["version"] = ""
    out["heures"] = _num(_col(d, "Heures_Avant_KO"))
    out = out[(out["cote"] > 1) & (out["mise"] > 0)]
    return out.sort_values("date", na_position="first").reset_index(drop=True)


def charger_journal(sport: str, chemin: str | None = None) -> pd.DataFrame:
    """CSV local (PA data dir, dossier script, cwd) puis URL. Plusieurs fichiers (MLB FG + F5) concaténés."""
    noms = [chemin] if chemin else FICHIERS_SPORT.get(sport, [])
    frames = []
    for nom in noms:
        cands = [nom] if os.path.isabs(nom) else [
            os.path.join(PA_DATA_DIR, nom), os.path.join(_ROOT, nom), os.path.join(os.getcwd(), nom),
        ]
        for p in cands:
            if os.path.isfile(p):
                try:
                    frames.append(pd.read_csv(p, encoding="utf-8-sig"))
                except Exception:
                    pass
                break
    if not frames and not chemin:
        import requests
        for url in URLS_SPORT.get(sport, []):
            try:
                r = requests.get(url, timeout=20)
                if r.status_code == 200 and r.content:
                    from io import StringIO
                    frames.append(pd.read_csv(StringIO(r.content.decode("utf-8-sig"))))
            except Exception:
                pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ──────────────────────────────────────────────────────────────
# Statistiques
# ──────────────────────────────────────────────────────────────
def _pval_bilat(t: float) -> float:
    if t is None or not np.isfinite(t):
        return float("nan")
    return float(math.erfc(abs(t) / math.sqrt(2)))


def n_requis(moy: float, std: float, t_cible: float = 2.0) -> float:
    """Nombre de paris pour atteindre |t| = t_cible si la moyenne réelle vaut `moy`."""
    if not moy or not np.isfinite(moy) or not np.isfinite(std) or std <= 0:
        return float("inf")
    return float((t_cible * std / abs(moy)) ** 2)


def roi_attendu_depuis_clv(clv, marge: float):
    """CLV brute (prise/clôture − 1) → EV au prix juste : (1 + CLV)/(1 + marge) − 1."""
    return (1.0 + clv) / (1.0 + marge) - 1.0


@dataclass
class StatsCLV:
    n: int = 0
    moy: float = float("nan")
    mediane: float = float("nan")
    std: float = float("nan")
    t: float = float("nan")
    p: float = float("nan")
    pct_pos: float = float("nan")
    ic95: tuple = (float("nan"), float("nan"))
    roi_attendu: float = float("nan")
    source_roi: str = ""
    n_requis: float = float("inf")
    ev_t: float = float("nan")
    ev_ic95: tuple = (float("nan"), float("nan"))
    marge: float = float("nan")


def ev_par_pari(d: pd.DataFrame, marge: float) -> pd.Series:
    """EV estimée au prix juste de clôture : CLV no-vig si tracée, sinon CLV brute − marge."""
    return d["clv_novig"].where(d["clv_novig"].notna(), roi_attendu_depuis_clv(d["clv"], marge))


def analyser_clv(d: pd.DataFrame, marge: float) -> StatsCLV:
    v = d["clv"].dropna()
    s = StatsCLV(n=int(len(v)))
    if s.n == 0:
        return s
    s.moy, s.mediane = float(v.mean()), float(v.median())
    s.std = float(v.std(ddof=1)) if s.n > 1 else float("nan")
    if s.n > 1 and s.std > 0:
        se = s.std / math.sqrt(s.n)
        s.t = s.moy / se
        s.p = _pval_bilat(s.t)
        s.ic95 = (s.moy - 1.96 * se, s.moy + 1.96 * se)
    s.pct_pos = float((v > 0).mean())
    s.marge = marge
    ev = ev_par_pari(d, marge).dropna()
    n_nv = int(d["clv_novig"].notna().sum())
    s.roi_attendu = float(ev.mean()) if len(ev) else float("nan")
    s.source_roi = (f"CLV no-vig ({n_nv} paris) + CLV brute − marge {marge:.1%}" if n_nv
                    else f"CLV brute − marge clôture {marge:.1%}")
    if len(ev) > 1 and ev.std(ddof=1) > 0:
        se = float(ev.std(ddof=1)) / math.sqrt(len(ev))
        s.ev_t = s.roi_attendu / se
        s.ev_ic95 = (s.roi_attendu - 1.96 * se, s.roi_attendu + 1.96 * se)
    s.n_requis = n_requis(s.moy, s.std)
    return s


@dataclass
class StatsResultats:
    n: int = 0
    gagnes: int = 0
    perdus: int = 0
    nuls: int = 0
    mise_totale: float = 0.0
    pl: float = 0.0
    roi: float = float("nan")
    roi_se: float = float("nan")
    t: float = float("nan")
    p: float = float("nan")
    ic95: tuple = (float("nan"), float("nan"))
    max_dd: float = 0.0
    serie_perdante_max: int = 0
    cote_moy: float = float("nan")
    pl_attendu: float = float("nan")
    ecart_sigma: float = float("nan")
    n_requis: float = float("inf")


def _p_vrai(cote, roi):
    return np.clip((1.0 + roi) / cote, 0.001, 0.999)


def analyser_resultats(d: pd.DataFrame, roi_hyp: pd.Series | float | None = None) -> StatsResultats:
    r = d[d["regle"]].copy()
    s = StatsResultats(n=int(len(r)))
    if s.n == 0:
        return s
    s.gagnes = int((r["mult"] > 0).sum())
    s.perdus = int((r["mult"] < 0).sum())
    s.nuls = int((r["mult"] == 0).sum())
    s.mise_totale = float(r["mise"].sum())
    s.pl = float(r["profit"].sum())
    s.roi = s.pl / s.mise_totale if s.mise_totale > 0 else float("nan")
    s.cote_moy = float(r["cote"].mean())
    # ROI pondéré par la mise : variance via les rendements par pari
    w = r["mise"] / r["mise"].sum()
    ret = r["profit"] / r["mise"]
    var_w = float((w ** 2 * (ret - s.roi) ** 2).sum())
    if var_w > 0:
        s.roi_se = math.sqrt(var_w)
        s.t = s.roi / s.roi_se
        s.p = _pval_bilat(s.t)
        s.ic95 = (s.roi - 1.96 * s.roi_se, s.roi + 1.96 * s.roi_se)
    s.n_requis = n_requis(float(ret.mean()), float(ret.std(ddof=1)) if s.n > 1 else float("nan"))
    cum = r["profit"].cumsum()
    s.max_dd = float((cum.cummax().clip(lower=0) - cum).max())
    serie = best = 0
    for m in r["mult"]:
        serie = serie + 1 if m < 0 else 0
        best = max(best, serie)
    s.serie_perdante_max = best
    if roi_hyp is not None:
        roi_i = roi_hyp.reindex(r.index) if isinstance(roi_hyp, pd.Series) else pd.Series(roi_hyp, index=r.index)
        roi_i = roi_i.fillna(roi_i.mean() if roi_i.notna().any() else 0.0)
        p = _p_vrai(r["cote"].to_numpy(), roi_i.to_numpy())
        s.pl_attendu = float((r["mise"] * roi_i).sum())
        var = float((r["mise"].to_numpy() ** 2 * r["cote"].to_numpy() ** 2 * p * (1 - p)).sum())
        if var > 0:
            s.ecart_sigma = (s.pl - s.pl_attendu) / math.sqrt(var)
    return s


@dataclass
class Simulation:
    n_sims: int = 0
    n_paris: int = 0
    roi_hyp: float = float("nan")
    pl_percentiles: dict = field(default_factory=dict)
    p_perte: float = float("nan")
    rang_reel: float = float("nan")
    p_sans_edge: float = float("nan")
    dd_median: float = float("nan")
    dd_p95: float = float("nan")
    eventail: pd.DataFrame | None = None


def simuler_variance(d: pd.DataFrame, roi_hyp: float, n_sims: int = 5000, n_paris: int | None = None,
                     pl_reel: float | None = None, seed: int = 42, max_points: int = 300) -> Simulation:
    """Monte Carlo des mêmes paris (cotes, mises) sous l'hypothèse d'un ROI vrai `roi_hyp`.
    n_paris > nb paris réglés : rééchantillonne les paris (projection d'un volume futur)."""
    r = d[d["regle"]] if d["regle"].any() else d
    if r.empty:
        return Simulation()
    rng = np.random.default_rng(seed)
    cotes = r["cote"].to_numpy(dtype=float)
    mises = r["mise"].to_numpy(dtype=float)
    if n_paris and n_paris != len(cotes):
        idx = rng.integers(0, len(cotes), size=n_paris)
        cotes, mises = cotes[idx], mises[idx]
    n = len(cotes)
    sim = Simulation(n_sims=n_sims, n_paris=n, roi_hyp=roi_hyp)

    def _tirer(roi):
        p = _p_vrai(cotes, roi).astype(np.float32)
        gagne = rng.random((n_sims, n), dtype=np.float32) < p
        return np.where(gagne, mises * (cotes - 1), -mises).astype(np.float32)

    profits = _tirer(roi_hyp)
    cum = np.cumsum(profits, axis=1)
    finals = cum[:, -1]
    sim.pl_percentiles = {q: float(np.percentile(finals, q)) for q in (5, 25, 50, 75, 95)}
    sim.p_perte = float((finals < 0).mean())
    dd = (np.maximum.accumulate(np.maximum(cum, 0), axis=1) - cum).max(axis=1)
    sim.dd_median, sim.dd_p95 = float(np.median(dd)), float(np.percentile(dd, 95))
    pas = max(1, n // max_points)
    cols = np.arange(pas - 1, n, pas)
    sim.eventail = pd.DataFrame({
        "pari": cols + 1,
        "p5": np.percentile(cum[:, cols], 5, axis=0),
        "p50": np.percentile(cum[:, cols], 50, axis=0),
        "p95": np.percentile(cum[:, cols], 95, axis=0),
    })
    if pl_reel is not None and n == int(r["regle"].sum() or len(r)):
        sim.rang_reel = float((finals <= pl_reel).mean())
        del profits, cum
        finals0 = _tirer(0.0).sum(axis=1)
        sim.p_sans_edge = float((finals0 >= pl_reel).mean())
    return sim


@dataclass
class Verdict:
    clv: str = ""
    resultats: str = ""
    global_: str = ""
    niveau: str = "info"


def verdict(sc: StatsCLV, sr: StatsResultats, sport: str) -> Verdict:
    """Le juge est l'EV estimée (CLV hors marge) : battre la clôture brute ne suffit pas,
    il faut la battre de plus que la marge Pinnacle."""
    v = Verdict()
    ok = sc.n >= N_CLV_DIRECTION
    clv_txt = f"CLV brute {sc.moy:+.2%} (t={sc.t:.1f})" if sc.n > 1 else "CLV brute N/A"
    ev_txt = f"EV estimée {sc.roi_attendu:+.2%} (t={sc.ev_t:.1f})" if np.isfinite(sc.ev_t) else "EV estimée N/A"
    if not ok:
        ic = ""
        if np.isfinite(sc.ev_ic95[0]) and np.isfinite(sc.ev_ic95[1]):
            ic = f" IC95 CLEV/EV [{sc.ev_ic95[0]:+.2%} ; {sc.ev_ic95[1]:+.2%}]."
        v.clv = f"Seulement {sc.n} paris avec CLV — trop tôt (viser ≥ {N_CLV_DIRECTION}).{ic}"
    elif sc.ev_t >= 2:
        v.clv = f"{ev_txt} significativement positive ; {clv_txt}. Le marché valide les prises."
    elif sc.ev_t <= -2 and np.isfinite(sc.t) and sc.t >= 2:
        v.clv = (f"{clv_txt} : on bat la clôture, mais de moins que la marge (~{sc.marge:.1%}) → {ev_txt}. "
                 "Il faut des prises plus tôt / plus sélectives.")
    elif sc.ev_t <= -2 and np.isfinite(sc.t) and sc.t <= -2:
        v.clv = f"{clv_txt} et {ev_txt} : le marché va contre nos prises — le modèle ne bat pas la clôture."
    elif sc.ev_t <= -2:
        v.clv = f"{clv_txt} : on ne bat pas la clôture de plus que la marge (~{sc.marge:.1%}) → {ev_txt}."
    else:
        nr = f"~{sc.n_requis:,.0f}".replace(",", " ") if np.isfinite(sc.n_requis) else "∞"
        v.clv = f"{clv_txt}, {ev_txt} : non concluant — ~{nr} paris pour trancher sur la CLV brute."
    if sr.n == 0:
        v.resultats = "Résultats : aucun pari réglé dans ce journal."
    elif not np.isfinite(sr.ecart_sigma):
        v.resultats = f"Résultats : ROI {sr.roi:+.2%} sur {sr.n} paris (pas de référence CLV pour comparer)."
    elif sr.ecart_sigma <= -2:
        v.resultats = (f"Résultats nettement sous l'attendu ({sr.ecart_sigma:+.1f}σ) : "
                       "vérifier le règlement des paris / la capture des cotes avant d'accuser la variance.")
    elif sr.ecart_sigma >= 2:
        v.resultats = f"Résultats nettement au-dessus de l'attendu ({sr.ecart_sigma:+.1f}σ) : probablement de la chance."
    else:
        v.resultats = (f"ROI réel {sr.roi:+.2%} vs attendu {sc.roi_attendu:+.2%} ({sr.ecart_sigma:+.1f}σ) : "
                       "écart compatible avec la variance normale.")
    if ok and sc.ev_t >= 2:
        v.global_, v.niveau = "Stratégie gagnante selon la CLV : maintenir, les résultats suivront avec le volume.", "success"
    elif ok and sc.ev_t <= -2:
        v.global_, v.niveau = "Stratégie perdante selon la CLV : corriger le modèle / le timing avant d'augmenter le volume.", "error"
    else:
        v.global_, v.niveau = "Pas encore de conclusion statistique : continuer à collecter (paper trading).", "warning"
    return v


def segments(d: pd.DataFrame, col: str = "segment", marge: float = 0.03) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(col, dropna=False):
        sc = analyser_clv(g, marge)
        sr = analyser_resultats(g)
        rows.append({
            "Segment": key, "Paris": len(g), "n CLV": sc.n,
            "CLV moy (%)": sc.moy * 100, "t CLV": sc.t, "% CLV>0": sc.pct_pos * 100,
            "Réglés": sr.n, "P&L": sr.pl, "ROI (%)": sr.roi * 100, "t ROI": sr.t,
        })
    df = pd.DataFrame(rows)
    return df.sort_values("Paris", ascending=False).round(2) if not df.empty else df


# ──────────────────────────────────────────────────────────────
# Rapport texte
# ──────────────────────────────────────────────────────────────
def _pct(x, d=2):
    return f"{x:+.{d}%}" if x is not None and np.isfinite(x) else "N/A"


def rapport_texte(d: pd.DataFrame, sport: str, marge: float | None = None,
                  n_sims: int = 5000, unite: str = "U") -> str:
    marge = MARGE_CLOTURE_DEFAUT.get(sport, 0.03) if marge is None else marge
    sc = analyser_clv(d, marge)
    roi_h = ev_par_pari(d, marge)
    sr = analyser_resultats(d, roi_hyp=roi_h if sc.n else None)
    v = verdict(sc, sr, sport)
    L = [f"=== ANALYSE STRATÉGIE — {sport.upper()} ===",
         f"Paris : {len(d)} | période : {d['date'].min():%Y-%m-%d} → {d['date'].max():%Y-%m-%d}"
         if d["date"].notna().any() else f"Paris : {len(d)}",
         "", "1. CLV (vs clôture Pinnacle)",
         f"   n={sc.n}  moyenne={_pct(sc.moy)}  médiane={_pct(sc.mediane)}  % > 0 = {sc.pct_pos:.1%}"
         if sc.n else "   aucune CLV tracée",
         ]
    if sc.n > 1:
        clev = stats_intervalle(d["clv_novig"] if "clv_novig" in d.columns else [])
        L += [f"   t={sc.t:.2f}  p={sc.p:.3f}  IC95=[{_pct(sc.ic95[0])} ; {_pct(sc.ic95[1])}]",
              f"   CLEV n={clev['n']}  moyenne={_pct(clev['moy'])}  "
              f"IC95=[{_pct(clev['ic95'][0])} ; {_pct(clev['ic95'][1])}]",
              f"   EV estimée (ROI attendu) = {_pct(sc.roi_attendu)}  t={sc.ev_t:.2f}  "
              f"IC95=[{_pct(sc.ev_ic95[0])} ; {_pct(sc.ev_ic95[1])}]  ({sc.source_roi})",
              f"   paris requis pour t=2 : {sc.n_requis:,.0f}".replace(",", " ") if np.isfinite(sc.n_requis) else ""]
    L += ["", "2. Résultats réels"]
    if sr.n:
        L += [f"   réglés={sr.n} (G {sr.gagnes} / P {sr.perdus} / nuls {sr.nuls})  cote moy={sr.cote_moy:.2f}",
              f"   mise={sr.mise_totale:.2f} {unite}  P&L={sr.pl:+.2f} {unite}  ROI={_pct(sr.roi)}  "
              f"(t={sr.t:.2f}, IC95=[{_pct(sr.ic95[0])} ; {_pct(sr.ic95[1])}])",
              f"   drawdown max={sr.max_dd:.2f} {unite}  pire série perdante={sr.serie_perdante_max}"]
        if np.isfinite(sr.pl_attendu):
            L.append(f"   P&L attendu par la CLV={sr.pl_attendu:+.2f} {unite}  écart={sr.ecart_sigma:+.2f}σ")
    else:
        L.append("   aucun pari réglé")
    L += ["", "3. Simulateur de variance (mêmes cotes et mises)"]
    if sr.n >= 10:
        for label, roi in (("ROI attendu par la CLV", sc.roi_attendu if sc.n else 0.0),
                           ("Sans edge (ROI 0)", 0.0), ("Edge +3 %", 0.03)):
            if not np.isfinite(roi):
                continue
            sim = simuler_variance(d, roi, n_sims=n_sims, pl_reel=sr.pl)
            pc = sim.pl_percentiles
            L.append(f"   [{label} : {roi:+.2%}] P&L P5={pc[5]:+.1f} P50={pc[50]:+.1f} P95={pc[95]:+.1f} {unite} | "
                     f"P(perte)={sim.p_perte:.0%} | DD méd={sim.dd_median:.1f} P95={sim.dd_p95:.1f}"
                     + (f" | rang du réel={sim.rang_reel:.0%}" if np.isfinite(sim.rang_reel) else ""))
        sim0 = simuler_variance(d, 0.0, n_sims=n_sims, pl_reel=sr.pl)
        if np.isfinite(sim0.p_sans_edge):
            L.append(f"   Probabilité d'un P&L ≥ réel sans aucun edge : {sim0.p_sans_edge:.1%}")
    else:
        L.append("   pas assez de paris réglés (≥ 10)")
    L += ["", "VERDICT", f"   {v.clv}", f"   {v.resultats}", f"   → {v.global_}"]
    seg = segments(d, marge=marge)
    if not seg.empty:
        L += ["", "Par segment :", seg.head(15).to_string(index=False)]
    return "\n".join(x for x in L if x is not None)


# ──────────────────────────────────────────────────────────────
# Avant / après mise à jour
# ──────────────────────────────────────────────────────────────
def stats_intervalle(vals) -> dict:
    """Moyenne, t et IC95 d'une série de CLV ou de CLEV, en fraction."""
    v = pd.to_numeric(pd.Series(vals), errors="coerce").dropna()
    n = int(len(v))
    out = {"n": n, "moy": float("nan"), "t": float("nan"), "ic95": (float("nan"), float("nan"))}
    if n == 0:
        return out
    out["moy"] = float(v.mean())
    if n > 1:
        std = float(v.std(ddof=1))
        if std > 0:
            se = std / math.sqrt(n)
            out["t"] = out["moy"] / se
            out["ic95"] = (out["moy"] - 1.96 * se, out["moy"] + 1.96 * se)
    return out


def decouper_maj(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Avant = paris sans version (ancien modèle). Après = version renseignée (refonte)."""
    if d is None or d.empty or "version" not in d.columns:
        vide = d.iloc[0:0] if d is not None else pd.DataFrame()
        return vide, vide
    v = d["version"].fillna("").astype(str).str.strip()
    return d[v.eq("")].copy(), d[v.ne("")].copy()


def _welch(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """t et p de Welch : la moyenne de `b` diffère-t-elle de celle de `a` ?"""
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    se = math.sqrt(va / len(a) + vb / len(b))
    if se <= 0:
        return float("nan"), float("nan")
    t = (float(b.mean()) - float(a.mean())) / se
    return t, _pval_bilat(t)


def _ligne_periode(nom: str, d: pd.DataFrame, marge: float) -> dict:
    sc = analyser_clv(d, marge)
    sr = analyser_resultats(d)
    heures = d["heures"].dropna() if "heures" in d.columns else pd.Series(dtype=float)
    nv = d["clv_novig"].dropna() if "clv_novig" in d.columns else pd.Series(dtype=float)
    clev = stats_intervalle(nv)
    return {
        "Période": nom,
        "Paris": int(len(d)),
        "Réglés": sr.n,
        "En cours": int((~d["regle"]).sum()) if len(d) else 0,
        "n CLV": sc.n,
        "CLV brute": sc.moy,
        "IC95 CLV bas": sc.ic95[0],
        "IC95 CLV haut": sc.ic95[1],
        "% CLV>0": sc.pct_pos,
        "n CLEV": clev["n"],
        "CLEV": clev["moy"],
        "IC95 CLEV bas": clev["ic95"][0],
        "IC95 CLEV haut": clev["ic95"][1],
        "EV estimée": sc.roi_attendu,
        "P&L": sr.pl,
        "ROI": sr.roi,
        "H avant KO médian": float(heures.median()) if len(heures) else float("nan"),
        "_sc": sc,
        "_sr": sr,
        "_clev": clev,
    }


def comparer_avant_apres(d: pd.DataFrame, marge: float) -> dict:
    """Bilan CLV / résultats avant vs après la mise à jour, sans conclure trop tôt."""
    avant, apres = decouper_maj(d)
    la, lb = _ligne_periode("Avant", avant, marge), _ligne_periode("Après", apres, marge)
    t_clv, p_clv = _welch(avant["clv"], apres["clv"]) if len(avant) and len(apres) else (float("nan"), float("nan"))
    versions = sorted({v for v in apres.get("version", pd.Series(dtype=str)).astype(str) if v})
    niveau, message = "warning", ""
    n_juge = lb["n CLEV"] if lb["n CLEV"] else lb["n CLV"]
    ic = lb["_clev"]["ic95"] if lb["n CLEV"] else lb["_sc"].ic95
    ic_txt = (
        f"IC95 [{_pct(ic[0])} ; {_pct(ic[1])}]"
        if np.isfinite(ic[0]) and np.isfinite(ic[1]) else "IC95 N/A"
    )
    if n_juge < N_CLV_DIRECTION:
        mesure = "CLEV" if lb["n CLEV"] else "CLV"
        valeur = lb["CLEV"] if lb["n CLEV"] else lb["CLV brute"]
        message = (
            f"Trop tôt pour dire si l'on va dans la bonne direction : "
            f"{lb['Paris']} paris après la mise à jour, dont {lb['n CLV']} CLV "
            f"et {lb['n CLEV']} CLEV. Il faut au moins {N_CLV_DIRECTION} CLEV. "
            f"Pour l'instant, {mesure} {_pct(valeur)}, {ic_txt}."
        )
    else:
        clev = lb["CLEV"] if lb["n CLEV"] else lb["EV estimée"]
        if np.isfinite(ic[0]) and ic[0] > 0:
            niveau = "success"
            message = (
                f"Bonne direction : CLEV {_pct(clev)}, {ic_txt}. "
                f"L'intervalle est entièrement au-dessus de zéro."
            )
        elif np.isfinite(ic[1]) and ic[1] < 0:
            niveau = "error"
            message = (
                f"Mauvaise direction : CLEV {_pct(clev)}, {ic_txt}. "
                f"L'intervalle est entièrement sous zéro : le prix juste de clôture n'est pas battu."
            )
        else:
            message = (
                f"CLEV {_pct(clev)}, {ic_txt}. "
                f"L'intervalle traverse zéro : la direction n'est pas encore tranchée."
            )
    return {
        "avant": la, "apres": lb, "t_clv": t_clv, "p_clv": p_clv,
        "versions": versions, "niveau": niveau, "message": message,
        "n_avant": int(len(avant)), "n_apres": int(len(apres)),
    }


def tableau_avant_apres(cmp: dict) -> pd.DataFrame:
    rows = []
    for cle in ("avant", "apres"):
        r = {k: v for k, v in cmp[cle].items() if not k.startswith("_")}
        rows.append(r)
    df = pd.DataFrame(rows)
    for col in (
        "CLV brute", "IC95 CLV bas", "IC95 CLV haut", "% CLV>0",
        "CLEV", "IC95 CLEV bas", "IC95 CLEV haut", "EV estimée", "ROI",
    ):
        if col in df.columns:
            df[col] = df[col].map(lambda x: round(x * 100, 2) if pd.notna(x) else np.nan)
    df = df.rename(columns={
        "CLV brute": "CLV brute (%)",
        "IC95 CLV bas": "IC95 CLV bas (%)",
        "IC95 CLV haut": "IC95 CLV haut (%)",
        "% CLV>0": "% CLV>0",
        "CLEV": "CLEV (%)",
        "IC95 CLEV bas": "IC95 CLEV bas (%)",
        "IC95 CLEV haut": "IC95 CLEV haut (%)",
        "EV estimée": "EV estimée (%)",
        "ROI": "ROI (%)",
        "P&L": "P&L (U)",
    })
    if "P&L" in df.columns:
        df["P&L"] = df["P&L"].map(lambda x: round(x, 2) if pd.notna(x) else np.nan)
    if "H avant KO médian" in df.columns:
        df["H avant KO médian"] = df["H avant KO médian"].map(lambda x: round(x, 1) if pd.notna(x) else np.nan)
    return df


def rapport_avant_apres(d: pd.DataFrame, sport: str, marge: float | None = None) -> str:
    marge = MARGE_CLOTURE_DEFAUT.get(sport, 0.03) if marge is None else marge
    cmp = comparer_avant_apres(d, marge)
    versions = ", ".join(cmp["versions"]) if cmp["versions"] else "aucune"
    L = [
        f"=== AVANT / APRÈS MISE À JOUR — {sport.upper()} ===",
        f"Versions après : {versions}",
        "Coupure : version modèle vide = avant ; version renseignée = après.",
        "",
    ]
    for cle, titre in (("avant", "AVANT"), ("apres", "APRÈS")):
        r = cmp[cle]
        L += [
            titre,
            f"   paris={r['Paris']}  réglés={r['Réglés']}  en cours={r['En cours']}",
            f"   CLV brute n={r['n CLV']}  moy={_pct(r['CLV brute'])}  "
            f"IC95=[{_pct(r['IC95 CLV bas'])} ; {_pct(r['IC95 CLV haut'])}]  "
            f"% > 0 = {_pct(r['% CLV>0']) if np.isfinite(r['% CLV>0']) else 'N/A'}",
            f"   CLEV n={r['n CLEV']}  moy={_pct(r['CLEV'])}  "
            f"IC95=[{_pct(r['IC95 CLEV bas'])} ; {_pct(r['IC95 CLEV haut'])}]",
            f"   EV estimée={_pct(r['EV estimée'])}",
            f"   P&L={r['P&L']:+.2f}  ROI={_pct(r['ROI'])}" if r["Réglés"] else "   aucun pari réglé",
            f"   délai médian avant KO={r['H avant KO médian']:.1f} h" if np.isfinite(r["H avant KO médian"]) else "   délai avant KO : non tracé",
            "",
        ]
    if cmp["apres"]["n CLEV"] >= N_CLV_DIRECTION and np.isfinite(cmp["t_clv"]):
        L.append(f"Écart de CLV brute après − avant : t={cmp['t_clv']:.2f}  p={cmp['p_clv']:.3f}")
        L.append("")
    L += ["DIRECTION", f"   {cmp['message']}"]
    return "\n".join(L)


# ──────────────────────────────────────────────────────────────
# Onglet Streamlit
# ──────────────────────────────────────────────────────────────
def afficher_onglet_strategie(df_brut: pd.DataFrame, sport: str, unite: str = "U",
                              cle: str | None = None) -> None:
    import plotly.graph_objects as go
    import streamlit as st

    k = cle or f"strat_{sport}"
    d = normaliser(df_brut, sport)
    if d.empty:
        st.info("Journal vide — rien à analyser.")
        return
    marge = st.number_input("Marge Pinnacle à la clôture (overround 2 issues)", 0.0, 0.10,
                            float(MARGE_CLOTURE_DEFAUT.get(sport, 0.03)), 0.005, format="%.3f",
                            key=f"{k}_marge",
                            help="Sert à convertir la CLV brute en ROI attendu : (1+CLV)/(1+marge) − 1.")
    if "version" in d.columns and d["version"].astype(str).str.strip().ne("").any():
        cmp = comparer_avant_apres(d, marge)
        st.subheader("Avant / après la mise à jour")
        getattr(st, cmp["niveau"])(cmp["message"])
        st.dataframe(tableau_avant_apres(cmp), use_container_width=True, hide_index=True)
        if cmp["versions"]:
            st.caption("Après = " + ", ".join(cmp["versions"]) + ". Avant = paris sans version modèle.")
        st.caption(
            "CLEV = CLV sans la marge, comparée au prix juste de clôture. "
            "L'IC95 dit dans quelle fourchette se trouve la vraie moyenne."
        )
        if cmp["avant"]["n CLEV"] < 30:
            st.caption(
                f"CLEV avant : seulement {cmp['avant']['n CLEV']} pari(s) tracé(s). "
                "La comparaison avant/après se lit surtout sur la CLV brute."
            )
        vue = st.radio("Période analysée ci-dessous", ["Tout", "Avant", "Après"], horizontal=True, key=f"{k}_periode")
        if vue != "Tout":
            avant, apres = decouper_maj(d)
            d = avant if vue == "Avant" else apres
            if d.empty:
                st.info("Aucun pari dans cette période.")
                return
    sc = analyser_clv(d, marge)
    roi_h = ev_par_pari(d, marge)
    sr = analyser_resultats(d, roi_hyp=roi_h if sc.n else None)
    v = verdict(sc, sr, sport)
    getattr(st, v.niveau)(f"**{v.global_}**\n\n- {v.clv}\n- {v.resultats}")

    t1, t2, t3 = st.tabs(["1️⃣ CLV", "2️⃣ Résultats réels", "3️⃣ Simulateur de variance"])
    with t1:
        clev = stats_intervalle(d["clv_novig"] if "clv_novig" in d.columns else [])
        c = st.columns(5)
        c[0].metric("Paris avec CLV", sc.n)
        c[1].metric("CLV brute", _pct(sc.moy), help=f"IC95 [{_pct(sc.ic95[0])} ; {_pct(sc.ic95[1])}]")
        c[2].metric(
            "IC95 CLV",
            f"{_pct(sc.ic95[0])} → {_pct(sc.ic95[1])}" if np.isfinite(sc.ic95[0]) else "N/A",
        )
        c[3].metric("CLEV", _pct(clev["moy"]), help="CLV sans la marge, prix juste de clôture.")
        c[4].metric(
            "IC95 CLEV",
            f"{_pct(clev['ic95'][0])} → {_pct(clev['ic95'][1])}" if np.isfinite(clev["ic95"][0]) else "N/A",
            help=f"n = {clev['n']}",
        )
        if np.isfinite(sc.n_requis) and sc.n:
            st.caption(f"À ce niveau de CLV, il faut ~{sc.n_requis:,.0f} paris pour atteindre t = 2.".replace(",", " "))
        dc = d.dropna(subset=["clv"])
        if len(dc) >= 10:
            fen = st.slider("Fenêtre glissante", 10, 300, min(100, max(10, len(dc) // 3)), 10, key=f"{k}_fen")
            fig = go.Figure()
            x = dc["date"] if dc["date"].notna().all() else np.arange(len(dc))
            fig.add_trace(go.Scatter(x=x, y=dc["clv"].rolling(fen, min_periods=10).mean() * 100,
                                     name=f"CLV glissante {fen}", line=dict(color="#00BFFF")))
            fig.add_trace(go.Scatter(x=x, y=dc["clv"].expanding().mean() * 100, name="CLV cumulée",
                                     line=dict(color="#FFD700", dash="dot")))
            fig.add_hline(y=0, line_color="#888")
            fig.update_layout(template="plotly_dark", height=320, yaxis_title="CLV (%)",
                              margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True, key=f"{k}_clvfig")
        seg = segments(d, marge=marge)
        if not seg.empty:
            st.dataframe(seg, use_container_width=True, hide_index=True)

    with t2:
        if sr.n == 0:
            st.info("Aucun pari réglé (ce journal ne suit peut-être que la CLV).")
        else:
            c = st.columns(5)
            c[0].metric("Paris réglés", sr.n, help=f"G {sr.gagnes} / P {sr.perdus} / nuls {sr.nuls}")
            c[1].metric("P&L", f"{sr.pl:+.2f} {unite}")
            c[2].metric("ROI", _pct(sr.roi), help=f"IC95 [{_pct(sr.ic95[0])} ; {_pct(sr.ic95[1])}]")
            c[3].metric("t-stat ROI", f"{sr.t:.2f}" if np.isfinite(sr.t) else "N/A")
            c[4].metric("Drawdown max", f"{sr.max_dd:.2f} {unite}", help=f"Pire série : {sr.serie_perdante_max} pertes")
            if np.isfinite(sr.pl_attendu):
                c = st.columns(3)
                c[0].metric("P&L attendu (CLV)", f"{sr.pl_attendu:+.2f} {unite}")
                c[1].metric("Chance / malchance", f"{sr.pl - sr.pl_attendu:+.2f} {unite}")
                c[2].metric("Écart", f"{sr.ecart_sigma:+.2f} σ")
            r = d[d["regle"]].reset_index(drop=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=r["profit"].cumsum(), name="P&L réel", line=dict(color="#00FF88")))
            if sc.n:
                roi_i = roi_h.reindex(d.index)[d["regle"]].fillna(sc.roi_attendu).reset_index(drop=True)
                fig.add_trace(go.Scatter(y=(r["mise"] * roi_i).cumsum(), name="P&L attendu (CLV)",
                                         line=dict(color="#FFD700", dash="dash")))
            fig.add_hline(y=0, line_color="#888")
            fig.update_layout(template="plotly_dark", height=320, xaxis_title="Pari n°",
                              yaxis_title=f"P&L cumulé ({unite})", margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True, key=f"{k}_plfig")

    with t3:
        if sr.n < 10:
            st.info("Il faut au moins 10 paris réglés pour simuler.")
            return
        c = st.columns(3)
        defaut = float(np.clip(sc.roi_attendu if np.isfinite(sc.roi_attendu) else 0.0, -0.2, 0.2))
        roi_sim = c[0].number_input("ROI vrai supposé", -0.20, 0.20, round(defaut, 4), 0.005, format="%.4f",
                                    key=f"{k}_roi", help="Par défaut : le ROI attendu par la CLV.")
        n_paris = c[1].number_input("Nombre de paris simulés", 10, 20000, int(sr.n), 50, key=f"{k}_n",
                                    help="= paris réglés pour comparer au réel ; plus grand pour projeter.")
        n_sims = c[2].select_slider("Simulations", [1000, 2000, 5000, 10000], 5000, key=f"{k}_sims")
        sim = simuler_variance(d, roi_sim, n_sims=int(n_sims), n_paris=int(n_paris), pl_reel=sr.pl)
        pc = sim.pl_percentiles
        c = st.columns(5)
        c[0].metric("P&L médian", f"{pc[50]:+.1f} {unite}")
        c[1].metric("Intervalle 90 %", f"{pc[5]:+.0f} → {pc[95]:+.0f}")
        c[2].metric("P(finir en perte)", f"{sim.p_perte:.0%}")
        c[3].metric("Drawdown P95", f"{sim.dd_p95:.1f} {unite}", help=f"Médiane {sim.dd_median:.1f}")
        if np.isfinite(sim.rang_reel):
            c[4].metric("Rang du réel", f"{sim.rang_reel:.0%}",
                        help="Part des simulations qui finissent sous le P&L réel. <5 % ou >95 % = atypique.")
        if np.isfinite(sim.p_sans_edge):
            st.caption(f"Sans aucun edge (ROI 0), un P&L ≥ au réel arrive dans {sim.p_sans_edge:.1%} des cas.")
        ev = sim.eventail
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ev["pari"], y=ev["p95"], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=ev["pari"], y=ev["p5"], fill="tonexty", fillcolor="rgba(0,191,255,0.2)",
                                 line=dict(width=0), name="90 % des trajectoires"))
        fig.add_trace(go.Scatter(x=ev["pari"], y=ev["p50"], line=dict(color="#00BFFF"), name="Médiane"))
        if int(n_paris) == sr.n:
            reel = d[d["regle"]]["profit"].cumsum().reset_index(drop=True)
            fig.add_trace(go.Scatter(x=np.arange(1, len(reel) + 1), y=reel, line=dict(color="#00FF88"),
                                     name="Réel"))
        fig.add_hline(y=0, line_color="#888")
        fig.update_layout(template="plotly_dark", height=360, xaxis_title="Pari n°",
                          yaxis_title=f"P&L cumulé ({unite})", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True, key=f"{k}_simfig")
