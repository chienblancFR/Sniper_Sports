"""
Suivi CLV du sniper foot pour dashboard_foot.py (section « 📐 CLV & Suivi »).

Statistiques pures (testables sans Streamlit) + rendu Streamlit.
Sources : historique_sniper.csv (paris_log enrichi) et snapshots_foot.csv
(odds_snapshots exportés par le bot toutes les FOOT_SNAPSHOTS_EXPORT_MIN minutes).
"""
from __future__ import annotations

import os
from io import StringIO

import numpy as np
import pandas as pd

COLS_NUM = [
    "CLV", "CLV_Novig", "Edge", "EV_Modele", "Cote_Prise", "Cote_Cloture",
    "Cote_Ouverture", "Heures_Avant_KO", "Profit_Unites", "Mise",
    "P_Novig_Prise", "P_Novig_Cloture", "Prob_Modele", "Prob_Brute",
    "Ligne_Ouverture", "Ligne_Cloture", "Ligne_Changee",
]

BUCKETS_H = [
    (-np.inf, 1, "<1h"), (1, 6, "1-6h"), (6, 24, "6-24h"),
    (24, 48, "24-48h"), (48, 72, "48-72h"), (72, np.inf, ">72h"),
]
BUCKETS_COTE = [(0, 1.80, "<1.80"), (1.80, 1.95, "1.80-1.95"), (1.95, 2.10, "1.95-2.10"),
                (2.10, 2.40, "2.10-2.40"), (2.40, np.inf, "≥2.40")]
BUCKETS_EDGE = [(-np.inf, 0.03, "<3%"), (0.03, 0.05, "3-5%"), (0.05, 0.07, "5-7%"),
                (0.07, 0.10, "7-10%"), (0.10, 0.15, "10-15%"), (0.15, np.inf, "≥15%")]

DIMENSIONS = {
    "Ligue": "Nom_Ligue",
    "Tier": "Tier",
    "Marché": "Marche",
    "Timing (H avant KO)": "Bucket_H",
    "Bande de cote": "Bucket_Cote",
    "Bande d'edge": "Bucket_Edge",
    "Version modèle": "Version_Modele",
}

STATUTS_REGLES = {"WON", "HALF-WON", "VOID", "HALF-LOST", "LOST"}
EDGE_MAX_DEFAUT = 0.15


def _bucket(val, buckets) -> str | None:
    if val is None or pd.isna(val):
        return None
    for lo, hi, lab in buckets:
        if lo <= val < hi:
            return lab
    return None


def preparer(df: pd.DataFrame) -> pd.DataFrame:
    """Colonnes numériques + buckets. Tolère un CSV ancien (colonnes manquantes)."""
    d = df.copy()
    for c in COLS_NUM:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        else:
            d[c] = np.nan
    if "Marche" not in d.columns or d["Marche"].isna().all():
        d["Marche"] = d.get("Ligue", pd.Series("", index=d.index)).astype(str).map(
            lambda x: "totals" if "[totals]" in x.lower() else "spreads"
        )
    for c in ("Tier", "Version_Modele"):
        if c not in d.columns:
            d[c] = None
        d[c] = d[c].fillna("—").astype(str)
    if "Nom_Ligue" not in d.columns:
        d["Nom_Ligue"] = d.get("Ligue", pd.Series("", index=d.index)).astype(str).str.split(" [", regex=False).str[0]
    d["Bucket_H"] = d["Heures_Avant_KO"].map(lambda v: _bucket(v, BUCKETS_H)).fillna("—")
    d["Bucket_Cote"] = d["Cote_Prise"].map(lambda v: _bucket(v, BUCKETS_COTE)).fillna("—")
    d["Bucket_Edge"] = d["Edge"].map(lambda v: _bucket(v, BUCKETS_EDGE)).fillna("—")
    return d


def stats_clv(vals) -> dict:
    """n, moyenne, t-stat, % > 0 (CLV en fraction)."""
    v = pd.to_numeric(pd.Series(vals), errors="coerce").dropna()
    v = v[v != 0] if len(v) else v
    n = int(len(v))
    if n == 0:
        return {"n": 0, "moy": np.nan, "t": np.nan, "pct_pos": np.nan}
    m = float(v.mean())
    s = float(v.std(ddof=1)) if n > 1 else 0.0
    t = m / (s / np.sqrt(n)) if s > 0 else np.nan
    return {"n": n, "moy": m, "t": t, "pct_pos": float((v > 0).mean())}


def tableau_segments(d: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(col, dropna=False):
        s = stats_clv(g["CLV"])
        sn = stats_clv(g["CLV_Novig"])
        regles = g[g.get("Statut", pd.Series(index=g.index, dtype=str)).isin(STATUTS_REGLES)]
        mise = float(regles["Mise"].sum()) if len(regles) else 0.0
        pl = float(regles["Profit_Unites"].sum()) if len(regles) else 0.0
        rows.append({
            "Segment": key, "Paris": len(g), "n CLV": s["n"],
            "CLV moy (%)": s["moy"] * 100, "t-stat": s["t"], "% CLV>0": s["pct_pos"] * 100,
            "CLV no-vig (%)": sn["moy"] * 100, "n no-vig": sn["n"],
            "Edge moy (%)": float(g["Edge"].mean()) * 100 if g["Edge"].notna().any() else np.nan,
            "Réglés": len(regles), "P&L (U)": pl,
            "ROI (%)": pl / mise * 100 if mise > 0 else np.nan,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("Paris", ascending=False).round(2)


def calibration_edge_clv(d: pd.DataFrame, n_bins: int = 6) -> pd.DataFrame:
    """CLV moyen par quantile d'edge : un modèle utile a une pente positive."""
    x = d[["Edge", "CLV"]].dropna()
    x = x[x["CLV"] != 0]
    if len(x) < n_bins * 5:
        return pd.DataFrame()
    x = x.assign(bin=pd.qcut(x["Edge"], q=n_bins, duplicates="drop"))
    g = x.groupby("bin", observed=True).agg(
        edge_moy=("Edge", "mean"), clv_moy=("CLV", "mean"),
        clv_std=("CLV", "std"), n=("CLV", "size"),
    ).reset_index(drop=True)
    g["clv_se"] = g["clv_std"] / np.sqrt(g["n"])
    return g


def alertes(d: pd.DataFrame, edge_max: float = EDGE_MAX_DEFAUT,
            t_seuil: float = -2.0, n_min: int = 30) -> list[tuple[str, str]]:
    """(niveau, message). Aucune ligue n'est gelée : signalement uniquement."""
    out: list[tuple[str, str]] = []
    pend = d[d.get("Statut", pd.Series(index=d.index, dtype=str)) == "PENDING"]
    trop = pend[pend["Edge"] > edge_max]
    if len(trop):
        out.append(("warning", f"{len(trop)} pari(s) en cours avec edge > {edge_max:.0%} "
                               "(souvent un problème de données ou de modèle plutôt qu'une vraie value)."))
    for lig, g in d.groupby("Nom_Ligue"):
        s = stats_clv(g["CLV"])
        if s["n"] >= n_min and not np.isnan(s["t"]) and s["t"] <= t_seuil:
            out.append(("error", f"{lig} : CLV {s['moy']:+.2%} (t={s['t']:.1f}, n={s['n']}) "
                                 "significativement négatif — à surveiller (pas de gel)."))
    if "Date" in d.columns:
        dd = d.dropna(subset=["Date"]).sort_values("Date")
        vers = [v for v in dd["Version_Modele"].tolist() if v and v != "—"]
        if vers:
            derniere = vers[-1]
            recentes = set(vers[-20:])
            if len(recentes) > 1:
                out.append(("info", f"Plusieurs versions du modèle sur les 20 derniers paris "
                                    f"({', '.join(sorted(recentes))}) — dernière : {derniere}."))
    return out


def charger_snapshots(url: str | None, chemins: list[str]) -> pd.DataFrame:
    """Fichier local d'abord (PA), sinon URL."""
    src = None
    for p in chemins:
        if p and os.path.isfile(p):
            src = p
            break
    try:
        if src:
            df = pd.read_csv(src, encoding="utf-8-sig")
        elif url:
            import requests
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                return pd.DataFrame()
            df = pd.read_csv(StringIO(r.content.decode("utf-8-sig")))
        else:
            return pd.DataFrame()
    except Exception:
        return pd.DataFrame()
    requis = {"Event_ID", "Ligue", "Marche", "Selection", "Ligne", "Cote", "Ts", "Kickoff"}
    if df.empty or not requis.issubset(df.columns):
        return pd.DataFrame()
    df["Ts"] = pd.to_datetime(df["Ts"], utc=True, errors="coerce")
    df["Kickoff"] = pd.to_datetime(df["Kickoff"], utc=True, errors="coerce")
    for c in ("Cote", "Ligne", "Heures_Avant_KO"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def libelle_match_explorateur(ko, dom, ext, n) -> str:
    """Libellé du menu Match : coup d'envoi avec année, ou repli si la date manque."""
    prefix = "date inconnue"
    if ko is not None and not pd.isna(ko):
        try:
            prefix = pd.Timestamp(ko).strftime("%d/%m/%Y %H:%M")
        except (ValueError, TypeError, OverflowError):
            prefix = "date inconnue"
    return f"{prefix} · {dom} - {ext} ({int(n)} pts)"


def resume_mouvements(snap: pd.DataFrame) -> pd.DataFrame:
    """Par ligue × marché : nb matchs, changements/match, % lignes bougées, dérive moyenne ouverture→dernier."""
    if snap.empty:
        return pd.DataFrame()
    s = snap.sort_values("Ts")
    par_sel = s.groupby(["Ligue", "Marche", "Event_ID", "Selection"]).agg(
        n=("Cote", "size"), ligne0=("Ligne", "first"), ligne1=("Ligne", "last"),
        cote0=("Cote", "first"), cote1=("Cote", "last"), h0=("Heures_Avant_KO", "max"),
    ).reset_index()
    par_sel["ligne_bougee"] = (par_sel["ligne0"] - par_sel["ligne1"]).abs() > 0.01
    meme = par_sel[~par_sel["ligne_bougee"]]
    meme = meme.assign(derive=(meme["cote0"] / meme["cote1"] - 1).abs())
    g = par_sel.groupby(["Ligue", "Marche"]).agg(
        matchs=("Event_ID", "nunique"), changements_moy=("n", "mean"),
        pct_ligne_bougee=("ligne_bougee", "mean"), h_ouverture_moy=("h0", "mean"),
    )
    g["derive_prix_moy"] = meme.groupby(["Ligue", "Marche"])["derive"].mean()
    g = g.reset_index()
    g["pct_ligne_bougee"] *= 100
    g["derive_prix_moy"] *= 100
    return g.round(2).sort_values(["Ligue", "Marche"])


# ──────────────────────────────────────────────────────────────
# Rendu Streamlit
# ──────────────────────────────────────────────────────────────
def afficher_section_clv(df_live: pd.DataFrame, url_snapshots: str | None = None,
                         chemins_snapshots: list[str] | None = None) -> None:
    import plotly.graph_objects as go
    import streamlit as st

    d = preparer(df_live)
    if d.empty:
        st.info("Aucun pari dans le journal.")
        return

    st.subheader("📐 CLV — le juge de paix de la stratégie")
    st.caption(
        "CLV = cote prise / cote de clôture Pinnacle − 1. CLV no-vig = cote prise × p juste de clôture − 1 "
        "(uniquement si la ligne n'a pas bougé). Un t-stat > 2 sur ≥ 100 paris indique un vrai edge."
    )
    s, sn = stats_clv(d["CLV"]), stats_clv(d["CLV_Novig"])
    c = st.columns(6)
    c[0].metric("Paris avec CLV", f"{s['n']}")
    c[1].metric("CLV moyen", f"{s['moy']:+.2%}" if s["n"] else "N/A")
    c[2].metric("t-stat", f"{s['t']:.2f}" if not np.isnan(s["t"]) else "N/A")
    c[3].metric("% CLV > 0", f"{s['pct_pos']:.0%}" if s["n"] else "N/A")
    c[4].metric("CLV no-vig", f"{sn['moy']:+.2%}" if sn["n"] else "N/A", help=f"n={sn['n']}")
    c[5].metric("t no-vig", f"{sn['t']:.2f}" if not np.isnan(sn["t"]) else "N/A")

    for niveau, msg in alertes(d):
        getattr(st, niveau)(msg)

    dc = d.dropna(subset=["CLV"])
    dc = dc[dc["CLV"] != 0]
    if "Date" in dc.columns and len(dc) >= 10:
        dc = dc.sort_values("Date")
        fen = st.slider("Fenêtre CLV glissante (paris)", 10, 200, 50, step=10, key="clv_roll")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dc["Date"], y=dc["CLV"].rolling(fen, min_periods=10).mean() * 100,
                                 name=f"CLV glissant {fen}", line=dict(color="#00BFFF")))
        fig.add_trace(go.Scatter(x=dc["Date"], y=dc["CLV"].expanding().mean() * 100,
                                 name="CLV cumulé", line=dict(color="#FFD700", dash="dot")))
        fig.add_hline(y=0, line_color="#888")
        fig.update_layout(template="plotly_dark", height=330, yaxis_title="CLV (%)",
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("🧩 CLV par segment")
    dim = st.selectbox("Découper par", list(DIMENSIONS), key="clv_dim")
    tab = tableau_segments(d, DIMENSIONS[dim])
    if not tab.empty:
        st.dataframe(tab, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🎯 Calibration edge → CLV")
    st.caption("Si le modèle a de la valeur, les paris à plus gros edge doivent battre la clôture plus nettement.")
    cal = calibration_edge_clv(d)
    if cal.empty:
        st.info("Pas encore assez de paris avec CLV (≥ 30).")
    else:
        fig = go.Figure(go.Scatter(
            x=cal["edge_moy"] * 100, y=cal["clv_moy"] * 100, mode="markers+lines",
            error_y=dict(type="data", array=cal["clv_se"] * 196),
            text=[f"n={n}" for n in cal["n"]], marker=dict(size=10, color="#00FF88"),
        ))
        fig.add_hline(y=0, line_color="#888")
        fig.update_layout(template="plotly_dark", height=330, xaxis_title="Edge modèle (%)",
                          yaxis_title="CLV moyen (%) ± 1.96 SE", margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("📈 Explorateur de mouvements de cotes Pinnacle")
    snap = charger_snapshots(url_snapshots, chemins_snapshots or [])
    if snap.empty:
        st.info("snapshots_foot.csv introuvable — exporté par le bot toutes les heures (FOOT_SNAPSHOTS_EXPORT_MIN).")
        return
    res = resume_mouvements(snap)
    with st.expander("Résumé par ligue × marché", expanded=False):
        st.dataframe(res, use_container_width=True, hide_index=True)
    ligues = sorted(snap["Ligue"].dropna().unique())
    lig = st.selectbox("Ligue", ligues, key="mv_ligue")
    s_l = snap[snap["Ligue"] == lig]
    evts = (s_l.groupby("Event_ID").agg(dom=("Equipe_Dom", "first"), ext=("Equipe_Ext", "first"),
                                        ko=("Kickoff", "first"), n=("Cote", "size"))
            .reset_index().sort_values("ko"))
    if evts.empty:
        return
    labels = {
        r.Event_ID: libelle_match_explorateur(r.ko, r.dom, r.ext, r.n)
        for r in evts.itertuples()
    }
    eid = st.selectbox("Match", list(labels), format_func=labels.get, key="mv_evt")
    mk = st.radio("Marché", ["spreads", "totals"], horizontal=True, key="mv_mk")
    s_e = s_l[(s_l["Event_ID"] == eid) & (s_l["Marche"] == mk)].sort_values("Ts")
    if s_e.empty:
        st.info("Pas de snapshot pour ce marché.")
        return
    fig = go.Figure()
    for (sel, ligne), g in s_e.groupby(["Selection", "Ligne"]):
        fig.add_trace(go.Scatter(x=g["Ts"], y=g["Cote"], mode="lines+markers", line_shape="hv",
                                 name=f"{sel} {ligne:+g}" if mk == "spreads" else f"{sel} {ligne:g}"))
    if "Event_ID" in d.columns:
        paris = d[(d["Event_ID"] == eid) & (d["Marche"] == mk)]
        if not paris.empty and "Date" in paris.columns:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(paris["Date"], utc=True, errors="coerce"), y=paris["Cote_Prise"],
                mode="markers", marker=dict(symbol="star", size=16, color="#FFD700"), name="Pari pris",
            ))
    fig.update_layout(template="plotly_dark", height=380, yaxis_title="Cote Pinnacle",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
