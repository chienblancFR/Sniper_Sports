"""
utils_mlb_dashboard.py — Utilitaires légers pour dashboard_mlb.py (Streamlit Cloud).
Évite d'importer utils.py complet (calibration foot, numpy/scipy lourds).
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def verifier_authentification():
    import os

    try:
        mot_de_passe_attendu = st.secrets["MOT_DE_PASSE"]
    except Exception:
        mot_de_passe_attendu = os.environ.get("DASHBOARD_PASSWORD", "sniper2025")

    if "mlb_authentifie" not in st.session_state:
        st.session_state.mlb_authentifie = False

    if st.session_state.mlb_authentifie:
        return

    st.markdown("## 🔒 Accès Restreint")
    with st.form("mlb_login_form", clear_on_submit=False):
        mdp = st.text_input("Mot de passe :", type="password")
        if st.form_submit_button("Connexion"):
            if mdp == mot_de_passe_attendu:
                st.session_state.mlb_authentifie = True
                st.rerun()
            else:
                st.error("Mot de passe incorrect.")
    st.stop()


def nettoyer_colonnes_numeriques(df: pd.DataFrame, colonnes: list) -> pd.DataFrame:
    for col in colonnes:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def convertir_dates(df: pd.DataFrame) -> pd.DataFrame:
    candidates = ["Date", "date", "Kickoff", "kickoff", "datetime"]
    for col in candidates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            if hasattr(df[col].dt, "tz") and df[col].dt.tz is not None:
                df[col] = df[col].dt.tz_localize(None)
            if col != "Date":
                df.rename(columns={col: "Date"}, inplace=True)
            break
    return df


def afficher_alertes_chargement(statut: str, df: pd.DataFrame, msg_succes: str = ""):
    if statut == "error":
        st.error("⚠️ Impossible de charger les données. Vérifiez l'URL source ou la connexion.")
        st.stop()
    elif statut == "missing":
        st.warning("⚠️ Fichier de données introuvable (URL distante et fichier local).")
        st.stop()
    elif statut == "empty" or (statut == "ok" and df.empty):
        if msg_succes:
            st.info(msg_succes)
        else:
            st.info("Aucune donnée disponible pour le moment.")
            st.stop()


def filtre_temporel_sidebar(df: pd.DataFrame, key_prefix: str = "live") -> pd.DataFrame:
    if df.empty or "Date" not in df.columns:
        return df

    st.sidebar.subheader("📅 Période")
    periode = st.sidebar.radio(
        "Afficher les",
        options=["7 derniers jours", "30 derniers jours", "90 derniers jours", "Tout"],
        index=3,
        key=f"{key_prefix}_filtre_periode",
    )

    if periode != "Tout":
        jours = {"7 derniers jours": 7, "30 derniers jours": 30, "90 derniers jours": 90}[periode]
        date_min = pd.Timestamp.now() - pd.Timedelta(days=jours)
        df = df[df["Date"] >= date_min]

    return df


def calculer_max_drawdown(df: pd.DataFrame, col_profit: str, capital_initial: float):
    df = df.copy()
    if "Date" in df.columns:
        df = df.sort_values("Date").reset_index(drop=True)

    df["Bankroll"] = capital_initial + df[col_profit].cumsum()
    peak = df["Bankroll"].cummax()
    drawdown = (peak - df["Bankroll"]) / peak
    max_dd_pct = drawdown.max() * 100 if not drawdown.empty else 0.0
    return df, max_dd_pct


def _hex_to_rgb(hex_color: str) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"{r},{g},{b}"


def appliquer_theme_dark(fig: go.Figure):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FFFFFF", size=12),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.08)",
            linecolor="rgba(255,255,255,0.2)",
            tickcolor="rgba(255,255,255,0.3)",
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.08)",
            linecolor="rgba(255,255,255,0.2)",
            tickcolor="rgba(255,255,255,0.3)",
        ),
        margin=dict(l=10, r=10, t=30, b=10),
    )


def creer_graphique_bankroll(
    df: pd.DataFrame,
    hover_data: list = None,
    couleur: str = "#00FF00",
    unite: str = "Unités",
) -> go.Figure:
    fig = go.Figure()
    x_vals = df["Date"] if "Date" in df.columns else df.index
    fig.add_trace(go.Scatter(
        x=x_vals,
        y=df["Bankroll"],
        mode="lines",
        fill="tozeroy",
        line=dict(color=couleur, width=2.5),
        fillcolor=f"rgba({_hex_to_rgb(couleur)},0.10)",
        name=f"Capital ({unite})",
        hovertemplate=(
            "<b>%{x|%d/%m/%Y}</b><br>"
            f"Capital : %{{y:.2f}} {unite}<extra></extra>"
        ),
    ))
    fig.update_layout(
        yaxis_title=f"Capital ({unite})",
        xaxis_title="",
        showlegend=False,
        hovermode="x unified",
    )
    appliquer_theme_dark(fig)
    return fig


def creer_graphique_pl_marche(
    df: pd.DataFrame,
    col_x: str,
    titre_x: str = "Catégorie",
    titre_y: str = "P&L",
) -> go.Figure:
    couleurs = ["#00FF00" if v >= 0 else "#FF4500" for v in df["P_and_L"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df[col_x],
        y=df["P_and_L"],
        marker_color=couleurs,
        text=[f"{v:+.2f} u<br>{n} paris" for v, n in zip(df["P_and_L"], df["Volume"])],
        textposition="outside",
        name="P&L",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="#FFFFFF", opacity=0.4)
    fig.update_layout(xaxis_title=titre_x, yaxis_title=titre_y, showlegend=False)
    appliquer_theme_dark(fig)
    return fig


def stats_roi_1u(df: pd.DataFrame) -> dict:
    """
    ROI à mise plate (1 U par ticket GAGNÉ/PERDU) et IC 95 %.
    IC = moyenne ± 1.96 × écart-type / √n. Indisponible sous 2 paris.
    """
    vide = {
        "n": 0,
        "roi_pct": None,
        "ic_bas": None,
        "ic_haut": None,
        "traverse_zero": None,
    }
    if df is None or df.empty or "Result" not in df.columns or "Cote" not in df.columns:
        return vide

    sub = df[df["Result"].isin(["✅ GAGNÉ", "❌ PERDU"])]
    cote = pd.to_numeric(sub["Cote"], errors="coerce")
    ok = cote.notna() & (cote > 1.0)
    sub = sub.loc[ok]
    cote = cote.loc[ok]
    n = int(len(sub))
    if n == 0:
        return vide

    ret = pd.Series(-1.0, index=sub.index)
    ret = ret.mask(sub["Result"].eq("✅ GAGNÉ"), cote - 1.0)
    roi = float(ret.mean())
    out = {
        "n": n,
        "roi_pct": roi * 100.0,
        "ic_bas": None,
        "ic_haut": None,
        "traverse_zero": None,
    }
    if n < 2:
        return out
    se = float(ret.std(ddof=1)) / (n ** 0.5)
    bas = (roi - 1.96 * se) * 100.0
    haut = (roi + 1.96 * se) * 100.0
    out["ic_bas"] = bas
    out["ic_haut"] = haut
    out["traverse_zero"] = bas <= 0.0 <= haut
    return out


def format_ic_roi_1u(stats: dict) -> str:
    if not stats or stats.get("ic_bas") is None or stats.get("ic_haut") is None:
        return "IC indisponible"
    return f"{stats['ic_bas']:+.1f} % à {stats['ic_haut']:+.1f} %"


def lecture_ic_roi_1u(stats: dict) -> str:
    if not stats or stats.get("n", 0) == 0:
        return "Aucun pari réglé"
    if stats.get("traverse_zero") is None:
        return "Moins de 2 paris : IC non calculé"
    if stats["traverse_zero"]:
        return "La fourchette contient 0 : le signe du ROI n’est pas établi"
    if stats["ic_bas"] > 0:
        return "Fourchette entièrement au-dessus de 0"
    return "Fourchette entièrement sous 0"


def tableau_roi_1u_par_marche(df: pd.DataFrame, col_marche: str = "Catégorie") -> pd.DataFrame:
    if df is None or df.empty or col_marche not in df.columns:
        return pd.DataFrame()
    rows = []
    for marche, sub in df.groupby(col_marche, dropna=False):
        s = stats_roi_1u(sub)
        if s["n"] == 0:
            continue
        rows.append({
            "Marché": marche,
            "Paris": s["n"],
            "ROI 1 U %": round(s["roi_pct"], 2),
            "IC 95 %": format_ic_roi_1u(s),
            "Lecture": lecture_ic_roi_1u(s),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Marché").reset_index(drop=True)


def stats_clv_clev(df: pd.DataFrame) -> dict:
    """
    CLV brute = cote prise / cote de clôture − 1.
    CLEV = cote prise × probabilité de clôture sans marge − 1 (colonne CLV_Novig).
    Moyennes uniquement sur les clôtures relevées. CLEV absente si la colonne manque.
    """
    out = {"n_clv": 0, "clv_brute": None, "n_clev": 0, "clev": None}
    if df is None or df.empty or "CLV_Fermeture" not in df.columns:
        return out
    rel = df.loc[masque_clv_ok(df)]
    clv = pd.to_numeric(rel["CLV_Fermeture"], errors="coerce").dropna()
    out["n_clv"] = int(len(clv))
    if len(clv):
        out["clv_brute"] = float(clv.mean())
    if "CLV_Novig" in rel.columns:
        clev = pd.to_numeric(rel["CLV_Novig"], errors="coerce").dropna()
        out["n_clev"] = int(len(clev))
        if len(clev):
            out["clev"] = float(clev.mean())
    return out


def tableau_clev_par_horaire(df: pd.DataFrame) -> pd.DataFrame:
    """CLEV des tickets selon l'heure de prise. Sert à séparer timing et paramètre."""
    if df is None or df.empty or "Heures_Avant_KO" not in df.columns or "CLV_Novig" not in df.columns:
        return pd.DataFrame()
    sub = df.loc[masque_clv_ok(df)].copy()
    sub["Heures_Avant_KO"] = pd.to_numeric(sub["Heures_Avant_KO"], errors="coerce")
    sub["CLV_Novig"] = pd.to_numeric(sub["CLV_Novig"], errors="coerce")
    sub["CLV_Fermeture"] = pd.to_numeric(sub.get("CLV_Fermeture"), errors="coerce")
    sub = sub[sub["Heures_Avant_KO"].notna() & sub["CLV_Novig"].notna()]
    if sub.empty:
        return pd.DataFrame()
    bornes = [0.0, 1.0, 2.0, 4.01]
    labels = ["moins de 1 h", "1 h à 2 h", "2 h à 4 h"]
    sub["Bande"] = pd.cut(sub["Heures_Avant_KO"], bins=bornes, labels=labels, right=False)
    rows = []
    for bande, part in sub.groupby("Bande", observed=False):
        if part.empty:
            continue
        rows.append({
            "Heure de prise": str(bande),
            "Clôtures": int(len(part)),
            "CLEV %": round(float(part["CLV_Novig"].mean()), 2),
            "CLV brute %": round(float(part["CLV_Fermeture"].mean()), 2) if part["CLV_Fermeture"].notna().any() else None,
        })
    return pd.DataFrame(rows)


def tableau_clev_checkpoints(df: pd.DataFrame) -> pd.DataFrame:
    """CLEV de la même ligne à 180, 120, 60 et 30 min, contre la même clôture."""
    if df is None or df.empty or "CLV_OK" not in df.columns:
        return pd.DataFrame()
    ok = df["CLV_OK"].astype(str).str.upper().str.strip().eq("OUI")
    sub = df.loc[ok]
    rows = []
    for cp, label in ((180, "180 min"), (120, "120 min"), (60, "60 min"), (30, "30 min")):
        col = f"CLEV_T{cp}"
        if col not in sub.columns:
            continue
        clev = pd.to_numeric(sub[col], errors="coerce").dropna()
        if clev.empty:
            continue
        clv_col = f"CLV_T{cp}"
        clv = pd.to_numeric(sub[clv_col], errors="coerce").dropna() if clv_col in sub.columns else pd.Series(dtype=float)
        rows.append({
            "Point avant match": label,
            "Lignes": int(len(clev)),
            "CLEV %": round(float(clev.mean()), 2),
            "CLV brute %": round(float(clv.mean()), 2) if len(clv) else None,
        })
    return pd.DataFrame(rows)


def tableau_clv_clev_par_marche(df: pd.DataFrame, col_marche: str = "Catégorie") -> pd.DataFrame:
    if df is None or df.empty or col_marche not in df.columns or "CLV_Fermeture" not in df.columns:
        return pd.DataFrame()
    rows = []
    for marche, sub in df.groupby(col_marche, dropna=False):
        s = stats_clv_clev(sub)
        rows.append({
            "Marché": marche,
            "Paris": int(len(sub)),
            "Clôtures": s["n_clv"],
            "CLV brute %": round(s["clv_brute"], 2) if s["clv_brute"] is not None else None,
            "CLEV %": round(s["clev"], 2) if s["clev"] is not None else None,
            "CLEV n": s["n_clev"],
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Marché").reset_index(drop=True)


def masque_clv_ok(df: pd.DataFrame) -> pd.Series:
    """Tickets dont la clôture a été relevée. Sans CLV_OK (journal 2026) : CLV non nulle."""
    clv = pd.to_numeric(df["CLV_Fermeture"], errors="coerce")
    ancien = clv.notna() & (clv != 0)
    if "CLV_OK" not in df.columns:
        return ancien
    ok = df["CLV_OK"].astype(str).str.upper().str.strip()
    return ok.eq("OUI").where(df["CLV_OK"].notna(), ancien)


def preparer_calibration_mlb(df_termines: pd.DataFrame) -> pd.DataFrame:
    """
    Journal MLB clôturé → p_model + outcome pour Brier / calibration.
    p_model = Edge(%)/100 + 1/Cote  (edge journalisé à la prise).
    """
    if df_termines is None or df_termines.empty:
        return pd.DataFrame()
    need = {"Cote", "Result"}
    if not need.issubset(df_termines.columns):
        return pd.DataFrame()

    out = df_termines[df_termines["Result"].isin(["✅ GAGNÉ", "❌ PERDU"])].copy()
    if out.empty:
        return pd.DataFrame()

    out["Cote"] = pd.to_numeric(out["Cote"], errors="coerce")
    if "Edge_Pct" in out.columns:
        edge = pd.to_numeric(out["Edge_Pct"], errors="coerce")
    elif "Edge" in out.columns:
        edge = out["Edge"].apply(
            lambda v: pd.to_numeric(
                str(v).replace("%", "").replace(",", "."), errors="coerce"
            )
        )
    else:
        return pd.DataFrame()

    # Proba qui a servi au pari : Edge + 1/cote. Après Platt, P_Modele doit
    # être cette même proba. On ne renormalise pas les deux côtés.
    out["p_model"] = (edge / 100.0) + (1.0 / out["Cote"])
    if "P_Modele" in out.columns:
        p_journal = pd.to_numeric(out["P_Modele"], errors="coerce")
        # Journaux 2026 P0 : P_Modele hors push, très proche de Edge+1/cote.
        # On ne le reprend que s'il colle à la proba du pari.
        proche = p_journal.notna() & ((p_journal - out["p_model"]).abs() <= 0.02)
        out.loc[proche, "p_model"] = p_journal[proche]
    out["p_brut"] = float("nan")
    if "P_Brute" in out.columns:
        out["p_brut"] = pd.to_numeric(out["P_Brute"], errors="coerce")
    out["p_close"] = float("nan")
    if "P_Close_Novig" in out.columns:
        out["p_close"] = pd.to_numeric(out["P_Close_Novig"], errors="coerce").where(masque_clv_ok(out))
    out = out[out["p_model"].between(0.05, 0.95)]
    out["outcome"] = (out["Result"] == "✅ GAGNÉ").astype(float)
    out["edge_pct"] = edge
    return out


def preparer_calibration_evaluations(df: pd.DataFrame) -> pd.DataFrame:
    """Lignes évaluées réglées → p_model / p_brut / outcome. Push exclus."""
    if df is None or df.empty:
        return pd.DataFrame()
    need = {"Resultat", "P_Modele_Derniere", "P_Brute_Derniere", "Marche"}
    if not need.issubset(df.columns):
        return pd.DataFrame()
    out = df.copy()
    out["Resultat"] = out["Resultat"].astype(str).str.upper()
    out = out[out["Resultat"].isin(["GAGNE", "PERDU"])].copy()
    if out.empty:
        return out
    out["p_model"] = pd.to_numeric(out["P_Modele_Derniere"], errors="coerce")
    out["p_brut"] = pd.to_numeric(out["P_Brute_Derniere"], errors="coerce")
    out["outcome"] = (out["Resultat"] == "GAGNE").astype(float)
    out["Categorie"] = out["Marche"]
    return out[out["p_model"].between(0.05, 0.95)]


def calculer_brier_score(df_cal: pd.DataFrame) -> float | None:
    if df_cal is None or df_cal.empty:
        return None
    if "p_model" not in df_cal.columns or "outcome" not in df_cal.columns:
        return None
    return float(((df_cal["p_model"] - df_cal["outcome"]) ** 2).mean())


def calibration_par_probabilite_mlb(
    df_cal: pd.DataFrame,
    bin_width: float = 0.05,
    p_min: float = 0.40,
    p_max: float = 0.80,
) -> pd.DataFrame:
    if df_cal is None or df_cal.empty:
        return pd.DataFrame()
    rows = []
    p = p_min
    while p < p_max:
        hi = min(p + bin_width, p_max)
        sub = df_cal[(df_cal["p_model"] >= p) & (df_cal["p_model"] < hi)]
        if not sub.empty:
            rows.append({
                "Tranche": f"{p:.0%}-{hi:.0%}",
                "p_pred": float(sub["p_model"].mean()),
                "p_reel": float(sub["outcome"].mean()),
                "N": len(sub),
            })
        p = hi
    return pd.DataFrame(rows)


def tableau_brier_par_segment(
    df_cal: pd.DataFrame,
    col_segment: str,
    min_n: int = 3,
) -> pd.DataFrame:
    if df_cal is None or df_cal.empty or col_segment not in df_cal.columns:
        return pd.DataFrame()
    rows = []
    for seg, sub in df_cal.groupby(col_segment, dropna=False):
        if len(sub) < min_n:
            continue
        brier = calculer_brier_score(sub)
        ligne_close = {}
        if "p_close" in sub.columns and sub["p_close"].notna().any():
            c = sub[sub["p_close"].notna()]  # mêmes tickets des deux côtés
            ligne_close = {
                "N close": len(c),
                "Brier modèle (N close)": round(calculer_brier_score(c), 4),
                "Brier close": round(float(((c["p_close"] - c["outcome"]) ** 2).mean()), 4),
            }
        rows.append({
            "Segment": seg,
            "N": len(sub),
            "Brier": round(brier, 4) if brier is not None else None,
            **ligne_close,
            "p_modèle %": round(sub["p_model"].mean() * 100, 1),
            "WR %": round(sub["outcome"].mean() * 100, 1),
            "Gap pp": round((sub["outcome"].mean() - sub["p_model"].mean()) * 100, 1),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Brier")


def creer_graphique_calibration_prob_mlb(df_bins: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df_bins is None or df_bins.empty:
        return fig
    fig.add_trace(go.Scatter(
        x=df_bins["p_pred"],
        y=df_bins["p_reel"],
        mode="markers+text",
        text=df_bins["N"].astype(str),
        textposition="top center",
        marker=dict(size=10, color="#00BFFF"),
        name="Observé",
    ))
    fig.add_trace(go.Scatter(
        x=[0.4, 0.8],
        y=[0.4, 0.8],
        mode="lines",
        line=dict(color="#888", dash="dash"),
        name="Parfait",
    ))
    fig.update_layout(
        xaxis_title="Probabilité modèle",
        yaxis_title="Fréquence réelle",
        xaxis=dict(tickformat=".0%", range=[0.35, 0.85]),
        yaxis=dict(tickformat=".0%", range=[0.35, 0.85]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    appliquer_theme_dark(fig)
    return fig


def creer_graphique_clv_cumule(
    df_clv: pd.DataFrame,
    col_marche: str = "Type_Marche",
    couleurs: dict | None = None,
) -> go.Figure:
    fig = go.Figure()
    couleurs_defaut = {"Totals (Buts)": "#FF4500", "Handicap Asiatique": "#00BFFF"}
    couleurs_map = {**couleurs_defaut, **(couleurs or {})}
    palette = ["#00BFFF", "#FF4500", "#00FF00", "#FFD700", "#DA70D6", "#FF69B4"]
    a_dates = "Date" in df_clv.columns and df_clv["Date"].notna().any()

    for i, marche in enumerate(df_clv[col_marche].unique()):
        df_cat = df_clv[df_clv[col_marche] == marche].sort_values("Date").reset_index(drop=True)
        df_cat["CLV_Pct"] = df_cat["CLV"] * 100
        df_cat["CLV_Moy_Cumulee"] = df_cat["CLV_Pct"].expanding().mean()
        axe_x = df_cat["Date"] if a_dates else df_cat.index
        couleur = couleurs_map.get(marche) or palette[i % len(palette)]
        fig.add_trace(go.Scatter(
            x=axe_x,
            y=df_cat["CLV_Moy_Cumulee"],
            mode="lines",
            name=marche,
            line=dict(color=couleur, width=2.5),
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="#FFFFFF", opacity=0.5)
    fig.update_layout(
        yaxis_title="Beat The Close moyen (%)",
        xaxis_title="Date du pari" if a_dates else "Volume de paris",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    appliquer_theme_dark(fig)
    return fig
