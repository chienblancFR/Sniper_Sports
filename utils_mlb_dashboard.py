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

    # Edge journalisé en points de % (ex. 8.5) → fraction
    out["p_model"] = (edge / 100.0) + (1.0 / out["Cote"])
    if "P_Modele" in out.columns:  # proba journalisée (hors push), plus exacte
        out["p_model"] = pd.to_numeric(out["P_Modele"], errors="coerce").fillna(out["p_model"])
    out["p_close"] = float("nan")
    if "P_Close_Novig" in out.columns:
        out["p_close"] = pd.to_numeric(out["P_Close_Novig"], errors="coerce").where(masque_clv_ok(out))
    out = out[out["p_model"].between(0.05, 0.95)]
    out["outcome"] = (out["Result"] == "✅ GAGNÉ").astype(float)
    out["edge_pct"] = edge
    return out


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
