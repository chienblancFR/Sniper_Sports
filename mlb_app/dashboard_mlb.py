import os
import sys
from datetime import datetime
from io import StringIO

# Streamlit Cloud lance ce fichier depuis mlb_app/ : skips_journal et config_env sont à la racine.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import requests
import streamlit as st

from utils_mlb_dashboard import (
    afficher_alertes_chargement,
    calculer_brier_score,
    calculer_max_drawdown,
    calibration_par_probabilite_mlb,
    convertir_dates,
    creer_graphique_bankroll,
    creer_graphique_calibration_prob_mlb,
    creer_graphique_clv_cumule,
    creer_graphique_pl_marche,
    filtre_temporel_sidebar,
    format_ic_roi_1u,
    lecture_ic_roi_1u,
    masque_clv_ok,
    nettoyer_colonnes_numeriques,
    preparer_calibration_evaluations,
    preparer_calibration_mlb,
    stats_clv_clev,
    stats_roi_1u,
    tableau_brier_par_segment,
    tableau_clev_checkpoints,
    tableau_clev_par_horaire,
    tableau_clv_clev_par_marche,
    tableau_roi_1u_par_marche,
    verifier_authentification,
)

# ==========================================
# ⚙️ CONFIGURATION DE LA PAGE
# ==========================================
st.set_page_config(page_title="MLB Quant Dashboard", page_icon="⚾", layout="wide")

verifier_authentification()

try:
    from config_env import load_project_env
    load_project_env("mlb")
except Exception:
    pass

MLB_SAISON_TAG = os.environ.get("MLB_SAISON_TAG", "SEC2027").strip() or "SEC2027"
FICHIER_FG = os.environ.get("MLB_FICHIER_FG", f"sniper_history_{MLB_SAISON_TAG}.csv")
FICHIER_F5 = os.environ.get("MLB_FICHIER_F5", f"sniper_history_f5_{MLB_SAISON_TAG}.csv")
URL_FG = os.environ.get(
    "MLB_URL_FG",
    f"https://chienblanc.pythonanywhere.com/data/{FICHIER_FG}",
)
URL_F5 = os.environ.get(
    "MLB_URL_F5",
    f"https://chienblanc.pythonanywhere.com/data/{FICHIER_F5}",
)
PA_DATA_DIR = "/home/chienblanc/data"
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CAPITAL_INITIAL = float(os.environ.get("MLB_BANKROLL", "100"))
MLB_DRY_RUN = str(os.environ.get("MLB_DRY_RUN", "true")).strip().lower() in (
    "1", "true", "yes", "on", "oui",
)

st.title("⚾ Centre de Commandement : Sniper MLB")
if MLB_DRY_RUN:
    st.info(f"🧪 **Paper trading** `{MLB_SAISON_TAG}` — journal simulé, pas de mise réelle.")
else:
    st.warning(f"⚠️ Mode **LIVE** `{MLB_SAISON_TAG}`")
COULEURS_CLV_MLB = {
    "Full Game · Moneyline": "#00BFFF",
    "Full Game · Over/Under": "#FF4500",
    "F5 · Moneyline": "#FFD700",
    "F5 · Over/Under": "#00FF00",
}


def _candidats_fichiers(nom: str) -> list[str]:
    paths = []
    if nom == FICHIER_FG and os.environ.get("MLB_HISTORIQUE_FG"):
        paths.append(os.environ["MLB_HISTORIQUE_FG"])
    elif nom == FICHIER_F5 and os.environ.get("MLB_HISTORIQUE_F5"):
        paths.append(os.environ["MLB_HISTORIQUE_F5"])
    if os.path.isdir(PA_DATA_DIR):
        paths.append(os.path.join(PA_DATA_DIR, nom))
    paths.extend([
        os.path.join(_SCRIPT_DIR, nom),
        os.path.join(os.getcwd(), nom),
        os.path.join(os.path.expanduser("~"), nom),
    ])
    seen, out = set(), []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _score_mlb(df: pd.DataFrame, mtime: float) -> tuple:
    """Priorité : plus de lignes, puis paris en attente, puis fraîcheur."""
    n_attente = 0
    if "Result" in df.columns:
        for val in df["Result"]:
            if _statut_pari(val) == "En attente":
                n_attente += 1
    return (len(df), n_attente, mtime)


def _reparer_encodage(val) -> str:
    """Corrige le double encodage UTF-8 des emojis dans les CSV PA."""
    if not isinstance(val, str):
        return str(val)
    try:
        return val.encode("latin-1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return val


def _statut_pari(val) -> str:
    """Normalise les libellés Result (emojis, mojibake, variantes)."""
    s = _reparer_encodage(str(val)).strip().upper()
    if "GAGN" in s:
        return "✅ GAGNÉ"
    if "PERDU" in s:
        return "❌ PERDU"
    if "REMBOURS" in s or "VOID" in s or "PUSH" in s:
        return "🔄 REMBOURSÉ"
    if "ATTENTE" in s or s in ("PENDING", "OPEN"):
        return "En attente"
    return str(val).strip()


def _charger_csv_mlb(url: str, fichier_local: str):
    """Meilleure source disponible (local ou URL) — priorité au journal le plus complet."""
    erreurs = []
    best_df, best_src, best_score = None, None, (-1, -1, -1.0)

    def _consider(df: pd.DataFrame, src: str, mtime: float):
        nonlocal best_df, best_src, best_score
        if df is None or df.empty:
            return
        score = _score_mlb(df, mtime)
        if score > best_score:
            best_score, best_df, best_src = score, df, src

    for path in _candidats_fichiers(fichier_local):
        if not os.path.isfile(path):
            continue
        try:
            df = pd.read_csv(path)
            if df.empty:
                erreurs.append(f"{path}: vide")
                continue
            mtime = os.path.getmtime(path)
            _consider(
                df,
                f"fichier · {path} ({datetime.fromtimestamp(mtime):%d/%m %H:%M}, {len(df)} lignes)",
                mtime,
            )
        except Exception as e:
            erreurs.append(f"{path}: {e}")

    try:
        r = requests.get(url, timeout=20)
        if r.status_code == 200:
            df = pd.read_csv(StringIO(r.text))
            if not df.empty:
                _consider(df, f"URL PA · {fichier_local} ({len(df)} lignes)", 0.0)
            elif best_df is None:
                return df, "empty", f"URL PA · {fichier_local} (vide)"
        else:
            erreurs.append(f"URL HTTP {r.status_code}")
    except Exception as e:
        erreurs.append(f"URL: {e}")

    if best_df is not None:
        return best_df, "ok", best_src

    return pd.DataFrame(), "missing", " | ".join(erreurs) if erreurs else "introuvable"


def _parse_edge_pct(val) -> float | None:
    try:
        return float(str(val).strip().replace("%", "").replace(",", "."))
    except (TypeError, ValueError):
        return None


def _definir_type_pari(pari_str: str) -> str:
    pari_upper = str(pari_str).upper()
    if "OVER" in pari_upper or "UNDER" in pari_upper:
        return "Over/Under"
    return "Moneyline"


def _enrichir_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    colonnes_numeriques = ["Cote", "Mise", "Cote_Fermeture", "CLV_Fermeture", "CLV_Novig"]
    df = nettoyer_colonnes_numeriques(df, colonnes_numeriques)
    df = convertir_dates(df)

    if "Type_Pari" not in df.columns and "Pari" in df.columns:
        df["Type_Pari"] = df["Pari"].apply(_definir_type_pari)

    if "Result" in df.columns:
        df["Result"] = df["Result"].apply(_statut_pari)

    df["Edge_Pct"] = df["Edge"].apply(_parse_edge_pct) if "Edge" in df.columns else None
    df["Catégorie"] = df["Segment"] + " · " + df["Type_Pari"]

    def calc_pl(row):
        if row["Result"] == "✅ GAGNÉ":
            return float(row["Mise"]) * (float(row["Cote"]) - 1)
        if row["Result"] == "❌ PERDU":
            return -float(row["Mise"])
        return 0.0

    df["P&L"] = df.apply(calc_pl, axis=1)
    return df


@st.cache_data(ttl=60)
def load_and_merge_data():
    df_fg, stat_fg, src_fg = _charger_csv_mlb(URL_FG, FICHIER_FG)
    df_f5, stat_f5, src_f5 = _charger_csv_mlb(URL_F5, FICHIER_F5)

    dfs = []
    sources = []
    if stat_fg == "ok" and not df_fg.empty:
        df_fg = df_fg.copy()
        df_fg["Segment"] = "Full Game"
        dfs.append(df_fg)
        sources.append(f"FG: {src_fg}")
    if stat_f5 == "ok" and not df_f5.empty:
        df_f5 = df_f5.copy()
        df_f5["Segment"] = "F5"
        dfs.append(df_f5)
        sources.append(f"F5: {src_f5}")

    if not dfs:
        if stat_fg == "missing" and stat_f5 == "missing":
            return pd.DataFrame(), "missing", f"{src_fg} · {src_f5}"
        if stat_fg == "error" or stat_f5 == "error":
            return pd.DataFrame(), "error", f"{src_fg} · {src_f5}"
        return pd.DataFrame(), "empty", " · ".join(sources) if sources else "aucune source"

    df = _enrichir_df(pd.concat(dfs, ignore_index=True))
    return df, "ok", " | ".join(sources)


# ==========================================
# 🎛️ SIDEBAR
# ==========================================
st.sidebar.header("⚙️ Contrôles")
if st.sidebar.button("🔄 Rafraîchir les données", use_container_width=True):
    load_and_merge_data.clear()
    st.rerun()

df, statut_chargement, source = load_and_merge_data()
st.caption(f"📡 Live : **{source}** (cache 60 s)")

def _charger_evaluations_mlb():
    nom = f"journal_evaluations_mlb_{MLB_SAISON_TAG}.csv"
    url = os.environ.get(
        "MLB_URL_EVAL",
        f"https://chienblanc.pythonanywhere.com/data/{nom}",
    )
    df_eval, statut, src = _charger_csv_mlb(url, nom)
    return df_eval, statut, src


def afficher_calibration_evaluations():
    st.markdown("---")
    st.subheader("Calibration sur toutes les lignes évaluées")
    st.caption(
        "Chaque côté analysé est gardé, y compris un edge négatif. "
        "Une ligne = un match et une sélection, avec la dernière proba vue avant le match. "
        "Les deux côtés d’un marché sont inclus : ce n’est pas le ROI des tickets pris."
    )
    df_eval, statut_eval, src_eval = _charger_evaluations_mlb()
    colonnes_eval = {"Resultat", "P_Modele_Derniere", "P_Brute_Derniere", "Marche"}
    if statut_eval != "ok" or df_eval.empty or not colonnes_eval.issubset(df_eval.columns):
        st.info("Journal d’évaluation encore vide. Il se remplit dès le premier scan 2027.")
        return
    st.caption(f"Source : {src_eval}")
    df_cal_eval = preparer_calibration_evaluations(df_eval)
    n_attente = int((df_eval["Resultat"].astype(str).str.upper() == "EN_ATTENTE").sum())
    st.caption(f"{len(df_eval)} lignes évaluées · {len(df_cal_eval)} réglées hors push · {n_attente} en attente.")
    tableau_ck = tableau_clev_checkpoints(df_eval)
    if not tableau_ck.empty:
        st.markdown("**CLEV de la même ligne selon le moment**")
        st.caption(
            "Chaque point est la cote vue à 180, 120, 60 ou 30 min, comparée à la même clôture sans marge. "
            "Une case vide veut dire qu’aucun scan n’est tombé dans cette fenêtre."
        )
        st.dataframe(tableau_ck, use_container_width=True, hide_index=True)
    if len(df_cal_eval) < 20:
        st.info("Calibration complète : minimum 20 lignes réglées hors push.")
        return
    brier_eval = calculer_brier_score(df_cal_eval)
    gap_eval = (df_cal_eval["outcome"].mean() - df_cal_eval["p_model"].mean()) * 100
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Brier lignes évaluées", f"{brier_eval:.4f}")
    e2.metric("Lignes réglées", len(df_cal_eval))
    e3.metric("Prob. moyenne", f"{df_cal_eval['p_model'].mean() * 100:.1f} %")
    e4.metric("Fréquence réelle", f"{df_cal_eval['outcome'].mean() * 100:.1f} %", f"gap {gap_eval:+.1f} pp")
    brut = df_cal_eval[df_cal_eval["p_brut"].between(0.05, 0.95)]
    if len(brut) >= 20:
        brier_brut = float(((brut["p_brut"] - brut["outcome"]) ** 2).mean())
        st.caption(f"Brier proba brute {brier_brut:.4f} · Brier proba calibrée {brier_eval:.4f}. Plus bas = mieux.")
    df_bins_eval = calibration_par_probabilite_mlb(df_cal_eval, p_min=0.10, p_max=0.90)
    if not df_bins_eval.empty:
        st.plotly_chart(creer_graphique_calibration_prob_mlb(df_bins_eval), use_container_width=True)
    tb_eval = tableau_brier_par_segment(df_cal_eval, "Categorie", min_n=3)
    if not tb_eval.empty:
        st.dataframe(tb_eval, use_container_width=True, hide_index=True)


if statut_chargement == "missing":
    st.warning(
        "⚠️ Journaux MLB introuvables.\n\n"
        f"**Détail :** {source}\n\n"
        f"Le dashboard lit `{FICHIER_FG}` et `{FICHIER_F5}` "
        "(local, dossier PA `/data/`, ou URL PythonAnywhere). "
        "Vérifiez que le bot MLB tourne et publie les CSV paper."
    )
    afficher_calibration_evaluations()
    st.stop()

afficher_alertes_chargement(
    statut_chargement, df,
    msg_succes="⚾ Le radar MLB est armé. En attente de la première transaction...",
)

n_attente_raw = int((df["Result"] == "En attente").sum()) if not df.empty else 0
with st.sidebar.expander("🔍 Diagnostic données", expanded=(n_attente_raw == 0 and not df.empty)):
    st.write(f"**Source :** {source}")
    st.write(f"**Lignes totales :** {len(df)}")
    st.write(f"**En attente (brut) :** {n_attente_raw}")
    if not df.empty and "Result" in df.columns:
        st.write("**Résultats :**", df["Result"].value_counts().to_dict())
        connus = {"✅ GAGNÉ", "❌ PERDU", "🔄 REMBOURSÉ", "En attente"}
        n_autres = int((~df["Result"].isin(connus)).sum())
        if n_autres:
            st.write(f"**Résultats non classés :** {n_autres}")
    if not df.empty and "Segment" in df.columns:
        st.write("**Par segment :**", df["Segment"].value_counts().to_dict())

st.sidebar.markdown("---")
st.sidebar.header("🎯 Filtres Live")

vue = st.sidebar.radio("Vue", ["📊 Dashboard", "🧪 Analyse stratégie"], key="mlb_vue", horizontal=True)
if vue == "🧪 Analyse stratégie":
    from analyse_strategie import afficher_onglet_strategie
    st.header("🧪 Analyse stratégie — CLV, résultats réels, variance")
    afficher_onglet_strategie(filtre_temporel_sidebar(df, key_prefix="mlb_strat"), "mlb", unite="U")
    st.stop()

df_live = filtre_temporel_sidebar(df, key_prefix="mlb")

if not df_live.empty and "Segment" in df_live.columns:
    segment_choisi = st.sidebar.selectbox(
        "⏱️ Segment :",
        ["Tous", "Full Game", "F5"],
        key="mlb_segment",
    )
    if segment_choisi != "Tous":
        df_live = df_live[df_live["Segment"] == segment_choisi]

if not df_live.empty and "Match" in df_live.columns:
    equipes = set()
    for match in df_live["Match"].dropna().unique():
        if " @ " in str(match):
            teams = str(match).split(" @ ")
            equipes.add(teams[0].strip())
            equipes.add(teams[1].strip())
    equipe_choisie = st.sidebar.selectbox(
        "⚾ Équipe :",
        ["Toutes les Équipes"] + sorted(equipes),
        key="mlb_equipe",
    )
    if equipe_choisie != "Toutes les Équipes":
        df_live = df_live[df_live["Match"].str.contains(equipe_choisie, na=False, regex=False)]

if not df_live.empty and "Catégorie" in df_live.columns:
    categories = sorted(df_live["Catégorie"].unique().tolist())
    marche_choisi = st.sidebar.selectbox(
        "📊 Marché ciblé :",
        ["Tous les Marchés"] + categories,
        key="mlb_marche",
    )
    if marche_choisi != "Tous les Marchés":
        df_live = df_live[df_live["Catégorie"] == marche_choisi]

if df_live.empty:
    if df.empty:
        st.stop()
    st.info("Aucune transaction ne correspond aux filtres sélectionnés.")
    st.stop()

# ==========================================
# 📊 KPI
# ==========================================
df_termines = df_live[df_live["Result"].isin(["✅ GAGNÉ", "❌ PERDU"])].copy()
df_attente = df_live[df_live["Result"] == "En attente"].copy()
df_clotures = df_live[df_live["Result"].isin(["✅ GAGNÉ", "❌ PERDU", "🔄 REMBOURSÉ"])].copy()

total_pl = df_termines["P&L"].sum() if not df_termines.empty else 0.0
capital_actuel = CAPITAL_INITIAL + total_pl
total_mise = df_termines["Mise"].sum() if not df_termines.empty else 0.0
roi = (total_pl / total_mise * 100) if total_mise > 0 else 0
winrate = (
    len(df_termines[df_termines["Result"] == "✅ GAGNÉ"]) / len(df_termines) * 100
    if not df_termines.empty else 0
)

max_dd_pct = 0.0
if not df_termines.empty:
    df_termines, max_dd_pct = calculer_max_drawdown(df_termines, "P&L", CAPITAL_INITIAL)

df_clv_ok = (
    df_termines[masque_clv_ok(df_termines)]
    if not df_termines.empty else pd.DataFrame()
)
prix = stats_clv_clev(df_termines)
df_edge_ok = df_termines[df_termines["Edge_Pct"].notna()] if not df_termines.empty else pd.DataFrame()
edge_moy = df_edge_ok["Edge_Pct"].mean() if not df_edge_ok.empty else None

c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
c1.metric("Capital Actuel", f"{capital_actuel:.2f} U", f"{total_pl:+.2f} U")
c2.metric("ROI", f"{roi:.2f} %")
c3.metric("Winrate", f"{winrate:.1f} %")
c4.metric("Max Drawdown", f"{max_dd_pct:.1f} %")
c5.metric("Paris en Attente", f"{len(df_attente)}")
c6.metric(
    "CLV brute",
    f"{prix['clv_brute']:+.2f} %" if prix["clv_brute"] is not None else "N/A",
    help=f"Cote prise contre cote de clôture, marge comprise. {prix['n_clv']} / {len(df_termines)} clôtures.",
)
c7.metric(
    "CLEV",
    f"{prix['clev']:+.2f} %" if prix["clev"] is not None else "N/A",
    help=(
        f"Cote prise contre clôture sans marge. {prix['n_clev']} paris. "
        "Au-dessus de 0, le prix avait une valeur réelle."
        if prix["clev"] is not None
        else "CLEV indisponible : le journal n’a pas encore la clôture sans marge."
    ),
)
legende_prix = (
    "CLV brute : le prix a-t-il bougé en notre faveur ? "
    "CLEV : ce prix bat-il la clôture Pinnacle une fois la marge retirée ?"
)
if edge_moy is not None:
    legende_prix += f" Edge moyen : {edge_moy:+.2f} %."
st.caption(legende_prix)

st.markdown("#### ROI à 1 U et intervalle de confiance")
st.caption(
    "Mise plate : chaque ticket compte 1 U. "
    "L’IC 95 % dit si le ROI observé peut encore venir du hasard. "
    "Le ROI du bandeau ci-dessus reste pondéré par les mises réelles."
)
stats_1u = stats_roi_1u(df_termines)
k1, k2, k3 = st.columns(3)
k1.metric(
    "ROI à 1 U",
    f"{stats_1u['roi_pct']:+.2f} %" if stats_1u["roi_pct"] is not None else "N/A",
    help=f"Sur {stats_1u['n']} paris GAGNÉ / PERDU, hors remboursements",
)
k2.metric("IC 95 %", format_ic_roi_1u(stats_1u))
k3.metric("Paris à 1 U", stats_1u["n"])
st.caption(lecture_ic_roi_1u(stats_1u))

tableau_1u = tableau_roi_1u_par_marche(df_termines)
if not tableau_1u.empty:
    st.dataframe(tableau_1u, use_container_width=True, hide_index=True)

if not df_termines.empty:
    st.markdown("#### Battre la clôture Pinnacle")
    if prix["clev"] is None:
        st.caption(
            "CLV brute = cote prise contre cote de clôture affichée. "
            "CLEV = cote prise contre clôture sans marge. "
            "La CLEV reste vide : ce journal n’a pas encore `CLV_Novig`."
        )
    else:
        st.caption(
            "CLV brute = cote prise contre cote de clôture affichée. "
            "CLEV = cote prise contre clôture sans marge. "
            f"CLEV calculée sur {prix['n_clev']} clôture(s)."
        )
    tableau_prix = tableau_clv_clev_par_marche(df_termines)
    if not tableau_prix.empty:
        st.dataframe(tableau_prix, use_container_width=True, hide_index=True)
    tableau_horaire = tableau_clev_par_horaire(df_termines)
    if not tableau_horaire.empty:
        st.markdown("#### CLEV selon l’heure de prise")
        st.caption(
            "Même clôture, tickets regroupés par heure avant le match. "
            "Si la CLEV s’améliore en se rapprochant du match, le sujet est le timing. "
            "Si elle reste mauvaise sous 1 h, le sujet est le paramètre ou le modèle."
        )
        st.dataframe(tableau_horaire, use_container_width=True, hide_index=True)

if not df_termines.empty and "Segment" in df_termines.columns:
    st.markdown("#### Comparaison Full Game vs F5")
    seg_cols = st.columns(2)
    for i, seg in enumerate(["Full Game", "F5"]):
        sub = df_termines[df_termines["Segment"] == seg]
        with seg_cols[i]:
            if sub.empty:
                st.caption(f"**{seg}** — aucun pari clôturé")
                continue
            pl_seg = sub["P&L"].sum()
            wr_seg = len(sub[sub["Result"] == "✅ GAGNÉ"]) / len(sub) * 100
            roi_seg = (pl_seg / sub["Mise"].sum() * 100) if sub["Mise"].sum() > 0 else 0
            st.metric(f"{seg}", f"{pl_seg:+.2f} U", f"ROI {roi_seg:.1f} % · WR {wr_seg:.0f} %")
            s_seg = stats_roi_1u(sub)
            if s_seg["roi_pct"] is not None:
                st.caption(
                    f"ROI 1 U {s_seg['roi_pct']:+.2f} % · IC 95 % {format_ic_roi_1u(s_seg)}"
                )
            p_seg = stats_clv_clev(sub)
            clv_txt = f"{p_seg['clv_brute']:+.2f} %" if p_seg["clv_brute"] is not None else "N/A"
            clev_txt = f"{p_seg['clev']:+.2f} %" if p_seg["clev"] is not None else "N/A"
            st.caption(f"CLV brute {clv_txt} · CLEV {clev_txt}")

st.markdown("---")

# ==========================================
# 📈 BANKROLL & MARCHÉS
# ==========================================
st.subheader("📈 Évolution de la Bankroll")
if not df_termines.empty:
    fig_bankroll = creer_graphique_bankroll(
        df_termines,
        hover_data=["Date", "Match", "Pari", "P&L", "Segment"],
        couleur="#00BFFF",
        unite="Unités",
    )
    st.plotly_chart(fig_bankroll, use_container_width=True)
else:
    st.info("La courbe de croissance s'affichera dès qu'un pari sera classé GAGNÉ ou PERDU.")

col_gauche, col_droite = st.columns(2)

with col_gauche:
    st.subheader("🎯 Rentabilité et Volume par Marché")
    if not df_termines.empty:
        pl_detail = df_termines.groupby("Catégorie").agg(
            P_and_L=("P&L", "sum"),
            Volume=("P&L", "count"),
        ).reset_index()
        fig_segment = creer_graphique_pl_marche(
            pl_detail,
            col_x="Catégorie",
            titre_x="Type de Marché",
            titre_y="Profit & Loss (Unités)",
        )
        st.plotly_chart(fig_segment, use_container_width=True)
    else:
        st.write("Données insuffisantes.")

with col_droite:
    st.subheader("⚖️ Tracking CLV brute et CLEV")
    if not df_clv_ok.empty:
        df_clv_chart = df_clv_ok.copy()
        df_clv_chart["CLV"] = df_clv_chart["CLV_Fermeture"] / 100.0
        df_clv_chart["Type_Marche"] = df_clv_chart["Catégorie"]
        st.caption("CLV brute cumulée")
        fig_clv = creer_graphique_clv_cumule(
            df_clv_chart,
            col_marche="Type_Marche",
            couleurs=COULEURS_CLV_MLB,
        )
        st.plotly_chart(fig_clv, use_container_width=True)
        if "CLV_Novig" in df_clv_ok.columns and df_clv_ok["CLV_Novig"].notna().any():
            df_clev_chart = df_clv_ok[df_clv_ok["CLV_Novig"].notna()].copy()
            df_clev_chart["CLV"] = df_clev_chart["CLV_Novig"] / 100.0
            df_clev_chart["Type_Marche"] = df_clev_chart["Catégorie"]
            st.caption("CLEV cumulée, marge retirée")
            fig_clev = creer_graphique_clv_cumule(
                df_clev_chart,
                col_marche="Type_Marche",
                couleurs=COULEURS_CLV_MLB,
            )
            st.plotly_chart(fig_clev, use_container_width=True)
        else:
            st.caption("CLEV : pas encore de clôture sans marge dans ce journal.")
    elif not df_termines.empty:
        st.write("En attente des données de fermeture Pinnacle.")
    else:
        st.write("Données insuffisantes.")

# ==========================================
# 🎯 CALIBRATION & BRIER
# ==========================================
st.markdown("---")
st.subheader("🎯 Calibration du modèle (Brier)")
st.caption(
    "p_modèle = Edge + 1/cote à la prise, vs résultat réel. "
    "0 = parfait · ~0.25 ≈ pile-ou-face. Complète le CLV (marché) par la justesse des probs."
)

df_cal = preparer_calibration_mlb(df_termines)
if len(df_cal) >= 20:
    brier = calculer_brier_score(df_cal)
    gap_pp = (df_cal["outcome"].mean() - df_cal["p_model"].mean()) * 100
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Brier score", f"{brier:.4f}", help="0 = parfait · ~0.25 = aléatoire 50/50")
    b2.metric("Paris analysés", len(df_cal))
    b3.metric("Prob. moyenne modèle", f"{df_cal['p_model'].mean() * 100:.1f} %")
    b4.metric(
        "Win rate calibration",
        f"{df_cal['outcome'].mean() * 100:.1f} %",
        f"gap {gap_pp:+.1f} pp",
        help="Même échantillon que le Brier : probabilités entre 5 % et 95 %.",
    )
    if "p_brut" in df_cal.columns and df_cal["p_brut"].notna().sum() >= 20:
        brut = df_cal[df_cal["p_brut"].between(0.05, 0.95) & df_cal["p_model"].between(0.05, 0.95)]
        if len(brut) >= 20:
            brier_brut = float(((brut["p_brut"] - brut["outcome"]) ** 2).mean())
            brier_apres = float(((brut["p_model"] - brut["outcome"]) ** 2).mean())
            st.caption(
                f"Brier proba brute {brier_brut:.4f} · Brier proba du pari {brier_apres:.4f} "
                f"sur {len(brut)} paris. Plus bas = mieux. Le test utile est 2027, pas 2026."
            )

    col_cal_l, col_cal_r = st.columns(2)
    with col_cal_l:
        st.markdown("**Fiabilité par probabilité modèle**")
        df_bins = calibration_par_probabilite_mlb(df_cal)
        if not df_bins.empty:
            st.plotly_chart(
                creer_graphique_calibration_prob_mlb(df_bins),
                use_container_width=True,
            )
        else:
            st.info("Pas assez de paris dans les tranches de probabilité.")
    with col_cal_r:
        st.markdown("**Brier par marché** (≥ 3 paris)")
        tb = tableau_brier_par_segment(df_cal, "Catégorie", min_n=3)
        if not tb.empty:
            st.dataframe(tb, use_container_width=True, hide_index=True)
        else:
            st.caption("Pas assez de données par marché.")
else:
    st.info("Calibration Brier : minimum 20 paris clôturés requis.")

afficher_calibration_evaluations()

# ==========================================
# 📡 PARIS EN ATTENTE
# ==========================================
st.markdown("---")
st.subheader("📡 Radar MLB : Transactions en cours")
if not df_attente.empty:
    df_att = df_attente.copy()
    colonnes_att = ["Date", "Match", "Pari", "Segment", "Cote", "Edge", "Mise", "CLV_Fermeture"]
    colonnes_att = [c for c in colonnes_att if c in df_att.columns]
    df_att = df_att[colonnes_att].sort_values("Date")

    def _style_clv(val):
        try:
            v = float(val)
            if v > 1:
                return "color: #00FF00; font-weight: bold"
            if v < -1:
                return "color: #FF4500; font-weight: bold"
            return "color: #FFD700"
        except (TypeError, ValueError):
            return ""

    if "CLV_Fermeture" in colonnes_att:
        st.dataframe(
            df_att.style.map(_style_clv, subset=["CLV_Fermeture"]),
            use_container_width=True,
        )
    else:
        st.dataframe(df_att, use_container_width=True)
else:
    st.success("Aucun ordre en attente sur le marché.")

from skips_journal import afficher_section_skips
afficher_section_skips(
    "journal_skips_mlb.csv",
    url="https://chienblanc.pythonanywhere.com/data/journal_skips_mlb.csv",
    titre="MLB — opportunités écartées",
)

# ==========================================
# 🔍 ANALYSE PAR TRANCHES DE COTES
# ==========================================
st.markdown("---")
st.subheader("🔍 Analyse par Tranches de Cotes (Où est l'Edge ?)")

if not df_termines.empty:
    bins = [1.0, 1.50, 1.80, 2.20, 2.60, 5.0]
    labels = [
        "Très Favori (<1.50)",
        "Favori (1.50-1.80)",
        "Equilibré (1.80-2.20)",
        "Outsider (2.20-2.60)",
        "Gros Outsider (>2.60)",
    ]
    df_termines["Tranche_Cote"] = pd.cut(df_termines["Cote"], bins=bins, labels=labels)
    pl_cotes = df_termines.groupby("Tranche_Cote", observed=False).agg(
        P_and_L=("P&L", "sum"),
        Volume=("P&L", "count"),
    ).reset_index()
    pl_cotes = pl_cotes[pl_cotes["Volume"] > 0]

    fig_cotes = creer_graphique_pl_marche(
        pl_cotes,
        col_x="Tranche_Cote",
        titre_x="Tranches de Cotes",
        titre_y="Profit & Loss (Unités)",
    )
    st.plotly_chart(fig_cotes, use_container_width=True)

    if "Segment" in df_termines.columns:
        with st.expander("📊 Détail P&L par segment et tranche de cote"):
            pivot = df_termines.pivot_table(
                index="Tranche_Cote",
                columns="Segment",
                values="P&L",
                aggfunc="sum",
                observed=False,
            ).fillna(0)
            st.dataframe(pivot.style.format("{:+.2f}"), use_container_width=True)

# ==========================================
# 📰 JOURNAL DE BORD
# ==========================================
st.markdown("---")
st.subheader("📰 Historique complet des paris clôturés")

if not df_clotures.empty:
    df_hist = df_clotures.sort_values(by="Date", ascending=False).copy()
    colonnes_hist = ["Date", "Match", "Pari", "Segment", "Cote", "Mise", "Result", "P&L", "CLV_Fermeture", "CLV_Novig"]
    colonnes_hist = [c for c in colonnes_hist if c in df_hist.columns]
    df_hist = df_hist[colonnes_hist]
    df_hist["P&L"] = df_hist["P&L"].round(2)

    def colorer_resultat(val):
        if val == "✅ GAGNÉ":
            return "color: #00FF00; font-weight: bold"
        if val == "❌ PERDU":
            return "color: #FF4500; font-weight: bold"
        if val == "🔄 REMBOURSÉ":
            return "color: #FFD700; font-weight: bold"
        return ""

    st.caption(f"{len(df_hist)} pari(s) clôturé(s) affiché(s) (filtres sidebar appliqués).")
    st.dataframe(
        df_hist.style.map(colorer_resultat, subset=["Result"]),
        use_container_width=True,
        height=min(600, 35 * len(df_hist) + 38),
    )
else:
    st.write("Aucun pari clôturé pour le moment.")

st.markdown("---")
st.subheader("📰 Bilan : 10 derniers paris terminés")

if not df_clotures.empty:
    df_derniers = df_clotures.sort_values(by="Date", ascending=False).head(10)
    colonnes_hist = ["Date", "Match", "Pari", "Segment", "Cote", "Mise", "Result", "P&L", "CLV_Fermeture", "CLV_Novig"]
    colonnes_hist = [c for c in colonnes_hist if c in df_derniers.columns]
    df_derniers = df_derniers[colonnes_hist].copy()
    df_derniers["P&L"] = df_derniers["P&L"].round(2)

    def colorer_resultat(val):
        if val == "✅ GAGNÉ":
            return "color: #00FF00; font-weight: bold"
        if val == "❌ PERDU":
            return "color: #FF4500; font-weight: bold"
        if val == "🔄 REMBOURSÉ":
            return "color: #FFD700; font-weight: bold"
        return ""

    st.dataframe(
        df_derniers.style.map(colorer_resultat, subset=["Result"]),
        use_container_width=True,
    )
else:
    st.write("Aucun pari terminé pour le moment.")
