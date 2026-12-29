"""Dashboard Streamlit — chasseur CLV foot (séparé du dashboard xG)."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from utils import verifier_authentification

st.set_page_config(page_title="Foot CLV Hunter", page_icon="🎯", layout="wide")
verifier_authentification()

ROOT = Path(__file__).resolve().parent
CSV = Path(os.environ.get("FOOT_CLV_CSV", str(ROOT / "historique_clv.csv")))
RULES = ROOT / "foot_clv" / "data" / "clv_rules.json"
REPORT = ROOT / "foot_clv" / "data" / "clv_backtest_report.txt"

st.title("🎯 Foot CLV Hunter")
st.caption("Book séparé du sniper xG — objectif : CLV > 0 au coup d'envoi.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Paper live")
    if CSV.is_file():
        df = pd.read_csv(CSV)
        st.write(f"Source : `{CSV.name}` — {len(df)} lignes")
        if not df.empty:
            pending = df[df["statut"].astype(str).str.upper() == "PENDING"]
            done = df[df["clv"].notna() & (pd.to_numeric(df.get("cote_cloture"), errors="coerce") > 1)]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tickets", len(df))
            m2.metric("PENDING", len(pending))
            if not done.empty:
                clv = pd.to_numeric(done["clv"], errors="coerce")
                m3.metric("CLV moy", f"{100*clv.mean():+.2f}%")
                m4.metric("% CLV>0", f"{100*(clv>0).mean():.1f}%")
            else:
                m3.metric("CLV moy", "n/a")
                m4.metric("% CLV>0", "n/a")
            st.dataframe(df.tail(50), use_container_width=True)
        else:
            st.info("CSV vide — lance `python sniper_bot_foot_clv.py`")
    else:
        st.warning(f"Pas encore de `{CSV.name}`")
    from skips_journal import afficher_section_skips
    afficher_section_skips(
        "journal_skips_foot_clv.csv",
        titre="Foot CLV — opportunités écartées",
    )

with c2:
    st.subheader("Backtest offline")
    if REPORT.is_file():
        st.text(REPORT.read_text(encoding="utf-8")[-4000:])
    else:
        st.info("Lance `python -m foot_clv all` pour générer le rapport.")
    if RULES.is_file():
        import json
        rules = json.loads(RULES.read_text(encoding="utf-8"))
        st.write("Overall WF:", rules.get("overall_wf"))
        st.write("Ligues poche:", rules.get("ligues_ok"))

st.markdown("---")
st.header("🧪 Analyse stratégie — CLV, résultats réels, variance")
if CSV.is_file():
    from analyse_strategie import afficher_onglet_strategie
    afficher_onglet_strategie(pd.read_csv(CSV), "foot_clv", unite="U")
else:
    st.info(f"Pas encore de `{CSV.name}`")
