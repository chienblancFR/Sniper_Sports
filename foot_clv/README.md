# Foot CLV Hunter

Bot **séparé** du sniper xG (`sniper_bot_foot.py`).

Objectif : prendre des cotes Pinnacle qui ont, le plus souvent possible, une **CLV > 0** au coup d’envoi.

## Offline

```bash
python -m foot_clv proxies   # inventaire features
python -m foot_clv dataset   # H-24 ↔ close → foot_clv/data/clv_samples.csv
python -m foot_clv backtest  # poches + walk-forward → clv_rules.json
python -m foot_clv all
```

## Paper live

```bash
# env/foot_clv.env (+ secrets dans env/common.env)
python sniper_bot_foot_clv.py
```

Dashboard : `streamlit run dashboard_foot_clv.py`

## Fichiers

| Fichier | Rôle |
|---|---|
| `foot_clv/data/clv_rules.json` | Ligues poche + scores segment |
| `historique_clv.csv` | Journal paper |
| `foot_clv_paper.db` | SQLite paper |
| `env/foot_clv.env.example` | Config |
