"""
I/O journal tennis + publication dashboard PA (miroir ~/ + FTP).

Isolé de tennis_sniper pour que le settle CLV puisse publier même si
tennis_params / sniper sont partiellement désynchronisés sur PA.
"""
from __future__ import annotations

import ftplib
import os
import shutil
from pathlib import Path

PA_DATA_DIR = "/home/chienblanc/data"
_ROOT = Path(__file__).resolve().parent


def journal_nom() -> str:
    try:
        from tennis_params import TENNIS_JOURNAL_NOM

        return Path(TENNIS_JOURNAL_NOM).name
    except Exception:
        return Path(
            os.environ.get("TENNIS_JOURNAL_FILE", "journal_trading_tennis.csv")
        ).name


def journal_path() -> Path:
    try:
        from tennis_params import TENNIS_JOURNAL_PATH

        return Path(TENNIS_JOURNAL_PATH)
    except Exception:
        nom = journal_nom()
        if os.path.isdir(PA_DATA_DIR):
            return Path(PA_DATA_DIR) / nom
        return _ROOT / nom


def publier_journal_dashboard(path: Path | None = None) -> None:
    """
    Rend le journal visible pour Streamlit via l'URL PA /data/...

    Sur PythonAnywhere, le static `/data/` pointe souvent sur `~/` et non `~/data/`.
    Canonique : `~/data/` ; miroir : `~/JOURNAL_NOM`. En local : FTP si PA_FTP_*.
    """
    dest = Path(path) if path is not None else journal_path()
    if not dest.is_file():
        return

    journal_str = str(dest)
    nom = dest.name
    if os.path.isdir(PA_DATA_DIR) and (
        journal_str.startswith(PA_DATA_DIR) or os.path.isdir(PA_DATA_DIR)
    ):
        # Toujours tenter le miroir home si on est sur PA
        legacy = os.path.join(os.path.expanduser("~"), nom)
        try:
            if os.path.abspath(journal_str) != os.path.abspath(legacy):
                shutil.copy2(journal_str, legacy)
        except OSError as e:
            print(f"[tennis_journal] Miroir ~/ echoue : {e}", flush=True)
        # Si le canonique n'est pas encore dans ~/data, y copier aussi
        pa_canon = os.path.join(PA_DATA_DIR, nom)
        try:
            if os.path.abspath(journal_str) != os.path.abspath(pa_canon):
                os.makedirs(PA_DATA_DIR, exist_ok=True)
                shutil.copy2(journal_str, pa_canon)
        except OSError:
            pass
        return

    ftp_user = os.environ.get("PA_FTP_USER", "")
    ftp_pass = os.environ.get("PA_FTP_PASSWORD", "")
    if not ftp_user or not ftp_pass:
        return
    ftp_host = os.environ.get("PA_FTP_HOST", "ftp.pythonanywhere.com")
    remote_dir = os.environ.get("PA_FTP_REMOTE_DIR", "/home/chienblanc/data")
    try:
        with ftplib.FTP(ftp_host, timeout=30) as ftp:
            ftp.login(ftp_user, ftp_pass)
            ftp.cwd(remote_dir)
            with dest.open("rb") as f:
                ftp.storbinary(f"STOR {nom}", f)
            try:
                ftp.cwd("/home/chienblanc")
                with dest.open("rb") as f:
                    ftp.storbinary(f"STOR {nom}", f)
            except Exception:
                pass
        print(f"[tennis_journal] Upload FTP → {ftp_host} ({nom})", flush=True)
    except Exception as e:
        print(f"[tennis_journal] Upload FTP echoue : {e}", flush=True)
