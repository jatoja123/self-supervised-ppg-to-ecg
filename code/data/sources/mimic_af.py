"""Loader zbioru MIMIC PERform AF (19 nagrań z migotaniem przedsionków + 16 bez).

Każde nagranie to dwa pliki:
    mimic_perform_af_001_data.csv  - kolumny Time, PPG, ECG (125 Hz)
    mimic_perform_af_001_fix.txt   - opis, w nim linia "Original Subject ID: p000946"
"""

from pathlib import Path

import pandas as pd

from data.sources.base import Source
from data.sources.beat_alignment import aligned_chunks

HZ = 125

def default_root():
    projekt = Path(__file__).resolve().parents[3]
    return projekt / "dane"

def znajdz_pliki(root):
    pliki = sorted(Path(root).rglob("mimic_perform_*_data.csv"))
    if not pliki:
        raise FileNotFoundError(f"Nie ma plików mimic_perform_*_data.csv w {root}")
    return pliki

def sessions(root):
    return [plik.name for plik in znajdz_pliki(root)]

def iter_chunks(root, fs):
    for plik in znajdz_pliki(root):
        tabela = pd.read_csv(plik)
        tabela = tabela[["ECG", "PPG"]].interpolate(limit_direction="both")
        ecg = tabela["ECG"].to_numpy()
        ppg = tabela["PPG"].to_numpy()

        opis = plik.with_name(plik.name.replace("_data.csv", "_fix.txt")).read_text()
        osoba = opis.split("Original Subject ID:")[1].split()[0]

        yield from aligned_chunks(ecg, ppg, osoba, plik.name, fs, HZ, HZ)


SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
