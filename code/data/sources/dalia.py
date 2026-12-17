"""Loader zbioru PPG-DaLiA.

Każda osoba to jeden plik .pkl:
    DALIA/S3/S3.pkl  - w środku EKG z paska na klatce (700 Hz) i PPG z zegarka (64 Hz)

Plik ma taki sam układ jak w WESAD, więc do otwierania używamy funkcji z wesad.py.
"""

from pathlib import Path

from data.sources.base import Source
from data.sources.beat_alignment import aligned_chunks
from data.sources.wesad import read_pickle

ECG_HZ = 700
PPG_HZ = 64

def default_root():
    projekt = Path(__file__).resolve().parents[3]
    return projekt / "dane"

def znajdz_pliki(root):
    wszystkie = sorted(Path(root).resolve().rglob("S*.pkl"))
    pliki = [plik for plik in wszystkie if "DALIA" in plik.parts]
    if not pliki:
        raise FileNotFoundError(f"Nie ma plików DALIA/S*/S*.pkl w {root}")
    return pliki

def sessions(root):
    return [plik.name for plik in znajdz_pliki(root)]

def iter_chunks(root, fs):
    for plik in znajdz_pliki(root):
        ecg, ppg = read_pickle(plik)
        osoba = plik.stem

        yield from aligned_chunks(ecg, ppg, osoba, plik.name, fs, ECG_HZ, PPG_HZ)

SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
