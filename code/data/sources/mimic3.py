"""Loader zbioru MIMIC III (waveform).

Każde nagranie to dwa pliki o tej samej nazwie:
    3294446_0003.hea  - tekst: jakie kanały są w środku (II = EKG, PLETH = PPG), ile Hz
    3294446_0003.dat  - same liczby: próbka 1 wszystkich kanałów, próbka 2 wszystkich kanałów, ...
"""

from pathlib import Path

import numpy as np
import pandas as pd

from data.sources.base import Source
from data.sources.beat_alignment import aligned_chunks

MIN_SEKUND = 60


def default_root():
    projekt = Path(__file__).resolve().parents[3]
    return projekt / "dane"


def przeczytaj_opis(hea):
    linie = [l.split() for l in hea.read_text().splitlines() if l and not l.startswith("#")]
    liczba_kanalow = int(linie[0][1])
    kanaly = linie[1 : 1 + liczba_kanalow]
    nazwy = [kanal[-1] for kanal in kanaly]
    return linie[0], kanaly, nazwy


def znajdz_pliki(root):
    root = Path(root).resolve()
    pliki_dat = {p.name: p for p in root.rglob("*.dat") if "MIMIC-III" in p.parts}

    nagrania = {}
    for hea in root.rglob("*.hea"):
        if "MIMIC-III" not in hea.parts or "layout" in hea.name:
            continue
        naglowek, kanaly, nazwy = przeczytaj_opis(hea)
        if "II" not in nazwy or "PLETH" not in nazwy:
            continue
        if kanaly[0][0] not in pliki_dat:
            continue
        hz, liczba_probek = float(naglowek[2]), int(naglowek[3])
        if liczba_probek < MIN_SEKUND * hz:
            continue
        nagrania[hea.name] = (hea, pliki_dat[kanaly[0][0]])

    if not nagrania:
        raise FileNotFoundError(f"Nie ma nagrań MIMIC-III z kanałami II i PLETH w {root}")
    return [nagrania[nazwa] for nazwa in sorted(nagrania)]


def wczytaj(hea, dat):
    naglowek, kanaly, nazwy = przeczytaj_opis(hea)
    format_liczb = kanaly[0][1]

    if format_liczb == "16":
        liczby = np.fromfile(dat, dtype="<i2").astype(float)
        brak = -32768
    elif format_liczb == "80":
        liczby = np.fromfile(dat, dtype="u1").astype(float) - 128
        brak = -128
    else:
        raise ValueError(f"{hea}: nieznany format {format_liczb}")

    tabela = pd.DataFrame(liczby.reshape(-1, len(nazwy)), columns=nazwy)
    tabela = tabela[["II", "PLETH"]].replace(brak, np.nan).ffill().bfill()
    return tabela["II"].to_numpy(), tabela["PLETH"].to_numpy(), float(naglowek[2])


def sessions(root):
    return [hea.name for hea, dat in znajdz_pliki(root)]


def iter_chunks(root, fs):
    for hea, dat in znajdz_pliki(root):
        ecg, ppg, hz = wczytaj(hea, dat)
        if np.isnan(ecg).any() or np.isnan(ppg).any():
            continue
        osoba = hea.parent.name

        yield from aligned_chunks(ecg, ppg, osoba, hea.name, fs, hz, hz)


SOURCE = Source(default_root=default_root, sessions=sessions, iter_chunks=iter_chunks)
