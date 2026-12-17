"""Registered dataset adapters. Add a new dataset by adding one entry here."""

from data.sources.base import Chunk, Source
from data.sources import alyx, bidmc, capnobase, dalia, mimic3, mimic_af, wesad

SOURCES = {
    "alyx": alyx.SOURCE,
    "bidmc": bidmc.SOURCE,
    "capnobase": capnobase.SOURCE,
    "dalia": dalia.SOURCE,
    "mimic3": mimic3.SOURCE,
    "mimic_af": mimic_af.SOURCE,
    "wesad": wesad.SOURCE,
}

__all__ = ["Chunk", "Source", "SOURCES"]
