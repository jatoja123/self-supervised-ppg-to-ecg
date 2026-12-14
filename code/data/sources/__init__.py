"""Registered dataset adapters. Add a new dataset by adding one entry here."""

from data.sources.base import Chunk, Source
from data.sources import alyx, bidmc, wesad

SOURCES = {
    "alyx": alyx.SOURCE,
    "bidmc": bidmc.SOURCE,
    "wesad": wesad.SOURCE,
}

__all__ = ["Chunk", "Source", "SOURCES"]
