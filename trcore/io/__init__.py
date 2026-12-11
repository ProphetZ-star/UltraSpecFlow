"""Importers. load() picks one from the file extension; each returns a Dataset."""
from pathlib import Path

from .kerr_h5 import read_kerr
from .matrix import read_matrix

IMPORTERS = {'kerr_h5': read_kerr, 'matrix': read_matrix}


def importer_for(path) -> str:
    return 'kerr_h5' if Path(path).suffix.lower() in ('.h5', '.hdf5') else 'matrix'


def load(path, importer: str | None = None, **options):
    name = importer or importer_for(path)
    if name not in IMPORTERS:
        raise ValueError(f'unknown importer {name!r}; known: {", ".join(IMPORTERS)}')
    return IMPORTERS[name](path, **options)
