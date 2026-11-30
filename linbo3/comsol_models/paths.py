"""Resolve material tables for bundled and external MPH files."""

from hashlib import sha256
from pathlib import Path


MATERIALS_DIR = Path(__file__).resolve().parent / "materials"


def material_directory(model_path, bundled_directory):
    directory = Path(model_path).resolve().parent
    return MATERIALS_DIR if directory == bundled_directory else directory


def material_line_ending_hashes(path):
    """Raw SHA first, then SHA values for the same table in LF and CRLF form."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return tuple(dict.fromkeys(sha256(data).hexdigest() for data in (raw, lf, lf.replace(b"\n", b"\r\n"))))
