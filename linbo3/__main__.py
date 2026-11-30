"""Export COMSOL fields. Run analysis separately via python -m studies.<name>."""

import argparse
from pathlib import Path
import sys

from .comsol_models import SingleWaveguide2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("comsol",), default="comsol")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        SingleWaveguide2D.run_config(args.config)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
