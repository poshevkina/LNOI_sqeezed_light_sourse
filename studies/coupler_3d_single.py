"""Compatibility CLI for the native four-BMA 3D workflow (g=0.8 only)."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linbo3.comsol_models.coupler_3d.numeric import main
if __name__ == "__main__":
    main()
