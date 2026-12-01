"""Public COMSOL adapters used by research scripts."""

from .coupled import CoupledWaveguides2D
from .coupler_3d.model import ModePair, StraightCoupler3D
from .result_cache import SBendResult, StraightCouplerResult
from .sbend.model import SBendCoupler3D
from .sbend.sections import SectionFields
from .single import SingleWaveguide2D

__all__ = [
    "CoupledWaveguides2D", "SBendCoupler3D", "SBendResult", "SectionFields",
    "SingleWaveguide2D", "StraightCoupler3D", "StraightCouplerResult", "ModePair",
]
