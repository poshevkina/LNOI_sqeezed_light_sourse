"""Load verified modal inputs and compare the COMSOL material definitions."""

from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ...artifacts import read_json
from ..coupled.analysis import component_parity, load_mode_field


@dataclass(frozen=True)
class _SelectedMode:
    neff: float
    solution_id: str
    field_sha256: str


@dataclass(frozen=True)
class ModePair:
    symmetric: _SelectedMode
    antisymmetric: _SelectedMode
    family: str
    gap_um: float
    width_um: float
    wavelength_um: float
    report: Path
    template: Path

    def recipe(self):
        return dict(symmetric=asdict(self.symmetric), antisymmetric=asdict(self.antisymmetric))


def read_pair(report, *, family, gap_um, width_um, wavelength_um):
    """Read the 2D candidates and confirm the parity using their saved fields."""
    report = Path(report)
    config = read_json(report / "config.json")
    if not np.isclose(config["width_um"], width_um) or not np.isclose(
        config["wavelength_um"], wavelength_um
    ):
        raise ValueError("The 2D report uses a different width or wavelength")
    pairs = pd.read_csv(report / "pairs.csv")
    selected = pairs.loc[
        np.isclose(pairs.gap_um, gap_um) & pairs.family.eq(family) & pairs.status.eq("paired")
    ]
    if len(selected) != 1:
        raise ValueError(f"No confirmed 2D pair for {family} at g={gap_um:g}")
    candidates = pd.read_csv(report / "candidates.csv")
    result = {}
    for identifier in selected.iloc[0][["first_id", "second_id"]]:
        shift, outer, sol = identifier.split(":")
        rows = candidates.loc[
            np.isclose(candidates.gap_um, gap_um)
            & np.isclose(candidates["shift"], float(shift))
            & candidates.outer_solnum.eq(int(outer))
            & candidates.solnum.eq(int(sol))
        ]
        if len(rows) != 1:
            raise ValueError("Ambiguous 2D solution identifier")
        row = rows.iloc[0]
        reference = (report / row.field_reference).resolve()
        profile = load_mode_field(reference, outer_solnum=int(outer), solnum=int(sol))
        parity = component_parity(profile, 0 if family == "quasi-TE" else 1)
        if abs(parity) < .9 or abs(row.neff_imag) > 1e-6:
            raise ValueError("Unconfirmed 2D mode symmetry or loss")
        label = "symmetric" if parity > 0 else "antisymmetric"
        if label in result:
            raise ValueError("2D modes have the same component symmetry")
        result[label] = _SelectedMode(float(row.neff_real), identifier, read_json(reference)["field_sha256"])
    if set(result) != {"symmetric", "antisymmetric"}:
        raise ValueError("Incomplete 2D pair")
    cross_section = (report / config["model"]).resolve()
    return ModePair(**result, family=family, gap_um=gap_um, width_um=width_um,
                    wavelength_um=wavelength_um, report=report.resolve(), template=cross_section)


def validate_materials(template, source_2d):
    """Compare LN optical tensor and embedded interpolation tables in the two MPH files."""
    def signature(path):
        with ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("dmodel.xml"))
        entries = {}
        for function in root.iter("FunctionFeature"):
            props = {node.get("name"): node.get("value") or node.get("valueMatrix")
                     for node in function.findall("propertyValue")}
            name = props.get("p:funcname")
            if name in {"no_LiNbO3", "ne_LiNbO3"} and props.get("p:table"):
                entries[name] = props["p:table"]
        material, = [item for item in root.iter("Material") if item.get("name") == "LiNbO3"]
        entries["tensor"] = sorted(value for node in material.iter() for value in node.attrib.values()
                                   if "no_LiNbO3(lbd)^2" in value and "ne_LiNbO3(lbd)^2" in value)
        return entries
    left, right = signature(template), signature(source_2d)
    if left != right or len(left) != 3 or not left["tensor"]:
        raise ValueError("В 2D и 3D различаются таблицы LiNbO3 или оптический тензор")


def validate_silica_tensor(path):
    """The native straight model uses isotropic silica from n_SiO2(lbd)."""
    with ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("dmodel.xml"))
    media = [item for item in root.iter("Material") if item.get("name") == "SiO2"]
    tensors = [p.get("value") for medium in media for p in medium.iter("param")
               if p.get("param") == "relpermittivity"]
    expected = "9|" + "|".join(f"1,'{value}'" for value in (
        "n_SiO2(lbd)^2", "0", "0", "0", "n_SiO2(lbd)^2", "0", "0", "0", "n_SiO2(lbd)^2",
    ))
    if tensors != [expected]:
        raise ValueError("The solved MPH does not use the native isotropic SiO2 tensor")
