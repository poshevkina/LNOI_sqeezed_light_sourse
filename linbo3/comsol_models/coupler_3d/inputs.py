"""Validate physical material inputs for the native BMA workflow."""
from xml.etree import ElementTree
from zipfile import ZipFile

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
