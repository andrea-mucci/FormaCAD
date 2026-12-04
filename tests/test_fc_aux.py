"""Exercise CAM/FEM exclusion and the single AdditiveBox boundary without external files."""

import unittest
from xml.etree import ElementTree as ET

from cadbench.fc_aux import normalize
from cadbench.import_fc import _graph

PLACEMENT = '<PropertyPlacement Px="0" Py="0" Pz="0" Q0="0" Q1="0" Q2="0" Q3="1"/>'


def document():
    return ET.fromstring("<Document><Objects/><ObjectData/></Document>")


def obj(root, name, kind, **props):
    ET.SubElement(root.find("Objects"), "Object", name=name, type=kind)
    record = ET.SubElement(root.find("ObjectData"), "Object", name=name)
    group = ET.SubElement(record, "Properties")
    for key, value in props.items():
        child = ET.fromstring(value)
        typ = "App::Property" + child.tag
        ET.SubElement(group, "Property", name=key, type=typ).append(child)


def box(root, kind="Part::Box", **extra):
    size = '<Float value="10"/>'
    obj(
        root,
        "Box",
        kind,
        Length=size,
        Width=size,
        Height=size,
        Placement=PLACEMENT,
        Shape='<Part file="box.brp"/>',
        **extra,
    )


def additive():
    root = document()
    box(root, "PartDesign::AdditiveBox", BaseFeature='<Link value=""/>')
    obj(
        root,
        "Body",
        "PartDesign::Body",
        Placement=PLACEMENT,
        ExpressionEngine="<ExpressionEngine/>",
        Origin='<Link value="Origin"/>',
        Group='<LinkList count="1"><Link value="Box"/></LinkList>',
        Tip='<Link value="Box"/>',
        Shape='<Part file="body.brp"/>',
    )
    obj(root, "Origin", "App::Origin", OriginFeatures='<LinkList count="0"/>')
    ET.SubElement(ET.SubElement(root.find("Objects"), "ObjectDeps", Name="Box"), "Dep", Name="Body")
    return root


class AuxiliaryTests(unittest.TestCase):
    def test_body_reference_and_editable_dimensions(self):
        root, meta = normalize(additive())
        graph = _graph(root)
        self.assertEqual(meta["additive_box"]["tip_member"], "box.brp")
        self.assertEqual(graph["metadata"]["terminal_member"], "body.brp")
        self.assertEqual(graph["parameters"]["Box_Length"], 10)

    def test_invalid_body(self):
        for prop, attr, value in [("Tip", "value", "Unknown"), ("Placement", "Px", "2")]:
            root = additive()
            root.find(f"ObjectData/Object[@name='Body']/Properties/Property[@name='{prop}']/*").set(
                attr, value
            )
            with self.assertRaises(ValueError):
                normalize(root)

    def test_fem_downstream_only(self):
        root = document()
        box(root)
        obj(root, "Pressure", "Fem::ConstraintPressure", References='<Link value="Box"/>')
        root, meta = normalize(root)
        self.assertEqual(meta["excluded_objects"][0]["name"], "Pressure")
        self.assertEqual(_graph(root)["final"], "Box")
        root = document()
        box(root, Driver='<Link value="Pressure"/>')
        obj(root, "Pressure", "Fem::ConstraintPressure")
        with self.assertRaisesRegex(ValueError, "excluded"):
            normalize(root)

    def test_cam_resource_must_point_to_one_design(self):
        def proxy(module, cls):
            return f'<Python module="{module}" class="{cls}"/>'

        root = document()
        box(root)
        obj(
            root,
            "Job",
            "Path::FeaturePython",
            Proxy=proxy("Path.Main.Job", "ObjectJob"),
            Model='<Link value="Model"/>',
            Stock='<Link value="Stock"/>',
        )
        obj(
            root,
            "Model",
            "App::DocumentObjectGroup",
            Group='<LinkList count="1"><Link value="Clone"/></LinkList>',
        )
        obj(
            root,
            "Clone",
            "Part::FeaturePython",
            Proxy=proxy("draftobjects.clone", "Clone"),
            Objects='<LinkList count="1"><Link value="Box"/></LinkList>',
            PathResource='<String value="Model"/>',
        )
        obj(
            root,
            "Stock",
            "Part::FeaturePython",
            Proxy=proxy("Path.Main.Stock", "StockFromBase"),
            Base='<Link value="Model"/>',
        )
        bad = ET.fromstring(ET.tostring(root))
        bad.find(
            "ObjectData/Object[@name='Clone']/Properties/Property[@name='Objects']/LinkList/Link"
        ).set("value", "Gone")
        with self.assertRaisesRegex(ValueError, "target"):
            normalize(bad)
        root, meta = normalize(root)
        self.assertEqual(meta["cam_design_target"], "Box")
        self.assertEqual(_graph(root)["final"], "Box")

    def test_unknown_python_shape_is_not_silently_dropped(self):
        root = document()
        box(root)
        obj(root, "Mesh", "Fem::FemMeshObject")
        obj(root, "Other", "Part::FeaturePython")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            _graph(normalize(root)[0])
