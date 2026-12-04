import math
import unittest
from xml.etree import ElementTree as ET

from cadbench.solver_schema import recover, validate


def constraint(kind, value, name=""):
    return dict(
        Type=str(kind),
        Value=str(value),
        Name=name,
        First="0",
        Second="-2000",
        Third="-2000",
        FirstPos="0",
        SecondPos="0",
        ThirdPos="0",
    )


def fixture():
    root = ET.fromstring("""<Document><ObjectData>
        <Object name="Sketch"><Properties><Property name="Constraints">
        <ConstraintList count="4"><Constrain/><Constrain/><Constrain/><Constrain/></ConstraintList>
        </Property></Properties></Object>
        <Object name="Vars"><Properties>
        <Property name="Label"><String value="Inputs"/></Property>
        <Property name="Width" type="App::PropertyLength"/>
        <Property name="Rise" type="App::PropertyDistance"/>
        <Property name="Sweep" type="App::PropertyAngle"/>
        <Property name="Unused" type="App::PropertyDistance"/>
        </Properties></Object>
        </ObjectData></Document>""")
    m = dict(
        feature="Turn",
        sketch="Sketch",
        source_reversed=False,
        geometry=[
            dict(
                kind="LineSegment",
                construction=False,
                values=dict(StartX=0, StartY=0, StartZ=0, EndX=1, EndY=0, EndZ=0),
            )
        ],
        constraints=[
            constraint(7, 5.001, "HalfWidth"),
            constraint(8, 4),
            constraint(9, math.pi / 6),
            constraint(11, 3),
        ],
        expressions=dict(
            Sketch=[
                dict(path="Constraints.HalfWidth", expression="<<Inputs>>.Width / 2 + 1 um"),
                dict(path="Constraints[1]", expression="max(Vars.Rise; Vars.Width / 4)"),
                dict(path="Constraints[2]", expression="Vars.Sweep / 2"),
            ]
        ),
        saved_numeric_properties=dict(Vars=dict(Width=10, Rise=4, Sweep=60, Unused=9)),
    )
    return dict(nodes=[dict(op="revolve")], metadata=m), root


class SolverSchemaTests(unittest.TestCase):
    def test_typed_shared_and_independent_drivers(self):
        graph = recover(*fixture())
        self.assertEqual(graph["metadata"]["history_scope"], "original_constraints")
        self.assertEqual(graph["parameters"], dict(Width=10, Rise=4, Sweep=60, Sketch_C3=3))
        node = graph["nodes"][0]
        solver = node["solver"]
        self.assertEqual(solver["units"]["Sweep"], "deg")
        self.assertIn("Param_Width", solver["bindings"]["0"])
        self.assertIn("Param_Width", solver["bindings"]["1"])
        self.assertIn("1.0 um", solver["bindings"]["0"])
        self.assertIn("1 deg", solver["bindings"]["2"])
        validate(node, graph["parameters"] | dict(Width=12))
        solver["bindings"]["1"] = "Dimensions.Param_Rise"
        with self.assertRaisesRegex(ValueError, "altered sketch bindings"):
            validate(node, graph["parameters"])

    def test_collapsed_boundary_stays_a_snapshot(self):
        graph, root = fixture()
        graph["metadata"]["geometry"][0]["values"]["EndX"] = 0
        with self.assertRaisesRegex(ValueError, "collapsed boundary"):
            recover(graph, root)

    def test_invalid_or_stale_dependency(self):
        for expr in (
            "Vars.Sweep",
            "Vars.Width / 0",
            "Unknown.Width",
            "Vars.Width / 2",
            "Vars.Width / 2 + unrelated(1)",
            "Vars.Width / 2 + 1 um; 0",
        ):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                graph, root = fixture()
                graph["metadata"]["expressions"]["Sketch"][0]["expression"] = expr
                recover(graph, root)

    def test_incomplete_references_and_disabled_constraints(self):
        for change in (
            dict(First="3"),
            dict(IsActive="0"),
            dict(IsDriving="0"),
            dict(ElementIds="0 0 0"),
            dict(Type="100"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                graph, root = fixture()
                graph["metadata"]["constraints"][0].update(change)
                recover(graph, root)

    def test_ambiguous_label_and_duplicate_target(self):
        graph, root = fixture()
        ET.SubElement(
            root.find(".//Object[@name='Sketch']/Properties"), "Property", name="Label"
        ).append(ET.Element("String", value="Inputs"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            recover(graph, root)
        graph, root = fixture()
        graph["metadata"]["expressions"]["Sketch"][1]["path"] = "Constraints[0]"
        with self.assertRaisesRegex(ValueError, "target"):
            recover(graph, root)
