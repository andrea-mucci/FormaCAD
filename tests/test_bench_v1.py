"""Regression checks for the frozen out-of-family protocol."""

import ast
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from formacad.eval.bench_v1 import evaluate, families, sensor


def numeric(node):
    """Fold simple numeric expressions without executing the source."""
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = numeric(node.operand)
        return -value if value is not None else None
    if isinstance(node, ast.BinOp):
        left, right = numeric(node.left), numeric(node.right)
        if left is not None and right is not None:
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Div) and right:
                return left / right
    return None


def near_unit_literals(source):
    # Include aliases, reversed comparisons and common constant expressions.
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if (value := numeric(node)) is not None and 0.999 <= abs(value) < 1
    ]


def inventory(package):
    """Identify individual comparisons. No entire module or function gets a waiver."""
    found = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text())
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            value = numeric(node)
            if value is None or not 0.999 <= abs(value) < 1:
                continue
            if isinstance(parents.get(node), ast.UnaryOp):
                continue
            expr, function = node, ""
            while node in parents:
                node = parents[node]
                if isinstance(node, ast.Compare):
                    expr = node
                if isinstance(node, ast.Assign) and isinstance(parents.get(node), ast.Module):
                    # Preserve the binding so a numeric alias cannot impersonate a policy grid.
                    expr = node
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    function = node.name
                    break
            found.append((path.relative_to(package).as_posix(), function, ast.unparse(expr)))
    return sorted(found)


# The text reviewer's frozen operating points are independent of surface normals.
# Track the exact assignment separately from the pre-migration geometry inventory.
TEXT_REVIEW_GRID = (
    "inspect/design_consensus.py",
    "",
    "LEVELS = (0.8, 0.9, 0.95, 0.99, 0.999)",
)

# Frozen pre-migration expressions, including non-normal endpoint checks.
LEGACY_COMPARISONS = [
    (
        "cli/profile_generation.py",
        "intermediate_plane",
        "((dot < -1 + 1e-07) & (z < 0.001)).sum() < 16",
    ),
    ("cli/profile_generation.py", "intermediate_plane", "(parallel & (z > 0.999)).sum() < 16"),
    ("cli/profile_generation.py", "intermediate_plane", "abs(axis @ extrusion) < 0.999"),
    ("cli/profile_generation.py", "intermediate_plane", "dot > 1 - 1e-07"),
    ("kernel/surfaces.py", "interior", "up > 0.999"),
    ("models/channel_edits.py", "features", "normals[:, 2] > 0.99999"),
    ("models/feedback.py", "floor_review", "normals[:, 2] > 0.99999"),
    ("models/feedback_encoder.py", "cues", "obs['normals'][:, 2] > 0.99999"),
    ("models/geometry.py", "observe", "z > 0.999"),
    ("models/profile_encoder.py", "channels", "normals[:, 2] > 0.99999"),
    ("models/profile_encoder.py", "channels", "np.abs(normals[:, 2]) < 0.999"),
    ("solvers/channel_refinement.py", "refine", "normals[:, 2] > 0.99999"),
    ("solvers/channel_refinement.py", "refine", "np.abs(normals[:, 2]) < 0.999"),
    ("solvers/channel_repair.py", "fits", "np.abs(n @ axis) > 0.999"),
    ("solvers/fluted_fit.py", "inner", "x['normals'][:, 2] > 0.999"),
    ("solvers/profile.py", "frame", "abs(normals @ axis) > 0.999"),
    ("solvers/profile.py", "frame", "cosine < -0.999"),
    ("solvers/profile.py", "frame", "cosine > 0.999"),
    ("solvers/region.py", "frames", "cosine < 0.999998"),
    ("solvers/region.py", "infer", "abs(normals[:, 2]) > 0.999998"),
    ("solvers/wall_fit.py", "sections", "t > 1 - 1e-10"),
]


class FrozenBenchmark(unittest.TestCase):
    def test_package_shortcut_inventory(self):
        package = Path(evaluate.__file__).parents[2]
        combined = inventory(package)
        for name in ("models", "data", "inspect", "kernel", "solvers", "eval"):
            archived = inventory(package.parent / "archive" / name)
            combined.extend((name + "/" + path, fn, expr) for path, fn, expr in archived)
        self.assertEqual(sorted(combined), sorted([*LEGACY_COMPARISONS, TEXT_REVIEW_GRID]))

    def test_text_confidence_grid_does_not_exempt_normal_checks(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / TEXT_REVIEW_GRID[0]
            path.parent.mkdir()
            grid = TEXT_REVIEW_GRID[2]
            path.write_text(grid)
            self.assertEqual(inventory(root), [TEXT_REVIEW_GRID])
            for shortcut in ("mask = normals[:, 2] > 0.999", "threshold = 0.999"):
                path.write_text(shortcut)
                self.assertNotEqual(inventory(root), [TEXT_REVIEW_GRID])
                path.write_text(grid + "\n" + shortcut)
                entries = inventory(root)
                self.assertIn(TEXT_REVIEW_GRID, entries)
                self.assertEqual(len(entries), 2)

    def test_cases_and_topology(self):
        self.assertEqual(
            families.fingerprint(),
            "2a593ddda5ac3e7d661d51b048bfdffe9bce9b1e6cdb0c8993a00caa8541768b",
        )
        cases = list(families.cases())
        self.assertEqual(len(cases), 54)
        self.assertEqual(len({c["seed"] for c in cases}), 54)
        self.assertTrue(all(abs(c["base"]) >= 2 for c in cases))
        for index, genus, caps in [(0, 1, (1, 2)), (19, 1, (1, 1)), (38, 2, (2, 1))]:
            case = cases[index]
            shape = families.build(case)
            measured = evaluate.measure(shape)
            moved = evaluate.measure(shape.translate((8, -4, -17)))
            self.assertEqual(measured["betti"], (1, genus, 0))
            self.assertEqual(measured["caps"], caps)
            self.assertEqual(moved["caps"], caps)
            np.testing.assert_allclose(
                moved["bounds"], measured["bounds"] + [8, -4, -17], atol=1e-5
            )
            self.assertAlmostEqual(measured["bounds"][0, 2], case["base"], places=5)
            tri = evaluate.section_loft.tessellate(shape)
            first = sensor.observe(tri, case["seed"])
            second = sensor.observe(tri, case["seed"])
            self.assertEqual(
                set(first), {"points_mm", "normals", "center_mm", "pitch_mm", "depth_mm", "mask"}
            )
            self.assertEqual(first["points_mm"].shape, (512, 3))
            self.assertEqual(first["mask"].shape, (3, 64, 64))
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])

    def test_independent_generator(self):
        source = ast.parse(Path(families.__file__).read_text())
        for node in ast.walk(source):
            if isinstance(node, ast.ImportFrom):
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [name.name for name in node.names]
            else:
                continue
            self.assertTrue(set(modules) <= {"hashlib", "json", "cadquery", "numpy"})

    def test_noise(self):
        rng = np.random.default_rng(17)
        matrix, shift = sensor.pose(rng)
        self.assertAlmostEqual(np.linalg.norm(shift), 0.2)
        self.assertAlmostEqual(np.rad2deg(np.arccos((np.trace(matrix) - 1) / 2)), 0.5)
        normals = sensor.unit(rng.normal(size=(10000, 3)))
        perturbed = sensor.perturb(normals, rng)
        np.testing.assert_allclose(np.linalg.norm(perturbed, axis=1), 1)
        np.testing.assert_allclose((normals * perturbed).sum(1), np.cos(np.deg2rad(2)))
        mask = np.ones((3, 100, 100), bool)
        mask[:, :10] = False
        depth, valid = sensor.disturb_rays(np.full(mask.shape, 7.0), mask, rng)
        np.testing.assert_array_equal(valid.sum((1, 2)), [8550] * 3)
        self.assertFalse(valid[~mask].any())
        self.assertTrue((depth[~valid] == 0).all())
        self.assertAlmostEqual(depth[valid].std(), 0.10, delta=0.003)
        self.assertAlmostEqual(depth[valid].mean(), 7, delta=0.003)

    def test_no_exact_normal_shortcut(self):
        for expression in (
            "normals[:,2] > .999",
            "-9.99999e-1 >= z",
            "threshold = 0.9999",
            "threshold = 1 - 1e-5",
            "threshold = 9999/10000",
        ):
            self.assertTrue(near_unit_literals(expression))
        for source in Path(evaluate.__file__).parent.rglob("*.py"):
            self.assertEqual(near_unit_literals(source.read_text()), [], source.name)

    def test_legacy_gate(self):
        estimates = SimpleNamespace(median={}, box=lambda obs: {}, nearest=lambda obs: {})
        with patch.object(evaluate, "load_network", side_effect=AssertionError):
            result = evaluate.estimates(estimates, {}, None, False)
            self.assertEqual(set(result), {"median", "box", "nearest"})
            with self.assertRaises(ValueError):
                evaluate.run(Path("."), 1, weights=Path("."))
        disabled = evaluate.summarize([{}], False)["network"]
        self.assertFalse(disabled["enabled"])
        self.assertIsNone(disabled["failures"])

    def test_aggregate_records_gate(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(evaluate, "Baselines"),
            patch.object(evaluate, "load_network"),
            patch.object(evaluate, "ProcessPoolExecutor") as executor,
        ):
            pool = executor.return_value.__enter__.return_value
            pool.map.return_value = [(case["family"], {}) for case in families.cases()]
            for enabled in (False, True):
                output = Path(folder) / str(enabled)
                count = evaluate.run(
                    output, 1, weights=Path(".") if enabled else None, allow_legacy_priors=enabled
                )
                self.assertEqual(count, 54)
                report = json.loads(output.read_text())
                self.assertEqual(report["allow_legacy_priors"], enabled)
                self.assertEqual(report["aggregate"]["solver"]["enabled"], enabled)
                self.assertEqual(report["aggregate"]["network"]["enabled"], enabled)
                self.assertEqual(report["aggregate"]["network_solver"]["enabled"], enabled)
                self.assertEqual(report["families"]["plate"]["box"]["attempts"], 18)

    def test_failures_and_pairs(self):
        good = dict(
            errors=[0, 0, 0], topology=True, layout=True, passed=True, confidence=0.4, iou48=1
        )
        bad = dict(good, errors=[1, 2, 3], passed=False, topology=False, layout=False)
        rows = [dict(box=bad, network=good), dict(network=bad), {}]
        report = evaluate.summarize(rows, True)
        self.assertEqual(len(report), 6)
        row = report["network"]
        self.assertEqual(row["failures"], 1)
        self.assertEqual(row["matched_box_cases"], 1)
        self.assertEqual(row["minus_box_mae_mm"], [-1, -2, -3])
        self.assertEqual(row["spans_within_limit"], [1, 1, 1])
        self.assertEqual(row["diagnostic_iou48_zero_on_failure"], 2 / 3)
        self.assertEqual(
            row["risk_coverage"]["passed"][-1],
            dict(threshold=0.4, acted=2, coverage=2 / 3, risk=0.5),
        )
