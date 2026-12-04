import unittest
import torch

from cadbench import feedback6_data, joint6 as j, whole6 as w


class JointStudy(unittest.TestCase):
    def test_program_matches_nominal_design(self):
        for held in (False, True):
            for i in (0, 1, 2, 4, 7, 11, 14):
                request = feedback6_data.design(i, held)
                row = j.render(request, {})
                trace = dict(
                    operations=row["operations"],
                    copies=dict(zip(row["roles"], row["values"].values(), strict=True)),
                )
                w.evidence(row["words"], row["values"], trace)
                self.assertEqual(w.lower(trace)["request"], request)

    def test_changed_values_and_initial_encoder(self):
        base, vocab = w.load()
        request = feedback6_data.design(1, False)
        width = request["parameters"]["width"]
        rows = [j.render(request, {}), j.render(request, dict(width=width + 10))]
        x, v, *_ = j.batches(rows, vocab)
        self.assertTrue(torch.equal(x[0], x[1]))
        self.assertEqual(v[1, :, 4].sum().item(), 1)
        self.assertEqual(v[1, :, 2].sum().item(), 0.5)
        model = j.Joint(base).eval()
        self.assertTrue(torch.allclose(model.encode(x, v), base.encode(x)))
        self.assertIsNot(model.base, base)

    def test_risk_gradient_path(self):
        base, vocab = w.load()
        request = feedback6_data.design(1, True)
        x, v, *_ = j.batches([j.render(request, dict(width=32))], vocab)
        model = j.Joint(base).eval()
        h = model.encode(x, v)
        model.risk(h.detach(), x, v).sum().backward()
        self.assertIsNone(model.numeric.weight.grad)
        self.assertIsNone(model.base.embed.weight.grad)
        model.risk(h, x, v).sum().backward()
        self.assertGreater(model.numeric.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.base.embed.weight.grad.abs().sum().item(), 0)
