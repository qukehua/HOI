"""Small CPU regressions, independent of datasets and Qwen weights."""
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from ..mesh_geometry import basis_points
from .posttrain_dist import sync_adapter_cpu
from .stage1.model import TokenHOI
from .stage1.object_condition import _dynamic_features, _surface, object_condition
from .stage1.sequence import SequenceBuilder, Vocabulary
from .stage2.lora import attach, parameters_by_name, reference_policy, restore
from .stage3.grpo import log_distribution, objective
from .stage3.rewards import credit, hand_rewards, phases, APPROACH, FREE, TOUCH, HOLD, RELEASE


def _check_gloo(rank, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        params = [nn.Parameter(torch.full(shape, float(rank + i))) for i, shape in enumerate([(2, 3), (1, 2)])]
        sync_adapter_cpu(params, gradients=False)
        for i, p in enumerate(params):
            torch.testing.assert_close(p, torch.full_like(p, float(i)))
            p.grad = torch.full_like(p, float(i + 3 * rank))
        sync_adapter_cpu(params, gradients=True)
        for i, p in enumerate(params):
            torch.testing.assert_close(p.grad, torch.full_like(p, i + 1.5))
            torch.testing.assert_close(p, torch.full_like(p, float(i)))
    finally:
        dist.destroy_process_group()


class TestAdapterSync(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_gloo_initialization_and_mean_gradients(self):
        with TemporaryDirectory() as tmp:
            url = (Path(tmp).resolve() / "rendezvous").as_uri()
            torch.multiprocessing.spawn(_check_gloo, nprocs=2, args=(url,))


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embed = nn.Embedding(8, 8)
        self.q_proj = nn.Linear(8, 8)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds, past_key_values=None, **kwargs):
        x = self.q_proj(inputs_embeds).cumsum(1)
        if past_key_values is not None:
            x = x + past_key_values
        return SimpleNamespace(last_hidden_state=x, past_key_values=x[:, -1:])


class TestPostTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TokenHOI(TinyBackbone(), Vocabulary(8, 7, 1))

    def test_dynamic_geometry_only_for_observed_frames(self):
        vertices = np.array([[0., 0., 0.], [.4, 0., .1], [.1, .3, -.2]])
        obj = torch.full((3, 3, 9), float("nan"))
        obj[0, :2] = torch.tensor([[1, 2, 3, 1, 0, 0, 0, 1, 0],
                                   [-1, 0, 2, 0, -1, 0, 1, 0, 0]])
        view = dict(object=obj, valid_frames=torch.tensor([[1, 1, 0], [1]*3, [1]*3]),
                    object_mesh_path=["synthetic"], object_mesh_scale=[2.])
        self.addCleanup(_surface.cache_clear)
        self.addCleanup(_dynamic_features.cache_clear)
        with patch("tokenar_hoi.token_ar.stage1.object_condition.load_mesh_asset",
                   return_value=(vertices, None)):
            features, lengths = object_condition(view, ["101", "011", "111"])
            repeated, _ = object_condition(view, ["101", "011", "111"])
        self.assertEqual(_dynamic_features.cache_info().hits, 1)
        torch.testing.assert_close(features, repeated)
        self.assertEqual(lengths.tolist(), [2, 0, 0])
        self.assertEqual(features[1:].count_nonzero(), 0)
        self.assertIsNone(object_condition({}, ["011", "111"]))
        for i, rot in enumerate([np.eye(3), np.array([[0,-1,0],[1,0,0],[0,0,1]])]):
            world = 2 * vertices @ rot.T + obj[0, i, :3].numpy()
            anchors = basis_points() + world.mean(0)
            nearest = np.linalg.norm(world[None] - anchors[:, None], axis=-1).argmin(-1)
            np.testing.assert_allclose(features[0, i, 9:12], world.mean(0), atol=1e-6)
            np.testing.assert_allclose(features[0, i, 12:].reshape(-1, 3),
                                       world[nearest] - anchors, atol=1e-6)

    def test_dynamic_encoder_warm_start_mask_and_replay(self):
        v = self.model.vocab
        code = v.offset("object")
        ids = v.token(torch.tensor([[v.geometry, code, code+1, v.target, code],
                                    [v.geometry, v.missing, v.missing, v.target, code]]))
        bps = torch.randn(2, 1024, 3)
        old = self.model.embeddings(ids, bps).detach()
        layers = attach(self.model, 2, 4, ["q_proj"], object_stride=2)
        cond = (torch.randn(2, 4, 3084), torch.tensor([3, 0]))
        first = self.model.embeddings(ids, bps, cond)
        self.assertTrue(torch.equal(first, old))
        first.sum().backward()
        out = parameters_by_name(layers)["object_encoder.out.weight"]
        self.assertGreater(out.grad.abs().sum(), 0)
        with torch.no_grad():
            out.normal_(std=.01)
        updated = self.model.embeddings(ids, bps, cond)
        self.assertEqual((updated != old).any(-1).tolist(),
                         [[False, True, True, False, False], [False]*5])
        cond[0][:, 3] = float("nan")
        torch.testing.assert_close(self.model.embeddings(ids, bps, cond), updated)
        with reference_policy(layers):
            torch.testing.assert_close(self.model.embeddings(ids, bps, cond), old)
        single = tuple(t[:1] for t in cond)
        order = SequenceBuilder.order("101", 2)
        prefix = ids[0, :4]
        codes, sampled = self.model.generate_group(prefix.tolist(), order, bps[:1], 42, .85, 0, 3, single)
        actions = torch.stack([codes[k] for k in dict.fromkeys(order)], -1).flatten(1)
        offsets = torch.tensor([v.offset(k) for k in order])
        full = torch.cat([prefix.expand(3, -1), v.token(actions + offsets)], 1)
        replay = log_distribution(self.model, full, bps[:1].expand(3,-1,-1), offsets, v.codebook_size, .85, single)
        torch.testing.assert_close(sampled, replay.gather(-1, actions[..., None]).squeeze(-1))

    def test_stacked_adapters_and_frozen_reference(self):
        x = torch.randn(3, 8)
        initial = self.model.backbone.q_proj(x)
        first = attach(self.model, 2, 4, ["q_proj"])
        torch.testing.assert_close(initial, self.model.backbone.q_proj(x))
        self.model.backbone.q_proj(x).sum().backward()
        self.assertGreater(first["q_proj"].up.weight.grad.abs().sum(), 0)
        with torch.no_grad():
            first["q_proj"].up.weight.fill_(.1)
        parent = self.model.backbone.q_proj(x)
        self.assertFalse(torch.equal(initial, parent))
        second = attach(self.model, 3, 3, ["q_proj"])
        self.assertFalse(any(p.requires_grad for p in first["q_proj"].parameters()))
        restore(second, {k: torch.ones_like(p) for k, p in parameters_by_name(second).items()})
        with reference_policy(second):
            torch.testing.assert_close(self.model.backbone.q_proj(x), parent)
        self.assertFalse(torch.equal(self.model.backbone.q_proj(x), parent))
        self.assertEqual({id(p) for p in self.model.parameters() if p.requires_grad},
                         {id(p) for p in parameters_by_name(second).values()})

    def test_group_replay_matches_sampled_logp(self):
        layers = attach(self.model, 2, 2, ["q_proj"])
        vocab = self.model.vocab
        prefix = [0, vocab.token(vocab.geometry), vocab.token(vocab.target)]
        bps = torch.randn(1, 1024, 3)
        for mode in ("101", "111", "011"):
            order = SequenceBuilder.order(mode, 3)
            codes, old = self.model.generate_group(prefix, order, bps, 42, .85, 0, 3)
            actions = torch.stack([codes[k] for k in dict.fromkeys(order)], -1).flatten(1)
            offsets = torch.tensor([vocab.offset(k) for k in order])
            ids = torch.cat([torch.tensor(prefix).expand(3, -1), vocab.token(actions + offsets)], 1)
            args = (ids, bps.expand(3, -1, -1), offsets, vocab.codebook_size, .85)
            ref = log_distribution(self.model, *args).detach()
            torch.testing.assert_close(old, ref.gather(-1, actions[..., None]).squeeze(-1), atol=1e-5, rtol=1e-5)
            sample = (args, actions, old, ref, torch.randn_like(old))
            loss, stats = objective(self.model, sample, {"clip": .2, "kl_beta": .05})
            self.assertAlmostEqual(float(stats["mean_ratio"]), 1., places=5)
            self.assertAlmostEqual(float(stats["kl"]), 0.)
            loss.backward()
            self.assertGreater(layers["q_proj"].up.weight.grad.abs().sum(), 0)

    def test_per_hand_phases_and_relative_motion(self):
        active = torch.tensor([[0, 0, 1, 1, 0, 0, 0], [0] * 7], dtype=torch.bool).T
        labels = phases(active, 1)
        self.assertEqual(labels[:, 0].tolist(), [FREE, APPROACH, TOUCH, HOLD, RELEASE, RELEASE, FREE])
        self.assertEqual(labels[:, 1].tolist(), [FREE] * 7)
        distance = (~active).float() * .2
        local = torch.zeros(2, 7, 2, 3)
        local[1, 3:, 0] += .4
        _, reward, _ = hand_rewards(distance.expand(2, -1, -1), distance, local, local[0], 30., .05)
        self.assertGreater(reward[0, 3], reward[1, 3])
        self.assertEqual(phases(active[:1], 2).shape, (1, 2))

    def test_phase_and_fine_same_reward_different_credit(self):
        order = SequenceBuilder.order("101", 4)
        x = torch.zeros(3, 7)
        streams = {"human": x.clone(), "contact": x.clone()}
        streams["human"][0, 0] = 1
        streams["contact"][1, -1] = 1
        args = (streams, x, x, x, order, 2)
        a, seq = credit(*args, "phase", .6)
        b, local = credit(*args, "fine", .6)
        torch.testing.assert_close(a, b)
        self.assertEqual(local.shape, (3, 8))
        self.assertTrue(torch.equal(seq[:, :1].expand_as(seq), seq))
        self.assertGreater(local[0, 0], local[0, 1])
        self.assertGreater(local[1, -1], local[1, 1])
        torch.testing.assert_close(credit(*args, "fine", 0)[1], seq)
        zeros = x[:, :1]
        _, adv = credit({"object": zeros, "contact": zeros}, zeros, zeros, zeros,
                        ["object", "contact"], 2, "fine", .6)
        torch.testing.assert_close(adv, torch.zeros_like(adv))


if __name__ == "__main__":
    unittest.main()
