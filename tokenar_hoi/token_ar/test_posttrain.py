"""Small CPU regressions, independent of datasets and Qwen weights."""
from datetime import timedelta
import json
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
from . import ARCHITECTURE, OBJECT_INPUT
from .checkpoint import read_metadata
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

    def test_aligned_rejects_legacy_and_d4_checkpoints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "COMPLETE").touch()
            for cfg in ({}, {"dynamic_object": True}, {"object_input": "d4_frame_tokens_v1"}, {"object_input": OBJECT_INPUT}):
                data = {"architecture": ARCHITECTURE, "config": cfg}
                (root / "metadata.json").write_text(json.dumps(data), encoding="utf-8")
                if cfg.get("object_input") == OBJECT_INPUT:
                    self.assertEqual(read_metadata(root), data)
                else:
                    with self.assertRaisesRegex(ValueError, "Contact-first"):
                        read_metadata(root)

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

    def test_frame_tokens_are_inputs_only_and_fit_context(self):
        v = self.model.vocab
        builder = SequenceBuilder(SimpleNamespace(encode=lambda *a, **k: [0]*128), v,
                                  max_sequence_tokens=512, stride=2)
        codes = {k: [0]*60 for k in ("human", "object", "contact")}
        for mode in ("101", "111", "011"):
            args = (codes, mode, "move", 120, 30, "male", "omomo")
            example, order = builder.example(*args)
            prompt, _ = builder.example(*args, training=False)
            prefix = prompt["input_ids"]
            self.assertEqual(example["input_ids"][:len(prefix)], prefix)
            self.assertEqual(example["labels"][:len(prefix)], [-100]*len(prefix))
            self.assertEqual(prefix.count(v.token(v.object_frame)), 120 if mode == "101" else 0)
            self.assertEqual(len(example["input_ids"]), len(prefix) + len(order) + 1)
            self.assertLessEqual(len(example["input_ids"]), 512)

    def test_contact_first_only_in_101(self):
        self.assertEqual(SequenceBuilder.order("101", 3), ["contact", "human"] * 3)
        self.assertEqual(SequenceBuilder.order("111", 2), ["human", "object", "contact"] * 2)
        self.assertEqual(SequenceBuilder.order("011", 2), ["object", "contact"] * 2)

    def test_local_attention_and_same_bin_contact_at_fixed_global_state(self):
        # Hold Qwen fixed so a global attention path cannot hide an indexing bug.
        v = self.model.vocab
        c, h = v.offset("contact"), v.offset("human")
        ids = v.token(torch.tensor([[v.target, c, h, c+1, h+1, v.end]]))
        state = torch.randn(1, 6, 8)
        lengths = torch.tensor([3])
        features = torch.randn(1, 4, 3084)
        def predict(x, tokens):
            _, memory = self.model.object_encoder(x, lengths)
            return self.model._aligned_logits(state, tokens, memory, lengths)

        baseline = predict(features, ids)
        for frame in range(3):
            altered = features.clone()
            altered[0, frame, 12:] += torch.randn(3072)
            changes = (predict(altered, ids) != baseline).any(-1)[0]
            self.assertEqual(changes.tolist(), [frame < 2]*2 + [frame == 2]*2 + [False]*2)
        # A different C1 can change H1 only, never its own prediction or earlier steps.
        altered = ids.clone()
        altered[0, 3] += 1
        changes = (predict(features, altered) != baseline)[0]
        self.assertEqual(changes.any(-1).tolist(), [False, False, False, True, False, False])
        self.assertTrue(changes[3, h:h+v.codebook_size].any())
        self.assertFalse(changes[3, c:].any())
        altered[0, 3] = v.token(h)
        with self.assertRaisesRegex(ValueError, "contact then human"):
            predict(features, altered)

        x = features[:, :3].clone().requires_grad_()
        last = predict(x, ids)
        torch.testing.assert_close(last, baseline)
        last[0, 3, h].backward()
        self.assertEqual(x.grad[:, :2].count_nonzero(), 0)
        self.assertGreater(x.grad[:, 2, 12:].abs().sum(), 0)

    def test_contact_causality_and_padded_generation(self):
        v = self.model.vocab
        builder = SequenceBuilder(SimpleNamespace(encode=lambda *a, **k: [0]), v, stride=2)
        prefix = builder.prefix({"object": [0]}, "101", "", 1, 30, "male", "omomo")
        c = v.token(v.offset("contact"))
        ids = torch.tensor([prefix + [c], prefix + [c+1]])
        bps = torch.randn(1, 1024, 3)
        frames = torch.randn(1, 1, 3084)
        padded = torch.cat([frames, torch.full((1, 5, 3084), float("nan"))], 1)
        cond = (padded, torch.tensor([1]))
        scores = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                            object_bps=bps.expand(2, -1, -1), condition=cond)["logits"]
        torch.testing.assert_close(scores[0, :-1], scores[1, :-1])
        h = v.offset("human")
        self.assertFalse(torch.equal(scores[0, -1, h:h+7], scores[1, -1, h:h+7]))
        order = builder.order("101", 1)
        first = self.model.generate_codes(prefix, order, bps, temperature=0, condition=cond)
        second = self.model.generate_codes(prefix, order, bps, temperature=0, condition=(frames, cond[1]))
        self.assertEqual(first, second)
        with self.assertRaisesRegex(ValueError, "contact-human pair"):
            self.model.generate_codes(prefix, order[::-1], bps, condition=cond)

    def test_direct_frame_embeddings_gradients_mask_and_replay(self):
        v = self.model.vocab
        builder = SequenceBuilder(SimpleNamespace(encode=lambda *a, **k: [0]), v, stride=2)
        codes = {k: [0, 1] for k in ("human", "object", "contact")}
        examples = [builder.example(codes, m, "", 3, 30, "male", "omomo")[0]
                    for m in ("101", "011", "111")]
        batch = builder.collate(examples)
        ids = batch["input_ids"]
        code, frame = v.token(v.offset("object")), v.token(v.object_frame)
        j = ids[0].tolist().index(code)
        self.assertEqual(ids[0, j:j+5].tolist(), [code, frame, frame, code+1, frame])
        bps = torch.randn(3, 1024, 3)
        cond = (torch.randn(3, 4, 3084), torch.tensor([3, 0, 0]))
        with self.assertRaisesRegex(ValueError, "Missing continuous"):
            self.model.embeddings(ids, bps)
        with self.assertRaisesRegex(ValueError, "prefix slot"):
            self.model.embeddings(ids, bps, (cond[0], torch.tensor([2, 0, 0])))
        first = self.model.embeddings(ids, bps, cond).detach()
        encoder = self.model.object_encoder
        torch.testing.assert_close(first[ids == frame], encoder(*cond)[0])
        discrete = self.model.motion_embeddings.weight[v.offset("object")]
        torch.testing.assert_close(first[ids == code], discrete.expand_as(first[ids == code]))
        cond[0][:, 3] = float("nan")
        torch.testing.assert_close(self.model.embeddings(ids, bps, cond), first)
        changed = self.model.embeddings(ids, bps, (cond[0]*2, cond[1]))
        self.assertTrue(torch.equal((first != changed).any(-1), ids == frame))
        self.model(**batch, object_bps=bps, condition=cond)["loss"].backward()
        for layer in (encoder.surface[0], encoder.pose[0], encoder.out, self.model.backbone.q_proj,
                      encoder.aligned.contact, encoder.aligned.query, encoder.aligned.kv[-1],
                      encoder.aligned.scores[-1]):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
        sft = attach(self.model, 2, 4, ["q_proj"], train_encoder=True)
        self.assertIs(sft["object_encoder"], encoder)
        self.assertIn("object_encoder.out.weight", parameters_by_name(sft))
        self.assertIn("object_encoder.aligned.contact.weight", parameters_by_name(sft))
        rl = attach(self.model, 2, 4, ["q_proj"])
        self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
        with reference_policy(rl):
            torch.testing.assert_close(self.model.embeddings(ids, bps, cond), first)
        single = tuple(t[:1] for t in cond)
        order = SequenceBuilder.order("101", 2)
        prefix = ids[0, :ids[0].tolist().index(v.token(v.target))+1]
        codes, sampled = self.model.generate_group(prefix.tolist(), order, bps[:1], 42, .85, 0, 3, single)
        actions = torch.stack([codes[k] for k in dict.fromkeys(order)], -1).flatten(1)
        offsets = torch.tensor([v.offset(k) for k in order])
        full = torch.cat([prefix.expand(3, -1), v.token(actions + offsets)], 1)
        replay = log_distribution(self.model, full, bps[:1].expand(3,-1,-1), offsets, v.codebook_size, .85, single)
        torch.testing.assert_close(sampled, replay.gather(-1, actions[..., None]).squeeze(-1))
        replay[..., 0].sum().backward()
        self.assertGreater(rl["q_proj"].up.weight.grad.abs().sum(), 0)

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
        for mode in ("111", "011"):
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
        self.assertGreater(local[0, 1], local[0, 0])
        self.assertGreater(local[1, -2], local[1, -1])
        torch.testing.assert_close(credit(*args, "fine", 0)[1], seq)
        zeros = x[:, :1]
        _, adv = credit({"object": zeros, "contact": zeros}, zeros, zeros, zeros,
                        ["object", "contact"], 2, "fine", .6)
        torch.testing.assert_close(adv, torch.zeros_like(adv))


if __name__ == "__main__":
    unittest.main()
