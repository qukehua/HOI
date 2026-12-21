"""CPU regressions for hand locking and contact-weighted VQ supervision."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from ..geometry import rotation6d_to_matrix
from .body import beta_count, split_human
from .hand_lock import lock_hands
from .sample import complete
from .vae.codecs import CodecConfig, MotionVQVAE


class ArmGeometry:
    dataset = "omomo"

    def __call__(self, human, gender):
        _, pose, trans = split_human(human, self.dataset)
        joints = human.new_zeros((*human.shape[:2], 73, 3))
        r = rotation6d_to_matrix(pose)
        for side, hand in enumerate((25, 40)):
            shoulder, elbow = 16 + side, 18 + side
            joints[..., shoulder, :] = trans + human.new_tensor([side * 2., 0., 0.])
            upper = r[..., shoulder, :, :]
            lower = upper @ r[..., elbow, :, :]
            joints[..., elbow, :] = joints[..., shoulder, :] + .3 * upper[..., 0]
            joints[..., hand, :] = joints[..., elbow, :] + .25 * lower[..., 1]
        return None, joints


class HandLockTest(unittest.TestCase):
    def setUp(self):
        self.geometry = ArmGeometry()
        self.gender = torch.tensor([0])
        self.mesh = np.zeros((1, 3))
        self.human = torch.cat((torch.zeros(4, beta_count("omomo")),
                                torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(4, 52),
                                torch.zeros(4, 3)), -1).double()
        self.obj = torch.tensor([.26, .25, 0., 1., 0., 0., 0., 1., 0.], dtype=torch.float64).repeat(4, 1)

    def test_lock_preserves_local_point_and_clamps_unreachable_target(self):
        self.obj[1, 0] = .28
        self.obj[2] = torch.tensor([.22, .20, .12, 0., -1., 0., 1., 0., 0.])
        self.obj[3, 0] = 1.2
        before = self.obj.clone()
        result, info = lock_hands(self.human, self.obj, self.mesh, self.gender, self.geometry)
        self.assertEqual(info["first_frame"], [1, -1])
        self.assertEqual(info["locked_hand_frames"], 2)
        self.assertEqual(info["unreachable_hand_frames"], 1)
        self.assertTrue(torch.equal(self.obj, before))
        self.assertTrue(torch.equal(result[:2], self.human[:2]))
        hands = self.geometry(result[None], self.gender)[1][0, :, [25, 40]]
        local = (hands - self.obj[:, None, :3]) @ rotation6d_to_matrix(self.obj[:, 3:])
        torch.testing.assert_close(local[1, 0], local[2, 0])
        self.assertAlmostEqual(float(hands[3, 0].norm()), .55)
        torch.testing.assert_close(hands[:, 1], hands[:1, 1].expand(4, -1))

    def test_no_trigger_at_four_centimetres(self):
        result, info = lock_hands(self.human, self.obj, self.mesh, self.gender, self.geometry)
        self.assertTrue(torch.equal(result, self.human))
        self.assertEqual(info["first_frame"], [-1, -1])

    def test_101_decoding_always_follows_grasp(self):
        self.obj[0, 0] = .28
        self.obj[1:, 0] = .20
        batch = dict(valid_frames=torch.ones(1, 4, dtype=torch.bool),
                     object=self.obj[None], gender=self.gender, object_mesh_path=["synthetic"],
                     object_mesh_scale=[1.], object_bps=torch.zeros(1, 1024, 3))
        model, codecs, builder = Mock(spec=["generate_codes"]), Mock(), Mock()
        model.generate_codes.return_value = {"human": [0, 1], "contact": [2, 3]}
        codecs.config.dataset = "omomo"
        codecs.models = {"human": Mock(), "contact": Mock()}
        codecs.models["human"].decode.return_value = self.human
        codecs.models["contact"].decode.return_value = torch.zeros(4, 1)
        prompt = ([], [], {"object": [1, 1]}, batch, None, 4)
        with patch("tokenar_hoi.token_ar.sample.generation_prompt", return_value=prompt), \
             patch("tokenar_hoi.token_ar.stage1.object_condition.load_mesh_asset", return_value=(self.mesh, None)), \
             patch("tokenar_hoi.token_ar.hand_lock.load_mesh_asset", return_value=(self.mesh, None)):
            with self.assertRaisesRegex(ValueError, "body geometry"):
                complete(model, codecs, builder, batch, "101")
            result, _ = complete(model, codecs, builder, batch, "101", geometry=self.geometry)
        hand = self.geometry(result["human"][None], self.gender)[1][0, :, 25]
        relative = hand - self.obj[:, :3]
        torch.testing.assert_close(relative, relative[:1].expand_as(relative))
        torch.testing.assert_close(result["object"], self.obj)

    def test_contact_weighted_loss_and_gradients(self):
        cfg = CodecConfig(canonical_scene=True, network="residual", quantizer="ema", width=8,
                          latent_dim=4, codebook_size=8, depth=1, velocity_weight=0.,
                          hand_object_weight=1., hand_contact_boost=1.)
        model = MotionVQVAE(6, cfg, role="human")
        pred = torch.tensor([[[[.1, 0., 0.], [0., .4, 0.]]]], requires_grad=True)
        obj = torch.tensor([[[.4, .5, .3, 0., -1., 0., 1., 0., 0.]]])
        loss = model._hand_object_loss(pred, torch.zeros_like(pred), obj, torch.tensor([[[True, False]]]))
        self.assertAlmostEqual(loss.item(), .2, places=6)
        loss.sum().backward()
        torch.testing.assert_close(pred.grad.norm(dim=-1), torch.tensor([[[2/3, 1/3]]]))
        _, speed = model._human_motion_loss(torch.randn(2, 5, 330), torch.randn(2, 5, 330))
        self.assertFalse(speed.any())
        with self.assertRaisesRegex(ValueError, "Hand loss"):
            model.loss(torch.ones(1, 4, 6), torch.ones(1, 4, dtype=torch.bool),
                       geometry=self.geometry, gender=self.gender)


if __name__ == "__main__":
    unittest.main()
