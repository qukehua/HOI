import unittest

import numpy as np
import torch
from scipy.spatial import cKDTree

from tokenar_hoi.geometry import rotation6d_to_matrix
from tokenar_hoi.token_ar.body import split_human
from tokenar_hoi.token_ar.canonical import to_canonical
from .data import (HANDS, basis, global_pose, local_pose, object_features, padding_mask)
from .evaluate import decode, lock_hands
from .model import condition_mask, diffusion


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_rotations_and_native_pelvis(self):
        # Synthetic poses, including a nonzero first-frame yaw and shaped pelvis.
        class Layer:
            def root_rest(self, beta):
                return beta[:, :3] * .1

        class Geometry:
            layers = {"male": Layer()}

        source = torch.randn(5, 331, generator=torch.Generator().manual_seed(5))
        obj = torch.randn(5, 9)
        h, o, anchor = to_canonical(source, obj, "omomo")
        beta, pose, trans = split_human(h, "omomo")
        rotations = rotation6d_to_matrix(pose[:, :22])
        encoded = global_pose(rotations)
        local = rotation6d_to_matrix(local_pose(encoded).reshape(-1, 22, 6))
        torch.testing.assert_close(local, rotations, atol=2e-6, rtol=1e-5)
        stats = dict(lo=torch.full((72,), -1.), span=torch.full((72,), 2.),
                     betas={"male": beta[0]})
        body = torch.zeros(5, 204)
        body[:, :3] = trans + Geometry.layers["male"].root_rest(beta[0:1])
        body[:, 72:] = encoded
        restored = decode(body, o, anchor, 1, Geometry(), stats)
        torch.testing.assert_close(restored[:, -3:], source[:, -3:])
        pred = rotation6d_to_matrix(split_human(restored, "omomo")[1][:, :22])
        gt = rotation6d_to_matrix(split_human(source, "omomo")[1][:, :22])
        torch.testing.assert_close(pred, gt, atol=2e-6, rtol=1e-5)

    def test_moving_bps_and_grasp(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], np.float32)
        obj = torch.tensor([[0., 0, 0, 1, 0, 0, 0, 1, 0], [1., 2, 3, 0, -1, 0, 1, 0, 0]])
        tree = cKDTree(vertices)
        features = object_features(obj, (vertices, tree)).numpy()
        for frame, rot in enumerate(rotation6d_to_matrix(obj[:, 3:]).numpy()):
            world = vertices @ rot.T + obj[frame, :3].numpy()
            center = world.mean(0)
            points = center + basis()
            idx = np.linalg.norm(points[:, None] - world, axis=-1).argmin(-1)
            np.testing.assert_allclose(features[frame, :3], center, atol=1e-6)
            np.testing.assert_allclose(features[frame, 3:].reshape(-1, 3), world[idx] - points, atol=1e-6)
        hands = torch.tensor([[[1.01, 0, 0], [5., 5, 5]], [[0., 0, 0], [4., 4, 4]]])
        locked = lock_hands(hands, obj, tree)
        torch.testing.assert_close(locked[1, 0], torch.tensor([1., 3.01, 3.]))
        torch.testing.assert_close(locked[:, 1], hands[:, 1])

    def test_model_training_and_padding(self):
        model = diffusion(1, 3).eval()
        cond = torch.randn(1, 120, 3075)
        x = torch.randn(1, 120, 6)
        mask = padding_mask(torch.tensor([7]))
        self.assertEqual(int(mask.sum()), 8)
        model(x, cond, padding_mask=mask).backward()
        self.assertGreater(model.bps_encoder[0].weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            cond = torch.randn(1, 120, 259)
            t = torch.tensor([1])
            before = model.denoise_fn(x, t, cond, mask)
            cond[:, 7:] += 100
            after = model.denoise_fn(x, t, cond, mask)
            torch.testing.assert_close(before[:, :7], after[:, :7])
        observed = condition_mask(torch.zeros(1, 120, 204)) == 0
        self.assertTrue(observed[..., HANDS].all())
        self.assertEqual(int(observed.sum()), 120 * 6)


if __name__ == "__main__":
    unittest.main()
