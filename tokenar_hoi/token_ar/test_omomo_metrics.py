"""Run with python -m unittest tokenar_hoi.token_ar.test_omomo_metrics."""
import unittest

import numpy as np
import torch

from tokenar_hoi.token_ar.body import canonical_joint_indices
from tokenar_hoi.token_ar.evaluation_protocol import OMOMO_METRICS, aggregate_reports
from tokenar_hoi.token_ar.metrics import OMOMO_JOINTS, omomo_metrics, reconstruction
from tokenar_hoi.token_ar.tasks import object_to_human_row


class JointGeometry:
    dataset = "omomo"

    def __call__(self, joints, gender):
        return joints[:, :, :1], joints


class OmomoMetricsTest(unittest.TestCase):
    def setUp(self):
        self.pose = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0.], (4, 1))
        self.joints = np.ones((4, 73, 3))
        self.mesh = np.zeros((1, 3))

    def test_translation_and_joint_selection(self):
        for dataset in ("omomo", "grab"):
            mapping = canonical_joint_indices(dataset)
            self.assertEqual([mapping[i] for i in OMOMO_JOINTS[-2:]], [28, 43])
        pred = self.joints.copy()
        pred[:, :, 0] += np.arange(4)[:, None] / 10
        pred[:, [22, 23, 28, 43, 72]] += 10
        scores = omomo_metrics(pred, self.joints, self.pose, self.mesh)
        self.assertAlmostEqual(scores["HandJPE"], 15.)
        self.assertAlmostEqual(scores["MPJPE"], 0.)
        self.assertEqual((scores["C_prec"], scores["C_rec"], scores["C_acc"]), (0., 0., 1.))
        pred = self.joints.copy()
        pred[:, 40, 0] += .24
        scores = omomo_metrics(pred, self.joints, self.pose, self.mesh)
        self.assertAlmostEqual(scores["HandJPE"], 12.)
        self.assertAlmostEqual(scores["MPJPE"], 1.)

    def test_one_contact_per_frame_and_strict_threshold(self):
        # TP (opposite hands), FP (both hands), FN (exactly 5 cm), TN.
        gt, pred = self.joints.copy(), self.joints.copy()
        gt[[0, 2], 25] = 0
        pred[0, 40] = 0
        pred[1, [25, 40]] = 0
        pred[2, 25] = [.05, 0, 0]
        pred[:, 20:22] = 0
        scores = omomo_metrics(pred, gt, self.pose, self.mesh)
        for key in ("C_prec", "C_rec", "C_acc", "c_percent", "c_percent_real"):
            self.assertEqual(scores[key], .5)

    def test_rotated_and_translated_object(self):
        self.pose[:] = [2, 3, 4, 0, -1, 0, 1, 0, 0]
        self.joints[:, 25] = [2, 4, 4]
        scores = omomo_metrics(self.joints, self.joints, self.pose, np.array([[1., 0., 0.]]))
        self.assertEqual(scores["C_prec"], 1.)

    def test_mask_and_window_mean(self):
        poses = torch.from_numpy(self.pose)[None]
        joints = torch.from_numpy(self.joints)[None]
        joints[:, 0, 25] = 0
        target = dict(object=poses, human=joints, gender=torch.tensor([0]),
                      valid_frames=torch.tensor([[True, True, True, False]]))
        states = dict(object=poses, human=joints.clone())
        states["human"][:, 1:, :, 0] += .3
        rows = [reconstruction(states, target, JointGeometry(), "101", self.mesh, frame_indices=indices)
                for indices in ([0], [1, 2])]
        self.assertEqual(reconstruction(states, target, JointGeometry(), "101", self.mesh)["frames"], 3)
        self.assertEqual(set(rows[0]["metrics"]), set(OMOMO_METRICS))
        _, primary, micro = aggregate_reports(rows)
        self.assertEqual(micro, {})
        row = object_to_human_row(dict(primary=primary, windows=2, frames=3))
        self.assertAlmostEqual(row["HandJPE"], 15.)
        self.assertEqual(row["C_rec"], .5)
        self.assertEqual(row["joint_error_unit"], "cm")


if __name__ == "__main__":
    unittest.main()
