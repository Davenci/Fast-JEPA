"""Verify single-current-image inference never consumes target labels."""

import unittest

import numpy as np
import torch
from torch import nn

from forklift_training.prediction import current_image_inputs, predict_forklift


class IdentityNormalizer:
    def unnormalize(self, value):
        return value


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.information = None

    def get_action(self, information, horizon):
        assert horizon == 1
        self.information = information
        batch = information["pixels"].shape[0]
        return (
            torch.arange(112, dtype=torch.float32)
            .reshape(1, 1, 112)
            .repeat(batch, 1, 1)
        )


def sample_batch():
    return {
        "pixels": torch.full((2, 6, 3, 112, 112), 63, dtype=torch.uint8),
        "previous_action": torch.full((2, 6, 112), -0.5),
        "action": torch.full((2, 6, 112), 500.0),
    }


class ForkliftPredictionTests(unittest.TestCase):
    def test_model_conditions_use_previous_plan_and_current_image_only(self):
        model = RecordingModel()
        batch = sample_batch()
        result = predict_forklift(model, batch, IdentityNormalizer())
        self.assertEqual(result["targets"].shape, (2, 16, 7))
        self.assertEqual(result["robot_pose_in_current"].shape, (2, 16, 4))
        self.assertEqual(result["fork_joint_trajectory"].shape, (2, 16, 3))
        torch.testing.assert_close(
            model.information["action"], batch["previous_action"][:, :2]
        )
        torch.testing.assert_close(
            model.information["goal"], model.information["pixels"][:, :1]
        )
        np.testing.assert_array_equal(
            result["targets"],
            np.arange(112, dtype=np.float32).reshape(1, 16, 7).repeat(2, axis=0),
        )
        batch["action"].fill_(-900.0)
        unchanged = predict_forklift(model, batch, IdentityNormalizer())
        np.testing.assert_array_equal(unchanged["targets"], result["targets"])

    def test_rejects_multiframe_visual_inputs(self):
        batch = sample_batch()
        batch["pixels"][:, -1].fill_(255)
        with self.assertRaisesRegex(ValueError, "same current observation"):
            current_image_inputs(batch, torch.device("cpu"))

    def test_rejects_future_action_conditions(self):
        batch = sample_batch()
        batch["previous_action"][:, -1].fill_(5.0)
        with self.assertRaisesRegex(ValueError, "same causal plan"):
            current_image_inputs(batch, torch.device("cpu"))


if __name__ == "__main__":
    # Run the inference contract independently of GPU training.
    unittest.main()
