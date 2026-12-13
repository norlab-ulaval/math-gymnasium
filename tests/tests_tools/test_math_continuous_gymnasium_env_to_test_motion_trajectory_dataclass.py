# coding=utf-8
"""
Tests for ``math_gymnasium.tools.utils.math_continuous_gymnasium_env_to_test_motion_trajectory_dataclass``.

``pose`` and ``pose_gt`` keep their meaning (noisy and clean path). ``target_world_pose`` must
hold the array selected by the required ``target_world_pose`` keyword.
"""
import numpy as np
import pytest

from math_gymnasium.tools.utils import (
    math_continuous_gymnasium_env_to_test_motion_trajectory_dataclass,
)
from trajectory_container_tools.dataclasses.math_gymnasium_trajectory_dataclass import (
    MathEnvTrajectoryDataclass,
)

N = 12


class _ClosableMathTrajectory(MathEnvTrajectoryDataclass):
    """`MathEnvTrajectoryDataclass` that tolerates the `close()` call made by the converter."""

    def close(self):
        pass


def _make_math_trajectory(poses, poses_with_noise, obs, obs_with_noise):
    trj = _ClosableMathTrajectory.__new__(_ClosableMathTrajectory)
    trj.feature_name = "math"
    trj.obs_are_velocity = True
    trj.state_axes = type(
        "StateAxes",
        (),
        {
            "poses": poses,
            "poses_with_noise": poses_with_noise,
            "obs_with_noise": obs_with_noise,
        },
    )()
    trj.time_axis = type(
        "TimeAxis",
        (),
        {"wall": np.arange(N, dtype=float) * 0.1, "obs_with_noise": np.zeros((N, 1))},
    )()
    return trj


@pytest.fixture()
def math_trajectory():
    rng = np.random.default_rng(0)
    poses = rng.normal(size=(N, 2))
    poses_with_noise = poses + 0.1 * rng.normal(size=(N, 2))
    obs = rng.normal(size=(N, 2))
    obs_with_noise = obs + 0.1 * rng.normal(size=(N, 2))
    trj = _make_math_trajectory(poses, poses_with_noise, obs, obs_with_noise)
    return trj, poses, poses_with_noise


class TestMathTestMotionTrajectoryConverter:

    def test_pose_and_pose_gt_keep_noisy_and_clean_semantics(self, math_trajectory):
        trj, poses, poses_with_noise = math_trajectory

        converted = math_continuous_gymnasium_env_to_test_motion_trajectory_dataclass(
            trj, target_world_pose="pose"
        )

        np.testing.assert_array_equal(converted.pose, poses_with_noise)
        np.testing.assert_array_equal(converted.pose_gt, poses)

    @pytest.mark.parametrize(
        "target_world_pose, expected_key",
        [("pose", "poses_with_noise"), ("pose_gt", "poses")],
    )
    def test_target_world_pose_holds_the_selected_array(
        self, math_trajectory, target_world_pose, expected_key
    ):
        trj, poses, poses_with_noise = math_trajectory
        expected = {"poses": poses, "poses_with_noise": poses_with_noise}[expected_key]

        converted = math_continuous_gymnasium_env_to_test_motion_trajectory_dataclass(
            trj, target_world_pose=target_world_pose
        )

        np.testing.assert_array_equal(converted.target_world_pose, expected)

    def test_invalid_target_world_pose_raises(self, math_trajectory):
        trj, _, _ = math_trajectory

        with pytest.raises(ValueError, match="target_world_pose"):
            math_continuous_gymnasium_env_to_test_motion_trajectory_dataclass(
                trj, target_world_pose="pose_integrated"
            )
