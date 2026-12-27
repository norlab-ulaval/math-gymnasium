# coding=utf-8
import matplotlib

matplotlib.use("Agg")

import numpy as np
import omegaconf
import pytest
from matplotlib import pyplot as plt

from math_gymnasium.tools import plot_3d_utils


@plot_3d_utils._cfg_readonly_scope
def _fake_plot(cfg: omegaconf.DictConfig, fail: bool = False):
    readonly_inside = omegaconf.OmegaConf.is_readonly(cfg)
    if fail:
        raise ValueError("boom")
    return readonly_inside


@pytest.mark.parametrize("caller_flag", [None, False, True])
def test_cfg_readonly_scope_restores_caller_flag(caller_flag):
    cfg = omegaconf.OmegaConf.create({"a": {"b": 1}})
    omegaconf.OmegaConf.set_readonly(cfg, caller_flag)

    assert _fake_plot(cfg) is True
    assert cfg._get_node_flag("readonly") is caller_flag


def test_cfg_readonly_scope_restores_on_exception_and_allows_later_writes():
    cfg = omegaconf.OmegaConf.create({"a": {"b": 1}})
    with pytest.raises(ValueError, match="boom"):
        _fake_plot(cfg, fail=True)
    assert not omegaconf.OmegaConf.is_readonly(cfg)

    _fake_plot(cfg)
    with omegaconf.open_dict(cfg.a):  # e.g., a later model/trainer rebuild writing to cfg
        cfg.a.c = 2
    assert cfg.a.c == 2


@pytest.mark.parametrize(
    "plot_fct",
    [
        plot_3d_utils.three_dimension_environment_space_plot,
        plot_3d_utils.three_dimension_prediction_plot,
    ],
)
def test_public_3d_plot_functions_are_readonly_scoped(plot_fct):
    # Both helpers must only flag cfg read-only for their own duration (no leaked global flag).
    assert hasattr(plot_fct, "__wrapped__")


def _environment_space_plot(scale: float, axes_limits=None):
    cfg = omegaconf.OmegaConf.create(
        {"experiment": "test", "ms_model": {"history_len": 2, "horizon_len": 2}}
    )
    time_space = np.linspace(0.0, 1.0, 50)
    state_space = scale * np.stack(
        [np.sin(6 * time_space), np.cos(6 * time_space), time_space], axis=-1
    )
    return plot_3d_utils.three_dimension_environment_space_plot(
        cfg,
        time_space=time_space,
        state_space_3d=state_space,
        state_space_3d_with_noise=state_space + 0.01,
        title="test",
        state_space_label="test",
        figsize=(6, 4),
        axes_limits=axes_limits,
    )


def test_environment_space_plot_axes_limits_are_shared_between_trajectories():
    axes_limits = [[-5.0, 5.0], [-6.0, 6.0], [-1.0, 7.0]]
    try:
        for scale in (1.0, 3.0):
            _, ax_3d, ax_z, ax_x, ax_y = _environment_space_plot(scale, axes_limits)
            assert ax_3d.get_xlim() == pytest.approx(axes_limits[0])
            assert ax_3d.get_ylim() == pytest.approx(axes_limits[1])
            assert ax_3d.get_zlim() == pytest.approx(axes_limits[2])
            assert ax_x.get_ylim() == pytest.approx(axes_limits[0])
            assert ax_y.get_ylim() == pytest.approx(axes_limits[1])
            assert ax_z.get_ylim() == pytest.approx(axes_limits[2])
    finally:
        plt.close("all")


def test_environment_space_plot_default_axes_limits_follow_the_data():
    try:
        small = _environment_space_plot(1.0)[1].get_xlim()
        large = _environment_space_plot(3.0)[1].get_xlim()
        assert large[1] - large[0] > 2.0 * (small[1] - small[0])
    finally:
        plt.close("all")


@pytest.mark.parametrize(
    "axes_limits", [[[-1.0, 1.0], [-1.0, 1.0]], [[1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0]]]
)
def test_environment_space_plot_rejects_malformed_axes_limits(axes_limits):
    try:
        with pytest.raises(AssertionError, match="axes_limits"):
            _environment_space_plot(1.0, axes_limits)
    finally:
        plt.close("all")
