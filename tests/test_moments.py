"""Per-channel moment masking."""

import numpy as np
import pytest

from pyuvkinematics.results import channel_bright_mask, moments


def test_channel_bright_mask_per_plane_threshold():
    cube = np.zeros((3, 2, 2))
    cube[0, 0, 0] = 4.0
    cube[1, 0, 0] = 2.0
    cube[2, 1, 1] = 10.0
    rms = np.array([1.0, 1.0, 1.0])
    mask = channel_bright_mask(cube, rms, snr=3.0)
    assert mask.shape == cube.shape
    assert mask[0, 0, 0] and not mask[1, 0, 0]
    assert mask[2, 1, 1]
    assert mask.sum() == 2


def test_moments_mom1_uses_channel_mask_only():
    # bright line at ±50 km/s; high rms on the blue channel drops it from mom1
    cube = np.zeros((2, 3, 3))
    cube[0, 1, 1] = 10.0   # v = -50
    cube[1, 1, 1] = 10.0   # v = +50
    v = np.array([-50.0, 50.0])
    dv = 100.0
    chan = channel_bright_mask(cube, np.array([20.0, 1.0]), snr=3.0)
    assert not chan[0].any() and chan[1, 1, 1]

    m0, m1 = moments(cube, v, dv, channel_mask=chan)
    assert m0[1, 1] == pytest.approx(20.0 * dv)  # mom0 still full cube
    assert m1[1, 1] == pytest.approx(50.0)


def test_default_moment_mask_snr_is_three():
    from pyuvkinematics.config import DEFAULTS

    assert DEFAULTS["moment_mask_snr"] == 3.0
