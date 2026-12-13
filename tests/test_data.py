"""Spectral axis, channel selection, transformer and mock consistency."""

import numpy as np
import pytest

import autogalaxy as ag

from pyuvkinematics import mock, uvdata
from pyuvkinematics.grids import resolve_cube_geometry
from pyuvkinematics.models import AnalyticSB, DiscParameters, PARAMETER_NAMES, make_renderer
from pyuvkinematics.spectral import C_KM_S, spectral_axis
from pyuvkinematics.transform import CubeTransformer


def test_spectral_axis_radio_velocities_and_order():
    f0 = 230e9
    freqs = mock.channel_frequencies(f0, 8, 25.0)
    sp = spectral_axis(freqs, reference_frequency_ghz=230.0)
    assert sp.n_chan == 8 and abs(sp.dv_kms - 25.0) < 1e-9
    assert np.allclose(sp.velocities_kms, C_KM_S * (1 - freqs / f0))
    # descending frequency -> ascending velocity, so model and data orders match
    assert np.all(np.diff(sp.model_velocities_kms) > 0)
    cube = np.arange(8)[:, None, None] * np.ones((8, 2, 2))
    assert np.allclose(sp.to_data_order(cube)[:, 0, 0], np.argsort(np.argsort(sp.velocities_kms)))


def test_spectral_reference_from_rest_frequency_and_redshift():
    freqs = mock.channel_frequencies(345.796e9 / 3.0, 6, 40.0)
    sp = spectral_axis(freqs, rest_frequency_ghz=345.796, redshift=2.0)
    assert abs(sp.reference_frequency_hz - 345.796e9 / 3.0) < 1.0
    assert abs(np.mean(sp.velocities_kms)) < 1e-6


def test_spectral_axis_refuses_nonuniform_channels():
    freqs = np.array([230.0e9, 230.02e9, 230.05e9])
    with pytest.raises(ValueError):
        spectral_axis(freqs)


def test_select_channels_and_velocity_window():
    uvd, _ = mock.simulate_disc(n_vis=50, n_chan=12, dv_kms=30.0)
    sub = uvdata.select_channels(uvd, [2, 7])
    assert sub.n_chan == 5 and np.allclose(sub.frequencies, uvd.frequencies[2:7])
    assert sub.meta["channel_selection"] == [2, 7]
    win = uvdata.channel_window_kms(uvd, 230e9, -50.0, 50.0)
    sp = spectral_axis(win.frequencies, reference_frequency_ghz=230.0)
    assert sp.v_min >= -50.0 - 15.0 and sp.v_max <= 50.0 + 15.0
    assert 3 <= win.n_chan <= 4


def test_matrix_dft_matches_autoarray_and_truth_chi2():
    uvd, truth = mock.simulate_disc(n_vis=200, n_chan=6, seed=3)
    sp = spectral_axis(uvd.frequencies, reference_frequency_ghz=230.0)
    geo = resolve_cube_geometry(3.0, uvd.max_baseline_wavelengths,
                                uvd.baseline_percentile_wavelengths(95))
    p = DiscParameters.from_dict({k: v for k, v in truth.items() if k in PARAMETER_NAMES})
    cube = make_renderer("thindisk", geo, sp, AnalyticSB(), {}).cube(p)
    tr = CubeTransformer(uvd, geo, "dft")
    vis = tr.model_visibilities(cube)
    ref = []
    for c in range(uvd.n_chan):
        t = ag.TransformerDFT(uv_wavelengths=uvd.uv_wavelengths(c), real_space_mask=geo.mask())
        ref.append(np.asarray(t.visibilities_from(
            image=ag.Array2D(values=cube[c], mask=geo.mask()))).reshape(-1))
    ref = np.concatenate(ref)
    assert np.max(np.abs(vis - ref)) < 1e-10 * np.max(np.abs(ref))
    # the mock was made with the same operator and Gaussian noise
    assert abs(tr.chi_squared(vis) / tr.n_data - 1.0) < 0.1
    # zero-spacing flux of a channel equals the channel's image sum
    assert abs(vis[tr.slices[0]].real.max() - cube[0].sum()) < 0.05 * cube[0].sum() + 1e-6


def test_dirty_cube_has_analytic_rms():
    uvd, _ = mock.simulate_disc(n_vis=300, n_chan=4, sigma_jy=1e-3, seed=5)
    geo = resolve_cube_geometry(3.0, uvd.max_baseline_wavelengths,
                                uvd.baseline_percentile_wavelengths(95))
    tr = CubeTransformer(uvd, geo, "dft")
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1e-3, tr.n_samples) + 1j * rng.normal(0, 1e-3, tr.n_samples)
    dirty = tr.dirty_cube(noise)
    assert abs(dirty.std() / tr.rms_per_channel.mean() - 1.0) < 0.2


def test_flagged_rows_are_dropped():
    uvd, _ = mock.simulate_disc(n_vis=100, n_chan=3)
    flags = np.zeros(uvd.data.shape, bool)
    flags[1, :40] = True
    uvd.flags = flags
    geo = resolve_cube_geometry(3.0, uvd.max_baseline_wavelengths,
                                uvd.baseline_percentile_wavelengths(95))
    tr = CubeTransformer(uvd, geo, "dft")
    assert tr.n_samples == 300 - 40 and tr.n_data == 2 * (300 - 40)


def test_collapse_channels_pools_re_im_noise():
    """Freeform's MFS step needs sigma_re == sigma_im on every visibility
    (autoarray's sparse operator refuses any mismatch)."""
    from pyuvkinematics.freeform import collapse_channels

    uvd, _ = mock.simulate_disc(n_vis=50, n_chan=4, sigma_jy=1e-3, seed=2)
    # deliberately unequal re/im, including a minority of large mismatches
    noise = np.asarray(uvd.noise, complex).copy()
    noise.real[:] = 1e-3
    noise.imag[:] = 1.05e-3
    noise.real[:, :5] = 1e-3
    noise.imag[:, :5] = 1.2e-3
    uvd = type(uvd)(
        uvw=uvd.uvw, frequencies=uvd.frequencies, data=uvd.data, noise=noise,
        flags=uvd.flags, meta=dict(uvd.meta),
        antenna1=uvd.antenna1, antenna2=uvd.antenna2, time=uvd.time,
    )
    collapsed = collapse_channels(uvd)
    assert collapsed.n_chan == 1
    assert np.allclose(collapsed.noise.real, collapsed.noise.imag)
    # total variance conserved: 0.5*(sig_re^2 + sig_im^2) after channel mean
    assert collapsed.meta.get("noise_pooled_re_im") is True


def test_freeform_uncertainty_mode_helpers():
    """pyuvimage's Oct 2026 uncertainty block is {mode, terms}; bayesian
    maps must use model_bayesian so the errors match the sky."""
    from types import SimpleNamespace

    from pyuvkinematics.freeform import _freeform_model_image, _uncertainty_mode

    assert _uncertainty_mode({"uncertainty": {"mode": "bayesian", "terms": {}}}) == "bayesian"
    assert _uncertainty_mode({"uncertainty_map": True}) == "statistical"
    assert _uncertainty_mode({"uncertainty_map": False}) == "none"
    assert _uncertainty_mode({}) is None

    image = np.ones((4, 4))
    bayes = 2.0 * image
    pbcor = 0.5 * image
    p = SimpleNamespace(
        model_image=image, model_pbcor=pbcor, model_bayesian=bayes, pb=None,
    )
    assert np.array_equal(
        _freeform_model_image(p, pb_correction=True, uncertainty_mode="statistical"), pbcor)
    assert np.array_equal(
        _freeform_model_image(p, pb_correction=True, uncertainty_mode="bayesian"), bayes)


def _fake_product(n=8, value=1.0, unc=0.2):
    from types import SimpleNamespace
    image = np.full((n, n), value)
    return SimpleNamespace(
        model_image=image, model_pbcor=image, model_bayesian=None,
        uncertainty=unc * np.ones((n, n)), pb=None, posterior=None,
    )


def test_freeform_mfs_defaults(monkeypatch, tmp_path):
    """Default imaging=mfs: collapse channels, hilbert + statistical unc."""
    from types import SimpleNamespace

    from pyuvkinematics import freeform
    from pyuvkinematics.spectral import spectral_axis

    captured = {}

    def fake_run(dataset, **kwargs):
        captured["dataset"] = dataset
        captured.update(kwargs)
        return SimpleNamespace(
            products=[_fake_product()],
            geometry=SimpleNamespace(pixel_scale=0.1),
            parameters={"uncertainty": {"mode": "statistical", "terms": {}}},
        )

    monkeypatch.setattr("pyuvimage.run", fake_run)
    uvd, _ = mock.simulate_disc(n_vis=40, n_chan=3, sigma_jy=1e-3, seed=3)
    spectral = spectral_axis(uvd.frequencies, reference_frequency_ghz=230.0)
    sb, rec = freeform.reconstruct_surface_brightness(
        uvd, fov=2.0, spectral=spectral, out=tmp_path / "sb",
        pb_factor=1.13,
    )
    assert captured.get("mode") == "mfs"
    assert captured["dataset"].n_chan == 1
    assert captured.get("mesh_type") == "hilbert"
    assert captured.get("uncertainty") == "statistical"
    assert captured.get("pb_factor") == 1.13
    assert rec["imaging"] == "mfs"
    assert rec["n_channels"] == 3
    assert sb.uncertainty_jykms is not None


def test_freeform_cube_override(monkeypatch, tmp_path):
    """imaging=cube: no collapse, hilbert + per-channel prior."""
    from types import SimpleNamespace

    from pyuvkinematics import freeform
    from pyuvkinematics.spectral import spectral_axis

    captured = {}

    def fake_run(dataset, **kwargs):
        captured["dataset"] = dataset
        captured.update(kwargs)
        n_chan = int(np.asarray(dataset.frequencies).size)
        products = [_fake_product(value=1.0 + 0.1 * i) for i in range(n_chan)]
        return SimpleNamespace(
            products=products,
            geometry=SimpleNamespace(pixel_scale=0.1),
            parameters={"uncertainty": {"mode": "statistical", "terms": {}}},
        )

    monkeypatch.setattr("pyuvimage.run", fake_run)
    uvd, _ = mock.simulate_disc(n_vis=40, n_chan=3, sigma_jy=1e-3, seed=3)
    spectral = spectral_axis(uvd.frequencies, reference_frequency_ghz=230.0)
    sb, rec = freeform.reconstruct_surface_brightness(
        uvd, fov=2.0, spectral=spectral, out=tmp_path / "sb",
        imaging="cube", pb_factor=1.13,
    )
    assert captured.get("mode") == "cube"
    assert captured["dataset"].n_chan == 3
    assert captured.get("mesh_type") == "hilbert"
    assert captured.get("cube_prior") == "per-channel"
    assert captured.get("cube_mesh") == "channel"
    assert rec["imaging"] == "cube"
    expect = (1.0 + 1.1 + 1.2) * spectral.dv_kms
    assert np.allclose(sb.map_jykms, expect)


def test_freeform_pb_in_model_passthrough(monkeypatch, tmp_path):
    """surface_brightness.pyuvimage.pb_in_model reaches pyuvimage.run."""
    from types import SimpleNamespace

    from pyuvkinematics import freeform
    from pyuvkinematics.spectral import spectral_axis

    captured = {}

    def fake_run(dataset, **kwargs):
        captured.update(kwargs)
        n_chan = int(np.asarray(dataset.frequencies).size)
        products = [_fake_product() for _ in range(n_chan)]
        return SimpleNamespace(
            products=products,
            geometry=SimpleNamespace(pixel_scale=0.1),
            parameters={"uncertainty": {"mode": "none", "terms": {}}},
        )

    monkeypatch.setattr("pyuvimage.run", fake_run)
    uvd, _ = mock.simulate_disc(n_vis=40, n_chan=2, sigma_jy=1e-3, seed=4)
    spectral = spectral_axis(uvd.frequencies, reference_frequency_ghz=230.0)
    freeform.reconstruct_surface_brightness(
        uvd, fov=2.0, spectral=spectral, out=tmp_path / "sb",
        pyuvimage_kwargs={"pb_in_model": True, "uncertainty": "none"},
    )
    assert captured.get("pb_in_model") is True


def test_freeform_mfs_override_collapses(monkeypatch, tmp_path):
    """imaging=mfs collapses channels and fits one MFS sky."""
    from types import SimpleNamespace

    from pyuvkinematics import freeform
    from pyuvkinematics.spectral import spectral_axis

    captured = {}

    def fake_run(dataset, **kwargs):
        captured["dataset"] = dataset
        captured.update(kwargs)
        return SimpleNamespace(
            products=[_fake_product()],
            geometry=SimpleNamespace(pixel_scale=0.1),
            parameters={"uncertainty": {"mode": "statistical", "terms": {}}},
        )

    monkeypatch.setattr("pyuvimage.run", fake_run)
    uvd, _ = mock.simulate_disc(n_vis=40, n_chan=3, sigma_jy=1e-3, seed=3)
    spectral = spectral_axis(uvd.frequencies, reference_frequency_ghz=230.0)
    sb, rec = freeform.reconstruct_surface_brightness(
        uvd, fov=2.0, spectral=spectral, out=tmp_path / "sb", imaging="mfs",
        pyuvimage_kwargs={"uncertainty": "none", "mesh_type": "rectangular"},
    )
    assert captured.get("mode") == "mfs"
    assert captured["dataset"].n_chan == 1
    assert captured["dataset"].meta.get("collapsed_channels") == 3
    assert captured.get("mesh_type") == "rectangular"
    assert captured.get("uncertainty") == "none"
    assert rec["imaging"] == "mfs"
    assert sb.total_flux > 0


def test_moment0_from_channel_maps():
    from pyuvkinematics.freeform import (
        moment0_from_channel_maps, moment0_uncertainty_from_channel_maps,
    )

    maps = np.array([
        np.ones((2, 2)),
        2 * np.ones((2, 2)),
        3 * np.ones((2, 2)),
    ])
    dv = 10.0
    mom0 = moment0_from_channel_maps(maps, dv)
    assert np.allclose(mom0, 60.0)
    unc = np.array([
        0.1 * np.ones((2, 2)),
        0.2 * np.ones((2, 2)),
        0.2 * np.ones((2, 2)),
    ])
    mom0_unc = moment0_uncertainty_from_channel_maps(unc, dv)
    expect = np.sqrt(0.1**2 + 0.2**2 + 0.2**2) * dv
    assert np.allclose(mom0_unc, expect)


def test_config_imaging_validation():
    from pyuvkinematics import config

    s = config.load_settings({"dataset": "d", "fov": 2.0})
    assert s["surface_brightness"]["imaging"] == "mfs"
    try:
        config.load_settings({"dataset": "d", "fov": 2.0,
                              "surface_brightness": {"imaging": "bad"}})
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "imaging" in str(exc)


def test_freeform_perturbed_prefers_posterior_draws():
    from pyuvkinematics.models.sb import FreeformSB

    base = np.ones((4, 4))
    offsets = np.stack([np.full((4, 4), 0.5), np.full((4, 4), -0.25)])
    sb = FreeformSB(map_jykms=base, pixel_scale=0.1, uncertainty_jykms=0.1 * base,
                    posterior_offsets_jykms=offsets)
    p0 = sb.perturbed(0)
    p1 = sb.perturbed(1)
    assert np.allclose(p0.map_jykms, 1.5)
    assert np.allclose(p1.map_jykms, 0.75)
    assert "posterior draw" in p0.source
