"""Freeform surface brightness: the phase-1 reconstruction.

When ``surface_brightness.type == "freeform"`` the morphology is not a
parametric disc but a regularised maximum-likelihood image of the line's
velocity-integrated emission, obtained by running **pyuvimage** on the same
channels the kinematic fit will use.

By default (``surface_brightness.imaging: "mfs"``, matching pyuvimage's
``mode="mfs"``) the line channels are collapsed in the uv-plane and imaged
as one sky. Set ``imaging: "cube"`` to image each channel separately
(Hilbert–Delaunay with ``cube_prior="per-channel"`` by default) and sum to
moment-0; per-channel products stay under ``surface_brightness/``.

The map is primary-beam corrected (the kinematic forward model applies the
beam itself) and masked below an S/N threshold using the integrated
uncertainty. Freeform defaults ``mesh_type="hilbert"`` and
``uncertainty="statistical"``. Override via ``surface_brightness.pyuvimage``.

A map produced elsewhere (a pyuvimage ``model_pbcor.fits``, say) can be
supplied with ``map_fits`` instead.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from astropy.io import fits

from .models.sb import FreeformSB
from .spectral import SpectralAxis
from .uvdata import UVData

logger = logging.getLogger("pyuvkinematics")

#: pyuvimage options a pyuvkinematics run fixes itself and will not pass through
_RESERVED = {"dataset", "fov", "mode", "out", "image_centre", "write"}

IMAGING_MODES = ("cube", "mfs")


def _uncertainty_mode(parameters: dict | None) -> str | None:
    """``fit_parameters.json``'s uncertainty block is ``{mode, terms}`` since
    Oct 2026; older runs stored a boolean ``uncertainty_map`` instead."""
    if not parameters:
        return None
    unc = parameters.get("uncertainty")
    if isinstance(unc, dict) and unc.get("mode") is not None:
        return str(unc["mode"])
    if "uncertainty_map" in parameters:
        return "statistical" if parameters["uncertainty_map"] else "none"
    return None


def _freeform_model_image(p, *, pb_correction: bool, uncertainty_mode: str | None):
    """Sky the freeform map is built from.

    With ``uncertainty="bayesian"`` the errors belong to ``model_bayesian``
    (apparent Jy/pixel), so that is the map we carry -- primary-beam
    corrected when the kinematic model applies the beam itself. Otherwise the
    usual ``model_pbcor`` / ``model_image``.
    """
    if uncertainty_mode == "bayesian" and getattr(p, "model_bayesian", None) is not None:
        model = np.asarray(p.model_bayesian, float)
        if pb_correction and p.pb is not None:
            from pyuvimage import primary_beam as pv_pb
            model = pv_pb.pb_correct(model, p.pb)
        return model
    if pb_correction and p.model_pbcor is not None:
        return p.model_pbcor
    return p.model_image


def _pb_correct_map(image: np.ndarray, pb: np.ndarray | None) -> np.ndarray:
    """Match pyuvimage's ``uncertainty_pbcor.fits`` / ``model_pbcor``."""
    if pb is None:
        return np.asarray(image, float)
    from pyuvimage import primary_beam as pv_pb
    return np.asarray(pv_pb.pb_correct(image, pb), float)


def _offsets_from_posterior(post: dict, shape: tuple[int, int]) -> np.ndarray:
    """Native-orientation image offsets ``(n_draw, ny, nx)`` from a
    ``ProductSet.posterior`` block (``SingleFit.posterior_deltas``)."""
    delta = np.asarray(post["delta"], float)          # (n, n_par)
    mapping = post["mapping"]                         # (n_slim, n_par)
    unmasked = np.asarray(post["unmasked"], int)      # slim -> native flat
    slim = np.asarray(mapping @ delta.T, float)       # (n_slim, n)
    ny, nx = shape
    out = np.zeros((delta.shape[0], ny, nx), float)
    rows, cols = np.divmod(unmasked, nx)
    out[:, rows, cols] = slim.T
    return out


def integrated_from_channel_mean(map_mean_jy: np.ndarray, spectral: SpectralAxis) -> np.ndarray:
    """Jy/pixel per channel (channel mean) -> Jy km/s per pixel."""
    return np.asarray(map_mean_jy, float) * spectral.n_chan * spectral.dv_kms


def moment0_from_channel_maps(
    channel_maps_jy: np.ndarray, dv_kms: float,
) -> np.ndarray:
    """Stack of per-channel Jy/pixel maps ``(n_chan, ny, nx)`` → Jy km/s."""
    maps = np.asarray(channel_maps_jy, float)
    if maps.ndim != 3:
        raise ValueError(f"expected (n_chan, ny, nx), got shape {maps.shape}")
    return maps.sum(axis=0) * float(dv_kms)


def moment0_uncertainty_from_channel_maps(
    channel_unc_jy: np.ndarray, dv_kms: float,
) -> np.ndarray:
    """Independent-channel moment-0 1σ: ``sqrt(Σ σ_c²) × |dv|``."""
    unc = np.asarray(channel_unc_jy, float)
    if unc.ndim != 3:
        raise ValueError(f"expected (n_chan, ny, nx), got shape {unc.shape}")
    with np.errstate(invalid="ignore"):
        var = np.nansum(np.where(np.isfinite(unc), unc ** 2, 0.0), axis=0)
    return np.sqrt(var) * float(dv_kms)


def ensure_equal_re_im_noise(uvd: UVData) -> UVData:
    """Pool real/imag sigmas so every visibility has ``σ_re == σ_im``.

    Delegates to pyuvimage's ``with_pooled_noise`` (autoarray's
    ``noise_map_pooled_from``): same helper the sparse / ``--pb-in-model``
    path uses. autoarray refuses any re/im mismatch on the sparse operator.
    """
    from dataclasses import replace

    from pyuvimage.uvdata import with_pooled_noise

    noise = np.asarray(uvd.noise, complex)
    if np.allclose(noise.real, noise.imag):
        return uvd
    out = with_pooled_noise(uvd)
    meta = dict(out.meta)
    meta["noise_pooled_re_im"] = True
    return replace(out, meta=meta)


def collapse_channels(uvd: UVData) -> UVData:
    """Average every visibility over the (unflagged) channels: a single
    channel at the mean frequency whose sky is the channel-mean brightness.
    Noise adds in quadrature; rows flagged in every channel stay flagged.

    Real and imaginary sigmas are then pooled with pyuvimage's
    ``pooled_noise`` (same as ``ensure_equal_re_im_noise``).
    """
    from dataclasses import replace

    from pyuvimage.uvdata import pooled_noise

    data = np.asarray(uvd.data, complex)
    noise = np.asarray(uvd.noise, complex)
    good = ~np.asarray(uvd.flags, bool) if uvd.flags is not None else np.ones(data.shape, bool)
    n = good.sum(axis=0)
    flagged = n == 0
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(good, data, 0).sum(axis=0) / n
        var_re = np.where(good, noise.real**2, 0).sum(axis=0) / n**2
        var_im = np.where(good, noise.imag**2, 0).sum(axis=0) / n**2
        # keep separate re/im until pooled_noise (preserves total variance)
        sig_re = np.where(flagged, 1.0, np.sqrt(var_re))
        sig_im = np.where(flagged, 1.0, np.sqrt(var_im))
    mean = np.where(flagged, 0, mean)
    sigma = pooled_noise(sig_re + 1j * sig_im)
    meta = dict(uvd.meta)
    meta["collapsed_channels"] = int(uvd.n_chan)
    meta["noise_pooled_re_im"] = True
    return replace(
        uvd,
        frequencies=np.array([float(np.mean(uvd.frequencies))]),
        data=mean[None, :],
        noise=sigma[None, :],
        flags=flagged[None, :] if flagged.any() else None,
        meta=meta,
    )


def _apply_snr_mask(
    integrated: np.ndarray, unc_integrated: np.ndarray | None,
    snr_threshold: float | None,
) -> tuple[np.ndarray, float | None, np.ndarray | None]:
    """Zero pixels below ``snr_threshold`` on the integrated map."""
    if unc_integrated is None or snr_threshold is None or snr_threshold <= 0:
        return integrated, None, None
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(unc_integrated > 0, integrated / unc_integrated, 0.0)
    keep = snr >= float(snr_threshold)
    kept_flux = float(integrated[keep].sum())
    total_flux = float(integrated[integrated > 0].sum())
    masked_fraction = 1.0 - kept_flux / total_flux if total_flux > 0 else None
    integrated = np.where(keep, integrated, 0.0)
    logger.info(
        "  S/N >= %.2f keeps %d of %d pixels and %.1f%% of the positive flux",
        snr_threshold, int(keep.sum()), keep.size,
        100.0 * (1.0 - (masked_fraction or 0.0)),
    )
    return integrated, masked_fraction, keep


def _posterior_offsets_mfs(p, spectral, integrated, keep, pb_correction) -> np.ndarray | None:
    post = getattr(p, "posterior", None)
    if not post:
        return None
    try:
        deltas = _offsets_from_posterior(post, np.asarray(p.model_image).shape)
        delivered = np.asarray(p.model_image, float)
        draw_maps = delivered[None, ...] + deltas
        if pb_correction and p.pb is not None:
            draw_maps = np.stack([_pb_correct_map(d, p.pb) for d in draw_maps])
        draw_int = np.stack([
            integrated_from_channel_mean(d, spectral) for d in draw_maps
        ])
        offsets = draw_int - integrated[None, ...]
        if keep is not None:
            offsets = np.where(keep[None, ...], offsets, 0.0)
        logger.info("  kept %d correlated posterior draws for morphology_samples",
                    offsets.shape[0])
        return offsets
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not unpack posterior draws for morphology: %s", exc)
        return None


def _posterior_offsets_cube(
    products, spectral, integrated, keep, pb_correction,
) -> np.ndarray | None:
    """Integrate per-channel posterior draws to moment-0 offsets."""
    posts = [getattr(p, "posterior", None) for p in products]
    if not all(posts):
        logger.warning(
            "cube posterior draws incomplete (%d/%d planes); "
            "morphology_samples will use diagonal uncertainty",
            sum(1 for p in posts if p), len(products),
        )
        return None
    try:
        n_draw = None
        draw_mom0 = None
        for p in products:
            deltas = _offsets_from_posterior(p.posterior, np.asarray(p.model_image).shape)
            delivered = np.asarray(p.model_image, float)
            draw_maps = delivered[None, ...] + deltas
            if pb_correction and p.pb is not None:
                draw_maps = np.stack([_pb_correct_map(d, p.pb) for d in draw_maps])
            if n_draw is None:
                n_draw = draw_maps.shape[0]
                draw_mom0 = np.zeros((n_draw,) + integrated.shape, float)
            elif draw_maps.shape[0] != n_draw:
                raise ValueError(
                    f"posterior draw count mismatch across channels "
                    f"({draw_maps.shape[0]} vs {n_draw})"
                )
            draw_mom0 += draw_maps * spectral.dv_kms
        offsets = draw_mom0 - integrated[None, ...]
        if keep is not None:
            offsets = np.where(keep[None, ...], offsets, 0.0)
        logger.info("  kept %d correlated cube posterior draws for morphology_samples",
                    offsets.shape[0])
        return offsets
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not unpack cube posterior draws for morphology: %s", exc)
        return None


def _finish_sb(
    integrated, unc_integrated, posterior_offsets, pixel_scale, record_extra,
) -> tuple[FreeformSB, dict]:
    integrated = np.clip(np.asarray(integrated, float), 0.0, None)
    sb = FreeformSB(
        map_jykms=integrated, pixel_scale=pixel_scale, source="pyuvimage",
        uncertainty_jykms=unc_integrated,
        posterior_offsets_jykms=posterior_offsets,
    )
    record = {
        "source": "pyuvimage",
        "snr_threshold": record_extra.get("snr_threshold"),
        "masked_flux_fraction": record_extra.get("masked_flux_fraction"),
        "uncertainty_mode": record_extra.get("uncertainty_mode"),
        "mesh_type": record_extra.get("mesh_type"),
        "imaging": record_extra.get("imaging"),
        "n_channels": record_extra.get("n_channels"),
        "n_posterior_draws": (None if posterior_offsets is None
                              else int(posterior_offsets.shape[0])),
        "total_flux_jy_kms": sb.total_flux,
        "output": record_extra.get("output"),
        "pyuvimage": record_extra.get("pyuvimage"),
    }
    for key in ("cube_prior", "cube_mesh"):
        if record_extra.get(key) is not None:
            record[key] = record_extra[key]
    logger.info("  surface-brightness map: %.4g Jy km/s in %d lit pixels at %.4g\"/pixel",
                sb.total_flux, int(np.count_nonzero(integrated)), pixel_scale)
    return sb, record


def reconstruct_surface_brightness(
    uvd: UVData,
    fov: float,
    spectral: SpectralAxis,
    out: Path,
    snr_threshold: float = 0.5,
    pb_correction: bool = True,
    dish_diameter_m: float | None = None,
    pb_factor: float | None = None,
    pyuvimage_kwargs: dict | None = None,
    posterior_samples: int = 0,
    imaging: str = "mfs",
) -> tuple[FreeformSB, dict]:
    """Run pyuvimage on the selected channels; return the SB map and a
    record of the run. Products are written under ``out`` as pyuvimage writes
    them.

    ``imaging="mfs"`` (default, pyuvimage's ``mode``): collapse channels then
    one MFS sky. ``imaging="cube"``: per-channel Hilbert–Delaunay, integrate
    to moment-0. ``posterior_samples`` asks pyuvimage for correlated draws
    used by ``morphology_samples``.

    ``pb_factor`` is forwarded to ``pyuvimage.run`` (same Gaussian FWHM
    convention as the kinematic transformer). Pass ``pb_in_model`` /
    ``inversion`` etc. through ``pyuvimage_kwargs`` — with
    ``pb_in_model=True`` pyuvimage puts autoarray's Gaussian PB on the
    sparse operator (``F = Mᵀ P W̃ P M``) so the mesh is the true sky
    (sparse inversion only).
    """
    import pyuvimage

    imaging = str(imaging or "mfs").lower()
    if imaging not in IMAGING_MODES:
        raise ValueError(f"imaging must be one of {IMAGING_MODES}, not {imaging!r}")

    kwargs = {k: v for k, v in (pyuvimage_kwargs or {}).items() if k not in _RESERVED}
    kwargs.setdefault("streaming", False)
    kwargs.setdefault("mesh_type", "hilbert")
    if "uncertainty" not in kwargs and "uncertainty_map" not in kwargs:
        kwargs["uncertainty"] = "statistical"
    if pb_factor is not None:
        kwargs.setdefault("pb_factor", float(pb_factor))
    n_post = int(kwargs.get("posterior_samples", posterior_samples) or 0)
    if n_post > 0:
        kwargs["posterior_samples"] = n_post

    if imaging == "cube":
        return _reconstruct_cube(
            uvd, fov, spectral, out, snr_threshold, pb_correction,
            dish_diameter_m, kwargs,
        )
    return _reconstruct_mfs(
        uvd, fov, spectral, out, snr_threshold, pb_correction,
        dish_diameter_m, kwargs,
    )


def _reconstruct_mfs(
    uvd, fov, spectral, out, snr_threshold, pb_correction, dish_diameter_m, kwargs,
) -> tuple[FreeformSB, dict]:
    import pyuvimage

    logger.info(
        "freeform surface brightness: pyuvimage MFS on %d channels collapsed in the "
        "uv-plane, fov %.3g\", mesh_type=%s -> %s",
        uvd.n_chan, fov, kwargs.get("mesh_type"), out,
    )
    result = pyuvimage.run(
        collapse_channels(uvd), fov=fov, mode="mfs", out=str(out), image_centre="0,0",
        pb_correction=pb_correction, dish_diameter=dish_diameter_m, write=True,
        **kwargs,
    )
    p = result.products[0]
    unc_mode = _uncertainty_mode(result.parameters)
    model = np.nan_to_num(
        np.asarray(_freeform_model_image(p, pb_correction=pb_correction,
                                         uncertainty_mode=unc_mode), float),
        nan=0.0,
    )
    pixel_scale = float(result.geometry.pixel_scale)
    integrated = integrated_from_channel_mean(model, spectral)

    unc_integrated = None
    if p.uncertainty is not None:
        unc = _pb_correct_map(p.uncertainty, p.pb if pb_correction else None)
        unc_integrated = np.where(
            np.isfinite(unc), integrated_from_channel_mean(unc, spectral), 0.0,
        )
    integrated, masked_fraction, keep = _apply_snr_mask(
        integrated, unc_integrated, snr_threshold,
    )
    posterior_offsets = _posterior_offsets_mfs(
        p, spectral, np.clip(integrated, 0.0, None), keep, pb_correction,
    )
    return _finish_sb(
        integrated, unc_integrated, posterior_offsets, pixel_scale,
        {
            "snr_threshold": snr_threshold,
            "masked_flux_fraction": masked_fraction,
            "uncertainty_mode": unc_mode,
            "mesh_type": kwargs.get("mesh_type"),
            "imaging": "mfs",
            "n_channels": int(uvd.n_chan),
            "output": str(out),
            "pyuvimage": result.parameters,
        },
    )


def _reconstruct_cube(
    uvd, fov, spectral, out, snr_threshold, pb_correction, dish_diameter_m, kwargs,
) -> tuple[FreeformSB, dict]:
    import pyuvimage

    kwargs.setdefault("cube_mesh", "channel")
    kwargs.setdefault("cube_prior", "per-channel")
    dataset = ensure_equal_re_im_noise(uvd)
    logger.info(
        "freeform surface brightness: pyuvimage cube on %d channels "
        "(mesh_type=%s, cube_mesh=%s, cube_prior=%s), fov %.3g\" -> %s",
        dataset.n_chan, kwargs.get("mesh_type"), kwargs.get("cube_mesh"),
        kwargs.get("cube_prior"), fov, out,
    )
    result = pyuvimage.run(
        dataset, fov=fov, mode="cube", out=str(out), image_centre="0,0",
        pb_correction=pb_correction, dish_diameter=dish_diameter_m, write=True,
        **kwargs,
    )
    products = list(result.products)
    if not products:
        raise RuntimeError("pyuvimage cube mode returned no products")
    unc_mode = _uncertainty_mode(result.parameters)
    pixel_scale = float(result.geometry.pixel_scale)
    dv = float(spectral.dv_kms)

    models = []
    uncs = []
    for p in products:
        model = np.nan_to_num(
            np.asarray(_freeform_model_image(p, pb_correction=pb_correction,
                                             uncertainty_mode=unc_mode), float),
            nan=0.0,
        )
        models.append(model)
        if p.uncertainty is not None:
            unc = _pb_correct_map(p.uncertainty, p.pb if pb_correction else None)
            uncs.append(np.where(np.isfinite(unc), unc, 0.0))
        else:
            uncs.append(None)

    channel_maps = np.stack(models)
    integrated = moment0_from_channel_maps(channel_maps, dv)

    unc_integrated = None
    if all(u is not None for u in uncs):
        unc_integrated = moment0_uncertainty_from_channel_maps(np.stack(uncs), dv)

    integrated, masked_fraction, keep = _apply_snr_mask(
        integrated, unc_integrated, snr_threshold,
    )
    posterior_offsets = _posterior_offsets_cube(
        products, spectral, np.clip(integrated, 0.0, None), keep, pb_correction,
    )
    return _finish_sb(
        integrated, unc_integrated, posterior_offsets, pixel_scale,
        {
            "snr_threshold": snr_threshold,
            "masked_flux_fraction": masked_fraction,
            "uncertainty_mode": unc_mode,
            "mesh_type": kwargs.get("mesh_type"),
            "imaging": "cube",
            "cube_prior": kwargs.get("cube_prior"),
            "cube_mesh": kwargs.get("cube_mesh"),
            "n_channels": int(dataset.n_chan),
            "output": str(out),
            "pyuvimage": result.parameters,
        },
    )


def expected_map_centre_deg(uvd: UVData) -> tuple[float, float] | None:
    """Sky position of the image centre: the phase centre moved by any
    ``image_centre`` offset (pyuvimage's ``(y, x)`` arcsec convention)."""
    ra = uvd.meta.get("phase_centre_ra_deg")
    dec = uvd.meta.get("phase_centre_dec_deg")
    if ra is None or dec is None:
        return None
    ra, dec = float(ra), float(dec)
    off = uvd.meta.get("image_centre_offset_arcsec")
    if off:
        y0, x0 = float(off[0]), float(off[1])
        dec += y0 / 3600.0
        ra -= (x0 / 3600.0) / max(np.cos(np.radians(dec)), 1e-6)
    return ra, dec


def _read_map(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path) as hdul:
        data = np.asarray(hdul[0].data, float)
        header = hdul[0].header
    data = np.squeeze(data)
    if data.ndim != 2:
        raise ValueError(f"{path} is not a 2D image (shape {data.shape})")
    return data, header


def _checked_native(data: np.ndarray, header: fits.Header, path: Path,
                    expected_centre_deg: tuple[float, float] | None) -> tuple[np.ndarray, float]:
    """FITS -> native orientation, after checking the axes run the right way
    and the map is centred where the kinematic grid is centred."""
    cd1 = header.get("CDELT1", header.get("CD1_1"))
    cd2 = header.get("CDELT2", header.get("CD2_2"))
    if cd1 is None or cd2 is None:
        raise ValueError(f"{path} has no CDELT1/2; cannot tell its pixel scale or orientation")
    cd1, cd2 = float(cd1), float(cd2)
    if abs(abs(cd1) - abs(cd2)) > 1e-6 * abs(cd2):
        raise ValueError(f"{path} has non-square pixels ({cd1 * 3600:.5g}\" x {cd2 * 3600:.5g}\")")
    pixel_scale = abs(cd2) * 3600.0
    native = np.nan_to_num(data, nan=0.0)
    if cd2 > 0:
        native = np.flipud(native)          # FITS row 0 south -> native row 0 north
    else:
        logger.warning("%s has CDELT2 < 0 (north down); rows taken as they are", path)
    if cd1 > 0:
        logger.warning("%s has CDELT1 > 0 (east to the right); columns reversed", path)
        native = native[:, ::-1]
    ny, nx = native.shape
    if expected_centre_deg is not None and "CRVAL1" in header and "CRVAL2" in header:
        cx, cy = (nx + 1) / 2.0, (ny + 1) / 2.0
        crpix1, crpix2 = float(header.get("CRPIX1", cx)), float(header.get("CRPIX2", cy))
        dec_c = float(header["CRVAL2"]) + (cy - crpix2) * cd2
        ra_c = float(header["CRVAL1"]) + (cx - crpix1) * cd1 / max(np.cos(np.radians(dec_c)), 1e-6)
        ra_e, dec_e = expected_centre_deg
        d_ra = (ra_c - ra_e) * np.cos(np.radians(dec_e)) * 3600.0
        d_dec = (dec_c - dec_e) * 3600.0
        if np.hypot(d_ra, d_dec) > 0.5 * pixel_scale:
            raise ValueError(
                f"{path} is centred {d_ra:+.4f}\", {d_dec:+.4f}\" (RA, Dec) from the image "
                f"centre of the data ({ra_e:.6f}, {dec_e:.6f}); the map must be centred "
                "on the kinematic grid. Reconstruct it with the same image_centre, or set "
                "image_centre to match."
            )
    elif expected_centre_deg is None:
        logger.warning("dataset has no phase centre in its metadata; the map's centre "
                       "cannot be checked against the data")
    else:
        logger.warning("%s has no CRVAL1/2; its centre cannot be checked against the data", path)
    return native, pixel_scale


def surface_brightness_from_fits(
    path: str | Path,
    spectral: SpectralAxis,
    units: str = "jy_per_pixel_per_channel",
    snr_threshold: float | None = None,
    uncertainty_fits: str | Path | None = None,
    expected_centre_deg: tuple[float, float] | None = None,
) -> tuple[FreeformSB, dict]:
    """A user-supplied map (a pyuvimage ``model_pbcor.fits``, say), with the
    matching ``uncertainty.fits`` if the S/N mask is wanted. Orientation and
    centring are checked against the data; see `_checked_native`."""
    path = Path(path)
    data, header = _read_map(path)
    native, pixel_scale = _checked_native(data, header, path, expected_centre_deg)
    if units == "jy_per_pixel_per_channel":
        to_integrated = lambda m: integrated_from_channel_mean(m, spectral)  # noqa: E731
    elif units == "jy_kms_per_pixel":
        to_integrated = lambda m: np.asarray(m, float)  # noqa: E731
    else:
        raise ValueError("map_units must be jy_per_pixel_per_channel or jy_kms_per_pixel")
    integrated = to_integrated(native)
    unc = None
    masked_fraction = None
    if uncertainty_fits:
        udata, uheader = _read_map(Path(uncertainty_fits))
        unative, ups = _checked_native(udata, uheader, Path(uncertainty_fits), expected_centre_deg)
        if unative.shape != native.shape or abs(ups - pixel_scale) > 1e-6 * pixel_scale:
            raise ValueError("the uncertainty map does not match the surface-brightness map's grid")
        unc = to_integrated(unative)
        if snr_threshold is not None and snr_threshold > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                snr = np.where(unc > 0, integrated / unc, 0.0)
            keep = snr >= float(snr_threshold)
            total = float(integrated[integrated > 0].sum())
            kept = float(integrated[keep].sum())
            masked_fraction = 1.0 - kept / total if total > 0 else None
            integrated = np.where(keep, integrated, 0.0)
            logger.info("  S/N >= %.2f keeps %d of %d pixels and %.1f%% of the positive flux",
                        snr_threshold, int(keep.sum()), keep.size,
                        100.0 * (1.0 - (masked_fraction or 0.0)))
    elif snr_threshold is not None and snr_threshold > 0:
        logger.warning(
            "surface_brightness.snr_threshold = %.2f but no uncertainty_fits was given: the "
            "map is used unmasked (negative pixels clipped to zero)", snr_threshold,
        )
    sb = FreeformSB(map_jykms=np.clip(integrated, 0, None), pixel_scale=pixel_scale,
                    source=str(path), uncertainty_jykms=unc)
    return sb, {"source": str(path), "units": units, "uncertainty": str(uncertainty_fits) if uncertainty_fits else None,
                "snr_threshold": snr_threshold, "masked_flux_fraction": masked_fraction,
                "total_flux_jy_kms": sb.total_flux, "pixel_scale_arcsec": pixel_scale}
