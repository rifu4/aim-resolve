"""Dirty residual of a reconstruction and residual candidates for the detection (PLAN_residual_detection.md).

The dirty residual ``R^dagger N^-1 (d - R(beam * mean))`` shows flux in the data that the model does not
contain, e.g. compact sources that a smooth reconstruction leaves out. It is divided by a local noise level
(robust MAD in a sliding window), and its compact positive peaks become residual candidates for the agent.
A positive peak with a strong negative one next to it is a dipole: a model source that is misplaced or
misshaped, not a new source.
"""

import numpy as np

MAD = 1.4826  # MAD -> standard deviation of a Gaussian
SPEEDOFLIGHT = 299792458.0
CHI2_EDGES = (0, 500, 1000, 2000, 4000, 8000, 16000, 1e12)  # baseline length bins of the exact chi^2 [lambda]


def compute_residual(cfg, it, sky, samples):
    """Dirty residual of the posterior mean of iteration `it` against its data, with the exact response.

    Parameters
    ----------
    cfg : OptimizeKLConfig
        Configuration with the sections ``lh.{it}`` and its data section.
    it : int or str
        Iteration.
    sky : Model
        Sky model of the iteration.
    samples : MySamples
        Posterior samples.

    Returns
    -------
    dict or None
        ``residual`` on the sky grid (summed over the model frequencies), ``psf_peak`` (the peak of the dirty
        beam: the residual of a point source of flux F peaks at about ``F * psf_peak * beam``), ``pb`` (the
        primary beam at the reference frequency, 1 without ``pb_correction``) and the exact chi^2 of the
        posterior mean against every visibility, without the noise model: ``chi2`` (normalised as
        ``paper/real_data/exact_chi2_sf.py``, |d - m|^2 w / 2), ``chi2_bins`` per baseline length
        (``CHI2_EDGES`` [lambda]); None for image data.
    """
    import nifty8 as ift

    from .fast_resolve.beam import build_primary_beam
    from .fast_resolve.response import build_exact_responses
    from .resolve.observation import Observation

    lh = cfg.sections[f"lh.{it}"]
    data_sec = cfg.sections[str(lh["data"]).lstrip("=")]
    if "radio" not in str(data_sec.get("mode", "")) + str(data_sec.get("fun", "")):
        return None
    obs = Observation.load_npz(data_sec["fname"]).to_resolve_obs().to_double_precision()
    freq = np.asarray(sky.freq, dtype="float64")
    bounds = lh.get("freq_bounds")
    bounds = np.asarray(bounds, dtype="float64") if bounds is not None and freq.size > 1 else None
    R = build_exact_responses(obs, sky.grid, freq, bounds)[0]
    shape2 = tuple(R.domain.shape)[-2:]
    mean = np.mean([np.asarray(sky(x), dtype="float64") for x in samples], axis=0).reshape((-1,) + shape2)
    beam = np.ones((1,) + shape2)
    pb = lh.get("pb_correction")
    if pb:
        opts = {} if pb is True else dict(pb)
        beam = np.asarray(build_primary_beam(sky.grid, freq, obs, freq_bounds=bounds, **opts), dtype="float64")
        beam = beam.reshape((-1,) + shape2)
        mean = mean * beam  # (n_freq or 1, nx, ny), broadcast over the frequencies
    w = np.asarray(obs.weight.val)
    model = R(ift.makeField(R.domain, mean.reshape(R.domain.shape))).val
    d = np.asarray(obs.vis.val)
    # exact chi^2 by baseline length (the model visibilities are there anyway)
    ok = w > 0
    r2 = np.where(ok, np.abs(d - model) ** 2 * w / 2, 0.0)
    uvw = np.asarray(obs.uvw, dtype="float64")
    q = np.hypot(uvw[:, 0], uvw[:, 1])[:, None] * np.asarray(obs.freq, dtype="float64")[None, :] / SPEEDOFLIGHT
    q = np.broadcast_to(q, r2.shape)
    chi2 = float(r2[ok].mean())
    chi2_bins = [float(r2[ok & (q >= lo) & (q < hi)].mean()) if (ok & (q >= lo) & (q < hi)).any() else float("nan")
                 for lo, hi in zip(CHI2_EDGES[:-1], CHI2_EDGES[1:], strict=True)]
    res = R.adjoint(ift.makeField(R.target, (d - model) * w)).val
    res = np.asarray(res, dtype="float64").reshape((-1,) + shape2).sum(axis=0)
    # the dirty beam: a unit point source in the middle of the field (every model frequency), its peak
    delta = np.zeros((mean.shape[0],) + shape2)
    c = (shape2[0] // 2, shape2[1] // 2)
    delta[:, c[0], c[1]] = 1.0
    psf = R.adjoint(ift.makeField(R.target, R(ift.makeField(R.domain, delta.reshape(R.domain.shape))).val * w)).val
    psf = np.asarray(psf, dtype="float64").reshape((-1,) + shape2).sum(axis=0)
    psf_peak = float(psf[c])
    # the core of the dirty beam (pixels above 30 % of its peak, connected to it): a residual source not much larger
    # than this is unresolved, i.e. a point source
    from scipy.ndimage import label

    lbl, _ = label(psf >= 0.3 * psf_peak)
    psf_area = int((lbl == lbl[c]).sum())
    return dict(residual=res, psf_peak=psf_peak, psf_area=psf_area, pb=beam[beam.shape[0] // 2], chi2=chi2,
                chi2_bins=chi2_bins)


def local_sigma(res, window=64, step=16):
    """Local noise level of a residual map: robust MAD in a sliding window, on a coarse grid, interpolated.

    Parameters
    ----------
    res : np.ndarray
        2D residual.
    window, step : int
        Window size and spacing of the coarse grid [px].
    """
    from scipy.interpolate import RegularGridInterpolator

    res = np.asarray(res, dtype="float64")
    nx, ny = res.shape
    cx = np.arange(step // 2, nx, step)
    cy = np.arange(step // 2, ny, step)
    h = window // 2
    coarse = np.empty((cx.size, cy.size))
    for a, i in enumerate(cx):
        for b, j in enumerate(cy):
            w = res[max(i - h, 0): i + h, max(j - h, 0): j + h]
            coarse[a, b] = MAD * np.median(np.abs(w - np.median(w)))
    floor = max(float(np.median(coarse)) * 1e-3, 1e-300)
    coarse = np.maximum(coarse, floor)
    interp = RegularGridInterpolator((cx, cy), coarse, bounds_error=False, fill_value=None)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    return interp(np.stack([np.clip(ii, cx[0], cx[-1]), np.clip(jj, cy[0], cy[-1])], axis=-1))


def residual_peaks(z, thresholds=(5.0, 10.0), inner=0.7, size=7, merge_dist=5.0, avoid=(), dipole_frac=0.5,
                   compact=0.5):
    """Residual candidates and dipoles of a residual in units of its local sigma.

    Parameters
    ----------
    z : np.ndarray
        Residual / local sigma.
    thresholds : (float, float)
        Minimum peak in the inner field (within `inner` of the field radius) and in the outer field.
    size : int
        Size of the window for the local maxima and the dipole search [px], about two beams.
    merge_dist : float
        Peaks within this distance of a position in `avoid` (the candidates of the sky) are left out.
    dipole_frac : float
        A peak with a minimum below ``-dipole_frac * peak`` within `size` is a dipole.
    compact : float
        A peak has to stand out from the median of the ring between `size` / 2 and `size` around it by
        this fraction of its height (no broad patches of residual).

    Returns
    -------
    peaks : list of dict
        ``i``, ``j``, ``sigma`` of the residual candidates, brightest first.
    dipoles : list of dict
        ``i``, ``j`` (positive peak), ``i_neg``, ``j_neg``, ``sigma``, ``sigma_neg``.
    """
    from scipy.ndimage import maximum_filter

    z = np.asarray(z, dtype="float64")
    nx, ny = z.shape
    ci, cj = (nx - 1) / 2, (ny - 1) / 2
    rmax = inner * min(nx, ny) / 2
    lo = min(thresholds)
    loc = np.argwhere((z == maximum_filter(z, size=size)) & (z >= lo))
    avoid = np.asarray([(a[0], a[1]) for a in avoid], dtype="float64").reshape(-1, 2)
    h = size
    peaks, dipoles = [], []
    for i, j in loc:
        s = float(z[i, j])
        thr = thresholds[0] if np.hypot(i - ci, j - cj) <= rmax else thresholds[1]
        if s < thr:
            continue
        if avoid.size and np.min(np.hypot(avoid[:, 0] - i, avoid[:, 1] - j)) <= merge_dist:
            continue
        i0, i1, j0, j1 = max(i - h, 0), min(i + h + 1, nx), max(j - h, 0), min(j + h + 1, ny)
        win = z[i0:i1, j0:j1]
        k = np.unravel_index(np.argmin(win), win.shape)
        if win[k] < -dipole_frac * s:
            dipoles.append(dict(i=int(i), j=int(j), i_neg=int(i0 + k[0]), j_neg=int(j0 + k[1]),
                                sigma=round(s, 1), sigma_neg=round(float(win[k]), 1)))
            continue
        ii, jj = np.mgrid[i0:i1, j0:j1]
        rr = np.hypot(ii - i, jj - j)
        ring = win[(rr > size / 2) & (rr <= size)]
        if ring.size and s - float(np.median(ring)) < compact * s:
            continue
        peaks.append(dict(i=int(i), j=int(j), sigma=round(s, 1)))
    peaks.sort(key=lambda p: -p["sigma"])
    return peaks, dipoles


def flux_estimate(res_file, i, j, r=2):
    """Flux of a point source from its residual peak near pixel (i, j): peak / (dirty beam peak * primary beam).
    None if the file has no dirty beam (older files)."""
    with np.load(res_file) as f:
        if "psf_peak" not in f.files:
            return None
        res = np.asarray(f["residual"], dtype="float64")
        pb = np.asarray(f["pb"], dtype="float64") if "pb" in f.files else np.ones_like(res)
        psf_peak = float(f["psf_peak"])
    win = res[max(i - r, 0): i + r + 1, max(j - r, 0): j + r + 1]
    k = np.unravel_index(np.argmax(win), win.shape)
    ii, jj = max(i - r, 0) + k[0], max(j - r, 0) + k[1]
    if psf_peak <= 0 or win[k] <= 0:
        return None
    return float(win[k] / psf_peak / max(pb[ii, jj], 1e-3))


def beam_area(path):
    """Core area of the dirty beam [px] of a ``{it}_res.npz`` file (0 for older files)."""
    with np.load(path) as f:
        return int(f["psf_area"]) if "psf_area" in f.files else 0


def load_residual(path):
    """Residual / local sigma of a ``{it}_res.npz`` file."""
    with np.load(path) as f:
        return np.asarray(f["residual"], dtype="float64") / np.asarray(f["sigma"], dtype="float64")


def save_residual(path, res, zoom=1, window=64, step=16):
    """Local sigma of a residual and both to ``{it}_res.npz``; returns residual / sigma.

    `res` is the residual, or the dict of ``compute_residual`` (then the dirty beam peak and the primary beam
    are saved as well, for the flux estimate of sources found in the residual)."""
    extra = {}
    if isinstance(res, dict):
        extra = dict(psf_peak=res["psf_peak"], psf_area=res.get("psf_area", 0), pb=np.asarray(res["pb"], dtype="float32"))
        if "chi2" in res:
            extra |= dict(chi2=res["chi2"], chi2_bins=np.asarray(res["chi2_bins"]), chi2_edges=np.asarray(CHI2_EDGES))
        res = res["residual"]
    sigma = local_sigma(res, window=int(window * zoom), step=int(step * zoom))
    glob = MAD * float(np.median(np.abs(res - np.median(res))))
    np.savez_compressed(path, residual=np.asarray(res, dtype="float32"), sigma=np.asarray(sigma, dtype="float32"),
                        sigma_global=glob, zoom=zoom, **extra)
    return res / sigma
