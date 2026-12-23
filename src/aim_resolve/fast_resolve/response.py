"""Exact interferometric response builders for fast-resolve."""

import functools

import nifty8 as ift
import numpy as np


def frequency_domain(freq, freq_bounds=None):
    """Sky frequency domain of the interferometric response.

    resolve assigns every data channel to the model frequency whose bin
    contains it. By default (`freq_bounds` None) the bins are those of
    ``resolve.IRGSpace``: midpoints between neighbouring model frequencies,
    outer bounds mirrored. With `freq_bounds` the bin bounds are given
    explicitly, which decouples them from the model frequencies (e.g. fixed,
    equal-width bins with the model frequencies at the effective, weighted
    mean frequency of each bin).

    Parameters
    ----------
    freq : np.ndarray
        Model frequencies, strictly ascending.
    freq_bounds : array-like, optional
        Bin bounds, shape ``(freq.size + 1,)``, strictly ascending, with
        ``freq_bounds[k] <= freq[k] <= freq_bounds[k + 1]``.

    Returns
    -------
    resolve.IRGSpace
        Frequency domain whose ``binbounds()`` define the channel binning.
    """
    import resolve as rve

    if freq_bounds is None:
        return rve.IRGSpace(freq)

    freq = np.asarray(freq, dtype="float64")
    bounds = np.asarray(freq_bounds, dtype="float64").reshape(-1)
    if bounds.size != freq.size + 1:
        raise ValueError(f"freq_bounds needs {freq.size + 1} entries, got {bounds.size}")
    if np.any(np.diff(bounds) <= 0) or np.any(freq < bounds[:-1]) or np.any(freq > bounds[1:]):
        raise ValueError("freq_bounds must be ascending and contain each model frequency in its bin")
    return _bounded_irg_space()(freq, bounds)


@functools.cache
def _bounded_irg_space():
    """``resolve.IRGSpace`` with explicit bin bounds (class created once, on
    first use, so resolve is only imported when needed)."""
    import resolve as rve

    class BoundedIRGSpace(rve.IRGSpace):
        _needed_for_hash = ["_coordinates", "_binbounds"]

        def __init__(self, coordinates, binbounds):
            super().__init__(coordinates)
            self._binbounds = tuple(np.asarray(binbounds, dtype="float64"))

        def __repr__(self):
            return f"BoundedIRGSpace(coordinates={self._coordinates}, binbounds={self._binbounds})"

        def binbounds(self):
            return np.array(self._binbounds)

    return BoundedIRGSpace


def build_exact_responses(
    observation,
    grid,
    freq=None,
    freq_bounds=None,
    nthreads=24,
):
    """Build exact RNR response operators for fast-resolve.

    Constructs both the normal and padded (2x) interferometric response
    operators together with their corresponding RNR products.

    Parameters
    ----------
    observation : Observation
        Radio observation data.
    grid : SignalGrid
        Spatial grid of the sky model.
    freq : np.ndarray, optional
        Frequency array. Default is ``np.ones((1,))``.
    freq_bounds : array-like, optional
        Explicit channel-bin bounds for the model frequencies (see
        `frequency_domain`). Default is None (resolve's midpoint bins).
    nthreads : int, optional
        Threads of the wgridder (CPU). Default is 24 (the account's CPU quota; parallel runs share it).

    Returns
    -------
    R : Operator
        Normal-grid interferometric response.
    R_l : Operator
        Padded (2x) interferometric response.
    RNR : Operator
        Normal-grid RNR product.
    RNR_l : Operator
        Padded RNR product.
    """
    if freq is None:
        freq = np.ones((1,))
    import resolve as rve

    sdom = ift.RGSpace(grid.shape, distances=grid.dis / grid.fac)
    if freq.size > 1:
        inside = (freq >= observation.freq.min()) & (freq <= observation.freq.max())
        if freq_bounds is not None and not np.all(inside):
            raise ValueError("with freq_bounds all model frequencies must lie within the data frequencies")
        freq = freq[inside]
    fdom = frequency_domain(freq, freq_bounds if freq.size > 1 else None)
    sky_dom = rve.default_sky_domain(sdom=sdom, fdom=fdom)
    R = rve.InterferometryResponse(
        observation, sky_dom, True, 1e-9, verbosity=0, nthreads=nthreads
    )

    sdom_l = ift.RGSpace(tuple(2 * s for s in grid.shape), distances=sdom.distances)
    sky_dom_l = rve.default_sky_domain(sdom=sdom_l, fdom=fdom)
    R_l = rve.InterferometryResponse(
        observation, sky_dom_l, True, 1e-9, verbosity=0, nthreads=nthreads
    )

    if freq.size > 1:
        dch_l = ift.DomainChangerAndReshaper(R_l.domain[2:], R_l.domain)
        dch = ift.DomainChangerAndReshaper(R.domain[2:], R.domain)
    else:
        dch_l = ift.DomainChangerAndReshaper(R_l.domain[3], R_l.domain)
        dch = ift.DomainChangerAndReshaper(R.domain[3], R.domain)

    R_l = R_l @ dch_l
    R = R @ dch

    N_inv = ift.DiagonalOperator(observation.weight)
    RNR = R.adjoint @ N_inv @ R
    RNR_l = R_l.adjoint @ N_inv @ R_l

    return R, R_l, RNR, RNR_l


def apply_exact_response(RNR, val):
    """Apply the exact RNR response to a sky array.

    Parameters
    ----------
    RNR : Operator
        RNR operator.
    val : np.ndarray
        Sky value array.

    Returns
    -------
    np.ndarray
        Response-applied array.
    """
    return RNR(ift.makeField(RNR.domain, np.array(val))).val


class PaddedRNR:
    """Exact padded RNR for a sky on the normal grid.

    The sky is zero-padded centrally to the 2x padded grid (the field at
    the centre, as the padded response sees it) and ``RNR_l`` is applied:
    the residual of a padded fast likelihood (``KernelConvolve`` with
    ``padded``). Usable with ``apply_exact_response``.

    Parameters
    ----------
    RNR : Operator
        Normal-grid RNR operator (defines the domain).
    RNR_l : Operator
        Padded RNR operator.
    """

    def __init__(self, RNR, RNR_l):
        self.domain = RNR.domain
        self.target = RNR_l.target
        self.RNR_l = RNR_l

    def __call__(self, x):
        val = np.asarray(x.val)
        pad = [(0, 0)] * (val.ndim - 2) + [(s // 2, s - s // 2) for s in val.shape[-2:]]
        return self.RNR_l(ift.makeField(self.RNR_l.domain, np.pad(val, pad)))


class ChannelResidual:
    """Exact dirty image of the sky evaluated per data channel.

    The model has one image per frequency bin, the data one sky per channel.
    Within a bin the sky is extrapolated from the bin image with the local
    spectral slope of the model cube, ``s_k (nu / nu_k)^a_k``, and multiplied
    by the primary beam of the channel. Used instead of ``RNR`` in the
    residual of a major iteration, the inner fit (bins) stays as it is, but
    its fixed point is the optimum of the per-channel likelihood.

    Parameters
    ----------
    obs : resolve.Observation
        Radio observation (double precision).
    grid : SignalGrid
        Spatial grid of the sky model.
    freq : array-like
        Model frequencies [Hz], ascending.
    freq_bounds : array-like, optional
        Explicit channel-bin bounds (see ``frequency_domain``).
    R_adjoint : Operator or None
        Response whose adjoint gives the dirty image (the binned ``R``); None
        if only per-channel responses are needed.
    nthreads : int, optional
        Threads of the per-channel responses. Default is 24.
    chunk : int, optional
        Channels per adjoint gridder call (memory: rows x chunk complex values).
        Default is 16.

    Notes
    -----
    Memory: only the uvw coordinates, the channel frequencies and the weights
    of ``obs`` are kept (the weights as a reference, shared with the ``N_inv``
    of the RNR operators), not the visibilities, which are freed once the
    dirty image of the likelihood is built. ``__call__`` works on chunks of
    channels of one bin (model visibilities per channel, weighting, one
    adjoint per chunk, summed into the bin), so it never holds the full
    (row, channel) array: R^+ of a bin is the sum of R^+ over its channels,
    so the result equals the binned adjoint up to rounding and the gridder
    accuracy (epsilon 1e-9; measured: 1e-10 relative).
    """

    def __init__(self, obs, grid, freq, R_adjoint, freq_bounds=None, nthreads=24, chunk=16):
        self.chunk = int(chunk)
        self.grid = grid
        self.freq = np.asarray(freq, dtype="float64")
        self.nthreads = nthreads
        bounds = frequency_domain(self.freq, freq_bounds).binbounds()
        self.nu = np.asarray(obs.freq, dtype="float64")
        self.chan_bin = np.clip(np.searchsorted(bounds, self.nu, side="right") - 1, 0, self.freq.size - 1)
        if obs.vis.shape[0] != 1:
            raise ValueError("ChannelResidual needs Stokes-I data (one polarization).")
        self.uvw = np.asarray(obs.uvw, dtype="float64")
        self.weight = obs.weight.val[0]  # (row, channel), a view of the observation's weights
        self.nrow = self.weight.shape[0]
        # spatial domains: of the model sky (forward) and of the dirty image (adjoint, e.g. the padded grid of R_l)
        self.sdom = ift.RGSpace(self.grid.shape, distances=self.grid.dis / self.grid.fac)
        self.sdom_adj = self.sdom if R_adjoint is None else R_adjoint.domain[-1]
        self.out_shape = (self.freq.size,) + self.sdom_adj.shape

    def _single(self, sdom, nu):
        """Response of the channel(s) at ``nu`` (scalar or array) on ``sdom``: image -> (row, len(nu))."""
        from resolve.response import SingleResponse

        return SingleResponse(sdom, self.uvw, np.atleast_1d(np.asarray(nu, dtype="float64")), do_wgridding=True,
                              epsilon=1e-9, nthreads=self.nthreads)

    def _channel_sky(self, sky, slope, c):
        from .beam import build_primary_beam

        nu, k = self.nu[c], self.chan_bin[c]
        s_c = sky[k] * (nu / self.freq[k]) ** slope[k]
        return s_c * np.asarray(build_primary_beam(self.grid, [nu], channel_average=False), dtype="float64")

    def _prepare(self, sky):
        sky = np.asarray(sky, dtype="float64")
        return sky, np.gradient(np.log(np.clip(sky, 1e-300, None)), np.log(self.freq), axis=0)

    def predict(self, sky, channels=None):
        """Model visibilities (row, channel) of the intrinsic sky cube ``sky`` (all or the given channels)."""
        sky, slope = self._prepare(sky)
        channels = range(self.nu.size) if channels is None else list(channels)
        vis = np.zeros((self.nrow, len(channels)), dtype="complex128")
        for i, c in enumerate(channels):
            R = self._single(self.sdom, self.nu[c])
            vis[:, i] = np.asarray(R(ift.makeField(R.domain, self._channel_sky(sky, slope, c))).val).reshape(-1)
        return vis

    def __call__(self, sky, chunk=None):
        """Dirty image ``R^+ N^-1 R(sky per channel)`` on the bins of ``R``.

        Model visibilities per channel (each channel has its own sky); the
        adjoint for chunks of up to ``chunk`` channels of the same bin in one
        gridder call (memory: rows x chunk complex values, ~1.2 GB for the
        full 961-1503 MHz data and chunk 16).
        """
        chunk = chunk or self.chunk
        sky, slope = self._prepare(sky)
        out = np.zeros(self.out_shape, dtype="float64")
        for k in range(self.freq.size):
            chans = np.flatnonzero(self.chan_bin == k)
            for i0 in range(0, chans.size, chunk):
                cc = chans[i0 : i0 + chunk]
                v = np.empty((self.nrow, cc.size), dtype="complex128")
                for j, c in enumerate(cc):
                    R = self._single(self.sdom, self.nu[c])
                    v[:, j] = np.asarray(R(ift.makeField(R.domain, self._channel_sky(sky, slope, c))).val).reshape(-1)
                v *= self.weight[:, cc]
                Ra = self._single(self.sdom_adj, self.nu[cc])
                out[k] += np.asarray(Ra.adjoint(ift.makeField(Ra.target, v)).val)
        return out
