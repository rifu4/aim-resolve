"""Box energy of a single compact component for the component mode of the fast-resolve optimisation.

Within a major the fast energy is ``E(s) = 1/2 ||A(s)||^2`` with the affine response chain
``A(s) = K_n * (P (B s - s_old) - r)`` of the intrinsic sky ``s`` (``P`` the PSF convolution, ``B`` the primary beam,
``K_n`` the noise kernel times the noise-model value, ``s_old`` / ``r`` the old reconstruction / residual data of the
major). With all components but ``c`` fixed, ``s = s_fixed + s_c`` and ``E`` is exactly quadratic in ``s_c``::

    E(s_c) = 1/2 (B s_c)^T C (B s_c) + g^T s_c + const,   C = L^T L,  L(t) = K_n * (P t)  (apparent sky t),
    g = dE/ds_c at s_c = 0 (one evaluation of the full chain, exact).

``s_c`` lives in the component's box, so ``C`` is only needed for displacements within the box: it is probed once
with a delta at the box centre through the real chain (split PSF, noise kernel) and applied as a convolution on a grid
of twice the box size. Exact up to the position dependence of ``C`` within the box (the coarse branch of the split PSF
is not exactly translation invariant; checked by ``check_box_energy``).
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from nifty.re import Gaussian, Likelihood, Model, ShapeWithDtype

from .convolve import PSFConvolve, PSFSplitConvolve, fft_convolve, split_fft_convolve


def apparent_response(sky_response, noise_value):
    """The affine response chain ``A(s, s_old, r)`` of a fast likelihood (``NInvConvolve``) as a function of the
    intrinsic sky image ``s`` (noise model fixed at ``noise_value``) and the primary beam it uses."""
    psf = sky_response.psf_conv
    beam = getattr(psf.sky, "beam", None)
    beam = 1.0 if beam is None else beam
    ker = sky_response.fft_kernel * jnp.asarray(noise_value, dtype=jnp.real(sky_response.fft_kernel).dtype)

    if isinstance(psf, PSFSplitConvolve):
        def conv_psf(t):
            return split_fft_convolve(t, psf.kernel_high, psf.kernel_low, psf.padder_high, psf.padder_low,
                                      psf.slicer_high, psf.slicer_low, psf.downsampler, psf.upsampler)
    elif isinstance(psf, PSFConvolve):
        def conv_psf(t):
            return psf.slicer(fft_convolve(psf.padder(t), psf.fft_kernel))
    else:
        raise NotImplementedError(f"box energy: unsupported PSF convolution {type(psf).__name__}")

    def A(s, s_old=0.0, r=0.0):
        return fft_convolve(conv_psf(beam * s - s_old) - r, ker)

    def L(t):  # linear part, of the apparent sky t
        return fft_convolve(conv_psf(t), ker)

    return A, L, beam


def component_box(comp, pos, margin=0):
    """Bounding box (slices of the last two axes) of a component's footprint on the sky grid."""
    img = np.asarray(comp(pos, map=True))
    nz = np.any(img.reshape(-1, *img.shape[-2:]) != 0, axis=0)
    ii, jj = np.nonzero(nz)
    if ii.size == 0:
        raise ValueError(f"component {getattr(comp, 'prefix', comp)} has no footprint")
    n0, n1 = nz.shape
    return (slice(max(ii.min() - margin, 0), min(ii.max() + 1 + margin, n0)),
            slice(max(jj.min() - margin, 0), min(jj.max() + 1 + margin, n1)))


class BoxEnergy(Likelihood):
    """Fast energy of one component in its box (see the module docstring); a likelihood over the component's free
    latents ``free`` (dict key -> ShapeWithDtype), the other latents of the component fixed at ``fixed``.

    Only energy and metric (Gauss-Newton: ``J^T B C B J``): for MAP / frozen-sample KL minimisation, not for drawing
    samples."""

    comp: Any = dataclasses.field(metadata=dict(static=False))
    fixed: Any = dataclasses.field(metadata=dict(static=False))
    kfft: Any = dataclasses.field(metadata=dict(static=False))
    lin: Any = dataclasses.field(metadata=dict(static=False))
    beam_box: Any = dataclasses.field(metadata=dict(static=False))

    def __init__(self, comp, free, fixed, kfft, lin, beam_box, box):
        self.comp, self.fixed, self.kfft, self.lin, self.beam_box = comp, fixed, kfft, lin, beam_box
        self.box = box
        self.box_shape = lin.shape[-2:]
        super().__init__(domain=free)

    def _sky(self, x):
        return self.comp({**self.fixed, **x}, map=True)[..., self.box[0], self.box[1]]

    def _conv(self, t):
        n0, n1 = self.box_shape
        tp = jnp.zeros(t.shape[:-2] + (2 * n0, 2 * n1), dtype=t.dtype).at[..., :n0, :n1].set(t)
        return jnp.fft.irfft2(jnp.fft.rfft2(tp) * self.kfft, s=(2 * n0, 2 * n1))[..., :n0, :n1]

    def energy(self, primals, **kw):
        s = self._sky(primals)
        bs = self.beam_box * s
        return 0.5 * jnp.sum(bs * self._conv(bs)) + jnp.sum(self.lin * s)

    def metric(self, primals, tangents, **kw):
        _, ds = jax.jvp(self._sky, (primals,), (tangents,))
        _, vjp = jax.vjp(self._sky, primals)
        return vjp(self.beam_box * self._conv(self.beam_box * ds))[0]

    def normalized_residual(self, primals, **kw):
        return jnp.zeros((1,))


def build_box_energy(sky_model, sky_response, comp, pos, free_keys, old_rec, residual_data, noise_value=None,
                     margin=0, parity_average=True):
    """``BoxEnergy`` of component ``comp`` (a model of ``sky_model``) for the free latent keys ``free_keys``, at the
    current mean position ``pos`` (dict of all latents) of the major with old reconstruction / residual data."""
    if noise_value is None:
        noise_value = sky_response.noise_model(pos) if sky_response.noise_model is not None else 1.0
    A, L, beam = apparent_response(sky_response, noise_value)
    box = component_box(comp, pos, margin)
    s_comp = comp(pos, map=True)
    s_fixed = sky_model(pos) - s_comp
    # g = dE/ds_c at s_c = 0, exact through the full chain
    g = jax.grad(lambda s: 0.5 * jnp.sum(A(s_fixed + s, old_rec, residual_data) ** 2))(jnp.zeros_like(s_comp))
    # C probed with a delta at the box centre (apparent sky), cropped to +- (box size - 1)
    n0, n1 = box[0].stop - box[0].start, box[1].stop - box[1].start
    c0, c1 = box[0].start + n0 // 2, box[1].start + n1 // 2
    # averaged over the four parities of the probe position: the coarse branch of the split PSF (2 x 2 averaging)
    # makes C depend on the position relative to the coarse grid
    _, lt = jax.vjp(L, jnp.zeros_like(s_comp))
    h = 0.0
    for o0, o1 in ((0, 0), (0, 1), (1, 0), (1, 1)) if parity_average else ((0, 0),):
        delta = jnp.zeros_like(s_comp).at[..., c0 + o0, c1 + o1].set(1.0)
        h = h + np.roll(np.asarray(lt(L(delta))[0]), (-o0, -o1), axis=(-2, -1))
    h = h / (4 if parity_average else 1)
    N0, N1 = h.shape[-2:]
    win = np.zeros(h.shape[:-2] + (2 * n0 - 1, 2 * n1 - 1))  # C(dx, dy) for |dx| < n0, |dy| < n1 (0 outside the field)
    x0, x1 = max(c0 - (n0 - 1), 0), min(c0 + n0, N0)
    y0, y1 = max(c1 - (n1 - 1), 0), min(c1 + n1, N1)
    win[..., x0 - (c0 - (n0 - 1)):x1 - (c0 - (n0 - 1)), y0 - (c1 - (n1 - 1)):y1 - (c1 - (n1 - 1))] = h[..., x0:x1, y0:y1]
    k = np.zeros(h.shape[:-2] + (2 * n0, 2 * n1))
    k[..., : 2 * n0 - 1, : 2 * n1 - 1] = win
    k = np.roll(k, (-(n0 - 1), -(n1 - 1)), axis=(-2, -1))  # displacement d at index d mod 2n (circular)
    kfft = jnp.fft.rfft2(jnp.asarray(k))
    beam_full = jnp.broadcast_to(beam, s_comp.shape) if np.ndim(beam) else jnp.ones_like(s_comp)
    beam_box = beam_full[..., box[0], box[1]]
    lin = g[..., box[0], box[1]]
    free = {k_: ShapeWithDtype(np.shape(pos[k_]), jnp.result_type(pos[k_])) for k_ in free_keys}
    fixed = {k_: v for k_, v in pos.items() if k_ not in set(free_keys)}
    return BoxEnergy(comp, free, fixed, kfft, lin, beam_box, box)


# %% exact reduced block energy (all fixed components only through the precomputed residual A0)


class BlockResponse(Model):
    """``x -> L(B s_c(x))``: the linear part of the fast response applied to the apparent sky of the block's
    components (``comps``, mapped onto the sky grid) for the free latents ``x``; the components' other latents fixed
    at ``fixed``. All arrays are pytree children (arguments of the jitted functions, no constants)."""

    comps: Any = dataclasses.field(metadata=dict(static=False))
    fixed: Any = dataclasses.field(metadata=dict(static=False))
    psf_conv: Any = dataclasses.field(metadata=dict(static=False))
    kn: Any = dataclasses.field(metadata=dict(static=False))
    beam: Any = dataclasses.field(metadata=dict(static=False))

    def __init__(self, comps, free, fixed, psf_conv, kn, beam):
        self.comps, self.fixed, self.psf_conv, self.kn, self.beam = tuple(comps), fixed, psf_conv, kn, beam
        super().__init__(domain=free)

    def sky(self, x):
        p = {**self.fixed, **(x.tree if hasattr(x, "tree") else x)}
        return sum(c(p, map=True) for c in self.comps)

    def __call__(self, x):
        t = self.beam * self.sky(x)
        psf = self.psf_conv
        if isinstance(psf, PSFSplitConvolve):
            y = split_fft_convolve(t, psf.kernel_high, psf.kernel_low, psf.padder_high, psf.padder_low,
                                   psf.slicer_high, psf.slicer_low, psf.downsampler, psf.upsampler)
        else:
            y = psf.slicer(fft_convolve(psf.padder(t), psf.fft_kernel))
        return fft_convolve(y, self.kn)


def build_block_likelihood(sky_model, sky_response, comps, pos, free_keys, old_rec, residual_data, noise_value=None):
    """Exact fast likelihood of a component block: with all components but ``comps`` fixed at the mean position
    ``pos``, ``A(s_fixed + s_c) = A0 + L(B s_c)``, so the fast energy ``1/2 ||A||^2`` is the Gaussian likelihood with
    data ``-A0`` and model ``x -> L(B s_c(x))`` over the free latents ``free_keys``. ``A0`` (one evaluation of the
    full response chain) contains the fixed components; per evaluation only the block's components and the response
    of their image are computed. Supports energy, metric and samples (nifty ``Gaussian``)."""
    if noise_value is None:
        noise_value = sky_response.noise_model(pos) if sky_response.noise_model is not None else 1.0
    A, _, beam = apparent_response(sky_response, noise_value)
    psf = sky_response.psf_conv
    if not isinstance(psf, PSFSplitConvolve | PSFConvolve):
        raise NotImplementedError(f"reduced block energy: unsupported PSF convolution {type(psf).__name__}")
    s_fixed = sky_model(pos) - sum(c(pos, map=True) for c in comps)
    a0 = A(s_fixed, old_rec, residual_data)
    kn = sky_response.fft_kernel * jnp.asarray(noise_value, dtype=jnp.real(sky_response.fft_kernel).dtype)
    free = {k: ShapeWithDtype(np.shape(pos[k]), jnp.result_type(pos[k])) for k in free_keys}
    fixed = {k: v for k, v in pos.items() if k not in set(free_keys)}
    model = BlockResponse(comps, free, fixed, psf, kn, jnp.asarray(beam))
    return Gaussian(-a0).amend(model)

