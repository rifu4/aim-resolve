"""FFT-based convolution operators for fast-resolve likelihood evaluation."""

import dataclasses
import os
import pickle
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import vmap
from jax.lax import dynamic_slice
from jax.numpy.fft import fftn, ifftn
from jax.scipy.ndimage import map_coordinates
from nifty.re import Model, Vector

from ..model.grid import SignalGrid
from ..model.map import downsample, upsample
from ..model.noise import NoiseModel
from ..optimize.samples import domain_tree, model_init
from .kernel import build_n_inv_kernel, build_psf_kernel


class PSFConvolve(Model):
    """Convolution with the PSF kernel using FFTs.

    Use the ``build`` class method to create an instance.

    Parameters
    ----------
    sky : Model
        Sky model providing the signal to convolve.
    psf_kernel : np.ndarray
        Pre-computed PSF kernel array.
    """

    # sub-models as pytree children (static=False): their arrays (kernels, beam, masks) are arguments of the
    # jitted functions, not compile-time constants
    sky: Any = dataclasses.field(metadata=dict(static=False))
    fft_kernel: Any = dataclasses.field(metadata=dict(static=False))

    def __init__(self, sky, psf_kernel):
        self.sky = sky
        self.grid = sky.grid
        self.fft_kernel = build_fft_kernel(psf_kernel, psf_kernel.shape, self.grid.dvol)
        print("psf kernel shape:", self.fft_kernel.shape)
        self.padder = build_padder(self.sky.target.shape, self.fft_kernel.shape)
        self.slicer = build_slicer(
            tuple(k // 2 for k in psf_kernel.shape), self.sky.target.shape
        )
        super().__init__(domain=sky.domain, init=sky.init)

    def __call__(self, x, old_rec=0):
        # TODO: set old_rec to static and add to init (similar to fft-kernel) to avoid recompilation when it changes
        res = self.sky(x) - old_rec
        res = self.padder(res)
        res = fft_convolve(res, self.fft_kernel)
        res = self.slicer(res)
        return res

    @classmethod
    def build(cls, *, sky, RNR_l, psf_kernel_fn="", split=None):
        """Build a PSF convolution operator.

        Loads or creates the PSF kernel and optionally applies
        kernel-splitting for a hybrid high/low-resolution scheme.

        Parameters
        ----------
        sky : Model
            Sky model whose target shape defines the kernel grid.
        RNR_l : Operator
            Padded RNR operator used to compute the kernel (when no
            cached file is available).
        psf_kernel_fn : str, optional
            Path to load/save the PSF kernel. Default is ``''``.
        split : dict, optional
            Kernel-splitting parameters (``size`` and ``factor``). An
            empty dict disables splitting. Default is ``{}``.

        Returns
        -------
        PSFConvolve or PSFSplitConvolve
            The constructed convolution operator.

        Raises
        ------
        ValueError
            If the cached kernel shape does not match the expected shape.
        """
        if split is None:
            split = {}
        if os.path.isfile(psf_kernel_fn):
            with open(psf_kernel_fn, "rb") as f:
                psf_kernel = pickle.load(f)
        else:
            psf_kernel = build_psf_kernel(RNR_l)
            if psf_kernel_fn:
                with open(psf_kernel_fn, "wb") as f:
                    pickle.dump(psf_kernel, f)

        rk_shape = sky.target.shape[:-2] + tuple(s * 2 for s in sky.target.shape[-2:])
        if psf_kernel.shape != rk_shape:
            raise ValueError(
                f"psf kernel has wrong shape, expected {rk_shape}, got {psf_kernel.shape}."
            )

        if split:
            return PSFSplitConvolve(sky, psf_kernel, **split)
        else:
            return cls(sky, psf_kernel)


class PSFSplitConvolve(Model):
    """Hybrid high/low-resolution PSF convolution with kernel-splitting.

    Created via ``PSFConvolve.build`` when *split* parameters are given.

    Parameters
    ----------
    sky : Model
        Sky model providing the signal to convolve.
    psf_kernel : np.ndarray
        Full PSF kernel (split internally).
    size : int
        High-resolution kernel crop size.
    factor : int
        Down-sampling factor for the low-resolution part.
    """

    # sub-models as pytree children (static=False): their arrays (kernels, beam, masks) are arguments of the
    # jitted functions, not compile-time constants
    sky: Any = dataclasses.field(metadata=dict(static=False))
    kernel_high: Any = dataclasses.field(metadata=dict(static=False))
    kernel_low: Any = dataclasses.field(metadata=dict(static=False))

    def __init__(self, sky, psf_kernel, *, size, factor):
        self.sky = sky
        self.grid = sky.grid
        self.size = size
        self.factor = factor
        self.kernel_high, self.kernel_low = build_split_kernel(
            psf_kernel, self.grid.shape, self.size, self.factor, self.grid.dvol
        )
        print("split psf kernel shapes:", self.kernel_high.shape, self.kernel_low.shape)

        shape_high = (sky.freq.size,) + self.grid.shape
        self.padder_high = build_padder(shape_high, self.kernel_high.shape)
        self.slicer_high = build_slicer((self.size // 2,) * 2, shape_high)

        shape_low = (sky.freq.size,) + tuple(s // self.factor for s in self.grid.shape)
        self.padder_low = build_padder(shape_low, self.kernel_low.shape)
        self.slicer_low = build_slicer(
            tuple(k * (self.factor - 1) // (2 * self.factor) for k in psf_kernel.shape),
            shape_low,
        )
        self.downsampler = basic_downsampler(self.grid.shape, self.factor, order=0)
        self.upsampler = basic_upsampler(shape_low, self.factor, order=0)

        super().__init__(domain=sky.domain, init=sky.init)

    def __call__(self, x, old_rec=0):
        res = self.sky(x) - old_rec
        res = split_fft_convolve(
            res,
            self.kernel_high,
            self.kernel_low,
            self.padder_high,
            self.padder_low,
            self.slicer_high,
            self.slicer_low,
            self.downsampler,
            self.upsampler,
        )
        return res


class KernelConvolve(Model):
    """Circular convolution with the inverse-noise kernel in place of the PSF.

    Created via ``NInvConvolve.build`` with ``psf_conv=None``. With the PSF
    replaced by the noise kernel ``K``, the fast energy
    ``0.5 ||K^-1/2 (K (s - old_rec) - res_data)||^2`` has the exact linear
    term ``-(s - old_rec) . res_data``, so the fixed point of the major
    iterations is the optimum of the exact likelihood; ``K`` only
    approximates the curvature.

    With ``padded`` the kernel lives on the 2x padded grid: the sky is
    zero-padded centrally (the layout of the padded exact response), so
    the convolution has no wrap-around within the field, and the
    residual data must be given on the padded grid as well.

    Parameters
    ----------
    sky : Model
        Sky model providing the signal to convolve.
    n_inv_kernel : np.ndarray
        Fourier-space inverse-noise kernel of the sky's target shape
        (``padded``: of the padded shape).
    padded : bool, optional
        Kernel on the 2x padded grid. Default is ``False``.
    """

    # sub-models as pytree children (static=False): their arrays (kernels, beam, masks) are arguments of the
    # jitted functions, not compile-time constants
    sky: Any = dataclasses.field(metadata=dict(static=False))
    fft_kernel: Any = dataclasses.field(metadata=dict(static=False))

    def __init__(self, sky, n_inv_kernel, padded=False):
        self.sky = sky
        self.grid = sky.grid
        self.fft_kernel = jnp.asarray(n_inv_kernel)
        shp = sky.target.shape
        self.pad_width = [(0, 0)] * (len(shp) - 2) + [(s // 2, s - s // 2) for s in shp[-2:]] if padded else None
        print("psf from the n inv kernel, shape:", self.fft_kernel.shape)
        super().__init__(domain=sky.domain, init=sky.init)

    def __call__(self, x, old_rec=0):
        res = self.sky(x) - old_rec
        if self.pad_width is not None:
            res = jnp.pad(res, self.pad_width)
        return fft_convolve(res, self.fft_kernel)


class NInvConvolve(Model):
    """Convolution with the inverse-noise kernel using FFTs.

    Use the ``build`` class method to create an instance.

    Parameters
    ----------
    psf_conv : PSFConvolve or PSFSplitConvolve
        PSF convolution model.
    n_inv_kernel : np.ndarray
        Pre-computed inverse-noise kernel.
    noise_model : NoiseModel
        Learnable noise scaling model.
    """

    # sub-models as pytree children (static=False): their arrays (kernels, beam, masks) are arguments of the
    # jitted functions, not compile-time constants
    psf_conv: Any = dataclasses.field(metadata=dict(static=False))
    noise_model: Any = dataclasses.field(metadata=dict(static=False))
    fft_kernel: Any = dataclasses.field(metadata=dict(static=False))

    def __init__(self, psf_conv, n_inv_kernel, noise_model):
        self.psf_conv = psf_conv
        self.grid = psf_conv.grid
        self.fft_kernel = 1.0 / jnp.sqrt(n_inv_kernel)
        print("n inv kernel shape:", self.fft_kernel.shape)
        self.noise_model = noise_model
        super().__init__(
            domain=Vector(domain_tree((self.psf_conv, self.noise_model), error=False)),
            init=model_init((self.psf_conv, self.noise_model), error=False),
        )

    def __call__(self, x, old_rec=0, res_data=0):
        res = self.psf_conv(x, old_rec) - res_data
        ker = self.fft_kernel * jnp.asarray(self.noise_model(x), dtype=jnp.real(self.fft_kernel).dtype)
        res = fft_convolve(res, ker)
        return res

    @classmethod
    def build(cls, *, psf_conv, RNR, n_inv_kernel_fn="", noise=None, sky=None, padded=False):
        """Build an inverse-noise convolution operator.

        Loads or creates the inverse-noise kernel and wraps it together
        with a ``NoiseModel``.

        Parameters
        ----------
        psf_conv : PSFConvolve or PSFSplitConvolve or None
            PSF convolution model. None: the noise kernel is used as the
            PSF as well (``KernelConvolve`` of *sky*).
        RNR : Operator
            RNR operator for kernel construction (when no cached file
            is available).
        n_inv_kernel_fn : str, optional
            Path to load/save the noise kernel. Default is ``''``.
        noise : dict or None, optional
            Noise configuration forwarded to ``NoiseModel.build``.
        sky : Model, optional
            Sky model (apparent sky) for ``psf_conv=None``.
        padded : bool, optional
            With ``psf_conv=None``: kernel on the 2x padded grid (*RNR* is
            then the padded RNR). Default is ``False``.

        Returns
        -------
        NInvConvolve
            The constructed noise convolution operator.

        Raises
        ------
        ValueError
            If the cached kernel shape does not match the expected shape.
        """
        if os.path.isfile(n_inv_kernel_fn):
            with open(n_inv_kernel_fn, "rb") as f:
                n_inv_kernel = pickle.load(f)
        else:
            n_inv_kernel = build_n_inv_kernel(RNR, 1e-3)
            if n_inv_kernel_fn:
                with open(n_inv_kernel_fn, "wb") as f:
                    pickle.dump(n_inv_kernel, f)

        nk_shape = (sky if psf_conv is None else psf_conv).target.shape
        if psf_conv is None and padded:
            nk_shape = nk_shape[:-2] + tuple(2 * s for s in nk_shape[-2:])
        if n_inv_kernel.shape != nk_shape:
            raise ValueError(
                f"n inv kernel has wrong shape, expected {nk_shape}, got {n_inv_kernel.shape}."
            )
        if psf_conv is None:
            psf_conv = KernelConvolve(sky, n_inv_kernel, padded)

        noise_model = NoiseModel.build(shape=psf_conv.target.shape, **noise)

        return cls(psf_conv, n_inv_kernel, noise_model)


def fft_convolve_2d(x, kernel):
    """Convolve a single 2-D image with a 2-D kernel via FFT."""
    return ifftn(kernel * fftn(x)).real


def fft_convolve(x, kernel):
    """Perform FFT convolution on 2-D or 3-D arrays.

    Parameters
    ----------
    x : jnp.ndarray
        Input array of shape (H, W) or (N, H, W).
    kernel : jnp.ndarray
        Convolution kernel of shape (H_k, W_k) or (N, H_k, W_k).

    Returns
    -------
    jnp.ndarray
        Convolved array of the same shape as *x*.
    """
    # kernel in single precision (``set_conv_precision``): the FFTs in float32, the result in the input's precision
    out_dtype = x.dtype
    if kernel.dtype in (jnp.complex64, jnp.float32):
        x = x.astype(jnp.float32)
    if x.ndim == 2 and kernel.ndim == 2:
        return fft_convolve_2d(x, kernel).astype(out_dtype)
    elif x.ndim == 3 and kernel.ndim == 3 and x.shape[0] == kernel.shape[0]:
        return vmap(fft_convolve_2d, in_axes=(0, 0))(x, kernel).astype(out_dtype)
    else:
        raise ValueError(
            "Input and kernel must be either 2-D or 3-D with matching leading dimension."
        )


def split_fft_convolve(
    x,
    kernel_high,
    kernel_low,
    padder_high,
    padder_low,
    slicer_high,
    slicer_low,
    downsampler,
    upsampler,
):
    """Perform a split high/low-resolution FFT convolution.

    Parameters
    ----------
    x : jnp.ndarray
        Input signal array.
    kernel_high : jnp.ndarray
        High-resolution FFT kernel.
    kernel_low : jnp.ndarray
        Low-resolution FFT kernel.
    padder_high, padder_low : callable
        Padding functions for each resolution.
    slicer_high, slicer_low : callable
        Slicing functions to crop the results.
    downsampler, upsampler : callable
        Down- and up-sampling functions of the low-resolution branch.

    Returns
    -------
    jnp.ndarray
        Combined convolution result.
    """
    if x.ndim == 2:
        x = x[None, :, :]

    x_high = padder_high(x)
    x_high = fft_convolve(x_high, kernel_high)
    x_high = slicer_high(x_high)

    x_low = padder_low(downsampler(x))
    x_low = fft_convolve(x_low, kernel_low)
    x_low = upsampler(slicer_low(x_low))

    return jnp.squeeze(x_high + x_low)


def build_padder(in_shape, out_shape):
    """Return a zero-padding function from *in_shape* to *out_shape*."""
    p_h, p_w = (o - i for i, o in zip(in_shape[-2:], out_shape[-2:], strict=False))
    pad_width = [(0, 0)] * (len(in_shape) - 2) + [(0, p_h), (0, p_w)]
    return lambda x: jnp.pad(x, pad_width)


def build_slicer(start_indices, out_shape):
    """Return a slicing function that extracts *out_shape* from a padded array."""
    start_indices = (0,) * (len(out_shape) - 2) + start_indices[-2:]
    return lambda x: dynamic_slice(x, start_indices, out_shape)


def build_fft_kernel(kernel, shape, dvol=1.0):
    """Build an FFT-space kernel from a spatial-domain kernel.

    Parameters
    ----------
    kernel : np.ndarray
        Spatial-domain kernel array.
    shape : tuple of int
        Desired shape of the FFT-space kernel (must be compatible with *kernel*).
    dvol : float, optional
        Volume element scaling factor. Default is 1.0.

    Returns
    -------
    jnp.ndarray
        FFT-space kernel array of shape *shape*.
    """
    return jnp.fft.fftn(kernel, shape[-2:], axes=(-2, -1)) * dvol


def build_split_kernel(kernel, shape, size, factor, dvol=1.0):
    """Split a PSF kernel into high- and low-resolution FFT kernels.

    Parameters
    ----------
    kernel : np.ndarray
        Full spatial-domain PSF kernel.
    shape : tuple of int
        Spatial shape of the sky model.
    size : int
        Crop size for the high-resolution kernel.
    factor : int
        Down-sampling factor for the low-resolution kernel.
    dvol : float, optional
        Volume element scaling. Default is 1.0.

    Returns
    -------
    kernel_high : jnp.ndarray
        FFT-space high-resolution kernel.
    kernel_low : jnp.ndarray
        FFT-space low-resolution kernel.
    """
    kernel = kernel[None] if kernel.ndim == 2 else kernel
    n_freq = kernel.shape[0]
    slices = (slice(0, n_freq),)
    slices += tuple(
        slice(k // 2 - size // 2, k // 2 + size // 2) for k in kernel.shape[-2:]
    )

    # high-res kernel
    fshape_high = (n_freq,) + tuple(s + size for s in shape)
    kernel_high = np.array(kernel[slices])
    kernel_high = build_fft_kernel(kernel_high, fshape_high, dvol)

    # low-res kernel
    fshape_low = (n_freq,) + tuple(k // factor for k in kernel.shape[-2:])
    kernel_low = np.array(kernel.copy())
    kernel_low[slices] = 0
    # The low-res tap at the kernel centre k // 2 // factor stands for offset 0, so
    # its block of `factor` fine pixels must be centred on offset 0. Blocks start at
    # multiples of `factor`, i.e. at the centre pixel itself, so shift the kernel by
    # (factor - 1) // 2 pixels (zero-filled) before averaging; otherwise the
    # low-res part is displaced by -(factor - 1) / 2 fine pixels.
    shift = (factor - 1) // 2
    if shift:
        shifted = np.zeros_like(kernel_low)
        shifted[..., shift:, shift:] = kernel_low[..., :-shift, :-shift]
        kernel_low = shifted
    kernel_low = basic_downsampler(kernel_low.shape, factor)(kernel_low)
    kernel_low = build_fft_kernel(kernel_low, fshape_low, dvol * (factor**2))

    return kernel_high, kernel_low


def basic_upsampler(in_shape, factor, order=0):
    return lambda x: upsample(x, factor)


def basic_downsampler(in_shape, factor, order=0):
    return lambda x: downsample(x, factor)


def map_coordinates_nd(array, coords, order):
    if array.ndim == 2:
        return map_coordinates(array, coords, order=order)
    flat = array.reshape((-1,) + array.shape[-2:])
    out = vmap(lambda a: map_coordinates(a, coords, order=order))(flat)
    return out.reshape(array.shape[:-2] + coords.shape[1:])


def get_relative_coords(in_shape, in_cen, factor, out_coords):
    out_coords_T = out_coords.T.reshape(-1, 2)
    out_coords_T -= in_cen
    out_coords_T *= factor
    out_coords_T += 0.5 * (jnp.array(in_shape) - 1)
    out_coords = out_coords_T.reshape(out_coords.T.shape).T
    return out_coords


def build_upsampler(in_shape, factor, order=0):
    spatial_shape = in_shape[-2:]
    in_grid = SignalGrid(spatial_shape)
    out_grid = in_grid.refine(factor)
    coords = get_relative_coords(
        spatial_shape, in_grid.cen, in_grid.factor, out_grid.coords
    )
    return lambda x: map_coordinates_nd(x, coords, order)


def build_downsampler(in_shape, factor, order=0):
    spatial_shape = in_shape[-2:]
    if any(s % factor != 0 for s in spatial_shape):
        raise ValueError(
            f"Input shape {spatial_shape} is not divisible by factor {factor}."
        )
    in_grid = SignalGrid(tuple(s // factor for s in spatial_shape), factor=factor)
    out_grid = in_grid.coarsen(factor)
    coords = get_relative_coords(
        spatial_shape, in_grid.cen, in_grid.factor, out_grid.coords
    )
    return lambda x: map_coordinates_nd(x, coords, order)


def set_conv_precision(model, dtype="float64"):
    """Store the FFT kernels of a fast-resolve response model in single or double precision.

    With ``dtype`` ``'float32'`` the FFT convolutions of ``fft_convolve`` run in single precision (about 2.5x faster
    on the GPU for the 3072 px, 8-frequency kernels, half the kernel memory; relative error of a convolution ~1e-6),
    everything else (sky model, residuals, energies, CG) stays in double precision. Works in place on
    ``NInvConvolve`` and the PSF / kernel convolutions below it; returns the model.

    Not suitable for the MF reconstructions so far: in the 2 deg synthetic test (Nov 2026) float32 was ~25 % faster
    per major, but the convolution error (~1e-6 of the largest values) biased the faint emission at a dynamic range
    of ~1e5 (ln I0 rms error 0.53 for the background and 0.17 for O0 after 14 majors, vs. 0.06 / 0.02 in float64).
    Keep float64 unless a mixed-precision scheme keeps the faint part exact.
    """
    single = str(dtype) in ("float32", "single")
    if not single and str(dtype) not in ("float64", "double"):
        raise ValueError(f"conv dtype must be 'float32' or 'float64', got {dtype!r}")

    def cast(a):
        a = jnp.asarray(a)
        if jnp.iscomplexobj(a):
            return a.astype(jnp.complex64 if single else jnp.complex128)
        return a.astype(jnp.float32 if single else jnp.float64)

    for m in (model, getattr(model, "psf_conv", None)):
        if m is None:
            continue
        for att in ("fft_kernel", "kernel_high", "kernel_low"):
            if hasattr(m, att):
                setattr(m, att, cast(getattr(m, att)))
    return model

