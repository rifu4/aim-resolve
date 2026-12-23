"""Single-precision FFT convolutions (fast_resolve.convolve.set_conv_precision / fft_convolve)."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from aim_resolve.fast_resolve.convolve import fft_convolve, set_conv_precision

jax.config.update("jax_enable_x64", True)


def _kernel(shape, seed=0):
    k = jax.random.normal(jax.random.PRNGKey(seed), shape) * jnp.exp(-jnp.arange(shape[-1]) / 4.0)
    return jnp.fft.fftn(k, axes=(-2, -1))


def test_float32_convolution_close_to_float64():
    x = jax.random.normal(jax.random.PRNGKey(1), (3, 64, 64))
    k64 = _kernel((3, 64, 64))
    y64 = fft_convolve(x, k64)
    y32 = fft_convolve(x, k64.astype(jnp.complex64))
    assert y32.dtype == jnp.float64  # result in the input's precision
    rel = float(jnp.linalg.norm(y32 - y64) / jnp.linalg.norm(y64))
    assert 1e-9 < rel < 1e-5


def test_float32_convolution_transposes():
    x = jax.random.normal(jax.random.PRNGKey(2), (2, 32, 32))
    y = jax.random.normal(jax.random.PRNGKey(3), (2, 32, 32))
    k = _kernel((2, 32, 32), 4).astype(jnp.complex64)
    A = lambda v: fft_convolve(v, k)  # noqa: E731
    At = jax.linear_transpose(A, x)
    lhs, rhs = jnp.vdot(y, A(x)), jnp.vdot(At(y)[0], x)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-5)


def test_set_conv_precision_casts_the_kernels():
    psf = SimpleNamespace(kernel_high=_kernel((2, 8, 8)), kernel_low=_kernel((2, 4, 4)))
    resp = SimpleNamespace(fft_kernel=jnp.ones((2, 8, 8)), psf_conv=psf)
    set_conv_precision(resp, "float32")
    assert resp.fft_kernel.dtype == jnp.float32
    assert psf.kernel_high.dtype == jnp.complex64 and psf.kernel_low.dtype == jnp.complex64
    set_conv_precision(resp, "float64")
    assert resp.fft_kernel.dtype == jnp.float64 and psf.kernel_high.dtype == jnp.complex128
