"""Reuse of the compiled functions across majors (fast_kl.reuse_structure / rebind_optimize_vi)."""

import jax
import jax.numpy as jnp
import nifty.re as jft
import numpy as np
import pytest
from nifty.re import OptimizeVI

from aim_resolve.fast_resolve.fast_kl import (
    build_likelihood,
    rebind_optimize_vi,
    reuse_structure,
)

jax.config.update("jax_enable_x64", True)
SHP = (6, 6)


class Resp(jft.Model):
    """Toy response with the call signature of NInvConvolve: sky(x) - old, minus the residual data."""

    def __init__(self, shared_init=True):
        self.sky = jft.Model(lambda x: jnp.exp(x["s"]), domain={"s": jft.ShapeWithDtype(SHP, jnp.float64)})
        # without `init` every model built on it gets a new initializer (the `_init` difference of the real models)
        kw = dict(init=self.sky.init) if shared_init else {}
        super().__init__(domain=self.sky.domain, **kw)

    def __call__(self, x, old=0.0, res=0.0):
        return 3.0 * (self.sky(x) - old) - res


def _lh(resp, seed):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    return build_likelihood(resp, jax.random.uniform(k1, SHP), jax.random.normal(k2, SHP))


@pytest.mark.parametrize("shared_init", [True, False])
def test_rebuilt_likelihood_takes_the_first_structure(shared_init):
    resp = Resp(shared_init)
    lh1, lh2 = _lh(resp, 1), _lh(resp, 2)
    same = jax.tree_util.tree_structure(lh1) == jax.tree_util.tree_structure(lh2)
    assert same == shared_init  # without a shared init only the `_init`s differ
    lh2r, diffs = reuse_structure(lh1, lh2)
    assert diffs is None
    assert jax.tree_util.tree_structure(lh2r) == jax.tree_util.tree_structure(lh1)
    x = resp.init(jax.random.PRNGKey(0))
    np.testing.assert_allclose(lh2r(x), lh2(x), rtol=1e-14)
    assert not np.allclose(lh2r(x), lh1(x))  # the new arrays are used, not the old ones


def test_other_static_change_is_not_reused():
    lh1, lh2 = _lh(Resp(), 1), _lh(Resp(), 2)  # different response models
    lh2r, diffs = reuse_structure(lh1, lh2)
    assert lh2r is None and diffs


@pytest.mark.parametrize("shared_init", [True, False])
@pytest.mark.parametrize("jit_steps", [False, True])
def test_rebound_optimize_vi_reuses_the_compiled_kl(jit_steps, shared_init):
    resp = Resp(shared_init)
    lh1, lh2 = _lh(resp, 1), _lh(resp, 2)
    kw = dict(n_total_iterations=None, linear_minimizer_jit=jit_steps, nonlinear_minimizer_jit=jit_steps)
    vi1 = OptimizeVI(lh1, **kw)
    vi2 = rebind_optimize_vi(vi1, reuse_structure(lh1, lh2)[0])
    pos = resp.init(jax.random.PRNGKey(0))
    smp = jft.Samples(pos=pos, samples=jax.tree.map(lambda a: jnp.stack([a, -a]), resp.init(jax.random.PRNGKey(3))))
    v1, _ = vi1.kl_value_and_grad(pos, smp)
    n_compiled = vi1.kl_value_and_grad.func._cache_size()  # (the cache of jit(_kl_vg) is shared by all OptimizeVIs)
    v2, g2 = vi2.kl_value_and_grad(pos, smp)
    assert vi1.kl_value_and_grad.func._cache_size() == n_compiled  # no new compile for the second likelihood
    v2_ref, g2_ref = OptimizeVI(lh2, **kw).kl_value_and_grad(pos, smp)  # a fresh, unshared build
    np.testing.assert_allclose(v2, v2_ref, rtol=1e-12)
    np.testing.assert_allclose(g2["s"], g2_ref["s"], rtol=1e-12)
    assert not np.isclose(v1, v2)
