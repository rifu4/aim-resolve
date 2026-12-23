"""Component mode of the fast-resolve optimisation: `n_minor_iterations` as a dict (components, parameters)."""

import jax
import jax.numpy as jnp
import nifty.re as jft
import nifty8 as ift
import numpy as np
import pytest

from aim_resolve.fast_resolve.fast_kl import block_fixed_keys, fast_optimize_kl
from aim_resolve.optimize.opt_config import OptimizeKLConfig, parse_component_blocks

jax.config.update("jax_enable_x64", True)

# %% parser


def test_parse_per_major_with_groups_and_joint_phases():
    comps, params = parse_component_blocks(
        {"components": "2*[[joint]] + 2*[[o0, o1, [p0, t0, t1], joint]] + 1*[[joint]]",
         "parameters": "2*[[]] + 2*[[alpha, beta, dev]] + 1*[[]]"}, 5)
    assert [len(c) for c in comps] == [1, 1, 4, 4, 1]
    assert comps[2] == [("o0",), ("o1",), ("p0", "t0", "t1"), ("joint",)]
    assert params[2] == [("alpha", "beta", "dev")] * 4
    assert params[0] == [()]


def test_parse_flat_lists_apply_to_every_major():
    comps, params = parse_component_blocks({"components": ["o1", "joint"], "parameters": ["beta"]}, 3)
    assert comps == [[("o1",), ("joint",)]] * 3
    assert params == [[("beta",), ("beta",)]] * 3
    comps, params = parse_component_blocks({"components": [["o0", "joint"]]}, 2)  # per-major list, last repeated
    assert comps == [[("o0",), ("joint",)]] * 2 and params == [[(), ()]] * 2


@pytest.mark.parametrize("spec, err", [
    ({"components": [["o0", "joint"]], "schedule": []}, KeyError),
    ({"parameters": []}, KeyError),
    ({"components": [[["o0", "joint"]]]}, ValueError),            # joint grouped with a component
    ({"components": ["o0", "joint"], "parameters": ["xi"]}, ValueError),
    ({"components": "4*[[o0, joint]]"}, ValueError),               # more majors than n_major
])
def test_parse_errors(spec, err):
    with pytest.raises(err):
        parse_component_blocks(spec, 3)


def test_parse_warns_without_final_joint(capsys):
    parse_component_blocks({"components": [["o0", "o1"]]}, 1)
    assert "does not end with `joint`" in capsys.readouterr().out


# %% key resolution

KEYS = ["bg.6 i0 xi", "bg.6 alpha xi", "nm.6", "o0.6 alpha xi", "o0.6 beta fluctuations", "o0.6 i0 xi",
        "o1.6 alpha xi", "o1.6 beta xi", "o1.6 dev sigma", "o1.6 i0 zeromode", "p0.6 alpha ", "p0.6 i0 ",
        "t0.6 beta xi", "t1.6 i0 xi"]


def free(comps, params=()):
    return sorted(set(KEYS) - set(block_fixed_keys(KEYS, comps, params)))


def test_block_keys():
    assert block_fixed_keys(KEYS, ("joint",)) == () and block_fixed_keys(KEYS, None) == ()
    assert free(("o1",)) == ["o1.6 alpha xi", "o1.6 beta xi", "o1.6 dev sigma", "o1.6 i0 zeromode"]
    assert free(("o1",), ("alpha", "beta", "dev")) == ["o1.6 alpha xi", "o1.6 beta xi", "o1.6 dev sigma"]
    assert free(("p0", "t0", "t1"), ("alpha", "beta")) == ["p0.6 alpha ", "t0.6 beta xi"]
    fixed = block_fixed_keys(KEYS, ("o0",), ("beta",))
    assert "bg.6 i0 xi" in fixed and "nm.6" in fixed and "o0.6 alpha xi" in fixed
    with pytest.raises(ValueError):
        block_fixed_keys(KEYS, ("o2",))
    with pytest.raises(ValueError):
        block_fixed_keys(KEYS, ("t1",), ("alpha",))  # t1 has no alpha latents here


# %% config: dict form of n_minor_iterations


def _sections(minor_mf, sample_mode_mf="nonlinear_update"):
    opt = dict(n_samples=1, draw_linear_kwargs={}, nonlinearly_update_kwargs={}, kl_kwargs={})
    return {
        "opt": {"odir": "x"},
        "opt.0": dict(opt, likelihood="=lh.0", n_major_iterations=2, n_minor_iterations=2, sample_mode="linear_resample"),
        "opt.1": dict(opt, likelihood="=lh.1", n_major_iterations=3, n_minor_iterations=minor_mf,
                      sample_mode=sample_mode_mf),
        "lh.0": {"mode": "fast"},
        "lh.1": {"mode": "fast"},
    }


def test_config_dict_minors_and_block_plan():
    cfg = OptimizeKLConfig(_sections({"components": "1*[[joint]] + 2*[[o0, o1, joint]]",
                                      "parameters": "1*[[]] + 2*[[alpha, beta]]"},
                                     sample_mode_mf='1*[nonlinear_update] + 2*[["", "", nonlinear_update]]'), {})
    d = dict(cfg)
    assert list(np.ravel(cfg.sections["opt.0"]["n_minor_iterations"])) == [2, 2, 1, 3, 3]
    comps = [d["block_components"](n) for n in range(11)]
    assert comps[:5] == [None] * 4 + [("joint",)]
    assert comps[5:] == [("o0",), ("o1",), ("joint",)] * 2
    assert d["block_parameters"](5) == ("alpha", "beta")
    assert [d["sample_mode"](n) for n in range(5, 8)] == ["", "", "nonlinear_update"]


def test_config_without_blocks_passes_no_block_keys():
    d = dict(OptimizeKLConfig(_sections(1), {}))
    assert "block_components" not in d and "block_parameters" not in d


def test_config_per_minor_length_mismatch():
    with pytest.raises(ValueError):
        OptimizeKLConfig(_sections({"components": [["o0", "o1", "joint"]]},
                                   sample_mode_mf='3*[["", nonlinear_update]]'), {})


# %% toy run: fixed latents stay fixed in their block minors

N = 6
DOM = {k: jft.ShapeWithDtype((N, N), jnp.float64) for k in ("bg.6 i0 xi", "o0.6 alpha xi", "o0.6 i0 xi", "o1.6 beta xi")}


class Sky(jft.Model):
    def __init__(self):
        super().__init__(domain=DOM)

    def __call__(self, x):
        return (0.5 * jnp.exp(x["bg.6 i0 xi"]) + jnp.exp(x["o0.6 i0 xi"] + 0.3 * x["o0.6 alpha xi"])
                + jnp.exp(0.5 * x["o1.6 beta xi"]))


class Resp(jft.Model):
    def __init__(self, sky):
        self.sky = sky
        super().__init__(domain=sky.domain, init=sky.init)

    def __call__(self, x, old_rec=0.0, res_data=0.0):
        return 3.0 * (self.sky(x) - old_rec) - res_data


@pytest.mark.parametrize("map_blocks", [False, True])
def test_toy_run_block_minors_hold_the_rest_fixed(map_blocks):
    sky = Sky()
    truth = jax.tree.map(lambda s: 0.5 * jax.random.normal(jax.random.PRNGKey(1), s.shape), DOM)
    rnr = ift.ScalingOperator(ift.RGSpace((N, N)), 3.0)
    lh = dict(data=3.0 * sky(truth), sky_model=sky, sky_response=Resp(sky), noise_model=None, RNR=rnr)
    plan = [("o0",), ("o1",), ("joint",)]
    seen = []

    def cb(samples, state, *a):
        seen.append((state.nit, {k: np.asarray(v) for k, v in samples.pos.tree.items()}))

    fast_optimize_kl(
        lh, key=0, n_major_iterations=2, n_minor_iterations=3, n_samples=1,
        sample_mode=(lambda n: "" if n % 3 < 2 else "nonlinear_resample") if map_blocks else "nonlinear_resample",
        draw_linear_kwargs=dict(cg_kwargs=dict(maxiter=5)),
        nonlinearly_update_kwargs=dict(minimize_kwargs=dict(maxiter=2)),
        kl_kwargs=dict(minimize_kwargs=dict(maxiter=3)),
        block_components=lambda n: plan[n % 3], block_parameters=lambda n: ("alpha",) if n % 3 == 0 else (),
        callback=cb,
    )
    assert [n for n, _ in seen] == list(range(1, 7))
    prev = None
    for n, pos in seen:
        if prev is not None:
            changed = {k for k in pos if not np.allclose(pos[k], prev[k], rtol=0, atol=1e-14)}
            allowed = {0: {"o0.6 alpha xi"}, 1: {"o1.6 beta xi"}, 2: set(DOM)}[(n - 1) % 3]
            assert changed <= allowed, (n, changed)
            if (n - 1) % 3 == 2:
                assert len(changed) > 2  # joint: more than the block latents move
        prev = pos


# %% reduced block likelihood (fast response NInvConvolve(PSFConvolve)): exact energy, block minors only move the block


class Comp(jft.Model):
    """Toy component on the sky grid: exp of its latents (``map=True`` / ``False`` give the same image)."""

    def __init__(self, prefix, keys):
        self.prefix, self.keys = prefix, keys
        super().__init__(domain={k: DOM[k] for k in keys})

    def __call__(self, x, map=True):
        return sum(jnp.exp(0.3 * x[k]) for k in self.keys) * 0.5


class CompSky(jft.Model):
    def __init__(self):
        self.models = [Comp("bg.6", ["bg.6 i0 xi"]), Comp("o0.6", ["o0.6 alpha xi", "o0.6 i0 xi"]),
                       Comp("o1.6", ["o1.6 beta xi"])]
        self.grid = type("G", (), dict(dvol=1.0))()
        super().__init__(domain=DOM)

    def __call__(self, x):
        return sum(m(x) for m in self.models)


class Noise(jft.Model):
    def __init__(self):
        super().__init__(domain={})

    def __call__(self, x):
        return jnp.asarray(2.0)


def _fast_response(sky):
    from aim_resolve.fast_resolve.convolve import NInvConvolve, PSFConvolve

    rng = np.random.default_rng(0)
    psf = np.exp(-0.5 * np.sum((np.indices((2 * N, 2 * N)) - N) ** 2, axis=0) / 1.5**2) + 0.05 * rng.random((2 * N, 2 * N))
    return NInvConvolve(PSFConvolve(sky, psf), 1.0 + rng.random((N, N)) ** 2, Noise())


def test_block_likelihood_is_exact():
    from aim_resolve.fast_resolve.component_fit import build_block_likelihood

    sky = CompSky()
    resp = _fast_response(sky)
    pos = jax.tree.map(lambda s: 0.3 * jax.random.normal(jax.random.PRNGKey(2), s.shape), DOM)
    old = sky(jax.tree.map(jnp.zeros_like, pos))
    r = jax.random.normal(jax.random.PRNGKey(3), resp(pos).shape)
    free = ["o0.6 alpha xi", "o0.6 i0 xi"]
    blk = build_block_likelihood(sky, resp, [sky.models[1]], pos, free, old, r)
    full = lambda p: 0.5 * jnp.sum(resp(p, old, r) ** 2)  # noqa: E731
    for eps in (0.0, 0.1, 1.0):
        x = {k: pos[k] + eps * jax.random.normal(jax.random.PRNGKey(4), pos[k].shape) for k in free}
        np.testing.assert_allclose(blk(x), full({**pos, **x}), rtol=1e-10)


def test_toy_run_reduced_blocks():
    sky = CompSky()
    resp = _fast_response(sky)
    truth = jax.tree.map(lambda s: 0.5 * jax.random.normal(jax.random.PRNGKey(1), s.shape), DOM)
    rnr = ift.ScalingOperator(ift.RGSpace((N, N)), 1.0)
    lh = dict(data=resp(truth), sky_model=sky, sky_response=resp, noise_model=None, RNR=rnr)
    plan = [("o0",), ("o1",), ("joint",)]
    seen = []

    def cb(samples, state, *a):
        seen.append((state.nit, {k: np.asarray(v) for k, v in samples.pos.tree.items()}))

    fast_optimize_kl(
        lh, key=0, n_major_iterations=1, n_minor_iterations=3, n_samples=1,
        sample_mode=lambda n: "nonlinear_resample" if n == 0 else ("" if n == 1 else "nonlinear_update"),
        draw_linear_kwargs=dict(cg_kwargs=dict(maxiter=5)),
        nonlinearly_update_kwargs=dict(minimize_kwargs=dict(maxiter=2)),
        kl_kwargs=dict(minimize_kwargs=dict(maxiter=3)),
        block_components=lambda n: plan[n % 3], block_parameters=lambda n: (),
        callback=cb,
    )
    assert [n for n, _ in seen] == [1, 2, 3]
    prev = None
    for n, pos in seen:
        if prev is not None:
            changed = {k for k in pos if not np.allclose(pos[k], prev[k], rtol=0, atol=1e-14)}
            allowed = {0: {"o0.6 alpha xi", "o0.6 i0 xi"}, 1: {"o1.6 beta xi"}, 2: set(DOM)}[(n - 1) % 3]
            assert changed <= allowed and changed, (n, changed)
        prev = pos


# %% safeguard after a minor: aborted KL minimisation / stalled sample updates are reported


def _state(kl_status, kl_nit, smp_status=None, smp_nit=None):
    from nifty.re.optimize import OptimizeResults

    ms = OptimizeResults(x=None, success=True, status=kl_status, fun=0.0, jac=None, nit=kl_nit)
    ss = None if smp_status is None else OptimizeResults(x=None, success=True, status=np.asarray(smp_status), fun=0.0,
                                                         jac=None, nit=np.asarray(smp_nit))
    return jft.OptimizeVIState(nit=171, key=jax.random.PRNGKey(0), sample_state=ss, minimization_state=ms, config={})


def test_check_minor(tmp_path):
    from aim_resolve.fast_resolve.fast_kl import check_minor

    assert check_minor(_state(50, 50, [20] * 6, [11] * 6), "joint", str(tmp_path)) == []
    assert check_minor(_state(0, 12), "o1", str(tmp_path)) == []  # converged
    msgs = check_minor(_state(-1, 1, [11, 11, 11, 11, -1, 11], [11, 11, 11, 11, 1, 11]), "joint", str(tmp_path))
    assert len(msgs) == 2 and "aborted after 1" in msgs[0] and "[4]" in msgs[1]
    text = (tmp_path / "SAFEGUARD.txt").read_text()
    assert text.count("SAFEGUARD iteration 0171 (joint)") == 2
