"""Optimise-KL loop with major/minor cycles for fast-resolve."""

import dataclasses
import logging
import os
import pickle
import time
from collections.abc import Callable
from typing import Any
from os import makedirs

import jax  # type: ignore
from jax import numpy as jnp
from jax import random
from jax.typing import ArrayLike
from nifty.re import (
    Gaussian,
    Model,
    OptimizeVI,
    OptimizeVIState,
    Samples,
    logger,
    static_cg,
)
from nifty.re.optimize import _static_newton_cg

from ..optimize.opt_kl import SMPL_MODE_GENERIC_TYP, _reduce, get_at_nit
from ..optimize.samples import MySamples, get_samples
from .response import apply_exact_response


class SkyResidualModel(Model):
    """Sky model that subtracts a previous reconstruction and residual.

    Wraps a ``sky_response`` model so that the forward evaluation computes
    the response to the difference between the current sky and an old
    reconstruction, minus residual data.

    Parameters
    ----------
    sky_response : Model
        Approximate response model.
    old_reconstruction : array_like
        Previous sky reconstruction subtracted before convolution.
    residual_data : array_like
        Residual data subtracted after convolution.
    """

    # sub-models as pytree children (static=False): their arrays (kernels, beam, masks) are arguments of the
    # jitted functions, not compile-time constants
    sky_response: Any = dataclasses.field(metadata=dict(static=False))
    old_reconstruction: ArrayLike = dataclasses.field(metadata=dict(static=False))
    residual_data: ArrayLike = dataclasses.field(metadata=dict(static=False))

    def __init__(self, sky_response, old_reconstruction, residual_data):
        self.sky_response = sky_response
        self.old_reconstruction = old_reconstruction
        self.residual_data = residual_data
        super().__init__(domain=sky_response.domain, init=sky_response.init)

    def __call__(self, x):
        return self.sky_response(x, self.old_reconstruction, self.residual_data)


def _static_diffs(ta, tb, out):
    """Collect the names of the static fields in which two pytree structures differ (recursively)."""
    na, nb = ta.node_data(), tb.node_data()
    if (na is None) != (nb is None) or (na is not None and na[0] is not nb[0]):
        out.append("<node type>")
        return
    if na is not None and na[1] != nb[1]:
        da, db = na[1], nb[1]
        if isinstance(da, tuple) and isinstance(db, tuple) and len(da) == len(db):
            for x, y in zip(da, db, strict=True):
                if x != y:
                    same_key = isinstance(x, tuple) and isinstance(y, tuple) and x[:1] == y[:1] and isinstance(x[0], str)
                    out.append(x[0] if same_key else "<static>")
        else:
            out.append("<static>")
    ca, cb = ta.children(), tb.children()
    if len(ca) != len(cb):
        out.append("<children>")
        return
    for x, y in zip(ca, cb, strict=True):
        _static_diffs(x, y, out)


def reuse_structure(template, new):
    """``new`` with the pytree structure of ``template``, so that jitted functions compiled for ``template`` are reused.

    A likelihood rebuilt for the next major differs from the previous one only in its arrays (old reconstruction,
    residual data: dynamic leaves) and in the ``_init`` initializers of its models (new ``functools.partial`` objects,
    compared by identity; only used to draw initial positions). JAX compares the static parts of a pytree by equality,
    so the rebuilt likelihood would be compiled anew. Returns ``(likelihood, None)`` if the structures differ only
    there (and the leaves have the same shapes and dtypes), else ``(None, differences)``.
    """
    lt, tt = jax.tree_util.tree_flatten(template)
    ln, tn = jax.tree_util.tree_flatten(new)
    if tt == tn:
        return new, None
    diffs = []
    _static_diffs(tt, tn, diffs)
    if len(lt) != len(ln):
        diffs.append("<number of leaves>")
    elif any(jnp.shape(a) != jnp.shape(b) or jnp.result_type(a) != jnp.result_type(b) for a, b in zip(lt, ln, strict=True)):
        diffs.append("<leaf shapes or dtypes>")
    if set(diffs) <= {"_init"}:
        return jax.tree_util.tree_unflatten(tt, ln), None
    return None, sorted(set(diffs))


def rebind_optimize_vi(opt_vi, likelihood):
    """Copy of ``opt_vi`` whose (jitted) functions take ``likelihood``: the same jitted callables, so no recompile
    if ``likelihood`` has the structure of the one ``opt_vi`` was built with."""
    import copy
    from functools import partial

    new = copy.copy(opt_vi)
    for att in ("kl_value_and_grad", "kl_metric", "draw_linear_residual", "nonlinearly_update_residual"):
        p = getattr(opt_vi, att)
        if not isinstance(p, partial) or not p.args:
            raise TypeError(f"OptimizeVI.{att} is not a partial with the likelihood as first argument")
        setattr(new, att, partial(p.func, likelihood, *p.args[1:], **p.keywords))
    p = opt_vi.get_status_message
    if isinstance(p, partial) and "residual" in p.keywords:
        new.get_status_message = partial(p.func, *p.args, **(p.keywords | dict(residual=likelihood.normalized_residual)))
    return new


def _latent_tree(samples):
    """The latent dictionary (key -> array) of the mean position of ``samples``."""
    pos = samples.pos
    return pos.tree if hasattr(pos, "tree") else pos


def block_fixed_keys(keys, comps, params=()):
    """Latent keys held fixed in a component block: all ``keys`` except those of the components ``comps`` (prefix
    before the first dot, e.g. ``o1`` of ``o1.6 beta xi``) whose second word is in ``params`` (all of them if
    ``params`` is empty). ``comps`` None or ``("joint",)``: nothing fixed. Raises if a component has no latents at
    all (unknown name) or if nothing in the block is free; a group member without the requested parameters (e.g.
    point sources without ``dev``) simply stays fixed."""
    if not comps or tuple(comps) == ("joint",):
        return ()
    comps, params = set(comps), set(params or ())
    unknown = comps - {k.split()[0].split(".")[0] for k in keys}
    if unknown:
        raise ValueError(f"component block {sorted(comps)}: no latents for {sorted(unknown)}")
    free = set()
    for k in keys:
        words = k.split()
        if words[0].split(".")[0] in comps and (not params or (len(words) > 1 and words[1] in params)):
            free.add(k)
    if not free:
        raise ValueError(f"component block {sorted(comps)} / parameters {sorted(params)}: no free latents")
    return tuple(k for k in keys if k not in free)


def check_minor(state, name="", odir=None, kl_nm="OPTIMIZE_KL"):
    """Safeguard after a minor iteration: warnings (logger and ``odir/SAFEGUARD.txt``) if the KL minimisation was
    aborted by its line search ("Energy would increase", status -1), and if nonlinear sample updates were aborted
    or stopped after one step while others continued (one sample far off, e.g. latents driven into the prior tails by
    a block; synthetic v3, Nov 19: the KL then makes no progress at all). Returns the list of messages."""
    import numpy as np

    msgs = []
    ms = state.minimization_state
    if ms is not None and getattr(ms, "status", None) is not None and np.ndim(ms.status) == 0:
        if int(ms.status) == -1:
            msgs.append(f"KL minimisation aborted after {int(ms.nit)} step(s): energy would increase along the "
                        f"Newton direction (no progress; check for extreme latents or a diverging sample)")
    ss = state.sample_state
    if ss is not None and hasattr(ss, "status") and np.ndim(ss.status) >= 1:
        st, nit = np.atleast_1d(np.asarray(ss.status)), np.atleast_1d(np.asarray(ss.nit))
        bad = [i for i in range(st.size) if st[i] == -1 or (nit[i] <= 1 < nit.max())]
        if bad:
            msgs.append(f"nonlinear sample update aborted / stalled for sample(s) {bad} (steps {nit.tolist()}): "
                        f"these samples are far from the others")
    for m in msgs:
        line = f"{kl_nm}: SAFEGUARD iteration {state.nit:04d}" + (f" ({name})" if name else "") + f": {m}"
        logger.warning(line)
        if odir:
            with open(os.path.join(odir, "SAFEGUARD.txt"), "a") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
    return msgs


def _supports_reduced(sky_response):
    """Whether the reduced block likelihood applies (``NInvConvolve`` with a split or plain PSF convolution)."""
    from .convolve import NInvConvolve, PSFConvolve, PSFSplitConvolve

    return isinstance(sky_response, NInvConvolve) and isinstance(sky_response.psf_conv, PSFSplitConvolve | PSFConvolve)


def _reduced_block_update(samples, state, lh_i, comps, params, old_rec, residual_data, vi_kwargs, user_constants,
                          user_point_estimates, cache=None):
    """One KL iteration of a component block with the exact reduced block likelihood: the samples restricted to the
    block's free latents, an ``OptimizeVI`` of the block likelihood (sampling / KL settings of the state's config at
    its nit), the result merged back (the other latents and their sample residuals unchanged)."""
    from nifty.re.tree_math.vector import Vector

    from .component_fit import build_block_likelihood

    tree = _latent_tree(samples)
    keys = sorted(tree)
    fixed = set(block_fixed_keys(keys, comps, params))
    free = [k for k in keys if k not in fixed]
    models = [m for m in lh_i["sky_model"].models if m.prefix.split(".")[0] in set(comps)]
    pos = {k: tree[k] for k in keys}
    lh_b = build_block_likelihood(lh_i["sky_model"], lh_i["sky_response"], models, pos, free, old_rec, residual_data)
    wrap = Vector if isinstance(samples.pos, Vector) else (lambda d: d)
    res = samples._samples
    res = (res.tree if hasattr(res, "tree") else res) if res is not None else None
    sub = Samples(pos=wrap({k: pos[k] for k in free}),
                  samples=wrap({k: res[k] for k in free}) if res is not None else None, keys=samples.keys)

    def within(u):
        return tuple(k for k in (u or ()) if k in set(free)) if isinstance(u, tuple | list) else ()

    cfg = dict(state.config, constants=within(user_constants), point_estimates=within(user_point_estimates))
    # compiled functions reused for the same block (same structure of the block likelihood) across minors / majors
    ck = (id(lh_i["sky_response"]), tuple(comps), tuple(params))
    hit = cache.get(ck) if cache is not None else None
    lh_r = reuse_structure(hit[0], lh_b)[0] if hit else None
    if lh_r is not None:
        vi_b = rebind_optimize_vi(hit[1], lh_r)
    else:
        vi_b = OptimizeVI(likelihood=lh_b, n_total_iterations=None, **vi_kwargs)
        if cache is not None:
            cache[ck] = (lh_b, vi_b)
    new_sub, st_b = vi_b.update(sub, OptimizeVIState(nit=state.nit, key=state.key, config=cfg))
    new_pos = {**pos, **_latent_tree(new_sub)}
    new_res = None
    if new_sub._samples is not None:
        r = new_sub._samples
        r = r.tree if hasattr(r, "tree") else r
        n_s = jnp.shape(jax.tree.leaves(r)[0])[0]
        if res is not None and jnp.shape(jax.tree.leaves(res)[0])[0] == n_s:
            new_res = {**res, **r}
        else:  # no (or a different number of) samples before: the fixed latents are point estimates in this block
            new_res = {**{k: jnp.zeros((n_s,) + jnp.shape(v), jnp.result_type(v)) for k, v in pos.items()}, **r}
    out = Samples(pos=wrap(new_pos), samples=wrap(new_res) if new_res is not None else None, keys=new_sub.keys)
    # nit / key / minimisation and sample states from the block run, the config of the full run
    return out, st_b._replace(config=state.config)


def build_likelihood(sky_response, old_reconstruction, residual_data):
    """Build the fast-resolve Gaussian likelihood for one minor cycle.

    Parameters
    ----------
    sky_response : Model
        Approximate response model.
    old_reconstruction : array_like
        Previous sky reconstruction.
    residual_data : array_like
        Residual (dirty-image minus predicted) data.

    Returns
    -------
    lh : Gaussian
        Gaussian likelihood amended with the residual response model.
    """

    model = SkyResidualModel(sky_response, old_reconstruction, residual_data)

    logger.setLevel(logging.ERROR)
    lh = Gaussian(jnp.broadcast_to(0.0, residual_data.shape)).amend(model)
    logger.setLevel(logging.DEBUG)
    return lh


def fast_optimize_kl(
    likelihood: dict | Callable[[int], dict],
    *,
    key: ArrayLike | int,
    n_major_iterations: int,
    n_minor_iterations: int | Callable[[int], int],
    n_samples: int | Callable[[int], int],
    position_or_samples=None,
    transitions: Callable | None = None,
    constants=(),
    point_estimates=(),
    jit=True,
    linear_minimizer_jit=False,
    nonlinear_minimizer_jit=False,
    reuse_compiled=True,
    kl_map=jax.vmap,
    residual_map="lmap",
    kl_reduce=_reduce,
    mirror_samples=True,
    draw_linear_kwargs=None,
    nonlinearly_update_kwargs=None,
    kl_kwargs=None,
    sample_mode: SMPL_MODE_GENERIC_TYP = "nonlinear_resample",
    resume: str | bool = False,
    callback: Callable[[Samples, OptimizeVIState], None] | None = None,
    odir: str | None = None,
    devices: list | None = None,
    plot_residuals=False,
    block_components=None,
    block_parameters=None,
    block_reduced=True,
) -> tuple[MySamples, OptimizeVIState, int]:
    """Run the fast-resolve optimise-KL loop with major/minor cycles.

    Parameters
    ----------
    likelihood : dict or callable
        Dictionary containing the values needed for the fast-resolve inference:
        - data: array-like (dirty image)
        - sky_model: Model (prior model for the sky)
        - sky_response: Model (approximate response model for the minor cycles)
        - noise_model: Model or None
        - RNR: Model or None (true response for the major cycles)
    key : int or array_like
        JAX random key (or integer seed).
    n_major_iterations : int
        Number of major (residual-update) iterations.
    n_minor_iterations : int or callable
        Number of minor (KL) iterations per major cycle.
    n_samples : int, callable or None
        Number of posterior samples.
    position_or_samples : Samples or tree-like or None, optional
        Initial position. Drawn randomly when None.
    transitions : callable or None, optional
        Transition function applied between iterations.
    constants : tuple or tree-like, optional
        Parameters held constant during KL minimisation.
    point_estimates : tuple or tree-like, optional
        Parameters treated as point estimates (not sampled).
    jit : bool, optional
        Whether to JIT-compile the KL value and gradient function. Default is True.
    linear_minimizer_jit : bool, optional
        Whether to JIT-compile the linear minimizer. Default is False.
    nonlinear_minimizer_jit : bool, optional
        Whether to JIT-compile the nonlinear minimizer. Default is False.
    reuse_compiled : bool, optional
        Reuse the compiled functions of the previous major when the likelihood is the same model (only its old
        reconstruction and residual data changed): the rebuilt likelihood gets the pytree structure of the
        first one (see ``reuse_structure``), so nothing is compiled again. Default is True.
    kl_map : callable or str, optional
        Map function for the KL minimisation.
    residual_map : callable or str, optional
        Map function for the residual computation.
    kl_reduce : callable, optional
        Reduce function for the KL minimisation.
    mirror_samples : bool, optional
        Whether to mirror samples. Default is True.
    draw_linear_kwargs : dict, optional
        Configuration for drawing linear samples.
    nonlinearly_update_kwargs : dict, optional
        Configuration for nonlinear sample updates.
    kl_kwargs : dict, optional
        Keyword arguments for the KL minimiser.
    sample_mode : str or callable, optional
        Sampling strategy. Default is ``'nonlinear_resample'``.
    resume : str or bool, optional
        Path or flag to resume a previous run. Default is False.
    callback : callable or None, optional
        Called after every minor iteration with ``(samples, state, mj)``.
    odir : str or None, optional
        Output directory for checkpoints and logs.
    devices : list or None, optional
        JAX devices for sample distribution.
    plot_residuals : bool, optional
        Whether to plot the residuals at each major iteration (to ``odir/residuals``). Default is False.
    block_components, block_parameters : callable or None, optional
        Component mode (from ``n_minor_iterations`` as a dict, ``opt_config.parse_component_blocks``): per KL
        iteration a tuple of component prefixes free in that minor (``("o1",)``, ``("p0", "t0", "t1")``) or
        ``("joint",)`` / None (everything free), and a tuple of free parameter names (second word of the latent
        keys: ``i0``, ``alpha``, ``beta``, ``dev``; empty: all latents of the components). All other latents are
        added to ``constants`` and ``point_estimates`` in that minor (``block_fixed_keys``). Default None.
    block_reduced : bool, optional
        Component blocks with the exact reduced block likelihood (``component_fit.build_block_likelihood``: the fixed
        components only through a precomputed residual, a separate KL over the block's latents) when the fast
        likelihood supports it (``NInvConvolve`` with a split or plain PSF convolution); else, and for ``joint``, the
        full likelihood with the fixed latents as constants / point estimates. Default True.

    Returns
    -------
    samples : MySamples
        Posterior samples.
    opt_vi_st : OptimizeVIState
        Final optimisation state.
    n_major_iterations : int
        Total number of major iterations performed.
    """
    if draw_linear_kwargs is None:
        draw_linear_kwargs = dict(cg_name="SL", cg_kwargs=dict())
    if nonlinearly_update_kwargs is None:
        nonlinearly_update_kwargs = dict(
            minimize_kwargs=dict(name="SN", cg_kwargs=dict(name=None))
        )
    if kl_kwargs is None:
        kl_kwargs = dict(
            minimize_kwargs=dict(name="M", cg_kwargs=dict(name=None)),
        )

    def add_static_update(fn_or_dict, update):
            if fn_or_dict is None:
                return update
            if callable(fn_or_dict):
                return lambda i: dict(fn_or_dict(i)) | update
            return dict(fn_or_dict) | update

    draw_linear_kwargs = add_static_update(draw_linear_kwargs, dict(cg=static_cg))
    nonlinearly_update_kwargs = add_static_update(
        nonlinearly_update_kwargs, dict(minimize=_static_newton_cg)
    )

    if devices is not None:

        def add_static_update(fn_or_dict, update):
            if fn_or_dict is None:
                return update
            if callable(fn_or_dict):
                return lambda i: dict(fn_or_dict(i)) | update
            return dict(fn_or_dict) | update

        draw_linear_kwargs = add_static_update(draw_linear_kwargs, dict(cg=static_cg))
        nonlinearly_update_kwargs = add_static_update(
            nonlinearly_update_kwargs, dict(minimize=_static_newton_cg)
        )
        if residual_map == "lmap":
            residual_map = "vmap"

    LAST_FILENAME = "last.pkl"
    MINISANITY_FILENAME = "minisanity.txt"
    last_fn = os.path.join(odir, LAST_FILENAME) if odir is not None else None
    sanity_fn = os.path.join(odir, MINISANITY_FILENAME) if odir is not None else None

    samples, opt_vi_st, msg, last_mj = {}, None, "", 0
    if resume:
        rdir = resume if os.path.isdir(resume) else odir

        old_last_fn = os.path.join(rdir, LAST_FILENAME)
        with open(old_last_fn, "rb") as f:
            samples, opt_vi_st, last_mj = pickle.load(f)

        old_sanity_fn = os.path.join(rdir, MINISANITY_FILENAME)
        with open(old_sanity_fn) as f:
            msg = f.read()

        if (
            opt_vi_st.nit
            - sum(get_at_nit(n_minor_iterations, mj) for mj in range(last_mj))
            < 0
        ):
            last_mj -= 1

    if odir:
        makedirs(odir, exist_ok=True)
        with open(sanity_fn, "w") as f:
            f.write(msg)

    key = random.PRNGKey(key) if isinstance(key, int) else key

    # component mode: per minor, the latents outside the block are held fixed (constants + point estimates); the
    # latent keys come from the samples of the current likelihood (set in the major loop)
    latent_keys = [None]

    def _block_at(nit):
        comps = get_at_nit(block_components, nit) if block_components is not None else None
        params = get_at_nit(block_parameters, nit) if block_parameters is not None else ()
        return comps, params or ()

    def _with_block(user):
        def fun(nit):
            u = get_at_nit(user, nit)
            comps, params = _block_at(nit)
            fixed = block_fixed_keys(latent_keys[0], comps, params) if latent_keys[0] is not None else ()
            if not fixed:
                return u
            if u and not isinstance(u, tuple | list):
                raise TypeError("component mode: constants / point_estimates must be tuples of latent keys")
            return tuple(sorted(set(u or ()) | set(fixed)))

        return fun

    user_constants, user_point_estimates = constants, point_estimates
    if block_components is not None:
        constants, point_estimates = _with_block(constants), _with_block(point_estimates)
    block_vi_cache = {}
    vi_kwargs = dict(jit=jit, linear_minimizer_jit=linear_minimizer_jit, nonlinear_minimizer_jit=nonlinear_minimizer_jit,
                     kl_map=kl_map, residual_map=residual_map, kl_reduce=kl_reduce, mirror_samples=mirror_samples,
                     devices=devices)

    if opt_vi_st is None or len(opt_vi_st.config) == 0:
        key, k_o = random.split(key)
        opt_vi_st_init = OptimizeVIState(
            nit=0,
            key=k_o,
            config=dict(
                n_samples=n_samples,
                draw_linear_kwargs=draw_linear_kwargs,
                nonlinearly_update_kwargs=nonlinearly_update_kwargs,
                kl_kwargs=kl_kwargs,
                sample_mode=sample_mode,
                point_estimates=point_estimates,
                constants=constants,
            ),
        )
        opt_vi_st = opt_vi_st_init if opt_vi_st is None else opt_vi_st
        if len(opt_vi_st.config) == 0:
            opt_vi_st = opt_vi_st._replace(config=opt_vi_st_init.config)

    fr_nm = "FAST-RESOLVE MAJOR"
    lh_i = None
    vi_cache = {}  # id(sky_response) -> (likelihood of its first major, OptimizeVI built for it)
    for i_mj in range(last_mj, n_major_iterations):
        mj_msg = f"\n{fr_nm}: Iteration {i_mj + 1:02d}\n"
        logger.info("\n" + mj_msg)

        if get_at_nit(likelihood, i_mj) is not None:
            logger.info("-> Building new likelihood")
            lh_i = get_at_nit(likelihood, i_mj)
            tr_i = get_at_nit(transitions, i_mj)
            key, samples = get_samples(
                key, samples, position_or_samples, lh_i, tr_i, opt_vi_st.nit
            )
        elif lh_i is None:
            for prev_mj in range(i_mj - 1, -1, -1):
                lh_i = get_at_nit(likelihood, prev_mj)
                if lh_i is not None:
                    break
            if lh_i is None:
                raise ValueError("No valid likelihood found for major iteration.")

        if opt_vi_st.nit > 0:
            # apparent sky (beam-attenuated) if the primary beam is in the forward model
            old_rec = MySamples.from_samples(samples).mean(lh_i.get("sky_app", lh_i["sky_model"]))
            if "channel_residual" in lh_i:
                sky_mean = MySamples.from_samples(samples).mean(lh_i["sky_model"])
                residual_data = lh_i["data"] - lh_i["channel_residual"](sky_mean)
            else:
                residual_data = lh_i["data"] - apply_exact_response(lh_i["RNR"], old_rec)
        else:
            residual_data = lh_i["data"]
            sky_shape = lh_i.get("sky_app", lh_i["sky_model"]).target.shape
            old_rec = jnp.zeros(sky_shape, dtype=residual_data.dtype)

        if plot_residuals and odir:
            from ..plot import plot_arrays

            # residual on the padded grid (psf_from_n_inv='padded'): the field at its centre
            res_plot = residual_data[
                (...,) + tuple(slice((r - s) // 2, (r - s) // 2 + s)
                               for r, s in zip(residual_data.shape[-2:], old_rec.shape[-2:], strict=True))
            ]
            plot_arrays(
                array=[old_rec, res_plot],
                rows=1,
                norm="log",
                odir=f"{odir}/residuals",
                name=f"mj_{i_mj:02d}",
            )

        lh_new = build_likelihood(lh_i["sky_response"], old_rec, residual_data)
        cached = vi_cache.get(id(lh_i["sky_response"])) if reuse_compiled else None
        lh_reuse, diffs = reuse_structure(cached[0], lh_new) if cached else (None, None)
        if lh_reuse is not None:
            # same structure as the likelihood of an earlier major: reuse its compiled functions
            opt_vi = rebind_optimize_vi(cached[1], lh_reuse)
            logger.info("-> Reusing the compiled functions of the previous major")
        else:
            if diffs:
                logger.info(f"-> Likelihood structure changed ({', '.join(diffs)}): compiling anew")
            opt_vi = OptimizeVI(
                likelihood=lh_new,
                n_total_iterations=None,
                jit=jit,
                linear_minimizer_jit=linear_minimizer_jit,
                nonlinear_minimizer_jit=nonlinear_minimizer_jit,
                kl_map=kl_map,
                residual_map=residual_map,
                kl_reduce=kl_reduce,
                mirror_samples=mirror_samples,
                devices=devices,
            )
            if reuse_compiled:
                vi_cache.clear()  # one likelihood at a time: keep no older compiled functions / arrays alive
                vi_cache[id(lh_i["sky_response"])] = (lh_new, opt_vi)
        del lh_new

        last_mn = opt_vi_st.nit - sum(
            get_at_nit(n_minor_iterations, mj) for mj in range(i_mj)
        )

        kl_nm = "OPTIMIZE_KL"
        for _i in range(last_mn, get_at_nit(n_minor_iterations, i_mj)):
            logger.info(f"{kl_nm}: Starting {opt_vi_st.nit + 1:04d}")
            if block_components is not None:
                latent_keys[0] = sorted(_latent_tree(samples))
                comps, params = _block_at(opt_vi_st.nit)
                n_fixed = len(block_fixed_keys(latent_keys[0], comps, params))
                name = "joint" if not comps or comps == ("joint",) else "+".join(comps)
                logger.info(f"{kl_nm}: block {name}" + (f" ({', '.join(params)})" if params and name != "joint" else "")
                            + f": {len(latent_keys[0]) - n_fixed} of {len(latent_keys[0])} latent keys free")
                t_block = time.time()
            # hand the samples over without keeping a reference here: `update` draws new
            # samples first, and the old ones (a full sample set from the second iteration
            # on) can only be freed during the KL minimisation if nothing else holds them
            # as nifty Samples: with sample_mode "" (MAP, e.g. component blocks) nifty passes them on unchanged to the
            # KL, which only accepts nifty Samples (MySamples come from get_samples / a resumed checkpoint)
            samples_box = [samples.to_samples() if isinstance(samples, MySamples) else samples]
            del samples
            reduced = (block_components is not None and block_reduced and name != "joint"
                       and _supports_reduced(lh_i["sky_response"]))
            if reduced:
                samples, opt_vi_st = _reduced_block_update(
                    samples_box.pop(), opt_vi_st, lh_i, comps, params, old_rec, residual_data, vi_kwargs,
                    get_at_nit(user_constants, opt_vi_st.nit), get_at_nit(user_point_estimates, opt_vi_st.nit),
                    cache=block_vi_cache if reuse_compiled else None)
            else:
                samples, opt_vi_st = opt_vi.update(samples_box.pop(), opt_vi_st)
            if block_components is not None:
                logger.info(f"{kl_nm}: block {name} done in {time.time() - t_block:.0f} s" + (" (reduced)" if reduced else ""))
            check_minor(opt_vi_st, name if block_components is not None else "", odir, kl_nm)
            kl_msg = opt_vi.get_status_message(samples, opt_vi_st, name=kl_nm)
            logger.info(mj_msg + kl_msg)
            if odir:
                with open(last_fn, "wb") as f:
                    pickle.dump(
                        (
                            MySamples.from_samples(samples),
                            opt_vi_st._replace(config={}),
                            i_mj + 1,
                        ),
                        f,
                    )
                with open(sanity_fn, "a") as f:
                    f.write(mj_msg + kl_msg)
            if callback is not None:
                callback(MySamples.from_samples(samples), opt_vi_st, i_mj + 1)

        jax.clear_caches()

    return MySamples.from_samples(samples), opt_vi_st, n_major_iterations
