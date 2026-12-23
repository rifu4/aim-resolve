"""Transition utilities for multi-iteration optimisation workflows.

Provides functions to transfer model parameters between successive
optimisation iterations, including random initialisation, frequency
extension, component addition and zoom refinement.
"""

import os
import pickle
from functools import partial

import jax
import jax.numpy as jnp
import nifty.re as jft
import numpy as np
from jax import random
from nifty.re import Model, Vector, random_like

from .mask import masks_from_model, masks_to_boxes, remove_freq_axis
from .model.components import ComponentModel
from .model.grid import PointGrid
from .model.map import map_signal, upsample
from .model.noise import NoiseModel
from .model.points import PointModel
from .model.signal import SignalModel
from .model.tiles import TileModel
from .model.util import check_type
from .modeling import get_offset
from .optimize.opt_dct import callable_optimize_dict
from .optimize.opt_kl import optimize_kl
from .optimize.samples import MySamples, domain_keys, domain_tree, random_init
from .plot import dynamic_limits, plot_arrays, plot_panels, plot_style, split_style
from .reuse import (
    box_regions,
    copy_plan,
    kept_pairs,
    renamed_latents,
    tile_copies,
    tile_slices,
)


def transition_func(
    mode,
    **kwargs,
):
    """Return a partially applied transition function for the given mode.

    Parameters
    ----------
    mode : {'anew', 'freq', 'addt', 'zoom'}
        Transition mode.
    **kwargs
        Additional keyword arguments forwarded to the selected transition
        function.

    Returns
    -------
    func : callable
        Partially applied transition function.

    Raises
    ------
    TypeError
        If *mode* is not recognised.
    """
    if mode == "anew":
        return partial(transition_anew, **kwargs)
    elif mode == "freq":
        return partial(transition_freq, **kwargs)
    elif mode == "addt":
        return partial(transition_util, func=transition_addt, **kwargs)
    elif mode == "zoom":
        return partial(transition_util, func=transition_zoom, **kwargs)
    else:
        raise TypeError(
            f"Unknown transition mode. Available modes are `anew`, `freq`, `addt` and `zoom`, but got mode `{mode}`."
        )


def transition_anew(
    key,
    *args,
    lh_new,
    **kwargs,
):
    """Generate a new random position for all model parameters.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.
    lh_new : dict
        Likelihood dictionary for the new optimisation iteration.

    Returns
    -------
    pos_new : MySamples
        Randomly initialised position.

    Raises
    ------
    ValueError
        If no model domains are found in *lh_new*.
    """
    models = [v for v in lh_new.values() if isinstance(v, Model)]
    if domain_keys(models) == set():
        raise ValueError(
            "Check that sky and noise models in the `lh_dict` are of type `nifty.re.Model`"
        )

    key, k_p = random.split(key)
    pos_new = random_init(k_p, models, factor=0.01)

    print("New model parameters:")
    for k, v in domain_tree(pos_new).items():
        print(f"  {k}:", v.shape)

    return pos_new


def transition_freq(
    key,
    samples,
    *args,
    lh_old,
    lh_new,
    reset_noise=False,
    **kwargs,
):
    """Transfer parameters from a single-frequency to a multi-frequency model.

    Copies matching model components and noise scaling from the previous
    iteration and randomly initialises any remaining parameters.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.
    samples : MySamples
        Samples from the previous iteration.
    lh_old : dict
        Likelihood dictionary for the previous iteration.
    lh_new : dict
        Likelihood dictionary for the new iteration.
    reset_noise : bool, optional
        Do not take over the learned noise scaling of the previous iteration:
        the new noise model starts at its prior. Default is ``False``.

    Returns
    -------
    samples_new : MySamples
        Samples initialised for the new multi-frequency iteration.
    """
    sky_old = lh_old["sky_model"]
    sky_new = lh_new["sky_model"]
    check_type(samples, MySamples)
    check_type(sky_old, ComponentModel)
    check_type(sky_new, ComponentModel)

    # initialize an empty position tree
    ptree = {}

    # copy over matching model components
    for sky_oi, sky_ni in zip(sky_old.models, sky_new.models, strict=False):
        if sky_ni.grid != sky_oi.grid:
            raise ValueError("Old and new sky model components have to match.")
        for key_oi in domain_keys(sky_oi):
            key_ni = key_oi.replace(sky_oi.prefix, sky_ni.prefix)
            ptree[key_ni] = domain_tree(samples)[key_oi]

    # load learned noise scaling of the previous iteration if available
    nm_old = lh_old["noise_model"]
    nm_new = lh_new["noise_model"]
    if isinstance(nm_old, NoiseModel) and isinstance(nm_new, NoiseModel) and not reset_noise:
        ptree[nm_new.prefix] = np.broadcast_to(
            domain_tree(samples)[nm_old.prefix], nm_new.target.shape
        )

    key, k_p = random.split(key)
    pos_new = random_init(
        k_p, [v for v in lh_new.values() if isinstance(v, Model)], ptree, factor=0.01
    )

    print("New model parameters:")
    for k, v in domain_tree(pos_new).items():
        print(f"  {k}:", v.shape)

    samples_new = MySamples(pos=pos_new, samples=None, keys=None)

    return samples_new


def transition_util(
    key,
    samples,
    it,
    *,
    func,
    lh_new,
    odir=None,
    **kwargs,
):
    """Cache-aware wrapper around a transition function.

    Loads a previously saved transition result if available.
    Otherwise, calls *func* and persists the result for future reuse.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.
    samples : MySamples
        Samples from the previous iteration.
    it : int
        Current optimisation iteration number.
    func : callable
        Transition function to call when no cache exists.
    lh_new : dict
        Likelihood dictionary for the new iteration.
    odir : str or None, optional
        Output directory for the cached transition file. Default is
        None.

    Returns
    -------
    samples : MySamples
        Samples initialised for the new iteration.
    """
    pos_fn = f"{odir}/{it}_trans.pkl" if odir else ""

    if odir:
        os.makedirs(odir, exist_ok=True)

    if os.path.isfile(pos_fn):
        with open(pos_fn, "rb") as f:
            samples = pickle.load(f)
        models = [v for v in lh_new.values() if isinstance(v, Model)]
        if domain_keys(samples) == domain_keys(models):
            return MySamples.from_samples(samples)

    samples, *_ = func(key, samples, it, lh_new=lh_new, odir=odir, **kwargs)

    if pos_fn:
        with open(pos_fn, "wb") as f:
            pickle.dump(samples, f)

    return samples


def transition_addt(
    key,
    samples,
    it,
    *,
    lh_old,
    lh_new,
    opt_dct,
    offsets=False,
    odir=None,
    mask=None,
    noise=None,
    plot_dct=None,
    style_dct=None,
    reset_noise=False,
    reuse=None,
    reuse_log=None,
    nested_first=False,
    embedded=False,
    skip_copies=None,
    level=True,
    reanchor=True,
    refit_background=None,
    **kwargs,
):
    """Add components by fitting them to the previous reconstruction.

    Optimises the new background, point, object and tile models on the
    corresponding masked regions of the old reconstruction and assembles
    the initial parameter tree for the next optimisation iteration.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.
    samples : MySamples
        Samples from the previous iteration.
    it : int
        Current optimisation iteration number.
    lh_old : dict
        Likelihood dictionary for the previous iteration.
    lh_new : dict
        Likelihood dictionary for the new iteration.
    opt_dct : dict
        Optimisation parameters for the component fits.
    offsets : bool, optional
        If True, compute and return per-component offsets. Default is
        False.
    odir : str or None, optional
        Output directory for diagnostic plots. Default is None.
    mask : str or None, optional
        Path to a ``.npz`` mask file. A new mask is created when None.
        Default is None.
    noise : dict, optional
        Noise configuration for the sub-optimisations. Default uses
        ``max_std=1e-5``.
    plot_dct : dict, optional
        Plotting parameters. Default is ``{'norm': 'log'}``.
    style_dct : dict, optional
        Style of the pipeline plots (the ``base_style`` section, see ``split_style``).
        If given, the masks and the fit of every stage are plotted with ``plot_panels``
        (target and fit side by side, shared colorbar, step label), otherwise with
        ``plot_arrays``. Default is None.
    reset_noise : bool, optional
        Do not take over the learned noise scaling of the previous iteration: the new
        noise model starts at its prior. Default is ``False``.
    reuse : dict, optional
        Kept components of the model step (section ``reuse.{it}``: ``objects`` {new: old prefix},
        ``tiles`` [[new, old copy index], ...]). Kept components whose overlap group is unchanged
        and whose grid did not change are copied (latent parameters and offsets of the previous
        posterior) instead of fitted; the background is then fitted on the old reconstruction minus
        the copied components. Default is None.
    reuse_log : str, optional
        File for the copy decisions (JSON). Default is None.
    nested_first : bool, optional
        Fit points and tiles before the objects and subtract their fits from the objects' targets,
        so that a compact source inside an object box is not fitted twice (by the tile and by the
        object). Default is ``False`` (objects first, every component on the same target).
    embedded : bool, optional
        Point sources on an object's emission (embedded sources, ``base_agent.embedded``) are fitted on
        the target minus their local level, and their fits are subtracted from the objects' targets
        (also without ``nested_first``). Default is ``False``.
    skip_copies : dict, optional
        ``{component prefix: [copy indices]}`` of points and tiles that are not fitted (section
        ``residual_only.{it}`` of the model step: sources found only in the residual, which the old
        reconstruction does not contain): they keep the offset of their model section and start at the
        prior median. Default is None.
    level : bool, optional
        Start the fit of every object and tile at the flux of its target (``start_level``: the
        zero mode is shifted, the offset stays). The offset is the mean of the log brightness, so
        a component with a large dynamic range (a jet in a large box) starts far below its flux,
        and a linear fit with the small fixed noise does not move from there. Default is True.

    reanchor : bool, optional
        Components that keep their old offset (copied and zoom-fitted ones, everything in the skip
        path) get their zero-mode shift moved into the offset (``reanchor_offsets``): the same image,
        the prior centred on the current brightness again, as for refitted components, whose offsets
        the model step sets from the reconstruction. Needs ``offsets``. Default is True.

    refit_background : np.ndarray or None, optional
        Detection masks (cores, without margins) on the sky grid of the new model: after the component fits, the
        background is fitted once more, on the old reconstruction minus the fitted components, everywhere except the
        detections (``refit_background_fit``); there the first background fit extrapolated it from outside the
        masks with margins. Default is None (no refit).
    Returns
    -------
    samples_new : MySamples
        Samples initialised for the new iteration.
    ofs_dct : dict
        Per-component offset dictionary (empty when *offsets* is False).
    """
    if noise is None:
        noise = dict(max_std=1e-5, parameters=dict())
    if plot_dct is None:
        plot_dct = dict(norm="log")

    sky_old = lh_old["sky_model"]
    sky_new = lh_new["sky_model"]
    check_type(samples, MySamples)
    check_type(sky_old, (ComponentModel, SignalModel, PointModel, TileModel))
    check_type(sky_new, ComponentModel)
    plot_dct = plot_dct.copy() | dict(label=None, grid=None, odir=odir)

    # get reconstruction of the previous iteration
    rec_old = np.asarray(samples.mean(sky_old))

    # load or create masks for an efficient separation of the components
    mask_fn = mask if mask else ""
    if os.path.isfile(mask_fn):
        mask_dct = dict(np.load(mask))
    else:
        mask_dct = masks_from_model(sky_new)
    mask_box = masks_to_boxes(sky_new, mask_dct)
    if odir:
        mask_val = [remove_freq_axis(v, sky_new.freq) for v in mask_dct.values()]
        mask_val = [np.sum(v, axis=0) if v.ndim == 3 else v for v in mask_val]
        if style_dct is not None:
            theme, _, pnl_dct = split_style(style_dct)
            group = dict(arrays=mask_val, labels=list(mask_dct), cmap=plot_dct.get("cmap", "inferno"), norm="linear", vmin=0, vmax=1)
            with plot_style(**theme):
                plot_panels([group], name=f"{it}_masks.png", odir=odir, step=f"pre-fit · it {it} · masks", **pnl_dct)
        else:
            p_dct = plot_dct | dict(name=f"{it}_masks.png", norm="linear", vmin=0, vmax=1)
            plot_arrays(mask_val, **p_dct)

    # initialize an empty position tree
    ptree = {}
    keys = list(random.split(key, 2 + len(sky_new.models)))

    # reuse: copy kept components with unchanged overlap groups (zoom step: fit them to their own old
    # component on the finer grid), subtract them from the target
    copy = _copy_components(sky_old, sky_new, reuse, reuse_log, samples) if reuse else {}
    if sky_old.grid != sky_new.grid and any(a == "copy" for _, a in copy.values()):
        print("reuse in the pre-fit: the sky grid changed, nothing is copied")
        copy = {n: (o, "refit" if a == "copy" else a) for n, (o, a) in copy.items()}

    def _taken(action):
        return {n: o for n, (o, a) in copy.items() if a == action and "[" not in n}

    def _taken_tiles(action):  # {new tile prefix: {new index: (old tile prefix, old index)}}
        return tile_copies({n: o for n, (o, a) in copy.items() if a == action and "[" in n})

    copied_obj, copied_tiles = _taken("copy"), _taken_tiles("copy")
    zoom_obj, zoom_tiles = _taken("zoom"), _taken_tiles("zoom")
    taken_obj = copied_obj | zoom_obj
    taken_tiles = {p: copied_tiles.get(p, {}) | zoom_tiles.get(p, {}) for p in set(copied_tiles) | set(zoom_tiles)}
    n_tiles = _n_tiles(sky_old, sky_new)
    old_tree = domain_tree(samples) if copy else {}
    old_by_prefix = {m.prefix: m for m in sky_old.models}
    # skip path: nothing new, changed or removed -> every component (and the background) is copied, no fit
    skip = None
    if copy and not (zoom_obj or zoom_tiles):
        skip = _skip_tree(samples, sky_old, sky_new, copied_obj, copied_tiles, old_tree)
    ofs_dct = {}
    if skip is not None:
        print("reuse in the pre-fit: nothing changed, all components and the background copied: no fit (skip path)")
        ptree, skip_ofs = skip
        ofs_dct = skip_ofs if offsets else {}
    else:
        rec_old_full = rec_old  # the old reconstruction before the kept components are subtracted (background refit)
        taken_img = 0.0
        if taken_obj or taken_tiles:
            # on the old sky grid, as the old reconstruction (at a zoom step the sky grid is refined)
            taken_img = _copied_image(samples, sky_old, sky_old, copy, mask_dct)
            rec_old = np.asarray(rec_old) - taken_img

        # optimize the new background model on the old reconstruction (mask regions around point sources and the object boxes)
        sky_bg = sky_new.background.copy()
        rec_bg = map_signal(sky_old.grid, sky_bg.grid)(rec_old)
        msk_bg = mask_box[sky_bg.prefix]
        if taken_obj or taken_tiles:
            # the regions of copied / zoom-fitted components hold only the old background now: fit it there as well
            msk_bg = _background_mask(sky_new, sky_bg, mask_dct, taken_obj, taken_tiles)
        sky_bg.mask = msk_bg
        pos_bg = optimize_and_plot(
            key=keys.pop(),
            sky=sky_bg,
            data=np.where(msk_bg, rec_bg, 0.0),
            noise=noise.copy(),
            opt_dct=opt_dct,
            plot_dct=plot_dct | dict(name=f"{it}_{sky_bg.prefix}.png"),
            style_dct=style_dct,
            step=f"pre-fit · it {it} · {sky_bg.prefix}",
        )
        ptree |= pos_bg.tree

        sky_bg.mask = None
        rec_sub = map_signal(sky_old.grid, sky_new.grid)(rec_old) - map_signal(
            sky_bg.grid, sky_new.grid
        )(np.asarray(sky_bg(pos_bg)))
        rec_sub = rec_sub.clip(0, None)
        ofs_dct = {}

        # optimize the new object and tile models on the corresponding regions of the old reconstruction.
        # nested_first: points and tiles first, their fits are subtracted from the objects' targets
        nested = np.zeros(np.shape(rec_sub))
        skip = {k: [int(x) for x in v] for k, v in (skip_copies or {}).items()}
        if skip:
            print(f"pre-fit: sources found only in the residual stay at the prior median: {skip}")
        # embedded points (inside object boxes): fitted above their local level, subtracted from the objects
        embedded = embedded_point_levels(sky_new, rec_sub, mask_box, mask_dct) if embedded else {}
        nested_emb = np.zeros(np.shape(rec_sub))
        for po, (_, emb) in embedded.items():
            print(f"pre-fit: {po} has embedded point sources (on object masks, {int(emb.sum())} px of point masks)")
        order = sky_new.points + sky_new.tiles + sky_new.objects if nested_first else sky_new.points + sky_new.objects + sky_new.tiles
        for sky_ci in order:
            if sky_ci.prefix in copied_obj:
                # copied: latent parameters of the old component, its offset is already in the model section
                ptree |= renamed_latents(old_tree, copied_obj[sky_ci.prefix], sky_ci.prefix)
                continue
            if sky_ci.prefix in zoom_obj:
                # zoom-fit: the old component, refined, is the target in the component's own space; no masks,
                # its offset is already in the model section (the old one)
                sky_oi = old_by_prefix[zoom_obj[sky_ci.prefix]]
                data_ni = own_to_new(sky_oi, sky_ci, samples.mean(partial(component_own, sky_oi)))
                print(f"reuse in the pre-fit: zoom-fit of {sky_ci.prefix} (= {sky_oi.prefix}) in its own space {data_ni.shape}")
                pos_ci = own_kl_fit(keys.pop(), sky_ci, data_ni, opt_dct, max_std=noise.get("max_std", 1e-5), level=level)
                pos_ci = optimize_and_plot(  # plot only (no opt_dct)
                    key=key,
                    sky=sky_ci,
                    data=map_signal(sky_oi.grid, sky_ci.grid)(samples.mean(sky_oi)),
                    pos=pos_ci,
                    plot_dct=plot_dct | dict(name=f"{it}_{sky_ci.prefix}.png"),
                    style_dct=style_dct,
                    step=f"pre-fit · it {it} · {sky_ci.prefix} · zoom-fit",
                )
                ptree |= pos_ci.tree
                continue
            is_tiles = isinstance(sky_ci, TileModel)
            # kept tiles of this tile component: {new index: (old tile prefix, old index)}
            ct = copied_tiles.get(sky_ci.prefix, {}) if is_tiles else {}
            zt = zoom_tiles.get(sky_ci.prefix, {}) if is_tiles else {}
            tt = taken_tiles.get(sky_ci.prefix, {}) if is_tiles else {}
            if is_tiles and ct and not zt and len(ct) == sky_ci.tiles.grid.n_copies:
                init = {k: np.zeros(v.shape) for k, v in domain_tree(sky_ci).items()}
                ptree |= tile_slices(old_tree, None, sky_ci.prefix, init, ct, n_tiles)
                continue
            is_obj = not isinstance(sky_ci, PointModel | TileModel)
            if is_obj and (nested_first or embedded):
                target = np.clip(np.asarray(rec_sub) - (nested if nested_first else nested_emb), 0, None)
            elif sky_ci.prefix in embedded:
                target = np.clip(np.asarray(rec_sub) - embedded[sky_ci.prefix][0], 0, None)  # broadcast over frequencies
            else:
                target = rec_sub
            sub_ci = map_signal(sky_new.grid, sky_ci.grid)(target)
            msk_ci = mask_box[sky_ci.prefix]
            if offsets:
                ofs_dct[sky_ci.prefix] = get_offset(sky_ci, sub_ci, msk_ci, sky_ci.freq)
                if is_tiles and tt:
                    # copied and zoom-fitted tiles keep the offsets of their model section
                    ofs = [float(v) for v in np.atleast_1d(ofs_dct[sky_ci.prefix])]
                    cur = np.atleast_1d(np.squeeze(np.asarray(sky_ci.tiles.offset)))
                    for kn in tt:
                        ofs[kn] = float(cur[kn])
                    ofs_dct[sky_ci.prefix] = ofs
                if skip.get(sky_ci.prefix):
                    # sources found only in the residual keep the offset of the model step (their residual flux)
                    cur = _copy_offsets(sky_ci)
                    ofs = [float(v) for v in np.atleast_1d(ofs_dct[sky_ci.prefix])]
                    for kn in skip[sky_ci.prefix]:
                        ofs[kn] = float(cur[kn])
                    ofs_dct[sky_ci.prefix] = ofs
                sky_ci.set_offset(ofs_dct[sky_ci.prefix])
            if isinstance(sky_ci, PointModel | TileModel):
                msk_ci = msk_ci.sum(axis=0).clip(0, 1)
            if is_tiles and zt:
                # zoom step with kept tiles: all tiles in their own space (per copy), the zoom-fitted (and copied)
                # ones on their own old tile, refined, the others on their cut-out of the target
                data_own = own_target(sky_ci, np.where(msk_ci, sub_ci, 0.0))
                shape_own = np.shape(data_own)
                data_own = np.array(_with_copy_axis(sky_ci, data_own), dtype="float64")
                for kn, a in _old_tiles_own(samples, sky_old, sky_ci, tt).items():
                    data_own[kn] = a.reshape(data_own[kn].shape)
                data_own = data_own.reshape(shape_own)
                print(f"reuse in the pre-fit: tiles {sorted(zt)} zoom-fitted, {sky_ci.prefix} in its own space")
                pos_ci = own_kl_fit(
                    keys.pop(), sky_ci, data_own, opt_dct, max_std=noise.get("max_std", 1e-5), level=level, per_copy=False
                )
                taken_new = np.asarray(map_signal(sky_old.grid, sky_new.grid)(taken_img))
                plot_data = np.where(msk_ci, map_signal(sky_new.grid, sky_ci.grid)(np.asarray(rec_sub) + taken_new), 0.0)
                pos_ci = optimize_and_plot(  # plot only (no opt_dct)
                    key=key,
                    sky=sky_ci,
                    data=plot_data,
                    pos=pos_ci,
                    plot_dct=plot_dct | dict(name=f"{it}_{sky_ci.prefix}.png"),
                    style_dct=style_dct,
                    step=f"pre-fit · it {it} · {sky_ci.prefix} · zoom-fit",
                )
                ptree |= pos_ci.tree
                if ct:
                    ptree |= tile_slices(old_tree, None, sky_ci.prefix, pos_ci.tree, ct, n_tiles)
                if skip.get(sky_ci.prefix):
                    ptree = _reset_copies(ptree, sky_ci, skip[sky_ci.prefix])
                if nested_first:
                    img = np.asarray(map_signal(sky_ci.grid, sky_new.grid)(np.asarray(sky_ci(pos_ci))), dtype="float64")
                    regions = box_regions(sky_new, sky_new.grid)
                    fitted = [
                        r for k, r in regions.items()
                        if k.startswith(sky_ci.prefix + "[") and int(k.split("[")[1][:-1]) not in tt
                    ]
                    img = np.where(np.any(fitted, axis=0), img, 0.0) if fitted else np.zeros_like(img)
                    nested = nested + img.reshape(np.shape(nested))
                continue
            pos0 = None
            if level and not isinstance(sky_ci, PointModel):
                # start at the flux of the target (points: their offset is already the flux)
                pos0 = start_level(random.fold_in(keys[-1], 1), sky_ci, own_target(sky_ci, np.where(msk_ci, sub_ci, 0.0)))
            pos_ci = optimize_and_plot(
                key=keys.pop(),
                sky=sky_ci,
                data=np.where(msk_ci, sub_ci, 0.0),
                pos=pos0,
                noise=noise.copy(),
                opt_dct=opt_dct,
                plot_dct=plot_dct | dict(name=f"{it}_{sky_ci.prefix}.png"),
                style_dct=style_dct,
                step=f"pre-fit · it {it} · {sky_ci.prefix}",
            )
            ptree |= pos_ci.tree
            if skip.get(sky_ci.prefix):
                ptree = _reset_copies(ptree, sky_ci, skip[sky_ci.prefix])
            if sky_ci.prefix in embedded and not nested_first:
                # the fitted embedded points, for the objects' targets
                img = np.asarray(map_signal(sky_ci.grid, sky_new.grid)(np.asarray(sky_ci(pos_ci))), dtype="float64")
                emb = embedded[sky_ci.prefix][1]
                nested_emb = nested_emb + np.where(emb, img, 0.0).reshape(np.shape(nested_emb))
            if nested_first and not is_obj:
                # fitted point / tile image for the objects' targets (copied tiles are already subtracted)
                img = np.asarray(map_signal(sky_ci.grid, sky_new.grid)(np.asarray(sky_ci(pos_ci))), dtype="float64")
                if is_tiles and ct:
                    regions = box_regions(sky_new, sky_new.grid)
                    fitted = [
                        r for k, r in regions.items()
                        if k.startswith(sky_ci.prefix + "[") and int(k.split("[")[1][:-1]) not in ct
                    ]
                    img = np.where(np.any(fitted, axis=0), img, 0.0) if fitted else np.zeros_like(img)
                nested = nested + img.reshape(np.shape(nested))
            if is_tiles and ct:
                ptree |= tile_slices(old_tree, None, sky_ci.prefix, pos_ci.tree, ct, n_tiles)

    if refit_background is not None and skip is None:
        ptree = refit_background_fit(
            keys.pop() if keys else key, sky_new, ptree, map_signal(sky_old.grid, sky_new.grid)(rec_old_full),
            refit_background, opt_dct, noise=noise.copy(), plot_dct=plot_dct, style_dct=style_dct, it=it,
        )

    if reanchor and offsets:
        if skip is not None:
            keep = {m.prefix: None for m in sky_new.models if not isinstance(m, PointModel)}
        else:
            keep = dict.fromkeys(taken_obj)
            for p, tiles in taken_tiles.items():
                keep[p] = sorted(tiles)
        if keep:
            ptree, ofs_dct = reanchor_offsets(sky_new, ptree, ofs_dct, keep)

    rec_sky = map_signal(sky_old.grid, sky_new.grid)(rec_old)
    pos_sky = optimize_and_plot(
        key=keys.pop(),
        sky=sky_new,
        data=rec_sky,
        noise=noise.copy(),
        pos=Vector(ptree),
        opt_dct=None,
        plot_dct=plot_dct | dict(name=f"{it}_{sky_new.prefix}.png"),
        style_dct=style_dct,
        step=f"pre-fit · it {it} · {sky_new.prefix}",
    )
    ptree = pos_sky.tree

    # load learned noise scaling of the previous iteration if available
    nm_old = lh_old["noise_model"]
    nm_new = lh_new["noise_model"]
    if isinstance(nm_old, NoiseModel) and isinstance(nm_new, NoiseModel) and not reset_noise:
        nm_val = domain_tree(samples)[nm_old.prefix]
        if np.shape(nm_val) == tuple(nm_new.model.target.shape):
            ptree[nm_new.prefix] = nm_val
        else:
            # the noise scaling of the fast likelihood lives on the Fourier grid of the sky: a zoom changes it, and
            # the values cannot be mapped like a sky image; the new noise model starts at its prior
            print(f"noise model {nm_new.prefix}: new shape (zoom), starts at its prior")

    key, k_p = random.split(key)
    pos_new = random_init(
        k_p, [v for v in lh_new.values() if isinstance(v, Model)], ptree, factor=0.01
    )

    print("New model parameters:")
    for k, v in domain_tree(pos_new).items():
        print(f"  {k}:", v.shape)

    samples_new = MySamples(pos=pos_new, samples=None, keys=None)

    return samples_new, ofs_dct



def refit_background_fit(key, sky, ptree, rec_old, core, opt_dct, noise=None, plot_dct=None, style_dct=None, it=None):
    """Fit the background once more after the components: on the old reconstruction minus the fitted components,
    everywhere except the detections (``core``, on the sky grid of ``sky``), starting from the current background.

    Under the margins of the component masks, the first background fit only extrapolated from outside; here the
    background takes what the components leave there. Pixels where the components exceed the old reconstruction
    (target <= 0) are left out (the background is positive). Returns the parameter tree with the new background.
    """
    sky_bg = sky.background.copy()
    pos = Vector(dict(ptree))
    full = np.asarray(sky(pos), dtype="float64")
    bg_now = np.asarray(map_signal(sky_bg.grid, sky.grid)(np.asarray(sky_bg(pos))), dtype="float64")
    target = np.asarray(rec_old, dtype="float64").reshape(full.shape) - (full - bg_now)
    core = np.asarray(core, dtype="float64").reshape(full.shape[-2:])
    if sky_bg.grid != sky.grid:
        target = np.asarray(map_signal(sky.grid, sky_bg.grid)(target))
        core = np.asarray(map_signal(sky.grid, sky_bg.grid)(core))
    msk = (core <= 0) & (np.asarray(target).reshape(core.shape) > 0)
    print(f"pre-fit: background refit on old - components, {int(msk.sum())} px (detections and {int((target <= 0).sum())} "
          f"px with target <= 0 left out)")
    sky_bg.mask = msk
    keys = domain_keys(sky_bg)
    # all iterations of the transition, no early stop: stopped after 5 KL steps (m20 it 5) the refit had drifted from
    # its start outside the components (0.36 % -> 0.47 %), after all 15 it improves there as well (0.27 %)
    opt_dct = {k: v for k, v in dict(opt_dct).items() if k != "early_stop"}
    pos_bg = optimize_and_plot(
        key=key,
        sky=sky_bg,
        data=np.where(msk, np.asarray(target).reshape(msk.shape), 0.0),
        pos=Vector({k: v for k, v in dict(ptree).items() if k in keys}),
        noise=noise,
        opt_dct=opt_dct,
        plot_dct=(plot_dct or dict(odir=None)) | dict(name=f"{it}_{sky_bg.prefix}_refit.png"),
        style_dct=style_dct,
        step=f"pre-fit · it {it} · {sky_bg.prefix} refit",
    )
    sky_bg.mask = None
    return dict(ptree) | dict(pos_bg.tree)


def embedded_point_levels(sky, rec_sub, masks, mask_dct, r_in=3.0, r_out=6.0, margin=3.0):
    """Local level under the embedded point sources of a sky model: points on an object's emission, i.e.
    within `margin` base pixels of the detection (core >= 1) of an object mask of `mask_dct`.

    An embedded point sits on the emission of its object: it is fitted on the target minus the median of
    the ring r_in < r <= r_out base pixels around it, and its fit is subtracted from the object's target.

    Returns
    -------
    dict
        ``{point prefix: (level map on the sky grid, mask of the embedded points)}`` for the point
        components with embedded points; the level map holds each point's level within its mask.
    """
    from scipy.ndimage import binary_dilation

    from .reuse import CORE

    cores = [np.asarray(remove_freq_axis(np.asarray(v), sky.freq)) >= CORE for k, v in mask_dct.items() if k[0] == "o"]
    if not any(c.any() for c in cores) or not sky.points:
        return {}
    img = np.asarray(remove_freq_axis(np.asarray(rec_sub), sky.freq), dtype="float64")
    lims0 = np.asarray(sky.grid.lims, dtype="float64")[:, 0]
    fac = np.asarray(sky.grid.fac, dtype="float64")
    inside = binary_dilation(np.any(cores, axis=0).reshape(img.shape), iterations=max(1, int(round(margin * fac.max()))))
    out = {}
    for pm in sky.points:
        coos = np.asarray(pm.points.grid.coordinates, dtype="float64").reshape(-1, 2)
        pix = np.round((coos - lims0) * fac - 0.5).astype(int)
        msk = np.asarray(remove_freq_axis(np.asarray(masks[pm.prefix]), sky.freq)).reshape((-1,) + img.shape) > 0
        level, emb = np.zeros(img.shape), np.zeros(img.shape, dtype=bool)
        for (i, j), m in zip(pix, msk, strict=True):
            if not (0 <= i < img.shape[0] and 0 <= j < img.shape[1] and inside[i, j]):
                continue
            n = int(np.ceil(r_out * fac.max()))
            i0, i1, j0, j1 = max(i - n, 0), min(i + n + 1, img.shape[0]), max(j - n, 0), min(j + n + 1, img.shape[1])
            ii, jj = np.mgrid[i0:i1, j0:j1]
            rr = np.hypot(ii - i, jj - j) / fac.max()
            ring = img[i0:i1, j0:j1][(rr > r_in) & (rr <= r_out)]
            if ring.size:
                level = np.where(m, np.maximum(level, float(np.median(ring))), level)
                emb |= m
        if emb.any():
            out[pm.prefix] = (level, emb)
    return out


def _copy_offsets(model):
    """Offset of every copy of a point or tile component."""
    sig = model.points if isinstance(model, PointModel) else model.tiles
    off = np.asarray(sig.offset, dtype="float64")
    return off.reshape(_n_copies(model), -1)[:, 0]


def _reset_copies(tree, model, copies):
    """Latent parameters of some copies of a point or tile component set to 0 (prior median)."""
    tree = dict(tree)
    n = _n_copies(model)
    for key in domain_tree(model):
        if key not in tree:
            continue
        a = np.array(tree[key], dtype="float64", copy=True)
        if n == 1:
            if 0 in copies:
                a[...] = 0.0
        else:
            a[list(copies)] = 0.0
        tree[key] = a
    return tree


def _n_tiles(*skies):
    """``{tile prefix: number of tiles}`` of the tile components of sky models."""
    return {m.prefix: m.tiles.grid.n_copies for sky in skies for m in sky.models if isinstance(m, TileModel)}


def _skip_tree(samples, sky_old, sky_new, copied_obj, copied_tiles, old_tree, rtol=1e-6):
    """Latent parameters and offsets of the whole new sky if nothing changed, else None (skip path of
    the pre-fit): ``(tree, {new prefix: old offset})``.

    Nothing changed: the same sky and background grid, every new object and tile copied from an old
    one and every old object and tile copied (none dropped), the same point sources (positions), and
    the copied parameters have exactly the shapes of the new model. The model step sets a new offset
    for the background and the points every iteration, so the old offsets are taken over as well (and
    set on the new models). Final check: the new sky at the copied latents reproduces the old sky at
    its latent mean (``rtol``); otherwise the offsets are restored and None is returned.
    """
    if not isinstance(sky_old, ComponentModel) or sky_old.grid != sky_new.grid:
        return None
    bo, bn = sky_old.background, sky_new.background
    if bo.grid != bn.grid:
        return None
    tree = renamed_latents(old_tree, bo.prefix, bn.prefix)

    def kind(models, cls):
        return [m for m in models[1:] if isinstance(m, cls)]

    old_obj = [m for m in sky_old.models[1:] if not isinstance(m, PointModel | TileModel)]
    new_obj = [m for m in sky_new.models[1:] if not isinstance(m, PointModel | TileModel)]
    if set(copied_obj) != {m.prefix for m in new_obj} or set(copied_obj.values()) != {m.prefix for m in old_obj}:
        return None
    for n, o in copied_obj.items():
        tree |= renamed_latents(old_tree, o, n)

    # tiles (several tile components): every new tile copied, every old tile used exactly once
    old_t, new_t = kind(sky_old.models, TileModel), kind(sky_new.models, TileModel)
    if set(copied_tiles) - {nt.prefix for nt in new_t}:
        return None
    used = []
    for nt in new_t:
        ct = copied_tiles.get(nt.prefix, {})
        if sorted(ct) != list(range(nt.tiles.grid.n_copies)):
            return None
        used += list(ct.values())
        init = {k: np.zeros(np.shape(v)) for k, v in domain_tree(nt).items()}
        tree |= tile_slices(old_tree, None, nt.prefix, init, ct, _n_tiles(sky_old, sky_new))
    if sorted(used) != sorted((ot.prefix, k) for ot in old_t for k in range(ot.tiles.grid.n_copies)):
        return None

    old_p, new_p = kind(sky_old.models, PointModel), kind(sky_new.models, PointModel)
    if len(old_p) != len(new_p):
        return None
    for po, pn in zip(old_p, new_p, strict=True):
        co = np.asarray(po.points.grid.coordinates, dtype="float64")
        cn = np.asarray(pn.points.grid.coordinates, dtype="float64")
        if co.shape != cn.shape or not np.allclose(co, cn):
            return None
        tree |= renamed_latents(old_tree, po.prefix, pn.prefix)

    want = {k: np.shape(v) for k, v in domain_tree(sky_new).items()}
    if set(tree) != set(want) or any(np.shape(tree[k]) != want[k] for k in want):
        return None

    def per_copy(m):
        o = m.tiles.offset if isinstance(m, TileModel) else m.points.offset
        o = np.asarray(o, dtype="float64")
        return o.reshape(o.shape[0], -1)[:, 0]

    ofs = {bn.prefix: float(np.asarray(bo.offset))}
    old_by = {m.prefix: m for m in sky_old.models}
    for n, o in copied_obj.items():
        ofs[n] = float(np.asarray(old_by[o].offset))
    for nt in new_t:
        ct = copied_tiles[nt.prefix]
        ofs[nt.prefix] = [float(per_copy(old_by[po])[ko]) for po, ko in (ct[k] for k in range(nt.tiles.grid.n_copies))]
    for po, pn in zip(old_p, new_p, strict=True):
        ofs[pn.prefix] = [float(v) for v in per_copy(po)]

    new_by = {m.prefix: m for m in sky_new.models}
    before = {}
    for k, v in ofs.items():
        m = new_by[k]
        before[k] = (
            per_copy(m).tolist() if isinstance(m, TileModel | PointModel) else float(np.asarray(m.offset))
        )
        m.set_offset(v)
    img_new = np.asarray(sky_new(Vector(tree)), dtype="float64")
    img_old = np.asarray(sky_old(samples.pos), dtype="float64")
    diff = np.max(np.abs(img_new - img_old)) / max(np.max(np.abs(img_old)), 1e-300)
    if not diff <= rtol:
        print(f"reuse in the pre-fit: skip path rejected, the copied sky differs from the old one ({diff:.2e})")
        for k, v in before.items():
            new_by[k].set_offset(v)
        return None
    return tree, ofs


def reanchor_offsets(sky, tree, ofs_dct, keep):
    """Move the zero-mode shift of components into their offsets: the same image, zero mode at its prior mean.

    The log brightness is ``field + zero mode + offset`` with ``zero mode = mean + std * xi``
    (latent ``'{prefix} i0 zeromode'``), so ``xi -> 0`` and ``offset -> offset + std * xi`` keep the
    image and centre the prior on the current brightness. The shift is measured as the log ratio
    of the component with and without its zero-mode excitation (per copy for tiles).

    Parameters
    ----------
    sky : ComponentModel
        The new sky model; the offsets of its components are updated (``set_offset``).
    tree : dict
        Latent parameters of the new sky (not changed; a new dict is returned).
    ofs_dct : dict
        Offsets for the model file ``{prefix: offset}``; missing entries are taken from the models.
    keep : dict
        ``{prefix: None}`` for whole components, ``{prefix: [copy indices]}`` for some tiles.

    Returns
    -------
    tree, ofs_dct : dict
        Latents with the zero-mode excitations of these components at 0, offsets shifted.
    """
    tree, ofs_dct = dict(tree), dict(ofs_dct)
    by = {m.prefix: m for m in sky.models}
    for prefix, idx in keep.items():
        m = by.get(prefix)
        key = f"{prefix} i0 zeromode"
        if m is None or isinstance(m, PointModel) or key not in tree:
            continue
        xi = np.asarray(tree[key], dtype="float64")
        xi0 = np.zeros_like(xi)
        if idx is not None and isinstance(m, TileModel) and m.tiles.grid.n_copies == 1:
            idx = None  # a single tile: no copy axis, the whole component
        if idx is not None:
            sel = np.zeros(xi.shape[0], bool)
            sel[list(idx)] = True
            xi0 = np.where(sel.reshape((-1,) + (1,) * (xi.ndim - 1)), 0.0, xi)
        t0 = dict(tree) | {key: xi0}
        a = np.asarray(component_own(m, Vector(tree)), dtype="float64")
        b = np.asarray(component_own(m, Vector(t0)), dtype="float64")
        if isinstance(m, TileModel):
            a, b = _per_copy(m, a).sum(axis=1), _per_copy(m, b).sum(axis=1)
            o = np.asarray(m.tiles.offset, dtype="float64")
            old = np.asarray(ofs_dct.get(prefix, o.reshape(o.shape[0], -1)[:, 0]), dtype="float64").reshape(-1)
            new = old + np.log(a / b)
            new_list = [float(v) for v in new]
            m.set_offset(new_list)
            ofs_dct[prefix] = new_list
        else:
            old = float(np.asarray(ofs_dct.get(prefix, np.asarray(m.offset)), dtype="float64").reshape(-1)[0])
            new = old + float(np.log(a.sum() / b.sum()))
            m.set_offset(new)
            ofs_dct[prefix] = new
        tree[key] = xi0
        shift = np.atleast_1d(np.asarray(new) - old)
        print(f"re-anchored {prefix}" + (f" ({len(idx)} tiles)" if idx is not None else "")
              + f": offset shift {np.abs(shift).max():.3g} at most, zero mode back to its prior mean")
    return tree, ofs_dct


def _unstable_latents(samples, models, names, max_ratio=3.0):
    """Old components (names, tiles as ``prefix[k]``) whose image at the latent mean differs from their
    posterior mean by more than ``max_ratio`` in the peak: a copied latent mean would start far off the
    old reconstruction (strongly non-linear models at extreme latent values)."""
    out = {}
    for m in models:
        sel = [n for n in names if n.split("[")[0] == m.prefix]
        if not sel:
            continue
        at_pos = np.asarray(component_own(m, samples.pos))
        mean = np.asarray(samples.mean(partial(component_own, m)))
        if isinstance(m, TileModel | PointModel):
            pk_pos, pk_mean = _per_copy(m, at_pos).max(axis=1), _per_copy(m, mean).max(axis=1)
            idx = {n: int(n.split("[")[1][:-1]) for n in sel if "[" in n}
        else:
            pk_pos, pk_mean, idx = np.atleast_1d(at_pos.max()), np.atleast_1d(mean.max()), {n: 0 for n in sel}
        for n, k in idx.items():
            r = float(pk_pos[k]) / max(float(pk_mean[k]), 1e-300)
            if not 1 / max_ratio <= r <= max_ratio:
                out[n] = r
    return out


def _copy_components(sky_old, sky_new, reuse, reuse_log, samples=None):
    """Copy decisions of the kept components: ``{new name: (old name, 'copy' | 'refit')}``. With ``samples``,
    components whose old latent mean is far off their posterior mean (``_unstable_latents``) are refitted."""
    old_t = next((m for m in sky_old.models if isinstance(m, TileModel)), None)
    new_t = next((m for m in sky_new.models if isinstance(m, TileModel)), None)
    pairs = kept_pairs(reuse, new_t.prefix if new_t else "", old_t.prefix if old_t else "")
    new_reg, old_reg = box_regions(sky_new, sky_new.grid), box_regions(sky_old, sky_new.grid)
    by_prefix_old = {m.prefix: m for m in sky_old.models}
    by_prefix_new = {m.prefix: m for m in sky_new.models}

    def grid_of(model):
        return model.tiles.grid if isinstance(model, TileModel) else model.grid

    same_grid = {}
    for n, o in pairs.items():
        gn, go = grid_of(by_prefix_new[n.split("[")[0]]), grid_of(by_prefix_old[o.split("[")[0]])
        idx = (int(n.split("[")[1][:-1]), int(o.split("[")[1][:-1])) if "[" in n else (None, None)
        same_grid[n] = _grid_relation(gn, go, *idx)
    unstable = {}
    if samples is not None:
        bad = _unstable_latents(samples, sky_old.models, set(pairs.values()))
        unstable = {n: bad[o] for n, o in pairs.items() if o in bad}
        for n, r in unstable.items():
            print(f"reuse in the pre-fit: {pairs[n]} not copied, peak at its latent mean {r:.3g} x its posterior mean")
    plan = copy_plan(new_reg, old_reg, pairs, same_grid, unstable=unstable)
    decisions = {n: dict(old=pairs.get(n)) | d for n, d in plan.items()}
    n_copy = sum(d["action"] == "copy" for d in plan.values())
    n_zoom = sum(d["action"] == "zoom" for d in plan.values())
    print(f"reuse in the pre-fit: {n_copy} of {len(plan)} components copied, {n_zoom} zoom-fitted")
    for n, d in decisions.items():
        took = d["action"] in ("copy", "zoom")
        print(f"  {n}: {d['action']}" + (f" = {d['old']}" if took else f" ({d.get('reason', 'not kept')})"))
    if reuse_log:
        import json

        os.makedirs(os.path.dirname(reuse_log) or ".", exist_ok=True)
        with open(reuse_log, "w") as f:
            json.dump(decisions, f, indent=1)
    return {n: (pairs[n], d["action"]) for n, d in plan.items() if n in pairs}

def _grid_relation(gn, go, kn=None, ko=None):
    """Grid of a kept component against its old one: 'same', 'zoom' (the same box refined by a whole
    factor) or False. Tiles: the grids of the tile components and the indices of the two copies."""
    fn, fo = np.asarray(gn.fac, dtype="float64"), np.asarray(go.fac, dtype="float64")
    sn, so = np.asarray(gn.shape)[-2:], np.asarray(go.shape)[-2:]
    if np.all(fn == fo) and np.all(sn == so):
        return "same"
    ratio = fn / fo
    whole = np.all(ratio > 1) and np.allclose(ratio, np.round(ratio)) and np.all(ratio == ratio.flat[0])
    if whole and np.all(sn == np.round(ratio.flat[0]) * so):
        lims_n = np.asarray(gn.lims, dtype="float64")
        lims_o = np.asarray(go.lims, dtype="float64")
        if kn is not None:
            lims_n, lims_o = lims_n.reshape(-1, 2, 2)[kn], lims_o.reshape(-1, 2, 2)[ko]
        if lims_n.shape == lims_o.shape and np.allclose(lims_n, lims_o):
            return "zoom"
    return False


def _old_tiles_own(samples, sky_old, new_t, tiles):
    """Old tiles in their own space, refined to the new tile grid: ``{new index: array}`` for
    ``tiles = {new index: (old tile prefix, old index)}``."""
    by = {m.prefix: m for m in sky_old.models}
    out = {}
    for po in sorted({po for po, _ in tiles.values()}):
        old_t = by[po]
        ratio = int(round(float(np.asarray(new_t.tiles.grid.fac).flat[0] / np.asarray(old_t.tiles.grid.fac).flat[0])))
        own = _with_copy_axis(old_t, samples.mean(partial(component_own, old_t)))
        out |= {kn: np.asarray(upsample(own[ko], ratio)) for kn, (p, ko) in tiles.items() if p == po}
    return out


def _copied_image(samples, sky_old, sky_new, copy, mask_dct):
    """Old reconstruction of the copied and zoom-fitted components on the sky grid of ``sky_new`` (tiles:
    only those copies); pass ``sky_old`` as ``sky_new`` for the old sky grid."""
    to_new = map_signal(sky_old.grid, sky_new.grid) if sky_old.grid != sky_new.grid else (lambda a: a)
    by_prefix = {m.prefix: m for m in sky_old.models}
    out = 0.0
    regions = None
    tiles = {}
    for o, action in copy.values():
        if action not in ("copy", "zoom"):
            continue
        if "[" not in o:
            out = out + np.asarray(to_new(np.asarray(samples.mean(lambda x, m=by_prefix[o]: m(x, map=True)))))
        else:
            tiles.setdefault(o.split("[")[0], []).append(o)
    for prefix, names in tiles.items():
        img = np.asarray(to_new(np.asarray(samples.mean(lambda x, m=by_prefix[prefix]: m(x, map=True)))))
        regions = box_regions(sky_old, sky_new.grid) if regions is None else regions
        sel = np.any([regions[o] for o in names], axis=0)
        out = out + np.where(sel, img, 0.0)
    return out


def _background_mask(sky_new, sky_bg, mask_dct, copied_obj, copied_tiles):
    """Background mask: everywhere except the masks of the refitted components (on the background grid)."""
    refit = []
    for k, v in mask_dct.items():
        if k in ("sum",) or k.startswith("bg"):
            continue
        v = remove_freq_axis(np.asarray(v), sky_new.freq)
        if v.ndim == 3:  # tiles / points: one mask per copy
            refit += [m for i, m in enumerate(v) if not (k.startswith("t") and i in copied_tiles.get(k, {}))]
        elif k not in copied_obj:
            refit.append(v)
    msk = np.ones(sky_new.grid.shape) if not refit else 1.0 - np.clip(np.sum(refit, axis=0), 0, 1)
    msk = np.floor(np.asarray(map_signal(sky_new.grid, sky_bg.grid)(msk))) if sky_bg.grid != sky_new.grid else np.floor(msk)
    return np.asarray(msk.astype(bool))

def _field_part(model):
    """The SignalModel holding the log field of a component (the tiles' signal for tiles), or None."""
    if isinstance(model, TileModel):
        return model.tiles
    if isinstance(model, SignalModel) and not isinstance(model.grid, PointGrid):
        return model
    return None


def _suffixes(model, prefix):
    return {k[len(prefix):] for k in domain_keys(model)}


def spectral_zoom_applies(old, new):
    """Whether ``spectral_zoom`` maps ``old`` onto ``new``: background, object or tiles, a single frequency, the same
    parametrization (latent names after the prefix, with an excitation field ``... xi``), the same number of tiles and
    a grid refined by the same whole factor along both axes."""
    fo, fn = _field_part(old), _field_part(new)
    if fo is None or fn is None or fo.log_model is None or fn.log_model is None:
        return False
    if np.size(old.freq) != 1 or np.size(new.freq) != 1 or type(old) is not type(new):
        return False
    so, sn = _suffixes(fo.log_model, old.prefix), _suffixes(fn.log_model, new.prefix)
    if so != sn or not any(k.endswith(" xi") for k in so):
        return False
    shp_o, shp_n = tuple(fo.grid.shape)[-2:], tuple(fn.grid.shape)[-2:]
    z = [n / o for n, o in zip(shp_n, shp_o, strict=True)]
    if z[0] != z[1] or z[0] < 2 or z[0] != int(z[0]):
        return False
    return not isinstance(old, TileModel) or old.n_copies == new.n_copies


def _hartley(a):
    """Hartley transform of the correlated field (NIFTy's convention: mixing conventions flips the parity)."""
    from nifty.re.correlated_field import hartley

    return np.asarray(hartley(np.asarray(a), axes=(-2, -1)))


def band_limited_zoom(g, z, rolloff=0.0):
    """Band-limited (Fourier) interpolation of ``g`` (..., N0, N1) onto a grid refined by ``z``, at the new pixel
    centres (new pixel m at old index (m + 0.5) / z - 0.5), with a cosine roll-off over the top ``rolloff`` fraction of
    the old band per axis. Nyquist modes are split between +N/2 and -N/2 (the result stays real)."""
    n0, n1 = g.shape[-2:]
    G = np.fft.fft2(np.asarray(g, dtype="float64"), axes=(-2, -1))
    k0, k1 = np.fft.fftfreq(n0, 1 / n0), np.fft.fftfreq(n1, 1 / n1)
    K0, K1 = np.meshgrid(k0, k1, indexing="ij")
    G = G * np.exp(2j * np.pi * (K0 * (0.5 / z - 0.5) / n0 + K1 * (0.5 / z - 0.5) / n1))

    def window(k, n):
        r = np.abs(k) / (n / 2)
        if rolloff <= 0:
            return np.ones_like(r)
        return np.where(r <= 1 - rolloff, 1.0, 0.5 * (1 + np.cos(np.pi * np.clip((r - 1 + rolloff) / rolloff, 0, 1))))

    G = G * window(K0, n0) * window(K1, n1)
    nyq0, nyq1 = (K0 == -n0 / 2) & (n0 % 2 == 0), (K1 == -n1 / 2) & (n1 % 2 == 0)  # noqa: SIM300 (K0, K1: wave-number arrays)
    G = G * np.where(nyq0, 0.5, 1.0) * np.where(nyq1, 0.5, 1.0)
    out = np.zeros(g.shape[:-2] + (z * n0, z * n1), dtype=complex)
    for s0 in (1, -1):
        for s1 in (1, -1):
            use = (nyq0 if s0 < 0 else np.ones_like(nyq0)) & (nyq1 if s1 < 0 else np.ones_like(nyq1))
            kk0 = np.where(nyq0 & (s0 < 0), n0 // 2, K0).astype(int)
            kk1 = np.where(nyq1 & (s1 < 0), n1 // 2, K1).astype(int)
            out[..., kk0[use] % (z * n0), kk1[use] % (z * n1)] += G[..., use]
    return np.real(np.fft.ifft2(out, axes=(-2, -1))) * z * z


def spectral_zoom(old, new, x_old, rolloff=0.1):
    """Latent parameters of ``new`` (a background, object or tile component on a grid refined by a whole factor) that
    reproduce the log field of ``old`` at ``x_old`` band-limited (``band_limited_zoom``), with the new high modes at 0.

    The log field is linear in the excitations: with the other parameters of ``old`` copied (excitations of the
    non-parametric spectrum on the new k-grid at 0), the amplitude of the new field per mode follows from one
    evaluation at excitations 1, and the new excitations are the Hartley coefficients of the target divided by it.
    Other latents of ``new`` (e.g. a taper prior) are copied where their shape is unchanged, else 0. Returns None if
    the copied parameters do not give the same field without excitations (different meaning in the two models).
    """
    fo, fn = _field_part(old), _field_part(new)
    po, pn = old.prefix, new.prefix
    xi_o = next(k for k in x_old if k.startswith(po + " ") and k.endswith(" xi"))
    xi_n = pn + xi_o[len(po):]
    shapes = {k: tuple(v.shape) for k, v in dict(fn.log_model.domain).items()}
    x_new = {}
    for k, shp in shapes.items():
        ko = po + k[len(pn):]
        x_new[k] = np.asarray(x_old[ko]) if ko in x_old and np.shape(x_old[ko]) == shp else np.zeros(shp)

    def field(model, x, shp):
        return np.asarray(model.log_model(x), dtype="float64").reshape(shp)

    shp_o, shp_n = np.shape(x_old[xi_o]), shapes[xi_n]
    zeros_o = field(fo, {**x_old, xi_o: np.zeros(shp_o)}, shp_o)
    g_old = field(fo, x_old, shp_o) - zeros_o
    z = shp_n[-1] // shp_o[-1]
    target = band_limited_zoom(g_old, z, rolloff)
    zeros = field(fn, {**x_new, xi_n: np.zeros(shp_n)}, shp_n)
    # the copied parameters must mean the same in both models: the field without excitations is the same (e.g. a
    # latent of the same name could be a zero-mode scale in one model and a mean level in the other)
    if not np.allclose(band_limited_zoom(zeros_o, z), zeros, atol=1e-6 * max(1.0, np.abs(zeros_o).max())):
        return None
    n = shp_n[-1] * shp_n[-2]
    d = _hartley(field(fn, {**x_new, xi_n: np.ones(shp_n)}, shp_n) - zeros) / n  # amplitude per mode
    c = _hartley(target) / n
    ok = np.abs(d) > 1e-12 * np.max(np.abs(d))
    x_new[xi_n] = np.where(ok, c / np.where(ok, d, 1.0), 0.0)
    for k in domain_keys(new):  # e.g. taper parameters
        if k not in x_new:
            ko = po + k[len(pn):]
            shp = tuple(dict(domain_tree(new))[k].shape)
            x_new[k] = np.asarray(x_old[ko]) if ko in x_old and np.shape(x_old[ko]) == shp else np.zeros(shp)
    return x_new


def transition_zoom(
    key,
    samples,
    it,
    *,
    lh_old,
    lh_new,
    opt_dct,
    odir=None,
    noise=None,
    plot_dct=None,
    fit="kl",
    log_map=None,
    own_kl=None,
    flux_scale=1.0,
    reset_noise=False,
    style_dct=None,
    level=True,
    spectral=True,
    spectral_rolloff=0.1,
    **kwargs,
):
    """Transfer parameters to a higher-resolution (zoomed) grid.

    Re-optimises each component on the zoomed grid using the
    reprojected reconstruction from the previous iteration.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.
    samples : MySamples
        Samples from the previous iteration.
    it : int
        Current optimisation iteration number.
    lh_old : dict
        Likelihood dictionary for the previous iteration.
    lh_new : dict
        Likelihood dictionary for the new iteration.
    opt_dct : dict
        Optimisation parameters for the component fits.
    odir : str or None, optional
        Output directory for diagnostic plots. Default is None.
    noise : dict, optional
        Noise configuration for the sub-optimisations. Default uses
        ``max_std=1e-5``.
    plot_dct : dict, optional
        Plotting parameters. Default is ``{'norm': 'log'}``.
    fit : {'kl', 'own_kl', 'log_map', 'log_kl'}, optional
        How the components on a new grid are fitted to the old reconstruction:
        ``'kl'`` (default): KL fit (``opt_dct``) of the new component, mapped onto the
        full sky grid, to the old one; ``'own_kl'``: as ``'kl'``, but tiles and point
        sources in their own space, per copy (see ``own_kl_fit``); ``'log_map'``: MAP fit in log space of every
        component in its own space, per copy (each tile and each point source in its
        own array, no superposition; see ``log_map_fit``); ``'log_kl'``: the
        same log-space fit of every component in its own space, but optimised with the
        KL (``opt_dct``, with samples) instead of MAP (see ``log_kl_fit``). Components on
        an unchanged grid with matching parameters are copied in all cases.
    log_map : dict, optional
        Keyword arguments of ``log_map_fit`` for ``fit='log_map'`` (``sigma``,
        ``rel``, ``maxiter``, ``cg_maxiter``), of ``log_kl_fit`` for ``fit='log_kl'``
        (``sigma``, ``rel``).
    own_kl : dict, optional
        Start help of ``own_kl_fit`` for ``fit='own_kl'``: ``level`` (default True) and
        ``taper`` (default False) as in ``own_kl_fit``, ``taper_rel`` for the tiles (default
        1, the brightest pixel), and ``signals``: prefixes of signal components (e.g.
        ``[o0, o1]``) that are also fitted with ``own_kl_fit`` (default none), with
        ``signal_taper_rel`` (default 0.01).
    flux_scale : float, optional
        Factor applied to the old reconstruction before the new components are fitted to
        it, for new data on a different flux scale. The offsets of the new sky components
        are expected to be shifted by ln(flux_scale) (``zoom_extension``), so that copied
        components are scaled as well. Default is 1.0.
    reset_noise : bool, optional
        If True, the learned noise scaling of the previous iteration is not copied and
        the new noise model starts at its prior (e.g. for new data or weights). Default is
        ``False``.
    style_dct : dict, optional
        Style of the pipeline plots (the ``base_style`` section, see ``split_style``).
        If given, target and fit of every component are plotted with ``plot_panels``
        (tiles as sub-grids, shared colorbar, step label), otherwise with
        ``plot_arrays``. Default is None.
    level : bool, optional
        ``fit='kl'``: start the fit of every component that is not copied (except point sources) at
        the flux of the old component (``start_level``). ``fit='own_kl'`` has its own ``level`` in
        ``own_kl``. Default is True.
    spectral : bool, optional
        Spectral zoom of the background, objects and tiles (``spectral_zoom``): their excitations are mapped mode by
        mode, so the new field is the old one, band-limited, with the new high modes at the prior median; no fit,
        and no 2x2 block pattern of the old pixels (which a fit to the old reconstruction mapped onto the new grid
        reproduces, and the data hardly constrain below the beam). Applies to single-frequency components with the
        same parametrization whose grid is refined by a whole factor; the others (point sources) use ``fit``.
        Default is True.
    spectral_rolloff : float, optional
        Fraction of the old band (per axis) over which the mapped modes are rolled off with a cosine towards the old
        Nyquist frequency, against ringing at sharp peaks; 0: hard cut. Default is 0.1.

    Returns
    -------
    samples_new : MySamples
        Samples initialised for the zoomed iteration.
    None
        Placeholder for consistency with ``transition_addt``.
    """
    if noise is None:
        noise = dict(max_std=1e-5, parameters=dict())
    if plot_dct is None:
        plot_dct = dict(norm="log")

    sky_old = lh_old["sky_model"]
    sky_new = lh_new["sky_model"]
    check_type(samples, MySamples)
    check_type(sky_old, ComponentModel)
    check_type(sky_new, ComponentModel)
    plot_dct = plot_dct.copy() | dict(label=None, grid=None, odir=odir)

    # initialize an empty position tree
    ptree = {}
    keys = list(random.split(key, len(sky_new.models) + 1))

    if fit not in ("kl", "own_kl", "log_map", "log_kl"):
        raise ValueError(f"Unknown fit `{fit}` of the zoom transition, use `kl`, `own_kl`, `log_map` or `log_kl`.")
    log_map = {} if log_map is None else dict(log_map)
    own_kl = {} if own_kl is None else dict(own_kl)
    own_signals = {str(p) for p in own_kl.pop("signals", ())}
    taper_rel = dict(tiles=own_kl.pop("taper_rel", 1.0), signals=own_kl.pop("signal_taper_rel", 0.01))

    # copy over matching model components
    for sky_oi, sky_ni in zip(sky_old.models, sky_new.models, strict=False):
        if sky_ni.grid not in sky_oi.grid and sky_oi.grid in sky_ni.grid:
            raise ValueError("Old and new sky model components have to match.")
        rec_oi = flux_scale * map_signal(sky_oi.grid, sky_ni.grid)(samples.mean(sky_oi))
        copied = {
            k.replace(sky_oi.prefix, sky_ni.prefix)
            for k in domain_keys(samples)
            if k.startswith(sky_oi.prefix)
        }
        same_params = copied == set(domain_keys(sky_ni))
        own_signal = isinstance(sky_ni, SignalModel) and sky_ni.prefix.split(".")[0] in own_signals
        own = fit == "own_kl" and (isinstance(sky_ni, (TileModel, PointModel)) or own_signal)
        spec = None
        if spectral and spectral_zoom_applies(sky_oi, sky_ni):
            x_old = {k: np.asarray(v) for k, v in domain_tree(samples).items() if k.startswith(sky_oi.prefix + " ")}
            spec = spectral_zoom(sky_oi, sky_ni, x_old, rolloff=spectral_rolloff)
            if spec is None:
                print(f"zoom transition: no spectral zoom of {sky_ni.prefix} (different parametrization), `{fit}` instead")
        if spec is not None:
            pos_ci = Vector(spec)
            print(f"zoom transition: spectral zoom of {sky_ni.prefix} (excitations mapped mode by mode, no fit)")
            pos_ci = optimize_and_plot(  # plot only (no opt_dct)
                key=key,
                sky=sky_ni,
                data=rec_oi,
                pos=pos_ci,
                plot_dct=plot_dct | dict(name=f"{it}_{sky_ni.prefix}.png"),
                style_dct=style_dct,
                step=f"zoom transition · it {it} · {sky_ni.prefix} (spectral)",
            )
        elif own and not (sky_ni.grid == sky_oi.grid and same_params):
            data_ni = flux_scale * own_to_new(sky_oi, sky_ni, samples.mean(partial(component_own, sky_oi)))
            print(f"zoom transition: KL fit of {sky_ni.prefix} in its own space {data_ni.shape}")
            pos_ci = own_kl_fit(
                keys.pop(),
                sky_ni,
                data_ni,
                opt_dct,
                max_std=noise.get("max_std", 1e-5),
                taper_rel=taper_rel["signals" if own_signal else "tiles"],
                **own_kl,
            )
            pos_ci = optimize_and_plot(  # plot only (no opt_dct)
                key=key,
                sky=sky_ni,
                data=rec_oi,
                pos=pos_ci,
                plot_dct=plot_dct | dict(name=f"{it}_{sky_ni.prefix}.png"),
                style_dct=style_dct,
                step=f"zoom transition · it {it} · {sky_ni.prefix}",
            )
        elif fit in ("log_map", "log_kl") and not (sky_ni.grid == sky_oi.grid and same_params):
            data_ni = flux_scale * own_to_new(sky_oi, sky_ni, samples.mean(partial(component_own, sky_oi)))
            how = "MAP" if fit == "log_map" else "KL"
            print(f"zoom transition: log-space {how} fit of {sky_ni.prefix} in its own space {data_ni.shape}")
            if fit == "log_map":
                pos_ci = log_map_fit(keys.pop(), sky_ni, data_ni, **log_map)
            else:
                pos_ci = log_kl_fit(keys.pop(), sky_ni, data_ni, opt_dct, **log_map)
            pos_ci = optimize_and_plot(  # plot only (no opt_dct)
                key=key,
                sky=sky_ni,
                data=rec_oi,
                pos=pos_ci,
                plot_dct=plot_dct | dict(name=f"{it}_{sky_ni.prefix}.png"),
                style_dct=style_dct,
                step=f"zoom transition · it {it} · {sky_ni.prefix}",
            )
        elif sky_ni.grid == sky_oi.grid:
            pos_ci = {
                k.replace(sky_oi.prefix, sky_ni.prefix): v
                for k, v in domain_tree(samples).items()
                if k.startswith(sky_oi.prefix)
            }
            pos_ci = optimize_and_plot(
                key=keys.pop(),
                sky=sky_ni,
                data=rec_oi,
                pos=Vector(pos_ci),
                plot_dct=plot_dct | dict(name=f"{it}_{sky_ni.prefix}.png"),
                style_dct=style_dct,
                step=f"zoom transition · it {it} · {sky_ni.prefix}",
            )
        else:
            pos0 = None
            if level and not isinstance(sky_ni, PointModel):
                # start at the flux of the old component (see transition_addt, ``level``)
                data_ni = flux_scale * own_to_new(sky_oi, sky_ni, samples.mean(partial(component_own, sky_oi)))
                pos0 = start_level(random.fold_in(keys[-1], 1), sky_ni, data_ni)
            pos_ci = optimize_and_plot(
                key=keys.pop(),
                sky=sky_ni,
                data=rec_oi,
                pos=pos0,
                noise=noise.copy(),
                opt_dct=opt_dct,
                plot_dct=plot_dct | dict(name=f"{it}_{sky_ni.prefix}.png"),
                style_dct=style_dct,
                step=f"zoom transition · it {it} · {sky_ni.prefix}",
            )
        ptree |= pos_ci.tree

    rec_sky = flux_scale * map_signal(sky_old.grid, sky_new.grid)(samples.mean(sky_old))
    pos_sky = optimize_and_plot(
        key=keys.pop(),
        sky=sky_new,
        data=rec_sky,
        noise=noise.copy(),
        pos=Vector(ptree),
        opt_dct=None,
        plot_dct=plot_dct | dict(name=f"{it}_{sky_new.prefix}.png"),
        style_dct=style_dct,
        step=f"zoom transition · it {it} · {sky_new.prefix}",
    )
    ptree = pos_sky.tree

    # load learned noise scaling of the previous iteration if available
    nm_old = lh_old["noise_model"]
    nm_new = lh_new["noise_model"]
    if isinstance(nm_old, NoiseModel) and isinstance(nm_new, NoiseModel) and not reset_noise:
        nm_val = domain_tree(samples)[nm_old.prefix]
        if np.shape(nm_val) == tuple(nm_new.model.target.shape):
            ptree[nm_new.prefix] = nm_val
        else:
            # the noise scaling of the fast likelihood lives on the Fourier grid of the sky: a zoom changes it, and
            # the values cannot be mapped like a sky image; the new noise model starts at its prior
            print(f"noise model {nm_new.prefix}: new shape (zoom), starts at its prior")

    key, k_p = random.split(key)
    pos_new = random_init(
        k_p, [v for v in lh_new.values() if isinstance(v, Model)], ptree, factor=0.01
    )

    print("New model parameters:")
    for k, v in domain_tree(pos_new).items():
        print(f"  {k}:", v.shape)

    samples_new = MySamples(pos=pos_new, samples=None, keys=None)

    return samples_new, None


def component_own(model, x):
    """A sky component in its own space: tiles and point sources per copy, ``(n_copies, ...)``,
    without the mapping onto the sky grid; other components on their own grid."""
    if isinstance(model, (TileModel, PointModel)):
        return model(x, map=False)
    return model(x)


def own_target(model, image):
    """A target image on the output grid of a component (``model.grid``) in the component's own
    space (``component_own``): tiles are cut out per copy (zeros outside the field; the tiles
    must have the pixel size of their output grid, as in the pre-fit), other components are
    returned as they are. Point sources are not supported."""
    image = np.asarray(image, dtype="float64")
    if isinstance(model, PointModel):
        raise TypeError("own_target does not cut out point sources.")
    if not isinstance(model, TileModel):
        return image
    shape = jax.eval_shape(partial(component_own, model), model.init(random.PRNGKey(0))).shape
    lims0 = np.asarray(model.grid.lims, dtype="float64")[:, 0]
    fac = np.asarray(model.grid.fac, dtype="float64")
    if not np.allclose(fac, np.asarray(model.tiles.grid.fac, dtype="float64")):
        raise ValueError("own_target needs tiles with the pixel size of their output grid.")
    nx, ny = shape[-2:]
    out = np.zeros(shape)
    per = _with_copy_axis(model, out)  # a view: a single tile has no copy axis
    lims = np.asarray(model.tiles.grid.lims, dtype="float64").reshape((-1, 2, 2))
    for k, lm in enumerate(lims):
        i0, j0 = np.round((lm[:, 0] - lims0) * fac).astype(int)
        a0, b0 = max(i0, 0), max(j0, 0)
        cut = image[..., a0 : i0 + nx, b0 : j0 + ny]
        per[k, ..., a0 - i0 : a0 - i0 + cut.shape[-2], b0 - j0 : b0 - j0 + cut.shape[-1]] = cut
    return out


def own_to_new(old, new, values):
    """Map a component, given in its own space (``component_own``), from the old to the
    new (zoomed) component's own space.

    Signal components are mapped with ``map_signal``; tiles are zoomed per tile (same
    tile centres, integer resolution ratio); every refined point source takes the value
    of the old point source in whose coarse pixel it lies.
    """
    values = np.asarray(values)
    if isinstance(new, TileModel):
        check_type(old, TileModel)
        go, gn = old.tiles.grid, new.tiles.grid
        if go.n_copies != gn.n_copies:
            raise ValueError("The tiles of the old and new model have to match.")
        ratio = gn.fac / go.fac
        if ratio < 1 or not np.isclose(ratio, round(ratio)):
            raise ValueError(f"Tiles can only be zoomed by an integer factor, got {ratio}.")
        res = upsample(values, int(round(ratio)))
        if res.shape[-2:] != tuple(gn.shape[-2:]):
            raise ValueError(f"Zoomed old tiles {res.shape} do not match the new tiles {gn.shape}.")
        return res
    if isinstance(new, PointModel):
        check_type(old, PointModel)
        co = np.asarray(old.points.grid.coos).reshape(-1, 2)
        cn = np.asarray(new.points.grid.coos).reshape(-1, 2)
        parent = {tuple(c): i for i, c in enumerate(np.floor(co).astype(int).tolist())}
        try:
            idx = np.array([parent[tuple(c)] for c in np.floor(cn).astype(int).tolist()])
        except KeyError as e:
            raise ValueError(f"A new point source has no old point source in its coarse pixel {e}.") from e
        return values[idx]
    return np.asarray(map_signal(old.grid, new.grid)(values))


def _log_target(model, data, rel, floor=False):
    """Log data and log model of ``log_map_fit`` / ``log_kl_fit``, with the threshold ``rel`` times
    the maximum (per copy for tiles and point sources). ``floor=False``: only pixels above the
    threshold are kept (mask). ``floor=True``: all pixels, with the threshold ``f`` added to data
    and model, ``log(S + f)`` against ``log(d + f)``: above ``f`` as before, below ``f`` a model
    brighter than ``f`` is penalised, a fainter one is free (no flux is added)."""
    data = np.asarray(data, dtype="float64")
    shape = np.asarray(jax.eval_shape(model.log, model.init(random.PRNGKey(0))).shape)
    if tuple(shape) != data.shape:
        raise ValueError(f"The data {data.shape} do not match the component's own space {tuple(shape)}.")
    if isinstance(model, (TileModel, PointModel)):
        dmax = data.reshape(data.shape[0], -1).max(axis=1).reshape((-1,) + (1,) * (data.ndim - 1))
    else:
        dmax = data.max()
    if floor:
        log_f = jnp.asarray(np.log(np.broadcast_to(rel * dmax, data.shape)))
        log_d = jnp.logaddexp(jnp.asarray(np.log(np.maximum(data, np.finfo(np.float64).tiny))), log_f)
        return log_d, Model(lambda x: jnp.logaddexp(model.log(x), log_f), domain=model.domain, init=model.init)
    mask = jnp.asarray(data > rel * dmax, dtype="float64")
    log_d = jnp.asarray(np.log(np.maximum(data, np.finfo(np.float64).tiny))) * mask
    return log_d, Model(lambda x: model.log(x) * mask, domain=model.domain, init=model.init)


def _n_copies(model):
    """Number of copies of a tile or point component (1 for other components)."""
    if isinstance(model, TileModel):
        return int(model.tiles.grid.n_copies)
    if isinstance(model, PointModel):
        return int(model.points.grid.n_copies)
    return 1


def _with_copy_axis(model, a):
    """``a`` (the component in its own space) with the copy axis first: a component with a single tile
    or point source is built without it."""
    a = np.asarray(a)
    return a[None] if isinstance(model, (TileModel, PointModel)) and _n_copies(model) == 1 else a


def _per_copy(model, a):
    """``a`` as ``(n_copies, -1)``: per tile / point source, one copy for other components."""
    a = np.asarray(a, dtype="float64")
    return a.reshape(_n_copies(model), -1)


def start_taper(model, data, pos, frac=0.5, rel=1.0, steps=None):
    """Widen the Gaussian taper at the start until it is at least ``frac`` of its maximum at every
    pixel of the target above ``rel`` times its maximum (default: the brightest pixel), per tile
    for tiles: an off-centre source is visible from the start. The excitations of ``cov_x`` and
    ``cov_y`` are raised together in ``steps``; the prior is unchanged. Returns ``pos``
    unchanged if the model has no taper.
    """
    if steps is None:
        steps = np.arange(31.0)
    gm = getattr(model, "gaussian", None)
    keys = [k for k in pos.tree if k.endswith("cov_x") or k.endswith("cov_y")]
    if gm is None or len(keys) != 2:
        return pos
    d = _per_copy(model, data)
    n = d.shape[0]
    src = d >= rel * d.max(axis=1, keepdims=True)
    tree = dict(pos.tree)
    base = {k: np.asarray(tree[k]) for k in keys}
    best = np.full(n, steps[-1])
    for e in steps[::-1]:  # smallest step that reaches frac, per copy
        g = _per_copy(model, gm(Vector(dict(tree, **{k: base[k] + e for k in keys}))))
        g = g / g.max(axis=1, keepdims=True)
        reach = np.where(src, g, np.inf).min(axis=1) >= frac
        best = np.where(reach, e, best)
    for k in keys:
        tree[k] = jnp.asarray(base[k] + best.reshape(base[k].shape))
    return Vector(tree)


def start_level(key, model, data, pos=None, factor=0.01, clip=10.0):
    """Start position for the fit of tiles or point sources to ``data`` (own space, per copy)
    with the flux of every copy at the level of its target.

    The zero mode of every copy (domain key ending in ``zeromode``) is shifted such that
    ``sum(model)`` equals ``sum(data)`` per copy; the change of ``log(sum(model))`` per unit
    zero mode is measured, not assumed. A copy that starts far below its target has a
    vanishing gradient in a linear-space fit (``d S / d x = S``) and is never fitted.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Key of the random start (``factor`` times a prior draw) if ``pos`` is None.
    model : TileModel or PointModel
        The component.
    data : array-like
        Target in the component's own space, ``(n_copies, ...)``.
    pos : Vector, optional
        Start position to shift. Default is None.
    factor : float, optional
        Scale of the random start. Default is 0.01.
    clip : float, optional
        Bound of the zero-mode excitations. Default is 10.

    Returns
    -------
    Vector
        The start position (unchanged if the model has no zero mode).
    """
    if pos is None:
        pos = Vector(jax.tree_util.tree_map(lambda a: factor * a, dict(model.init(key))))
    elif not isinstance(pos, Vector):
        pos = Vector(dict(pos))
    zm = [k for k in pos.tree if k.endswith("zeromode")]
    if len(zm) != 1:
        return pos
    zm = zm[0]

    def log_flux(x):
        return np.log(np.maximum(_per_copy(model, component_own(model, x)).sum(axis=1), 1e-300))

    tree = dict(pos.tree)
    step = dict(tree, **{zm: tree[zm] + 1.0})
    slope = log_flux(Vector(step)) - log_flux(pos)
    target = np.log(np.maximum(_per_copy(model, data).sum(axis=1), 1e-300))
    shift = np.where(slope > 0, (target - log_flux(pos)) / np.where(slope > 0, slope, 1.0), 0.0)
    tree[zm] = jnp.clip(tree[zm] + shift.reshape(np.shape(tree[zm])), -clip, clip)
    return Vector(tree)


def early_stop(opt_dct, model, name=""):
    """Stop rule of the pre-fit fits from ``opt_dct['early_stop']`` (None if not set).

    The fit ends once the posterior mean image of ``model`` (a callable on the latent parameters)
    changed by less than ``rel_change`` (relative L2 norm) between consecutive KL iterations,
    ``patience`` times in a row and not before ``min_iterations``. The KL energy is no use here:
    with one sample and the small fixed noise of the pre-fit it scatters by several percent per
    iteration until the end. ``rel_change: 0`` only prints the change (to choose a threshold).
    """
    cfg = (opt_dct or {}).get("early_stop")
    if not cfg:
        return None
    tol = float(cfg.get("rel_change", 0.0))
    min_it, patience = int(cfg.get("min_iterations", 5)), int(cfg.get("patience", 2))
    # metric "l2": relative L2 change of the image (dominated by the brightest pixels); "log": rms of the
    # change of log(image) over the pixels above 1e-4 of the maximum (the relative change per pixel, faint
    # structure counts as much as bright one)
    metric, dump = cfg.get("metric", "l2"), cfg.get("dump")
    state = dict(prev=None, hits=0)

    def changes(img, prev):
        l2 = float(np.linalg.norm(img - prev) / max(np.linalg.norm(img), 1e-300))
        floor = 1e-4 * max(float(img.max()), float(prev.max()))
        m = (img > floor) | (prev > floor)
        lg = float(np.sqrt(np.mean(np.log(np.clip(img[m], floor, None) / np.clip(prev[m], floor, None)) ** 2))) if m.any() else 0.0
        return l2, lg

    def stop(samples, opt_state):
        img = np.asarray(samples.mean(model), dtype="float64")
        if dump:
            os.makedirs(dump, exist_ok=True)
            np.save(os.path.join(dump, f"{name.split()[0]}_{opt_state.nit:02d}.npy"), img)
        prev, state["prev"] = state["prev"], img
        if prev is None:
            return False
        l2, lg = changes(img, prev)
        change = lg if metric == "log" else l2
        state["hits"] = state["hits"] + 1 if change < tol else 0
        done = opt_state.nit >= min_it and state["hits"] >= patience
        print(f"early stop {name}: KL {opt_state.nit}, image change {l2:.2e} (L2), {lg:.2e} (log)"
              + (" -> stop" if done else ""), flush=True)
        return done

    return stop


def own_kl_fit(
    key, model, data, opt_dct, pos=None, max_std=1e-5, level=True, taper=False, taper_rel=1.0, callback=None,
    per_copy=True,
):
    """KL fit of tiles or point sources to ``data`` in their own space, per copy (also usable for a
    signal component on its own grid, one copy).

    The KL fit of the zoom transition (``fit='kl'``: Gaussian likelihood with noise std
    ``max_std`` times the maximum, one noise realisation added to the data, schedule
    ``opt_dct``), but on ``model(x, map=False)``, shape ``(n_copies, ...)``, instead of the
    full sky grid, and with the maximum of every copy: no superposition of tiles and the
    same relative weighting for faint and bright tiles.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Key of the noise realisation and the KL optimisation.
    model : TileModel or PointModel
        The component.
    data : array-like
        Target in the component's own space (``component_own``).
    opt_dct : dict
        Optimisation schedule of ``optimize_kl``.
    pos : Vector, optional
        Start position. Default is None (``optimize_kl`` default).
    max_std : float, optional
        Noise std relative to the maximum of every copy. Default is 1e-5.
    level : bool, optional
        Start with the flux of every copy at its target (``start_level``). Default is True.
    taper : bool, optional
        Start with the taper (of every tile) wide enough for the target (``start_taper``,
        before the flux level). Default is False.
    taper_rel : float, optional
        ``rel`` of ``start_taper``: the taper covers the pixels above ``taper_rel`` times the
        maximum. Default is 1 (the brightest pixel).
    callback : callable, optional
        Passed to ``optimize_kl`` (``callback(samples, opt_state)``). Default is None.
    per_copy : bool, optional
        Noise std relative to the maximum of every copy (True) or to the maximum of all copies
        (False: the noise of the pre-fit on the sky grid; much faster for faint copies, whose
        relative noise would otherwise be orders of magnitude below the one of the pre-fit).
        Default is True.

    Returns
    -------
    Vector
        The fitted position (latent mean).
    """
    if not isinstance(model, (TileModel, PointModel, SignalModel)):
        raise TypeError(f"own_kl_fit fits tiles, point sources and signal components, got {type(model).__name__}.")
    data = np.asarray(data, dtype="float64")
    shape = jax.eval_shape(partial(component_own, model), model.init(random.PRNGKey(0))).shape
    if tuple(shape) != data.shape:
        raise ValueError(f"The data {data.shape} do not match the component's own space {tuple(shape)}.")
    dmax = _per_copy(model, data).max(axis=1) if per_copy else np.atleast_1d(data.max())
    noise_std = max_std * np.broadcast_to(dmax.reshape((-1,) + (1,) * (data.ndim - 1)) if dmax.size > 1 else dmax[0], data.shape)
    k_n, k_o, k_p = random.split(key, 3)
    if taper:
        if pos is None:
            pos = Vector(jax.tree_util.tree_map(lambda a: 0.01 * a, dict(model.init(k_p))))
        pos = start_taper(model, data, pos, rel=taper_rel)
    if level:
        pos = start_level(k_p, model, data, pos)
    data = data + noise_std * np.asarray(random.normal(k_n, data.shape))
    lh_dct = dict(
        data=data,
        sky_response=Model(partial(component_own, model), domain=model.domain, init=model.init),
        noise_cov_inv=None,
        noise_std_inv=jnp.asarray(1.0 / noise_std),
        noise_model=None,
    )
    stop = early_stop(opt_dct, partial(component_own, model), f"{model.prefix} (own space)")
    samples, _ = optimize_kl(
        lh_dct, key=k_o, position_or_samples=pos, callback=callback, stop=stop, **callable_optimize_dict(opt_dct)
    )
    return samples.pos


def log_kl_fit(key, model, data, opt_dct, pos=None, sigma=0.1, rel=1e-4, floor=True):
    """KL fit of a sky component to ``data`` in log space, in the component's own space.

    The likelihood of ``log_map_fit`` (Gaussian in ``log S`` with std ``sigma``, threshold
    ``rel`` times the maximum, per copy for tiles and point sources), optimised with
    ``optimize_kl`` and the schedule ``opt_dct`` (with samples) instead of MAP. The samples
    keep the amplitudes of the correlated fields in check. By default all pixels enter with
    the threshold as floor (``floor``): with a mask, the samples and the amplitude are free
    outside it and the KL puts flux there.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Key of the KL optimisation.
    model : SignalModel, TileModel or PointModel
        The component; ``model.log(x)`` must have the shape of ``data``.
    data : array-like
        Target in the component's own space (``component_own``), positive.
    opt_dct : dict
        Optimisation schedule of ``optimize_kl``.
    pos : Vector, optional
        Start position. Default is None (``optimize_kl`` default).
    sigma : float, optional
        Standard deviation in log space (relative deviation). Default is 0.1.
    rel : float, optional
        Threshold relative to the maximum. Default is 1e-4.
    floor : bool, optional
        Fit ``log(S + f)`` to ``log(d + f)`` on all pixels, ``f = rel * max`` (default),
        instead of leaving out the pixels below ``f``.

    Returns
    -------
    Vector
        The fitted position (latent mean).
    """
    log_d, log_s = _log_target(model, data, rel, floor)
    lh_dct = dict(data=log_d, sky_response=log_s, noise_cov_inv=None, noise_std_inv=1.0 / sigma, noise_model=None)
    samples, _ = optimize_kl(lh_dct, key=key, position_or_samples=pos, **callable_optimize_dict(opt_dct))
    return samples.pos


HYPER_KEYS = ("fluctuations", "flexibility", "asperity", "sigma")


def log_map_fit(
    key,
    model,
    data,
    pos=None,
    sigma=0.1,
    rel=1e-4,
    maxiter=100,
    cg_maxiter=200,
    miniter=10,
    xtol=1e-8,
    hyper_std=0.3,
    hyper_keys=HYPER_KEYS,
):
    """MAP fit of a sky component to ``data`` in log space, in the component's own space.

    Minimises ``0.5 * sum_mask ((log S(x) - log data) / sigma)^2 + 0.5 * |x / s|^2`` with
    Newton-CG (Gauss-Newton metric), where ``log S`` is ``model.log`` (without the
    exponential, see ``SignalModel.log``). Relative deviations count the same for faint
    and bright structure. Only pixels above ``rel`` times the maximum enter the
    likelihood, per copy for tiles and point sources, otherwise of the whole component.

    The prior std ``s`` is 1 except for the amplitude hyperparameters (``hyper_keys``),
    where it is ``hyper_std``. A MAP fit trades excitations for amplitude (amplitude
    times xi is degenerate, a large amplitude with small xi is cheaper under the prior);
    the samples of the following KL then scale with that amplitude and the sky overflows.
    The tighter prior keeps the amplitudes near the prior median.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Key for the start position (``0.1`` times a prior draw) if ``pos`` is None.
    model : SignalModel, TileModel or PointModel
        The component; ``model.log(x)`` must have the shape of ``data``.
    data : array-like
        Target in the component's own space (``component_own``), positive.
    pos : Vector, optional
        Start position.
    sigma : float, optional
        Standard deviation in log space (relative deviation). Default is 0.1.
    rel : float, optional
        Pixels below ``rel`` times the maximum are left out. Default is 1e-4.
    maxiter : int, optional
        Maximum number of Newton steps. Default is 100.
    cg_maxiter : int, optional
        Maximum number of CG steps per Newton step. Default is 200.
    miniter : int, optional
        Minimum number of Newton steps. Default is 10.
    xtol : float, optional
        Convergence threshold of the Newton step per parameter (Newton-CG stops when
        the step norm is below ``xtol`` times the number of parameters). Default is
        1e-8; NIFTy's default of 1e-5 stops large components (e.g. a 3072^2
        background, ~1e7 parameters) after the first step.
    hyper_std : float, optional
        Prior std of the excitations of the amplitude hyperparameters. Default is 0.3;
        1 is the standard prior.
    hyper_keys : tuple of str, optional
        Domain keys whose last word is in ``hyper_keys`` get the prior std ``hyper_std``.
        Default: ``fluctuations``, ``flexibility``, ``asperity`` (correlated fields) and
        ``sigma`` (spectral deviations).

    Returns
    -------
    Vector
        The fitted position.
    """
    log_d, log_s = _log_target(model, data, rel)
    lh = jft.Gaussian(log_d, noise_std_inv=lambda r: r / sigma).amend(log_s)

    hyper = set(hyper_keys)
    prec = Vector({k: 1.0 / hyper_std**2 if k.split()[-1] in hyper else 1.0 for k in model.domain})

    def energy(x):
        return lh(x) + 0.5 * jft.vdot(x, prec * x)

    def hessp(x, v):  # Gauss-Newton metric of the likelihood + prior precision
        return lh.metric(x, v) + prec * v

    if pos is None:
        pos = Vector(jax.tree_util.tree_map(lambda a: 0.1 * a, dict(model.init(key))))
    return jft.newton_cg(
        fun_and_grad=jax.jit(jax.value_and_grad(energy)),
        x0=pos,
        hessp=jax.jit(hessp),
        maxiter=maxiter,
        miniter=min(miniter, maxiter),
        xtol=xtol,
        name=f"LOGMAP {getattr(model, 'prefix', '')}".strip(),
        cg_kwargs=dict(name=None, maxiter=cg_maxiter),
        energy_reduction_factor=1e-3,
    )


def optimize_and_plot(
    key,
    sky,
    data,
    pos=None,
    opt_dct=None,
    noise=None,
    plot_dct=None,
    style_dct=None,
    step=None,
):
    """Optimise a sky model on given data and optionally plot the result.

    When *opt_dct* is provided the model is fitted to *data* with added
    noise.  Diagnostic plots are written when ``plot_dct['odir']`` is
    set.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.
    sky : Model
        Sky model to optimise.
    data : np.ndarray
        Target data array.
    pos : Vector or None, optional
        Initial parameter position. Default is None.
    opt_dct : dict or None, optional
        Optimisation configuration. Skips fitting when None.
    noise : dict, optional
        Noise configuration for the fit. Default uses ``max_std=1e-5``.
    plot_dct : dict, optional
        Plotting parameters including ``odir`` and ``name``.
    style_dct : dict, optional
        Style of the pipeline plots (``base_style``); if given, target and fit are
        plotted with ``plot_panels``, otherwise with ``plot_arrays``. Default is None.
    step : str, optional
        Pipeline step shown above the ``plot_panels`` plots. Default is None.

    Returns
    -------
    pos : Vector
        Fitted (or initial) parameter position.
    """
    if noise is None:
        noise = dict(max_std=1e-5, parameters=dict())
    if plot_dct is None:
        plot_dct = dict(odir=None, name=None)

    if opt_dct:
        max_std = noise.get("max_std", 1e-5)
        noise_model = NoiseModel.build(shape=data.shape, **noise)

        k_n, k_o = random.split(key)
        noise_std = max_std * np.max(data)
        noise_init = np.asarray(noise_std * random_like(k_n, sky.target))
        data = data + noise_init

        lh_dct = dict(
            data=data,
            sky_response=sky,
            noise_cov_inv=None,
            noise_std_inv=noise_std**-1,
            noise_model=noise_model,
        )

        if "callback" in opt_dct and opt_dct["callback"]:

            def callback(samples, opt_state, *_):
                p_dct = plot_dct | dict(
                    odir=plot_dct["odir"] + "/callback",
                    name=f"{opt_state.nit}_{sky.prefix}",
                )
                if style_dct is not None:
                    _plot_target_and_fit(
                        None, samples.mean(sky), p_dct, style_dct, f"{step} · KL {opt_state.nit}" if step else None
                    )
                else:
                    plot_arrays(samples.mean(sky), **p_dct)
        else:
            callback = None

        stop = early_stop(opt_dct, sky, getattr(sky, "prefix", ""))
        opt_dct = callable_optimize_dict(opt_dct)

        samples, _ = optimize_kl(
            lh_dct, key=k_o, position_or_samples=pos, callback=callback, stop=stop, **opt_dct
        )
        pos = samples.pos

    if plot_dct["odir"] and style_dct is not None:
        if isinstance(sky, SignalModel):
            sky.mask = None
        if isinstance(sky, TileModel):
            _plot_tiles_target_and_fit(sky, data, pos, plot_dct, style_dct, step)
        else:
            _plot_target_and_fit(data, sky(pos), plot_dct, style_dct, step)
    elif plot_dct["odir"]:
        [plot_dct.pop(k) for k in ["vmin", "vmax"] if k in plot_dct]
        if isinstance(sky, SignalModel):
            sky.mask = None

        arrays = []
        for a in (data, sky(pos)):
            if a.ndim == 2:
                arrays += [
                    a,
                ]
            elif a.ndim == 3:
                arrays += [a[i] for i in range(a.shape[0])]

        plot_arrays(
            array=arrays,
            rows=2,
            vmin=max(sky(pos).min(), 1),
            vmax=sky(pos).max(),
            **plot_dct,
        )

    return pos


def _tile_cutouts(sky, image):
    """Cutouts of an image on the grid of a TileModel at the boxes of its tiles (central frequency)."""
    image = np.asarray(image, dtype="float64")
    image = image[image.shape[0] // 2] if image.ndim == 3 else image
    lims0 = np.asarray(sky.grid.lims, dtype="float64")[:, 0]
    fac = np.asarray(sky.grid.fac, dtype="float64")
    shape = np.asarray(sky.tiles.grid.shape)
    lims = np.asarray(sky.tiles.grid.lims, dtype="float64").reshape((-1, 2, 2))
    cuts = []
    for lm in lims:
        i0, j0 = np.round((lm[:, 0] - lims0) * fac).astype(int)
        cuts.append(image[i0 : i0 + shape[0], j0 : j0 + shape[1]])
    return cuts


def _plot_tiles_target_and_fit(sky, data, pos, plot_dct, style_dct, step, max_sub=100):
    """Target and fit of a TileModel as two sub-grid panels of its tiles (at most the ``max_sub`` brightest)."""
    from .plot.panels import _capped

    fits = np.asarray(sky(pos, map=False), dtype="float64")
    if sky.tiles.grid.n_copies == 1:
        fits = fits[None]
    if fits.ndim == 4:  # (tiles, freq, x, y): central frequency
        fits = fits[:, fits.shape[1] // 2]
    targets = _tile_cutouts(sky, data)
    (targets,), (label,), (sel,) = _capped([targets], ["target"], max_sub)
    fits = list(fits) if sel is None else [fits[i] for i in sel]
    theme, drange, pnl_dct = split_style(style_dct)
    vmin, vmax = dynamic_limits(np.array(targets), drange, plot_dct.get("vmin"), plot_dct.get("vmax"))
    group = dict(
        arrays=[targets, fits], labels=[label, label.replace("target", "fit")], cmap=plot_dct.get("cmap", "inferno"),
        vmin=vmin, vmax=vmax,
    )
    pnl_dct.pop("cols", None)
    with plot_style(**theme):
        plot_panels([group], name=plot_dct["name"], odir=plot_dct["odir"], step=step, cols=2, **pnl_dct)


def _plot_target_and_fit(data, fit, plot_dct, style_dct, step):
    """Target (if given) and fit of a transition stage side by side with one shared colorbar."""
    theme, drange, pnl_dct = split_style(style_dct)
    fit = np.asarray(fit, dtype="float64")
    fits = list(fit) if fit.ndim == 3 else [fit]
    if data is not None:
        data = np.asarray(data, dtype="float64")
        targets = list(data) if data.ndim == 3 else [data]
        arrays, labels = [], []
        for f, (d, m) in enumerate(zip(targets, fits, strict=True)):
            sfx = f" ch {f}" if len(fits) > 1 else ""
            arrays += [d, m]
            labels += [f"target{sfx}", f"fit{sfx}"]
        reference = np.array(targets)
    else:
        arrays, labels, reference = fits, ["fit"] * len(fits), np.array(fits)
    vmin, vmax = dynamic_limits(reference, drange, plot_dct.get("vmin"), plot_dct.get("vmax"))
    group = dict(arrays=arrays, labels=labels, cmap=plot_dct.get("cmap", "inferno"), vmin=vmin, vmax=vmax)
    cols = pnl_dct.pop("cols", None) or (2 if data is not None else None)
    with plot_style(**theme):
        plot_panels([group], name=plot_dct["name"], odir=plot_dct["odir"], step=step, cols=cols, **pnl_dct)
