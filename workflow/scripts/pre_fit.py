"""Script for performing pre-fit transitions between reconstruction iterations."""

import os
import pickle
import sys

import jax
import numpy as np

from aim_resolve import (
    OptimizeKLConfig,
    SetupKLConfig,
    get_builders,
    plot_components,
    plot_style,
    split_style,
    transition_addt,
    yaml_load,
)

jax.config.update("jax_enable_x64", True)


def detection_cores(odir, it, sky):
    """Union of the detection masks of iteration ``it`` (``files/{it}_det.npz``: objects and point sources, without the
    margins of the model step) on the sky grid of the new model (refined by nearest neighbour at a zoom step)."""
    import numpy as np

    det = np.load(f"{odir}/files/{it}_det.npz", mmap_mode="r")
    core = (np.any(np.asarray(det["cl_map"]) > 0, axis=0) | (np.asarray(det["ps_map"]) > 0)).astype("float64")
    shape = tuple(sky.grid.shape[-2:])
    if core.shape != shape:
        f = shape[0] // core.shape[0]
        if f * core.shape[0] != shape[0]:
            raise ValueError(f"detection masks {core.shape} do not fit the sky grid {shape}")
        core = np.repeat(np.repeat(core, f, axis=0), f, axis=1)
    return core


def main():
    """Run the additive transition from old to new sky model and update component offsets."""
    print(jax.devices())
    _, files = sys.argv[0], sys.argv[1:]
    mdl_yml, rec_pkl, base_yml, it = files

    # load the base yaml-file and extract output directory and plotting settings
    base_dct = yaml_load(base_yml)
    plt_dct = base_dct["base_plot"]
    theme, drange, pnl_dct = split_style(base_dct.get("base_style"))
    sky_dct = dict(
        dynamic_range=drange, vmin=plt_dct.get("vmin"), vmax=plt_dct.get("vmax"), cmap=plt_dct.get("cmap", "inferno")
    )
    odir = base_dct["base_opt"]["odir"]
    reuse_dct = dict(base_dct.get("base_model", {}).get("reuse") or {})

    # initialize the sky model using the OptimizeKLConfig class (mode is taken from the lh sections)
    cfg = OptimizeKLConfig.from_file([base_yml, mdl_yml], get_builders)

    # instantiate the sky model of the current iteration
    sky_mdl = cfg.instantiate_sec(f"sky.{it}")

    # perform the transition from the old to the new sky model
    tra_pkl = f"{odir}/opt/{it}_pre/last.pkl"
    if not base_dct["base_opt"]["rerun"] and os.path.isfile(tra_pkl):
        samples, offsets = pickle.load(open(tra_pkl, "rb"))
    else:
        samples, offsets = transition_addt(
            key=jax.random.PRNGKey(cfg.sections["opt"]["key"]),
            samples=pickle.load(open(rec_pkl, "rb"))[0],
            it=it,
            lh_old=cfg.instantiate_sec(f"lh.{int(it) - 1}"),
            lh_new=cfg.instantiate_sec(f"lh.{it}"),
            sky_old=cfg.instantiate_sec(f"sky.{int(it) - 1}"),
            sky_new=sky_mdl,
            offsets=True,
            opt_dct=cfg.sections["base_trans"],
            odir=f"{odir}/trans" if os.path.isdir(odir) else None,
            mask=f"{odir}/files/{it}_msk.npz",
            # fixed noise std (max_std * max) instead of the noise model of the reconstruction: with a per-pixel
            # noise model the fits inflate the noise where they do not fit yet and drop faint structure
            noise=dict(max_std=1e-5, parameters={}),
            plot_dct=base_dct["base_plot"],
            style_dct=base_dct.get("base_style", {}),
            # start the noise model of the new iteration at its prior instead of taking over the learned one
            reset_noise=base_dct.get("base_prefit", {}).get("reset_noise", False),
            # copy kept components with unchanged overlap groups (section reuse.{it} of the model step)
            reuse=cfg.sections.get(f"reuse.{it}") if reuse_dct.get("enabled", False) else None,
            reuse_log=f"{odir}/reuse/{it}_prefit.json",
            # points and tiles first, subtracted from the objects' targets (no double fit of nested sources)
            nested_first=base_dct.get("base_prefit", {}).get("nested_first", False),
            # embedded point sources (base_agent.embedded): fitted above their local level, subtracted from the objects
            embedded=bool(base_dct.get("base_agent", {}).get("embedded", False)),
            # background refit on old - components outside the detections (base_prefit.refit_background)
            refit_background=detection_cores(odir, it, sky_mdl) if base_dct.get("base_prefit", {}).get("refit_background") else None,
            # points and tiles of sources found only in the residual: not fitted, prior median and model-step offset
            skip_copies=cfg.sections.get(f"residual_only.{it}"),
            # start every object and tile fit at the flux of its target (the offset is the mean of the log)
            level=base_dct.get("base_prefit", {}).get("start_level", True),
            # copied / zoom-fitted components: zero-mode shift into the offset (prior centred on the current flux)
            reanchor=base_dct.get("base_prefit", {}).get("reanchor", True),
        )
        os.makedirs(os.path.dirname(tra_pkl), exist_ok=True)
        pickle.dump((samples, offsets), open(tra_pkl, "wb"))

    # the transition fits on its own instance of the sky model: apply its offsets here, too
    for md in sky_mdl.models:
        if md.prefix in offsets:
            md.set_offset(offsets[md.prefix])

    # plot the final results of the transition: sky and components with one shared colorbar
    with plot_style(**theme):
        plot_components(
            [sky_mdl] + list(sky_mdl.models),
            samples,
            name=f"{it}_pre.png",
            odir=f"{odir}/plots",
            step=f"pre-fit · it {it}",
            **sky_dct,
            **pnl_dct,
        )

    # load and update the model config with the new offsets
    cfg = SetupKLConfig.from_file(mdl_yml)

    for pf, of in offsets.items():
        # plain numbers for the YAML file (offsets of tiles and points are lists)
        of = np.asarray(of, dtype="float64")
        cfg.modify_sec(f"sky_{pf}", offset=of.tolist() if of.ndim else float(of))

    # save the new model yaml-file
    cfg.to_file(f"{odir}/files/{it}_pre.yml")


if __name__ == "__main__":
    from aim_resolve.monitor import track_step

    # wall-clock time, peak GPU memory, GPU use and peak RAM of the step (logs/{it}_pre_fit.json)
    with track_step(sys.argv, "pre_fit"):
        main()
