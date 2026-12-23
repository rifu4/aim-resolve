"""Script for running variational inference reconstruction and plotting results."""

import os
import pickle
import sys

import jax

from aim_resolve import (
    ImageData,
    Observation,
    OptimizeKLConfig,
    dynamic_limits,
    get_builders,
    plot_components,
    plot_panels,
    plot_style,
    split_style,
    yaml_load,
)

jax.config.update("jax_enable_x64", True)


def plot_residual(cfg, it, sky_mdl, samples, odir, theme, pnl_dct):
    """Dirty residual of the reconstruction in units of its local noise, with the model components drawn in."""
    import numpy as np

    from aim_resolve.plot.panels import _point_pixels, component_boxes
    from aim_resolve.residual import compute_residual, save_residual

    res = compute_residual(cfg, it, sky_mdl, samples)
    if res is None:
        return
    zoom = int(np.max(np.atleast_1d(sky_mdl.grid.factor)))
    z = save_residual(f"{odir}/files/{it}_res.npz", res, zoom=zoom)
    tiles, objects = component_boxes(cfg.sections, sky_mdl.grid, it)
    circles = []
    for m in getattr(sky_mdl, "points", ()):
        circles += [(x, y, max(4.0, 0.006 * max(z.shape))) for x, y in _point_pixels(m, sky_mdl.grid)]
    n5, n10 = int((z > 5).sum()), int((z > 10).sum())
    with plot_style(**theme):
        plot_panels(
            [dict(arrays=[np.clip(z, -10, 10)], labels=[f"residual / local sigma ({n5} px > 5, {n10} px > 10)"],
                  overlays=[dict(boxes=tiles + objects, circles=circles, box_color="black", circle_color="black")], cmap="RdBu_r", norm="linear", vmin=-10, vmax=10)],
            name=f"{it}_res.png",
            odir=f"{odir}/plots",
            step=f"reconstruct · it {it} · residual",
            **pnl_dct,
        )


def main():
    """Run the KL optimization for sky model reconstruction and generate diagnostic plots."""
    print(jax.devices())
    _, files = sys.argv[0], sys.argv[1:]
    mdl_yml, tra_pkl, base_yml, it = files

    # load model and base yaml-files and extract output directory
    base_dct = yaml_load(base_yml)
    plt_dct = base_dct["base_plot"]
    theme, drange, pnl_dct = split_style(base_dct.get("base_style"))
    sky_dct = dict(
        dynamic_range=drange, vmin=plt_dct.get("vmin"), vmax=plt_dct.get("vmax"), cmap=plt_dct.get("cmap", "inferno")
    )
    odir = base_dct["base_opt"]["odir"]

    # initialize the sky model using the OptimizeKLConfig class
    cfg = OptimizeKLConfig.from_file([base_yml, mdl_yml], get_builders)

    # instantiate the sky models of the current iteration
    sky_mdl = cfg.instantiate_sec(f"sky.{it}")
    # sky and all its components (also a single background component) for the panel plots
    panel_models = [sky_mdl] + list(sky_mdl.models)

    # print and plot the data
    if int(it) == 0:
        data = cfg.instantiate_sec(f"data.{it}")
        print(data, "\n")
        if isinstance(data, ImageData):
            images = [("data", "0_data.png", data.noisy_val.clip(0, None)), ("truth", "0_truth.png", data.val)]
        elif isinstance(data, Observation):
            d_val = data.dirty_image(sky_mdl.grid)
            images = [("data", "0_data.png", d_val[d_val.shape[0] // 2] if d_val.ndim == 3 else d_val)]
        else:
            images = []
        with plot_style(**theme):
            for step, nm, d_val in images:
                vmin, vmax = dynamic_limits(d_val, drange)
                plot_panels(
                    [dict(arrays=[d_val], cmap=sky_dct["cmap"], vmin=vmin, vmax=vmax)],
                    name=nm,
                    odir=f"{odir}/plots",
                    step=step,
                    **pnl_dct,
                )

    # optionally the posterior mean of the sky after every KL iteration (base_report.dump_means), e.g. to test
    # an early-stopping criterion for the majors afterwards
    dump_means = bool(base_dct.get("base_report", {}).get("dump_means", False))
    mdir = os.path.join(cfg.sections["opt"]["odir"], "means")
    plots = os.path.isdir(odir + "/callback/")

    # define a callback function to plot the results of the optimization after each iteration
    def callback(samples, state, *args):
        nit = args[0] if len(args) > 0 else state.nit
        from aim_resolve.monitor import current

        if current() is not None:
            current().event("kl", int(nit))  # time of every KL iteration (logs/{it}_reconstruct.json)
        if dump_means:
            import numpy as np

            os.makedirs(mdir, exist_ok=True)
            mean = np.asarray(samples.mean(sky_mdl), dtype="float32")
            np.save(os.path.join(mdir, f"{nit:04d}.npy"), mean[mean.shape[0] // 2] if mean.ndim == 3 else mean)
        if not plots:
            return
        with plot_style(**theme):
            plot_components(
                panel_models,
                samples,
                name=f"{nit}_sky.png",
                odir=f"{odir}/callback",
                step=f"reconstruct · it {it} · KL {nit}",
                **sky_dct,
                **pnl_dct,
            )

    # optimize the sky model. Start from pre-fit positions if available
    rec_pkl = os.path.join(cfg.sections["opt"]["odir"], "last.pkl")
    if not base_dct["base_opt"]["rerun"] and os.path.isfile(rec_pkl):
        samples, *_ = pickle.load(open(rec_pkl, "rb"))
    else:
        (samples, _) = (
            pickle.load(open(tra_pkl, "rb")) if os.path.isfile(tra_pkl) else (None, _)
        )
        # use all visible GPUs (cuda_device=0,1,... in the snakefile)
        visible_devices = jax.devices()
        samples, *_ = cfg.optimize_kl(
            position_or_samples=samples,
            callback=callback,  # always: the time of every KL iteration; plots / means only if switched on
            devices=visible_devices if len(visible_devices) > 1 else None,
        )

    # plot the final results of the optimization: the full sky ({it}_sky) and, if there are components
    # besides the background, the sky and all components with one shared colorbar ({it}_rec, sorted next to
    # the pre-fit plot {it}_pre with the same panels)
    with plot_style(**theme):
        plot_components(
            [sky_mdl],
            samples,
            name=f"{it}_sky.png",
            odir=f"{odir}/plots",
            step=f"reconstruct · it {it}",
            **sky_dct,
            **pnl_dct,
        )
        if len(sky_mdl.models) > 1:
            plot_components(
                panel_models,
                samples,
                name=f"{it}_rec.png",
                odir=f"{odir}/plots",
                step=f"reconstruct · it {it} · components",
                **sky_dct,
                **pnl_dct,
            )

    # save the reconstructed sky model and grid to a pkl-file
    rec_val = samples.mean(sky_mdl)
    rec_val = rec_val[rec_val.shape[0] // 2] if rec_val.ndim == 3 else rec_val
    rec = ImageData(rec_val, sky_mdl.grid, f"{it}_rec")
    rec.save(name=f"{it}_rec", odir=f"{odir}/files")

    # posterior mean of every component on its own grid, for the comparison of the detections over the
    # iterations (base_agent.history: hints and images of the next detection)
    if len(sky_mdl.models) > 1:
        from aim_resolve.detect_history import save_components

        try:
            save_components(sky_mdl, samples, f"{odir}/files/{it}_rec_components.npz")
        except Exception as err:  # only an aid for the next detection: never fail the reconstruction for it
            print(f"warning: component maps not saved ({type(err).__name__}: {err})")

    # dirty residual of the posterior mean (files/{it}_res.npz, plots/{it}_res.png): flux in the data that the model
    # does not contain, for the residual candidates of the next detection (base_report.residual, default on)
    if base_dct.get("base_report", {}).get("residual", True):
        try:
            plot_residual(cfg, it, sky_mdl, samples, odir, theme, pnl_dct)
        except Exception as err:  # an aid for the next detection only: never fail the reconstruction for it
            print(f"warning: residual not computed ({type(err).__name__}: {err})")

    # report of the iteration: fit, components, decisions, prior excitations, hints, times (report/{it}_report.md)
    if int(it) > 0:
        try:
            from aim_resolve.report import write_report

            compare = base_dct.get("base_report", {}).get("compare") or []
            print("report:", write_report(odir, int(it), compare))
        except Exception as err:  # a summary only: never fail the reconstruction for it
            print(f"warning: report not written ({type(err).__name__}: {err})")


if __name__ == "__main__":
    from aim_resolve.monitor import track_step

    # wall-clock time, peak GPU memory, GPU use and peak RAM of the step (logs/{it}_reconstruct.json)
    with track_step(sys.argv, "reconstruct"):
        main()
