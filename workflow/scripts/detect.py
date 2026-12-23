"""Script for detecting point sources and extended objects in reconstructed images."""

import json
import os
import sys

import numpy as np

from aim_resolve import (
    ImageData,
    agent_detect,
    dbscan_clustering,
    dynamic_limits,
    manual_detect,
    model_predict,
    objects2points,
    plot_panels,
    plot_style,
    split_style,
    yaml_load,
)

# pixel sizes of the agent settings (with the defaults of agent_detect) and the size of the rendered views
AGENT_PIXEL_KEYS = {"merge_dist": 5.0, "pair_dist": 40.0, "compact_box": 8, "snap_radius": 3, "obj_bridge": 0}
MAX_VIEW_PX = 1536


def scale_agent_settings(agent_dct, zoom):
    """Agent settings with the pixel sizes scaled by `zoom` (the zoom factor of the reconstruction).

    The rendered views grow with the zoom as well, up to MAX_VIEW_PX (about the largest image size
    the vision input uses), so that the overview still shows compact sources.
    """
    agent_dct = dict(agent_dct)
    if zoom <= 1:
        return agent_dct
    for key, default in AGENT_PIXEL_KEYS.items():
        val = agent_dct.get(key, default)
        agent_dct[key] = type(default)(round(val * zoom)) if isinstance(default, int) else float(val) * zoom
    agent_dct["view_px"] = min(MAX_VIEW_PX, int(agent_dct.get("view_px", 768)) * zoom)
    agent_dct["point_px"] = int(zoom)  # a point source is one base pixel: zoom x zoom pixels of the reconstruction
    print(f"agent settings scaled by the zoom {zoom}:", {k: agent_dct[k] for k in (*AGENT_PIXEL_KEYS, "view_px")})
    return agent_dct


def two_phase(rec, opt_pkl, odir, adir, it, agent_dct, base_shape):
    """Detection over several iterations (base_agent.history, PLAN_agent_detection.md).

    Phase 1: the task is exported and the agent writes the blind submission {it}_submission_blind.json.
    Comparison: the blind decisions are compared with all previous iterations; without disagreements the
    blind submission becomes the final one, otherwise agent/{it}_task/diff.md is written (phase 2).
    Phase 2: the agent writes the final submission {it}_submission.json.

    Returns True once the final submission exists, False while a phase waits for the agent.
    """
    from aim_resolve.agent_detect import check_submission, task_candidates
    from aim_resolve.detect_history import compare_with_history

    task_dir = f"{adir}/{it}_task"
    sub_file = f"{adir}/{it}_submission.json"
    blind_file = f"{adir}/{it}_submission_blind.json"
    if os.path.exists(sub_file):
        return True
    if not os.path.exists(blind_file):
        manual_detect(rec, task_dir, blind_file, rec_path=os.path.abspath(opt_pkl), **agent_dct)
        print(f"detection task (phase 1, blind) written to {task_dir}/task.md")
        print(f"write the blind submission to {blind_file} and run the detect step again")
        return False

    with open(blind_file) as f:
        blind = json.load(f)
    img, cands = task_candidates(rec, **agent_dct)
    check_submission(blind, cands)
    zoom = int(round(img.shp[0] / base_shape[0]))

    def contrast_at(p, r=3.0):
        """Largest contrast within r base pixels of a base position (positions of other zooms are approximate)."""
        lo = [int(np.clip(np.floor((v - r) * zoom), 0, n - 1)) for v, n in zip(p, img.shp, strict=True)]
        hi = [int(np.clip(np.ceil((v + r) * zoom), 1, n)) for v, n in zip(p, img.shp, strict=True)]
        return float(np.max(img.contrast[lo[0] : max(hi[0], lo[0] + 1), lo[1] : max(hi[1], lo[1] + 1)]))

    diffs = compare_with_history(
        odir, int(it), rec, blind, cands, base_shape, contrast_at, agent_dct.get("n_orders", 5)
    )
    if not diffs:
        print("no disagreements with the previous iterations: the blind submission is the final one")
        with open(sub_file, "w") as f:
            json.dump(dict(blind, changes=[]), f, indent=1)
        return True
    print(f"{len(diffs)} disagreement(s) with the previous iterations (phase 2): see {task_dir}/diff.md")
    print(f"write the final submission to {sub_file} and run the detect step again")
    return False


def history_log(log, adir, odir, it):
    """Both phases in the agent log, warnings for undecided disagreements, one line in agent/history.json."""
    from aim_resolve.detect_history import check_changes, log_history

    final = log["submission"]
    diff_file = f"{adir}/{it}_task/diff.json"
    blind_file = f"{adir}/{it}_submission_blind.json"
    diffs = []
    if os.path.exists(diff_file) and os.path.getmtime(diff_file) >= os.path.getmtime(blind_file):
        with open(diff_file) as f:
            diffs = json.load(f)["disagreements"]
    if os.path.exists(blind_file):
        with open(blind_file) as f:
            log["submission_blind"] = json.load(f)
    log["disagreements"] = diffs
    for w in check_changes(final, diffs):
        print("warning:", w)
    print("history:", log_history(odir, it, diffs, final))
    return log


def main():
    """Run source detection on a reconstructed image.

    Uses either a U-Net model with DBSCAN clustering or a Claude agent,
    selected by ``base_detect.method``: ``unet``, ``agent`` (Claude API) or
    ``manual`` (agent task answered by hand, see ``aim_resolve.agent_detect.manual_detect``).
    """
    _, files = sys.argv[0], sys.argv[1:]
    opt_pkl, base_yml, it = files

    # load model and base yaml-files and extract output directory
    base_dct = yaml_load(base_yml)
    plt_dct = base_dct["base_plot"]
    odir = base_dct["base_opt"]["odir"]
    method = base_dct.get("base_detect", {}).get("method", "unet")

    # load the reconstructed image and grid
    rec = ImageData.load(opt_pkl, dtype="float32")

    # pixel sizes in the settings refer to the base grid: scale them by the zoom factor of the reconstruction
    # (a 3x zoomed reconstruction has 3x more pixels per source), so one config works at any resolution
    zoom = int(np.max(np.atleast_1d(rec.grid.factor)))
    agent_dct = scale_agent_settings(base_dct.get("base_agent", {}), zoom)
    # detection over several iterations: blind decision, then comparison with the history (manual mode)
    history = bool(agent_dct.pop("history", False))
    # residual candidates (base_agent.residual): the residual of the reconstruction the detection runs on
    if agent_dct.pop("residual", False):
        res_file = f"{odir}/files/{int(it) - 1}_res.npz"
        if os.path.exists(res_file):
            agent_dct["residual"] = os.path.abspath(res_file)
        else:
            print(f"base_agent.residual: no residual {res_file}, detection without residual candidates")

    # task, submission and log of the agent detection go to {odir}/agent
    adir = f"{odir}/agent"
    if method in ("agent", "manual"):
        os.makedirs(adir, exist_ok=True)

    if method == "agent":
        # detect point sources and objects with the Claude agent and save its transcript
        if history:
            print("base_agent.history is only implemented for the manual mode (run_with_claude.sh): one phase")
        ps_map, cl_map, log = agent_detect(rec, **agent_dct)
        with open(f"{adir}/{it}_agent.json", "w") as f:
            json.dump(log, f, indent=1)

    elif method == "manual":
        # agent detection with a hand-written submission: export the task and stop if
        # the submission is missing, otherwise build the maps from it
        task_dir = f"{adir}/{it}_task"
        sub_file = f"{adir}/{it}_submission.json"
        if history:
            base_shape = tuple(int(s) for s in base_dct["grid_bg"]["space"])
            if not two_phase(rec, opt_pkl, odir, adir, it, agent_dct, base_shape):
                sys.exit(1)
        res = manual_detect(
            rec, task_dir, sub_file, rec_path=os.path.abspath(opt_pkl), **agent_dct
        )
        if res is None:
            print(f"detection task written to {task_dir}/task.md")
            print(f"write the submission to {sub_file} and run the detect step again")
            sys.exit(1)
        ps_map, cl_map, log = res
        if history:
            log = history_log(log, adir, odir, it)
        with open(f"{adir}/{it}_agent.json", "w") as f:
            json.dump(log, f, indent=1)

    elif method == "unet":
        # detect point sources and objects in the reconstructed image using the U-Net model
        seg_dct = base_dct["base_seg"]
        ps_map, oj_map = model_predict(rec, **seg_dct, print_ps=False)

        # load the clustering settings and cluster the detected objects
        cl_dct = base_dct["base_clu"]
        cl_alg = cl_dct.pop("alg")
        cl_map, noise_map = dbscan_clustering(oj_map, print_cl=True, **cl_dct)

        # convert one-pixel objects to point sources
        ps_map = objects2points(ps_map, noise_map, print_ps=True, **cl_dct)

    else:
        raise ValueError(f"unknown detection method '{method}', use 'unet', 'agent' or 'manual'")

    # drop detections at the border of the field: emission just outside the field wraps around (periodic
    # convolution) and shows up on opposite edges, and sources cut by the border cannot be modelled
    edge_dist = int(base_dct.get("base_detect", {}).get("edge_dist", 0) or 0) * zoom
    if edge_dist > 0:
        inner = np.zeros(ps_map.shape[-2:], dtype=bool)
        inner[edge_dist:-edge_dist, edge_dist:-edge_dist] = True
        keep = [i for i, m in enumerate(cl_map) if np.all(inner[m > 0])]
        for i in sorted(set(range(len(cl_map))) - set(keep)):
            pix = np.argwhere(cl_map[i] > 0)
            print(f"object {i} dropped: within {edge_dist} px of the field edge (centre {pix.mean(axis=0).round().astype(int)})")
        cl_map = np.asarray(cl_map)[keep] if keep else np.zeros((0,) + ps_map.shape[-2:])
        n_ps = int((ps_map > 0).sum())
        ps_map = np.where(inner, ps_map, 0)
        if int((ps_map > 0).sum()) < n_ps:
            print(f"{n_ps - int((ps_map > 0).sum())} point source(s) dropped: within {edge_dist} px of the field edge")

    # plot the reconstruction with a contour around each detected object and circles around the point sources
    theme, drange, pnl_dct = split_style(base_dct.get("base_style"))
    rec_val = np.squeeze(np.asarray(rec.val, dtype="float64"))
    vmin, vmax = dynamic_limits(rec_val, drange, plt_dct.get("vmin"), plt_dct.get("vmax"))
    radius = max(4.0, 0.006 * max(rec_val.shape))
    overlay = dict(
        contours=list(cl_map),
        contour_numbers=True,
        circles=[(x, y, radius) for x, y in np.argwhere(ps_map > 0)],
    )
    with plot_style(**theme):
        plot_panels(
            [
                dict(
                    arrays=[rec_val],
                    labels=[f"{int((ps_map > 0).sum())} points, {len(cl_map)} objects"],
                    overlays=[overlay],
                    cmap=plt_dct.get("cmap", "inferno"),
                    vmin=vmin,
                    vmax=vmax,
                )
            ],
            name=f"{it}_det.png",
            odir=f"{odir}/plots",
            step=f"detect · it {it}",
            **pnl_dct,
        )

    # save the detected point sources and clustered objects
    # positions of the sources found only in the residual (pixel indices of this grid): the model step starts them
    # at their flux in the residual, the pre-fit leaves them at the prior median
    res_pos = np.asarray(log.get("residual_positions", []) if method in ("agent", "manual") else [], dtype="int64")
    np.savez(f"{odir}/files/{it}_det", ps_map=ps_map, cl_map=cl_map, res_pos=res_pos.reshape(-1, 2))


if __name__ == "__main__":
    from aim_resolve.monitor import track_step

    # wall-clock time, peak GPU memory, GPU use and peak RAM of the step (logs/{it}_detect.json)
    with track_step(sys.argv, "detect"):
        main()
