"""Report of one pipeline iteration: fit, components, decisions of detection, model step and pre-fit, prior
excitations, hints for the next detection and the time of every step, as ``{odir}/report/{it}_report.md``.

Written after every reconstruction (``workflow/scripts/reconstruct.py``) and on demand for existing runs::

    python -m aim_resolve.report runs/fast_vi_1f_1536_1z_agent43 2 --compare runs/fast_vi_1f_1536_1z_agent4

Everything is read from the files of the run (minisanity, model files, decision logs, component maps, the
snakemake log); nothing is recomputed, so the report takes a second.
"""

import json
import os
import re

import numpy as np

CHI2 = re.compile(r"reduced Chi²:\s*([0-9.e+-]+)±\s*([0-9.e+-]+)")
PRIOR = re.compile(r"^(\S+(?: \S+)*?)\s+:: 'reduced Chi²:\s*([0-9.e+-]+)±\s*[0-9.e+-]+, avg:\s*([0-9.e+-]+)±\s*[0-9.e+-]+, #dof:\s*(\d+)'")
EXCITATION = 3.0  # |mean of the latent| in prior standard deviations from which a parameter is listed


def _json(path, default=None):
    if not os.path.isfile(path):
        return default
    with open(path) as f:
        return json.load(f)


def parse_minisanity(path):
    """Reduced chi^2 of the likelihood after every KL iteration and the prior residuals of the last one.

    Returns
    -------
    chi2 : list of float
    prior : dict
        ``{name: (avg, dof)}``; avg is the mean of the latent, in prior standard deviations.
    """
    if not os.path.isfile(path):
        return [], {}
    chi2, prior, block = [], {}, None
    with open(path) as f:
        for line in f:
            if "Likelihood residual" in line:
                block, prior = "lh", {}
                continue
            if "Prior residual" in line:
                block = "prior"
                continue
            if block == "lh" and (m := CHI2.search(line)):
                chi2.append(float(m.group(1)))
                block = None
            elif block == "prior" and (m := PRIOR.match(line.strip())):
                prior[m.group(1).strip()] = (float(m.group(3)), int(m.group(4)))
    return chi2, prior


def chi2_history(odir):
    """{iteration: [chi^2 per KL iteration]} of all finished reconstructions of a run.

    A reconstruction resumes the optimisation of the previous one, and its minisanity file starts with the
    KL iterations of all earlier ones: only the entries after them belong to the iteration.
    """
    full = {}
    if not os.path.isdir(f"{odir}/opt"):
        return full
    for d in os.listdir(f"{odir}/opt"):
        m = re.fullmatch(r"(\d+)_rec", d)
        if m:
            chi2, _ = parse_minisanity(f"{odir}/opt/{d}/minisanity.txt")
            if chi2:
                full[int(m.group(1))] = chi2
    out, prev = {}, []
    for k in sorted(full):
        cur = full[k]
        if cur[: len(prev)] == prev:
            if len(cur) > len(prev):
                out[k] = cur[len(prev):]
            # else: the reconstruction has just started, only the copied history is there
        else:
            out[k] = cur
        prev = cur
    return out


def early_stops(log_file, it):
    """Last early-stopping line of every pre-fit component of iteration `it`: {name: (KL steps, stopped)}."""
    out = {}
    if not os.path.isfile(log_file):
        return out
    pat = re.compile(rf"early stop (\S+\.{it}): KL (\d+), image change \S+ \(L2\), \S+ \(log\)( -> stop)?")
    with open(log_file, errors="replace") as f:
        for line in f:
            if m := pat.search(line):
                out[m.group(1)] = (int(m.group(2)), bool(m.group(3)))
    return out


def step_times(odir, it):
    """Wall time of every step of iteration `it` [h] from the times of its files."""
    f = f"{odir}/files"
    seq = [("detect", f"{it - 1}_rec.pkl", f"{it}_det.npz"), ("model", f"{it}_det.npz", f"{it}_mdl.yml"),
           ("pre-fit", f"{it}_mdl.yml", f"{it}_pre.yml"), ("reconstruct", f"{it}_pre.yml", f"{it}_rec.pkl")]
    out = {}
    for name, a, b in seq:
        if os.path.isfile(f"{f}/{a}") and os.path.isfile(f"{f}/{b}"):
            out[name] = (os.path.getmtime(f"{f}/{b}") - os.path.getmtime(f"{f}/{a}")) / 3600
    return out


STEPS = ("detect", "model", "pre_fit", "reconstruct")


def step_resources(odir, it):
    """The tracked resources of the steps of iteration `it` ({step: logs/{it}_{step}.json})."""
    out = {}
    if not os.path.isdir(f"{odir}/logs"):
        return out
    for name in sorted(os.listdir(f"{odir}/logs")):
        m = re.fullmatch(rf"{int(it)}_(.+)\.json", name)
        if m:
            out[m.group(1)] = _json(f"{odir}/logs/{name}", {})
    return dict(sorted(out.items(), key=lambda kv: (STEPS.index(kv[0]) if kv[0] in STEPS else 9, kv[0])))


def kl_times(res):
    """Durations [min] of the KL iterations of a tracked reconstruction (from its "kl" events)."""
    ev = [e["time"] for e in res.get("events", []) if e.get("name") == "kl"]
    if not ev:
        return []
    t = [res["start"]] + ev
    return [(b - a) / 60 for a, b in zip(t[:-1], t[1:], strict=True)]


def solver_stats(log_file, it):
    """Convergence of the minimisers in the (last) reconstruction of iteration `it` from the snakemake log.

    Returns {"SL": (stopped at maxiter, solves), "SN": (...), "M": (stopped at maxiter, KL iterations)}:
    SL, the CG of the linear sampling (one solve per sample and KL iteration); SN, the nonlinear sample
    update; M, the KL minimisation (a stop at maxiter is intended where the schedule sets min = max).
    """
    if not os.path.isfile(log_file):
        return None
    with open(log_file, errors="replace") as f:
        lines = f.readlines()
    starts = [k for k, line in enumerate(lines) if f"localrule {int(it)}. reconstruct" in line]
    if not starts:
        return None
    seg, end = lines[starts[-1]:], None
    for k, line in enumerate(seg[1:], 1):
        if line.startswith("localrule ") or "Finished jobid" in line or "Error in rule" in line:
            end = k
            break
    seg = seg[:end]
    sl_bad = sum(line.startswith("SL: Iteration \u2716") for line in seg)
    sl_all = sum(len([x for x in m.group(1).split(",") if x.strip()]) for line in seg
                 if (m := re.search(r"Linear sampling status \(([^)]*)\)", line)))
    if not sl_all:
        # nonlinear_resample: no status line of the linear draws; one CG solve per pair of mirrored samples
        sl_all = sum(len([x for x in m.group(1).split(",") if x.strip()]) // 2 for line in seg
                     if (m := re.search(r"#\(Nonlinear sampling steps\) \(([^)]*)\)", line)))
    sn_bad = sum(line.startswith("SN: Iteration Limit") for line in seg)
    sn_all = sum(len([x for x in m.group(1).split(",") if x.strip()]) for line in seg
                 if (m := re.search(r"#\(Nonlinear sampling steps\) \(([^)]*)\)", line)))
    m_bad = sum(line.startswith("M: Iteration Limit") for line in seg)
    m_all = sum(line.startswith("OPTIMIZE_KL: Iteration ") for line in seg)
    return {"SL": (sl_bad, sl_all), "SN": (sn_bad, sn_all), "M": (m_bad, m_all)}


def claude_usage(odir, it):
    """Claude usage of the detection of iteration `it` (all calls, also those that hit the usage limit)."""
    paths = []
    for d in (f"{odir}/agent/{int(it)}_task", *[f"{odir}/bak/{b}" for b in (os.listdir(f"{odir}/bak") if os.path.isdir(f"{odir}/bak") else [])
                                                if re.fullmatch(rf"limit_it{int(it)}", b)]):
        if os.path.isdir(d):
            paths += [f"{d}/{n}" for n in sorted(os.listdir(d)) if re.fullmatch(r"claude_phase\d\.json", n)]
    calls = [x for x in (_json(p, None) for p in paths) if isinstance(x, dict)]
    if not calls:
        return None
    u = [c.get("usage") or {} for c in calls]
    return dict(
        calls=len(calls),
        limit_hits=sum(bool(c.get("is_error")) and "limit" in str(c.get("result", "")).lower() for c in calls),
        cost_usd=round(sum(float(c.get("total_cost_usd") or 0) for c in calls), 2),
        minutes=round(sum(float(c.get("duration_ms") or 0) for c in calls) / 60000, 1),
        turns=sum(int(c.get("num_turns") or 0) for c in calls),
        input_tokens=sum(int(x.get("input_tokens", 0)) + int(x.get("cache_creation_input_tokens", 0)) + int(x.get("cache_read_input_tokens", 0)) for x in u),
        output_tokens=sum(int(x.get("output_tokens", 0)) for x in u),
    )


def exact_chi2(odir, it):
    """Exact chi^2 (no noise model) of iteration `it` from its residual file: (total, [(lo, hi, chi2)])."""
    path = f"{odir}/files/{int(it)}_res.npz"
    if not os.path.isfile(path):
        return None
    with np.load(path) as f:
        if "chi2" not in f.files:
            return None
        e, b = f["chi2_edges"], f["chi2_bins"]
        return float(f["chi2"]), [(float(e[k]), float(e[k + 1]), float(b[k])) for k in range(len(b))]


def component_fluxes(odir, it):
    """Flux of every component kind in the posterior mean of iteration `it` (``{it}_rec_components.npz``)."""
    path = f"{odir}/files/{it}_rec_components.npz"
    if not os.path.isfile(path):
        return None
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        bg_scale = (meta.get("bg_zoom", 1) / meta.get("zoom", 1)) ** 2  # flux per pixel on another grid
        out = {"background": float(np.sum(f["bg"])) / bg_scale}
        for prefix, cm in meta["components"].items():
            kind = {"object": prefix.split(".")[0], "tile": f"tiles {prefix.split('.')[0]}", "point": "points"}[cm["kind"]]
            out[kind] = out.get(kind, 0.0) + float(np.sum(f[prefix]))
    return out


def residual_stats(odir, it, base_shape, levels=(5, 7, 10), size=7):
    """Number of residual peaks above the levels, inside and outside the component boxes: {level: (in, out)}."""
    from scipy.ndimage import maximum_filter

    from .detect_history import model_components

    path = f"{odir}/files/{it}_res.npz"
    if not os.path.isfile(path):
        return None
    with np.load(path) as f:
        z = np.asarray(f["residual"], dtype="float64") / np.asarray(f["sigma"], dtype="float64")
        zoom = int(f["zoom"]) if "zoom" in f.files else 1
    pk = np.argwhere((z == maximum_filter(z, size=size * zoom)) & (z > min(levels)))
    boxes = [np.asarray(c["box"]) * zoom for c in model_components(f"{odir}/files/{it}_mdl.yml", it, base_shape)
             if "box" in c]
    inside = np.array([any(b[0] <= i < b[1] and b[2] <= j < b[3] for b in boxes) for i, j in pk], dtype=bool)
    vals = z[pk[:, 0], pk[:, 1]] if len(pk) else np.zeros(0)
    return {s: (int(((vals > s) & inside).sum()), int(((vals > s) & ~inside).sum())) for s in levels}


def _counts(odir, it, base_shape):
    from .detect_history import model_components

    comps = model_components(f"{odir}/files/{it}_mdl.yml", it, base_shape)
    out = {"objects": sum(c["kind"] == "object" for c in comps), "points": sum(c["kind"] == "point" for c in comps)}
    for c in comps:
        if c["kind"] == "tile":
            key = f"tiles {c['size']} px"
            out[key] = out.get(key, 0) + 1
    return out


def _fmt(v):
    return "–" if v is None else f"{v:.3g}" if isinstance(v, float) else str(v)


def plot_chi2(path, runs):
    """Reduced chi^2 after every KL iteration, pipeline iterations one after the other, for several runs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.2))
    seps = []
    for name, hist in runs.items():
        x, xs, y, ends = 0, [], [], []
        for _, chi2 in hist.items():
            xs += list(range(x, x + len(chi2)))
            y += chi2
            x += len(chi2)
            ends.append(x - 0.5)
        if y:
            ax.plot(xs, y, marker=".", ms=3, lw=1, label=name)
        seps = ends if len(ends) > len(seps) else seps  # the separators of the run with the most iterations
    for e in seps[:-1]:
        ax.axvline(e, color="0.7", lw=0.5)
    ax.set_yscale("log")
    ax.set_xlabel("KL iteration (all reconstructions, pipeline iterations separated by lines)", fontsize=8)
    ax.set_ylabel("reduced chi² (likelihood)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(odir, it, compare=(), base_shape=None):
    """Write ``{odir}/report/{it}_report.md`` (and the chi^2 plot) and return its path.

    Parameters
    ----------
    odir : str
        Output directory of the run.
    it : int
        Iteration (its reconstruction should be finished).
    compare : list of str
        Output directories of other runs whose chi^2 is shown next to this run's.
    base_shape : tuple, optional
        Shape of the base grid; default from ``files/base.yml`` (``grid_bg.space``).
    """
    from .detect_history import posterior_hints
    from .optimize.yml import yaml_load

    it = int(it)
    name = os.path.basename(os.path.normpath(odir))
    if base_shape is None:
        base = yaml_load(f"{odir}/files/base.yml")
        base_shape = tuple(int(s) for s in base["grid_bg"]["space"])
    rdir = f"{odir}/report"
    os.makedirs(rdir, exist_ok=True)
    L = [f"# {name} · iteration {it}", ""]

    # --- fit
    hist = {name: chi2_history(odir)}
    for c in compare:
        hist[os.path.basename(os.path.normpath(c))] = chi2_history(c)
    plot_chi2(f"{rdir}/{it}_chi2.png", hist)
    its = sorted({k for h in hist.values() for k in h})
    L += ["## Fit", "", "Reduced chi² of the likelihood at the end of each reconstruction (minisanity; the noise model",
          "is part of it, so runs with other noise priors are not strictly comparable).", ""]
    L.append("| run | " + " | ".join(f"it {k}" for k in its) + " |")
    L.append("|---" * (len(its) + 1) + "|")
    for run, h in hist.items():
        L.append(f"| {run} | " + " | ".join(_fmt(h[k][-1]) if k in h else "–" for k in its) + " |")
    chi2 = hist[name].get(it, [])
    if len(chi2) >= 4:
        n = max(1, len(chi2) // 4)
        drop = 100 * (chi2[-n - 1] - chi2[-1]) / chi2[-n - 1]
        L += ["", f"Within iteration {it} ({len(chi2)} KL iterations, the minor ones of each major included): {chi2[0]:.3g} after "
              f"the first, {chi2[-n - 1]:.3g} before the last {n}, {chi2[-1]:.3g} at the end: "
              + (f"down by {drop:.0f} % over the last {n}." if drop > 0.5 else
                 f"up by {-drop:.0f} % over the last {n}." if drop < -0.5 else f"flat over the last {n}.")]
    ex = exact_chi2(odir, it)
    if ex:
        L += ["", f"Exact chi² of the posterior mean against every visibility, without the noise model (files/{it}_res.npz): "
              f"**{ex[0]:.3f}**; by baseline length [λ]: "
              + ", ".join(f"{lo:g}-{'∞' if hi > 1e11 else f'{hi:g}'}: {c:.3f}" for lo, hi, c in ex[1]) + "."]
    sv = solver_stats(f"{os.path.normpath(odir)}_snakemake.log", it)
    if sv and any(v[1] for v in sv.values()):
        names = {"SL": "linear sampling (CG)", "SN": "nonlinear sample update", "M": "KL minimisation"}
        L += ["", "Minimisers of the reconstruction stopped at their maximum number of iterations (not converged; for the "
              "KL minimisation intended where the schedule sets min = max): "
              + ", ".join(f"{names[k]} {b} of {a}" for k, (b, a) in sv.items() if a) + "."]
    L += ["", f"![chi2]({it}_chi2.png)", ""]

    # --- components
    L += ["## Components", ""]
    cnt, cnt0 = _counts(odir, it, base_shape), _counts(odir, it - 1, base_shape) if it > 1 else {}
    keys = sorted(set(cnt) | set(cnt0))
    L += ["| | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|",
          f"| it {it} | " + " | ".join(str(cnt.get(k, 0)) for k in keys) + " |"]
    if cnt0:
        L.append(f"| it {it - 1} | " + " | ".join(str(cnt0.get(k, 0)) for k in keys) + " |")
    fl, fl0 = component_fluxes(odir, it), component_fluxes(odir, it - 1)
    if fl:
        tot = sum(fl.values())
        L += ["", "Flux shares of the posterior mean (sum of each component)" + (f", change against it {it - 1}" if fl0 else "") + ":", ""]
        for k, v in fl.items():
            ch = f" ({v / fl0[k]:.2f}x)" if fl0 and fl0.get(k) else ""
            L.append(f"- {k}: {100 * v / tot:.1f} %{ch}")
    else:
        L += ["", f"(no component maps for this iteration: files/{it}_rec_components.npz, written since Nov 11)"]
    L.append("")

    # --- detection
    sub = _json(f"{odir}/agent/{it}_submission.json")
    if sub:
        L += ["## Detection", ""]
        L.append("- " + ", ".join(f"{k}: {len(v)}" for k, v in sub.items() if isinstance(v, list) and k != "changes"))
        hist_line = next((h for h in (_json(f"{odir}/agent/history.json", []) or []) if h.get("it") == it), None)
        cu = claude_usage(odir, it)
        if cu:
            L.append(f"- Claude: {cu['calls']} call(s), {cu['minutes']} min, {cu['turns']} turns, {cu['input_tokens'] / 1e3:.0f}k input "
                     f"and {cu['output_tokens'] / 1e3:.0f}k output tokens, ${cu['cost_usd']}"
                     + (f"; usage limit hit {cu['limit_hits']}x" if cu["limit_hits"] else ""))
        if hist_line:
            L.append(f"- comparison with the history: {hist_line['disagreements']} disagreement(s) {hist_line.get('kinds', {})}, "
                     f"kept blind {hist_line['kept_blind']}, took previous {hist_line['took_previous']}, new {hist_line['new']}, "
                     f"keep_type {hist_line['keep_type']}")
        L.append("")

    # --- model step and pre-fit decisions
    L += ["## Model step and pre-fit", ""]
    reuse = _json(f"{odir}/reuse/{it}_reuse.json")
    if reuse:
        L.append(f"- kept from it {it - 1}: {len(reuse.get('objects', {}))} object(s), {len(reuse.get('tiles', {}))} tile(s)")
    prom = _json(f"{odir}/reuse/{it}_promote.json")
    if prom:
        L.append("- point promotion: " + ", ".join(f"{k} {len(v)}" for k, v in prom.items() if isinstance(v, list) and k != "no_promote"))
    pre = _json(f"{odir}/reuse/{it}_prefit.json")
    if pre:
        acts = {}
        for d in pre.values():
            acts[d.get("action")] = acts.get(d.get("action"), 0) + 1
        guard = [k for k, d in pre.items() if "latent mean" in str(d.get("reason", ""))]
        L.append("- pre-fit: " + ", ".join(f"{k} {v}" for k, v in acts.items()) + (f"; copy guard refitted {', '.join(guard)}" if guard else ""))
    es = early_stops(f"{os.path.normpath(odir)}_snakemake.log", it)
    if es:
        stopped = {k: v for k, v in es.items() if v[1]}
        full = {k: v for k, v in es.items() if not v[1]}
        L.append(f"- early stopping: {len(stopped)} fit(s) stopped early (" + ", ".join(f"{k} at KL {v[0]}" for k, v in stopped.items())
                 + f"), {len(full)} ran all steps (" + ", ".join(full) + ")")
    L.append("")

    # --- prior excitations
    _, prior = parse_minisanity(f"{odir}/opt/{it}_rec/minisanity.txt")
    exc = {k: v for k, v in prior.items() if abs(v[0]) >= EXCITATION and "xi" not in k and "spectrum" not in k}
    L += ["## Prior", "", f"Parameters whose latent mean lies {EXCITATION:g} or more prior standard deviations from 0 "
          "(the prior and the data disagree; for tiles and points the mean over all copies):", ""]
    L += [f"- {k}: {v[0]:+.1f}" + (f" (mean of {v[1]})" if v[1] > 1 else "") for k, v in sorted(exc.items(), key=lambda x: -abs(x[1][0]))] or ["none"]
    L.append("")

    # --- residual
    rs = residual_stats(odir, it, base_shape)
    if rs:
        L += ["## Residual", "", f"Peaks of the dirty residual in units of its local noise (files/{it}_res.npz), inside and "
              "outside the boxes of the model components:", ""]
        L += [f"- > {s} sigma: {n_in + n_out} ({n_in} inside, {n_out} outside)" for s, (n_in, n_out) in rs.items()]
        L.append("")

    # --- hints for the next detection
    hints = posterior_hints(odir, it, base_shape)
    L += ["## Hints for the next detection", "", *(hints or ["none (or no component maps)"]), ""]

    # --- time and plots
    res = step_resources(odir, it)
    if res:
        L += ["## Resources", "", "Tracked per step (logs/{it}_{step}.json): wall-clock time, peak GPU memory of the process, total "
              "use of its GPU at that peak and at most (a shared GPU), mean GPU utilisation, peak RAM.", "",
              "| step | status | time | GPU | peak GPU mem | GPU total at peak / max | GPU util | peak RAM |",
              "|---|---|---|---|---|---|---|---|"]
        for s, v in res.items():
            gpu = ",".join(v.get("gpus") or []) or "-"
            util = "-" if v.get("mean_gpu_util") is None else f"{v['mean_gpu_util']:.0f} %"
            L.append(f"| {s} | {v.get('status', '?')[:40]} | {v.get('seconds', 0) / 3600:.2f} h | {gpu} | "
                     f"{v.get('peak_gpu_mb', 0) / 1024:.1f} GB | {v.get('gpu_total_at_peak_mb', 0) / 1024:.1f} / "
                     f"{v.get('max_gpu_total_mb', 0) / 1024:.1f} GB | {util} | {v.get('peak_rss_mb', 0) / 1024:.1f} GB |")
        kt = kl_times(res.get("reconstruct", {}))
        if kt:
            L += ["", f"KL iterations of the reconstruction: {len(kt)}, first {kt[0]:.1f} min, median {float(np.median(kt)):.1f} min, "
                  f"last {kt[-1]:.1f} min."]
        L.append("")
    else:
        t = step_times(odir, it)
        if t:
            L += ["## Time", "", "Time between the files of the steps (waits and restarts included; no tracked resources):", "",
                  " · ".join(f"{k} {v:.1f} h" for k, v in t.items()) + f" · total {sum(t.values()):.1f} h", ""]
    L += ["## Plots", ""]
    for p in (f"{it}_det", f"{it}_mdl", f"{it}_pre", f"{it}_rec", f"{it}_res", f"{it}_sky"):
        if os.path.isfile(f"{odir}/plots/{p}.png"):
            L.append(f"- [{p}](../plots/{p}.png)")
    path = f"{rdir}/{it}_report.md"
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return path


def resources_summary(odir):
    """Resources of all tracked iterations of a run: time, peak GPU memory and RAM per step, Claude usage."""
    its = sorted({int(m.group(1)) for n in (os.listdir(f"{odir}/logs") if os.path.isdir(f"{odir}/logs") else [])
                  if (m := re.fullmatch(r"(\d+)_.+\.json", n))})
    L = [f"# Resources of {os.path.basename(os.path.normpath(odir))}", "",
         "| it | step | time | peak GPU mem | peak RAM | GPU util |", "|---|---|---|---|---|---|"]
    tot_h, tot_cost = 0.0, 0.0
    for it in its:
        for s, v in step_resources(odir, it).items():
            tot_h += v.get("seconds", 0) / 3600
            util = "-" if v.get("mean_gpu_util") is None else f"{v['mean_gpu_util']:.0f} %"
            L.append(f"| {it} | {s} | {v.get('seconds', 0) / 3600:.2f} h | {v.get('peak_gpu_mb', 0) / 1024:.1f} GB | "
                     f"{v.get('peak_rss_mb', 0) / 1024:.1f} GB | {util} |")
        cu = claude_usage(odir, it)
        if cu:
            tot_cost += cu["cost_usd"]
            L.append(f"| {it} | Claude | {cu['minutes'] / 60:.2f} h | - | - | ${cu['cost_usd']}, {cu['calls']} call(s)"
                     + (f", limit {cu['limit_hits']}x" if cu["limit_hits"] else "") + " |")
    L += ["", f"Total tracked time {tot_h:.1f} h, Claude ${tot_cost:.2f}."]
    return "\n".join(L)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Report of pipeline iterations ({odir}/report/{it}_report.md)")
    parser.add_argument("odir")
    parser.add_argument("its", nargs="*", type=int, help="iterations (default: all finished reconstructions)")
    parser.add_argument("--compare", nargs="+", default=[], help="other runs for the chi² comparison")
    parser.add_argument("--resources", action="store_true", help="print a summary of the resources of all iterations")
    args = parser.parse_args(argv)
    its = args.its or [k for k in chi2_history(args.odir) if k > 0]
    if args.resources:
        print(resources_summary(args.odir))
        return
    for it in its:
        print(write_report(args.odir, it, args.compare))


if __name__ == "__main__":
    main()
