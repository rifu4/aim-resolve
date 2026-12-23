"""Report of a pipeline iteration from the files of a run."""

import json

from aim_resolve.report import chi2_history, early_stops, parse_minisanity, write_report


def _mini(chi2s, prior=None):
    out = []
    for c in chi2s:
        out += ["OPTIMIZE_KL: Likelihood residual(s):", f"'reduced Chi²:     {c}±  0.0037, avg:  -0.0064±   0.001, #dof:2359296'",
                "", "OPTIMIZE_KL: Prior residual(s):"]
        for name, avg, dof in prior or []:
            out.append(f"{name:<24}:: 'reduced Chi²:     1.0±     0.1, avg:     {avg:+}±    0.1, #dof: {dof:>6}'")
    return "\n".join(out) + "\n"


def test_report_of_a_small_run(tmp_path):
    run = tmp_path / "run"
    for k, chi2 in ((0, [50, 10]), (1, [50, 10, 6, 5]), (2, [50, 10, 6, 5, 8, 4])):
        (run / "opt" / f"{k}_rec").mkdir(parents=True)
        prior = [("bg.2 i0 zeromode", -4.2, 1), ("t0.2 i0 zeromode", -12.0, 64), ("bg.2 i0 xi", 5.0, 100)] if k == 2 else []
        (run / "opt" / f"{k}_rec" / "minisanity.txt").write_text(_mini(chi2, prior))
    (run / "files").mkdir()
    (run / "files" / "base.yml").write_text("grid_bg:\n  space: [64, 64]\n")
    (run / "agent").mkdir()
    (run / "agent" / "2_submission.json").write_text(json.dumps(dict(objects=[], groups=[], compact_ids=[1, 2], extra_compact=[])))
    (tmp_path / "run_snakemake.log").write_text(
        "early stop bg.2: KL 5, image change 1e-3 (L2), 1e-2 (log) -> stop\nearly stop o0.2: KL 15, image change 1e-3 (L2), 0.1 (log)\n")
    # the minisanity of a reconstruction starts with the KL iterations of the earlier ones
    assert chi2_history(str(run)) == {0: [50.0, 10.0], 1: [6.0, 5.0], 2: [8.0, 4.0]}
    assert parse_minisanity(str(run / "opt" / "2_rec" / "minisanity.txt"))[1]["t0.2 i0 zeromode"] == (-12.0, 64)
    assert early_stops(str(tmp_path / "run_snakemake.log"), 2) == {"bg.2": (5, True), "o0.2": (15, False)}
    path = write_report(str(run), 2)
    md = open(path).read()
    assert "| run | it 0 | it 1 | it 2 |" in md and "| 10 | 5 | 4 |" in md
    assert "t0.2 i0 zeromode: -12.0 (mean of 64)" in md and "bg.2 i0 zeromode: -4.2" in md and "xi" not in md.split("## Prior")[1]
    assert "compact_ids: 2" in md and "bg.2 at KL 5" in md
    assert (run / "report" / "2_chi2.png").exists()


def test_monitor_solver_stats_claude_usage_and_resources(tmp_path, monkeypatch):
    import numpy as np

    from aim_resolve.monitor import track
    from aim_resolve.report import (
        claude_usage,
        exact_chi2,
        kl_times,
        resources_summary,
        solver_stats,
        step_resources,
    )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # no GPU: only time and RAM
    run = tmp_path / "run"
    with track(str(run), 2, "reconstruct", interval=0.05) as mon:
        mon.event("kl", 1)
        mon.event("kl", 2)
    res = step_resources(str(run), 2)["reconstruct"]
    assert res["status"] == "ok" and res["gpus"] == [] and res["peak_rss_mb"] > 0 and len(kl_times(res)) == 2
    try:
        with track(str(run), 2, "pre_fit", interval=0.05):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert step_resources(str(run), 2)["pre_fit"]["status"].startswith("failed: RuntimeError")

    log = tmp_path / "run_snakemake.log"
    log.write_text("\n".join([
        "localrule 1. reconstruct:", "SL: Iteration ✖✖✖ (100) E:1", "OPTIMIZE_KL: Linear sampling status (100, 100)",
        "localrule 2. reconstruct:", "SL: Iteration ✖✖✖ (100) E:1", "SL: Iteration ✖✖✖ (100) E:1",
        "OPTIMIZE_KL: Linear sampling status (100, 100)", "OPTIMIZE_KL: Linear sampling status (80, 60)",
        "SN: Iteration Limit", "OPTIMIZE_KL: #(Nonlinear sampling steps) (11, 11)", "M: Iteration Limit",
        "OPTIMIZE_KL: Iteration 0021 E:1", "OPTIMIZE_KL: Iteration 0022 E:1", "Finished jobid: 3", "SL: Iteration ✖ later",
    ]))
    assert solver_stats(str(log), 2) == {"SL": (2, 4), "SN": (1, 2), "M": (1, 2)}

    task = run / "agent" / "2_task"
    task.mkdir(parents=True)
    usage = dict(input_tokens=10, cache_creation_input_tokens=1000, cache_read_input_tokens=5000, output_tokens=300)
    (task / "claude_phase1.json").write_text(json.dumps(dict(total_cost_usd=0.5, duration_ms=120000, num_turns=12, usage=usage)))
    (run / "bak" / "limit_it2").mkdir(parents=True)
    (run / "bak" / "limit_it2" / "claude_phase0.json").write_text(json.dumps(
        dict(is_error=True, result="You've hit your 5-hour limit", total_cost_usd=0.0, duration_ms=300, num_turns=1)))
    cu = claude_usage(str(run), 2)
    assert cu["calls"] == 2 and cu["limit_hits"] == 1 and cu["cost_usd"] == 0.5 and cu["input_tokens"] == 6010

    (run / "files").mkdir()
    np.savez(run / "files" / "2_res.npz", residual=np.zeros((4, 4)), sigma=np.ones((4, 4)), chi2=0.52,
             chi2_bins=np.array([3.1, 0.4]), chi2_edges=np.array([0, 500, 1e12]))
    total, bins = exact_chi2(str(run), 2)
    assert total == 0.52 and bins[0] == (0.0, 500.0, 3.1)
    summary = resources_summary(str(run))
    assert "| 2 | reconstruct |" in summary and "Claude" in summary and "limit 1x" in summary
