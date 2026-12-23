"""Residual map and residual candidates for the detection."""

from types import SimpleNamespace

import numpy as np

from aim_resolve.agent_detect import _Image, export_task, task_candidates
from aim_resolve.residual import local_sigma, residual_peaks, save_residual


def test_local_sigma_follows_the_noise_level():
    rng = np.random.default_rng(1)
    res = rng.standard_normal((256, 256))
    res[:, 128:] *= 3.0  # three times the noise in one half
    s = local_sigma(res, window=64, step=16)
    assert abs(np.median(s[:, :96]) - 1) < 0.1 and abs(np.median(s[:, 160:]) - 3) < 0.3
    # a single bright source hardly raises the local sigma (robust MAD)
    res2 = rng.standard_normal((256, 256))
    res2[100, 100] = 200.0
    assert abs(local_sigma(res2)[100, 100] - 1) < 0.1


def test_residual_peaks_rules():
    rng = np.random.default_rng(2)
    z = 0.3 * rng.standard_normal((200, 200))
    z[100, 100] = 20.0  # a compact source in the inner field: candidate
    z[60, 120] = 12.0  # a dipole: positive peak with a negative one next to it
    z[62, 122] = -9.0
    z[130, 80] = 15.0  # next to a candidate of the sky: covered already
    ii, jj = np.mgrid[0:200, 0:200]
    z += 8.0 * np.exp(-((ii - 100) ** 2 + (jj - 150) ** 2) / (2 * 8.0**2))  # a broad patch, no compact peak
    z[5, 100] = 8.0  # outer field: below the outer threshold of 10
    z[195, 100] = 12.0  # outer field above it: candidate
    peaks, dipoles = residual_peaks(z, (5, 10), avoid=[(131, 81)], merge_dist=5)
    assert [(p["i"], p["j"]) for p in peaks] == [(100, 100), (195, 100)]
    assert [(d["i"], d["j"], d["i_neg"], d["j_neg"]) for d in dipoles] == [(60, 120, 62, 122)]


def _sky_and_residual(tmp_path):
    n = 128
    rng = np.random.default_rng(3)
    val = np.full((n, n), 1e-3) * (1 + 0.01 * rng.standard_normal((n, n)))
    val[64, 64] += 0.5  # bright source: a candidate of the sky
    res = 1e-4 * rng.standard_normal((n, n))
    res[40, 80] += 3e-3  # a source missing from the model: only in the residual
    res[64, 64] += 3e-3  # residual of the bright source: covered by its candidate
    save_residual(tmp_path / "0_res.npz", res)
    return val, str(tmp_path / "0_res.npz")


def test_task_with_residual_candidates(tmp_path):
    val, res_file = _sky_and_residual(tmp_path)
    rec = SimpleNamespace(val=val)
    settings = dict(n_orders=5, view_px=256, min_contrast=20.0, merge_dist=5.0, pair_dist=40.0, pair_ratio=15.0)
    img, plain = task_candidates(rec, **settings)
    img, cands = task_candidates(rec, **settings, residual=res_file, residual_sigma=[5, 10])
    assert cands[: len(plain)] == plain  # the candidates of the sky are the same
    res_c = [c for c in cands if c.get("residual")]
    assert [(c["i"], c["j"]) for c in res_c] == [(40, 80)] and res_c[0]["id"] == len(plain)
    export_task(rec, str(tmp_path / "task"), "rec.pkl", "sub.json", **settings, residual=res_file, residual_sigma=[5.0, 10.0])
    task = (tmp_path / "task" / "task.md").read_text()
    assert "Residual candidates" in task and f"--residual {res_file} --residual-sigma 5.0 10.0" in task
    assert (tmp_path / "task" / "residual.png").exists()
    # without the residual the task is as before
    export_task(rec, str(tmp_path / "plain"), "rec.pkl", "sub.json", **settings)
    plain_task = (tmp_path / "plain" / "task.md").read_text()
    assert "Residual" not in plain_task and not (tmp_path / "plain" / "residual.png").exists()


def test_sheet_shows_sky_and_residual_of_a_residual_candidate(tmp_path):
    val, res_file = _sky_and_residual(tmp_path)
    from aim_resolve.residual import load_residual

    img = _Image(val, view_px=256)
    img.res_z = load_residual(res_file)
    cands = img.find_candidates(min_contrast=20.0, merge_dist=5.0)
    k = next(c["id"] for c in cands if c.get("residual"))
    png = img.render_sheet([cands[0]["id"], k])
    assert len(png) > 1000
    assert img.render(0, 128, 0, 128, "residual")


def test_residual_source_is_snapped_and_masked_on_the_residual():
    from aim_resolve.agent_detect import boxes_to_maps

    n = 96
    val = np.full((n, n), 1e-3)
    val[64, 64] = 0.5  # a sky source
    val[30, 33] += 2e-4  # a faint bump next to the residual source: the sky alone would snap there
    z = np.zeros((n, n))
    z[30, 30] = 20.0  # compact residual source, invisible in the sky
    ii, jj = np.mgrid[0:n, 0:n]
    z += 15.0 * np.exp(-((ii - 70) ** 2 + (jj - 20) ** 2) / (2 * 3.0**2))  # a wider residual source
    out = []
    ps, cl = boxes_to_maps(val, [], [dict(i=64, j=64)], residual_srcs=[dict(i=31, j=31), dict(i=70, j=21)], res_z=z,
                           res_out=out, snap_radius=3)
    assert out == [[30, 30], [70, 20]]  # snapped to the residual peaks, not to the sky bump at (30, 33)
    assert ps[30, 30] == 0 and ps[64, 64] == 1  # residual sources never become points directly
    assert any(m[30, 30] > 0 and m[30, 33] == 0 for m in cl)  # a mask around the residual peak
    assert any(m[70, 20] > 0 and m.sum() > 1 for m in cl)


def test_flux_estimate_and_reset_of_copies(tmp_path):
    from aim_resolve.residual import flux_estimate
    from aim_resolve.transition import _reset_copies

    res = np.zeros((40, 40))
    res[20, 21] = 6.0
    pb = np.full((40, 40), 0.5)
    np.savez(tmp_path / "r.npz", residual=res, sigma=np.ones_like(res), psf_peak=3.0, pb=pb)
    assert flux_estimate(tmp_path / "r.npz", 20, 20) == 4.0  # 6 / 3 / 0.5
    np.savez(tmp_path / "old.npz", residual=res, sigma=np.ones_like(res))
    assert flux_estimate(tmp_path / "old.npz", 20, 20) is None

    import jax

    from .test_transition_zoom import UBIK, _sky

    sky = _sky(1, UBIK, "3")
    tm = sky.tiles[0]
    x = tm.init(jax.random.PRNGKey(0))
    tree = {k: np.ones(np.shape(v)) for k, v in dict(getattr(x, "tree", x)).items()}
    out = _reset_copies(tree, tm, [1])
    assert all(np.all(out[k][1] == 0) and np.all(out[k][0] == 1) for k in tree)


def test_model_step_marks_residual_only_components(tmp_path):
    import importlib.util
    import json
    import pathlib

    path = pathlib.Path(__file__).parents[1] / "workflow" / "scripts" / "model.py"
    spec = importlib.util.spec_from_file_location("model_script", path)
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    n = 64
    ps = np.zeros((n, n))
    ps[10, 10] = ps[40, 50] = 1  # the second point comes from the residual
    tile = np.zeros((1, n, n))
    tile[0, 20:30, 20:30] = 1.0  # a residual source wide enough for a tile
    mask_dct = {"t0.2": tile, "p0.2": np.zeros((2, n, n))}
    res = np.zeros((n, n))
    res[40, 50], res[25, 25] = 8.0, 4.0
    (tmp_path / "files").mkdir()
    np.savez(tmp_path / "files" / "1_res.npz", residual=res, sigma=np.ones_like(res), psf_peak=2.0, pb=np.ones_like(res))
    sections = {"sky_p0.2": {"offset": [10.0, 3.0]}, "sky_t0.2": {"offset": [2.0]}}
    cfg = type("Cfg", (), {"sections": sections, "add_sec": lambda self, k, **kw: sections.__setitem__(k, kw)})()
    out = ms.residual_only(cfg, mask_dct, ps, [[40, 50], [25, 25]], 1, 2, str(tmp_path), [1.0])
    assert out == {"p0.2": [1], "t0.2": [0]} and sections["residual_only.2"] == {"p0.2": [1], "t0.2": [0]}
    assert sections["sky_p0.2"]["offset"] == [10.0, round(float(np.log(4.0)), 1)]  # 8 / 2
    assert sections["sky_t0.2"]["offset"] == [round(float(np.log(2.0 / 100)), 1)]  # 4 / 2 over the 100 mask pixels
    assert len(json.load(open(tmp_path / "reuse" / "2_residual.json"))) == 2


def test_residual_sources_always_become_tiles():
    """Also a residual source of the size of the dirty beam gets a mask (a tile), not a point: a wrong point would
    confirm itself in the next detection; the promotion decides later from the posterior."""
    from aim_resolve.agent_detect import boxes_to_maps

    n = 96
    val = np.full((n, n), 1e-3)
    ii, jj = np.mgrid[0:n, 0:n]
    z = 20.0 * np.exp(-((ii - 30) ** 2 + (jj - 30) ** 2) / (2 * 2.0**2))  # unresolved: the width of the dirty beam
    ps, cl = boxes_to_maps(val, [], [], residual_srcs=[dict(i=30, j=30)], res_z=z, res_out=[])
    assert ps.sum() == 0 and len(cl) == 1 and cl[0][30, 30] > 0


def test_residual_only_section_survives_the_model_file(tmp_path):
    """The section is bookkeeping (never referenced by the model), like reuse.{it}: it must not be dropped."""
    from aim_resolve.optimize.util import clean_dict

    dct = {"opt.1": {"likelihood": "=lh.1"}, "lh.1": {"sky": "=sky.1"}, "sky.1": {}, "residual_only.1": {"t0.1": [0, 3]},
           "unused.1": {"x": 1}}
    out = clean_dict(dct)
    assert out["residual_only.1"] == {"t0.1": [0, 3]} and "unused.1" not in out
