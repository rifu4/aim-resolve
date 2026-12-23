"""Tiles in several sizes: class assignment, class hysteresis of kept tiles, pre-fit with two tile components."""

import importlib.util
import os

import jax
import numpy as np
from nifty.re import Vector

from aim_resolve.mask import masks_from_maps, tile_class, tile_sizes
from aim_resolve.model.components import ComponentModel
from aim_resolve.model.grid import SignalGrid
from aim_resolve.model.signal import SignalModel
from aim_resolve.model.tiles import TileModel
from aim_resolve.optimize.samples import MySamples
from aim_resolve.reuse import kept_pairs, tile_copies, tile_slices
from aim_resolve.transition import _skip_tree, reanchor_offsets

from .test_transition_zoom import FOV, GAUSS, UBIK

jax.config.update("jax_enable_x64", True)
N = 128


def _objects(*sizes):
    """Square detections of the given widths, side by side."""
    maps = np.zeros((len(sizes), N, N))
    x = 4
    for k, s in enumerate(sizes):
        maps[k, 60 : 60 + s, x : x + s] = 1
        x += s + 12
    return maps


def _width(mask):
    ii, jj = np.nonzero(mask)
    return max(np.ptp(ii), np.ptp(jj)) + 1


class TestClasses:
    def test_smallest_size_that_fits(self):
        # widths with margin 4 on each side: 14 (-> 24 px tile), 28 (-> 48 px), 58 (-> object)
        md = masks_from_maps(np.zeros((N, N)), _objects(6, 20, 50), it=3, margin_fac=0.0, margin_min=4,
                             tile_size=[48, 24], tile_pad=4)
        assert sorted(k for k in md if k[0] in "to") == ["o0.3", "t0.3", "t1.3"]
        assert [_width(m) for m in md["t0.3"]] == [14] and [_width(m) for m in md["t1.3"]] == [28]

    def test_pad_decides_at_the_boundary(self):
        # width 22: fits 24 without pad, not with pad 4 (22 > 20)
        kw = dict(margin_fac=0.0, margin_min=4, tile_size=[24, 48])
        assert "t0.3" in masks_from_maps(np.zeros((N, N)), _objects(14), it=3, tile_pad=0, **kw)
        md = masks_from_maps(np.zeros((N, N)), _objects(14), it=3, tile_pad=4, **kw)
        assert "t0.3" not in md and "t1.3" in md

    def test_one_size_as_before(self):
        md = masks_from_maps(np.zeros((N, N)), _objects(6, 20, 50), it=3, margin_fac=0.0, margin_min=4, tile_size=48)
        assert sorted(k for k in md if k[0] in "to") == ["o0.3", "t0.3"] and md["t0.3"].shape[0] == 2

    def test_zoom_scales_sizes_and_pad(self):
        # at zoom 2 the detection is twice as wide: same class as at zoom 1
        md = masks_from_maps(np.zeros((2 * N, 2 * N)), np.kron(_objects(6), np.ones((2, 2))), it=3, factor=2,
                             margin_fac=0.0, margin_min=4, tile_size=[24, 48], tile_pad=4)
        assert "t0.3" in md and "t1.3" not in md

    def test_tile_class_and_sizes(self):
        assert tile_sizes([48, 24]) == [24, 48] and tile_sizes(0) == [] and tile_sizes(48) == [48]
        assert tile_class("t1.5", [24, 48]) == 48 and tile_class("t0.5", [24, 48]) == 24


def _model_script():
    path = os.path.join(os.path.dirname(__file__), "..", "steering", "scripts", "model.py")
    spec = importlib.util.spec_from_file_location("model_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kept_tile_moves_to_the_class_of_its_old_size(tmp_path):
    """A small source that was a 48 px tile (one tile size before) stays a 48 px tile; a new one is 24 px."""
    ms = _model_script()
    kw = dict(margin_fac=0.0, margin_min=4, tile_size=[24, 48], tile_pad=4)
    new = masks_from_maps(np.zeros((N, N)), _objects(6, 6), it=3, **kw)
    assert new["t0.3"].shape[0] == 2 and "t1.3" not in new
    old = {"t0.2": new["t0.3"][:1]}  # the first source, as a tile of the old 48 px component
    os.makedirs(tmp_path / "files")
    np.savez(tmp_path / "files" / "2_msk.npz", **old)
    prev = {"sky_t0.2": dict(tile_grid=dict(space=[48, 48], center=[[0.0, 0.0]]), offset=[11.0])}
    mdl = dict(reuse=dict(enabled=True), masks=dict(margin_min=4), tiles=dict(tile_size=[24, 48], tile_pad=4))
    out = ms.reuse_components(new, prev, mdl, str(tmp_path), 3, 1, 1, [1.0])
    assert out["tiles"] == {"t1.3[0]": "t0.2[0]"} and out["n"] == 1
    assert new["t0.3"].shape[0] == 1 and new["t1.3"].shape[0] == 1
    np.testing.assert_array_equal(new["t1.3"][0], old["t0.2"][0])
    # the reuse section and the copy of center and offset
    sec = {}
    ms.write_reuse(type("C", (), {"add_sec": lambda self, k, **v: sec.update({k: v})})(), out, 3)
    assert sec["reuse.3"]["tiles"] == [["t1.3[0]", "t0.2[0]"]]
    ti = dict(tile_grid=dict(center=[[5.0, 5.0]]), offset=[9.0])
    ms.reuse_tiles(ti, "t1.3", prev, out["tiles"])
    assert ti["tile_grid"]["center"][0] == [0.0, 0.0] and ti["offset"][0] == 11.0
    # single tiles (flat center, scalar offset) on both sides
    prev1 = {"sky_t0.2": dict(tile_grid=dict(space=[48, 48], center=[1.0, 2.0]), offset=12.0)}
    ti1 = dict(tile_grid=dict(center=[5.0, 5.0]), offset=9.0)
    ms.reuse_tiles(ti1, "t1.3", prev1, {"t1.3[0]": "t0.2[0]"})
    assert ti1["tile_grid"]["center"] == [1.0, 2.0] and ti1["offset"] == 12.0


def test_kept_pairs_both_formats():
    assert kept_pairs({"tiles": [["t1.3[0]", "t0.2[4]"]]}, "x", "y") == {"t1.3[0]": "t0.2[4]"}
    assert kept_pairs({"tiles": [[0, 4]]}, "t0.3", "t0.2") == {"t0.3[0]": "t0.2[4]"}
    assert tile_copies({"t1.3[0]": "t0.2[4]", "t1.3[2]": "t1.2[1]"}) == {"t1.3": {0: ("t0.2", 4), 2: ("t1.2", 1)}}


def _sky2(prefix, small_centers, large_centers):
    """Background + a small and a large tile component on a 64^2 field."""
    grid = dict(space=[64, 64], fov=[2 * f for f in FOV])
    bg = SignalModel.build(grid=grid, params=UBIK, prefix=f"bg.{prefix}", offset=6.0)

    def tiles(c, space, centers, offset):
        return TileModel.build(grid=grid, tile_grid=dict(space=[space, space], center=centers, n_copies=len(centers)),
                               params=UBIK, prefix=f"t{c}.{prefix}", offset=[offset] * len(centers), gaussian=GAUSS)

    return ComponentModel(SignalGrid.build(**grid), bg, f"sky.{prefix}",
                          tiles(0, 8, small_centers, 9.0), tiles(1, 16, large_centers, 8.0))


def test_skip_path_and_reanchoring_with_two_tile_components():
    small, large = [[-20.0, -20.0], [20.0, 20.0]], [[-20.0, 20.0]]
    sky_old = _sky2("2", small, large)
    pos = Vector(sky_old.init(jax.random.PRNGKey(3)))
    samples, tree = MySamples(pos=pos, samples=None, keys=None), dict(pos.tree)
    # the two small tiles in the other order, the large one kept
    sky_new = _sky2("3", small[::-1], large)
    ct = {"t0.3": {0: ("t0.2", 1), 1: ("t0.2", 0)}, "t1.3": {0: ("t1.2", 0)}}
    new_tree, ofs = _skip_tree(samples, sky_old, sky_new, {}, ct, tree)
    np.testing.assert_allclose(np.asarray(sky_new(Vector(new_tree))), np.asarray(sky_old(pos)), rtol=1e-12)
    assert ofs["t0.3"] == [9.0, 9.0] and ofs["t1.3"] == [8.0]
    # an old tile not used (dropped) -> no skip
    assert _skip_tree(samples, sky_old, _sky2("3", small[:1], large), {}, {"t0.3": {0: ("t0.2", 0)},
                                                                            "t1.3": {0: ("t1.2", 0)}}, tree) is None
    # re-anchoring per tile component keeps the sky
    t2, _ = reanchor_offsets(sky_new, new_tree, ofs, {"t0.3": [0], "t1.3": [0]})
    np.testing.assert_allclose(np.asarray(sky_new(Vector(t2))), np.asarray(sky_old(pos)), rtol=1e-10)


def test_tile_slices_from_two_old_components():
    tree = {"t0.2 xi": np.arange(3.0), "t1.2 xi": 10 + np.arange(2.0)}
    out = tile_slices(tree, None, "t1.3", {"t1.3 xi": np.zeros(3)}, {0: ("t1.2", 1), 2: ("t0.2", 0)})
    assert out["t1.3 xi"].tolist() == [11.0, 0.0, 0.0]


# ---------------------------------------------------------------------------------------------------
# point promotion of compact tiles (model step)
# ---------------------------------------------------------------------------------------------------


class _FakeTiles:
    """Stand-in for a tile model: fixed own-space images, ``n`` copies."""

    def __init__(self, imgs):
        self.imgs = np.asarray(imgs, dtype=float)
        self.tiles = type("T", (), {"grid": type("G", (), {"n_copies": len(imgs)})()})()

    def __call__(self, x, map=False):
        return self.imgs * x


class _FakeSamples(list):
    def mean(self, fn):
        return np.mean([fn(x) for x in self], axis=0)


def _tile(width, n=24):
    yy, xx = np.mgrid[:n, :n]
    return np.exp(-0.5 * ((yy - 11) ** 2 + (xx - 12) ** 2) / width**2) + 1e-6


def test_core_share_separates_points_from_extended_tiles():
    ms = _model_script()
    tm = _FakeTiles([_tile(0.5), _tile(4.0)])
    mean, worst, peaks = ms.core_shares(tm, _FakeSamples([1.0, 1.2]), radius=2)
    assert mean[0] > 0.99 and mean[1] < 0.3 and worst[0] > 0.99 and peaks[0] == (11, 12)


def test_promotion_hysteresis_and_reindexing(tmp_path, monkeypatch):
    from aim_resolve.model.grid import SignalGrid

    ms = _model_script()
    monkeypatch.setattr(ms, "load_old_posterior", lambda *a: (None, None))
    monkeypatch.setattr(ms, "halo_ratios", lambda sky, s, coords, r: [0.0] * len(coords))  # no halo
    grid = SignalGrid.build(space=[N, N], fov=[1.0, 1.0])
    kw = dict(margin_fac=0.0, margin_min=4, tile_size=[24, 48], tile_pad=4)
    md = masks_from_maps(np.zeros((N, N)), _objects(6, 6, 30), it=3, **kw)  # two small tiles, one large
    # a point promoted in iteration 2 inside the first small tile and one inside the large tile
    def coord(px):
        return ((np.asarray(px) - 0.5 * (np.asarray(grid.shp) - 1)) / np.asarray(grid.fac) + np.asarray(grid.cen)).tolist()

    os.makedirs(tmp_path / "reuse")
    json_pts = [coord((62, 6)), coord((70, 60))]
    (tmp_path / "reuse" / "2_promote.json").write_text(__import__("json").dumps(dict(points=json_pts)))
    reuse = dict(objects={}, tiles={"t0.3[1]": "t0.2[5]"}, n=1)
    reuse_tiles_before = dict(reuse["tiles"])
    mdl = dict(points=True, masks=dict(margin_min=4), tiles=dict(tile_size=[24, 48], tile_pad=4),
               promote=dict(enabled=True))
    # no kept-tile check here (would need the old posterior): only the hysteresis
    reuse_no_kept = dict(objects={}, tiles={}, n=0)
    ps = ms.promote_tiles(md, np.zeros((N, N)), reuse_no_kept, mdl, "", "", str(tmp_path), 3, grid, 1, [1.0])
    log = __import__("json").loads((tmp_path / "reuse" / "3_promote.json").read_text())
    assert [d["tile"] for d in log["kept"]] == ["t0.3[0]"]  # compact detection: stays a point
    assert [d["tile"] for d in log["demoted"]] == ["t1.3[0]"]  # wide detection (38 px > 20): back to a tile
    assert int(ps.sum()) == 1 and md["t0.3"].shape[0] == 1 and md["t1.3"].shape[0] == 1 and md["p0.3"].shape[0] == 1
    # re-indexing of the kept tiles when a tile in front of them is removed
    md2 = masks_from_maps(np.zeros((N, N)), _objects(6, 6), it=3, **kw)
    assert ms._rebuild_tiles(md2, 3, [1.0], {"t0.3[0]"}, reuse_tiles_before) == {"t0.3[0]": "t0.2[5]"}


def test_single_tile_component_through_the_pre_fit_helpers(tmp_path):
    """A tile class with one tile is built without the copy axis: every pre-fit helper has to cope."""
    from aim_resolve.transition import (
        _plot_tiles_target_and_fit,
        component_own,
        own_kl_fit,
        own_target,
        own_to_new,
        start_level,
        start_taper,
    )

    from .test_transition_zoom import KL_SHORT

    grid = dict(space=[64, 64], fov=[2 * f for f in FOV])

    def one(zoom=1):
        return TileModel.build(grid=dict(grid, factor=zoom),
                               tile_grid=dict(space=[16, 16], center=[[-20.0, 20.0]], n_copies=1, factor=zoom),
                               params=UBIK, prefix="t1.3", offset=[8.0], gaussian=dict(cov_x=[0.1, 0.01], cov_y=[0.1, 0.01]))

    tm = one()
    truth = Vector(tm.init(jax.random.PRNGKey(5)))
    sky_img = np.asarray(tm(truth))
    tgt = own_target(tm, sky_img)
    np.testing.assert_allclose(tgt, np.asarray(component_own(tm, truth)), rtol=1e-10)
    pos = start_level(jax.random.PRNGKey(6), tm, tgt)
    pos = start_taper(tm, tgt, pos)
    pos = own_kl_fit(jax.random.PRNGKey(7), tm, tgt, dict(KL_SHORT, n_total_iterations=2), pos=pos)
    assert np.all(np.isfinite(np.asarray(component_own(tm, pos))))
    zoomed = own_to_new(tm, one(2), np.asarray(component_own(tm, truth)))
    assert zoomed.shape == tuple(np.shape(component_own(one(2), one(2).init(jax.random.PRNGKey(0)))))
    _plot_tiles_target_and_fit(tm, sky_img, pos, dict(odir=str(tmp_path), name="t.png", norm="log"), {}, "test")


def test_promoted_point_detected_as_point_again_is_carried(tmp_path, monkeypatch):
    """A promoted point that the agent detects as a point again needs no change, but stays in the log, so that
    the hysteresis still knows it if a later detection makes it a tile again."""
    import json

    from aim_resolve.model.grid import SignalGrid

    ms = _model_script()
    monkeypatch.setattr(ms, "load_old_posterior", lambda *a: (None, None))
    monkeypatch.setattr(ms, "halo_ratios", lambda sky, s, coords, r: [0.0] * len(coords))  # no halo
    grid = SignalGrid.build(space=[N, N], fov=[1.0, 1.0])
    ps = np.zeros((N, N))
    ps[40, 50] = 1  # the agent detects the source as a point
    md = masks_from_maps(ps, np.zeros((0, N, N)), it=4, margin_fac=0.0, margin_min=4, tile_size=[24, 48], tile_pad=4)
    coord = ((np.asarray((40, 50)) - 0.5 * (np.asarray(grid.shp) - 1)) / np.asarray(grid.fac) + np.asarray(grid.cen)).tolist()
    other = ((np.asarray((100, 100)) - 0.5 * (np.asarray(grid.shp) - 1)) / np.asarray(grid.fac) + np.asarray(grid.cen)).tolist()
    os.makedirs(tmp_path / "reuse")
    (tmp_path / "reuse" / "3_promote.json").write_text(json.dumps(dict(points=[coord, other])))
    mdl = dict(points=True, masks=dict(margin_min=4), tiles=dict(tile_size=[24, 48], tile_pad=4), promote=dict(enabled=True))
    out = ms.promote_tiles(md, ps, dict(objects={}, tiles={}, n=0), mdl, "", "", str(tmp_path), 4, grid, 1, [1.0])
    log = json.loads((tmp_path / "reuse" / "4_promote.json").read_text())
    assert log["carried"] == [coord] and log["points"] == [coord]  # the source no longer detected is not carried
    assert int(out.sum()) == 1 and not log["kept"] and not log["promoted"]


def test_halo_demotion_turns_a_promoted_point_back_into_a_tile(tmp_path, monkeypatch):
    """A promoted point with a large background halo leaves the point map, becomes a (small) tile and is never
    promoted again; a promoted point without halo stays a point."""
    import json

    from aim_resolve.model.grid import SignalGrid

    ms = _model_script()
    grid = SignalGrid.build(space=[N, N], fov=[1.0, 1.0])

    def coord(px):
        return ((np.asarray(px) - 0.5 * (np.asarray(grid.shp) - 1)) / np.asarray(grid.fac) + np.asarray(grid.cen)).tolist()

    ps = np.zeros((N, N))
    ps[40, 50] = ps[90, 30] = 1  # both promoted sources detected as points again
    md = masks_from_maps(ps, np.zeros((0, N, N)), it=4, margin_fac=0.0, margin_min=4, tile_size=[24, 48], tile_pad=4)
    os.makedirs(tmp_path / "reuse")
    (tmp_path / "reuse" / "3_promote.json").write_text(json.dumps(dict(points=[coord((40, 50)), coord((90, 30))])))
    monkeypatch.setattr(ms, "load_old_posterior", lambda *a: (None, None))
    monkeypatch.setattr(ms, "halo_ratios", lambda sky, s, coords, r: [0.6, 0.05])  # the first is resolved
    mdl = dict(points=True, masks=dict(margin_min=4), tiles=dict(tile_size=[24, 48], tile_pad=4), promote=dict(enabled=True))
    out = ms.promote_tiles(md, ps, dict(objects={}, tiles={}, n=0), mdl, "", "", str(tmp_path), 4, grid, 1, [1.0])
    log = json.loads((tmp_path / "reuse" / "4_promote.json").read_text())
    assert [d["coord"] for d in log["halo_demoted"]] == [coord((40, 50))] and log["no_promote"] == [coord((40, 50))]
    assert out[40, 50] == 0 and out[90, 30] == 1 and md["p0.4"].shape[0] == 1
    assert md["t0.4"].shape[0] == 1 and md["t0.4"][0][40, 50] > 0  # a small tile at the demoted source
    assert log["carried"] == [coord((90, 30))]


def test_keep_type_overrides_the_promotion_rules(tmp_path, monkeypatch):
    """keep_type of the submission: a source kept as a point survives the halo demotion, a promoted point kept as
    a tile is not kept as a point by the hysteresis."""
    import json

    from aim_resolve.model.grid import SignalGrid

    ms = _model_script()
    grid = SignalGrid.build(space=[N, N], fov=[1.0, 1.0])

    def coord(px):
        return ((np.asarray(px) - 0.5 * (np.asarray(grid.shp) - 1)) / np.asarray(grid.fac) + np.asarray(grid.cen)).tolist()

    # the conversion of the submission's pixel positions
    os.makedirs(tmp_path / "agent")
    (tmp_path / "agent" / "4_submission.json").write_text(json.dumps(dict(keep_type=[
        dict(i=40, j=50, type="point", reason=""), dict(i=62, j=6, type="tile", reason="a double"), dict(i=1, j=1, type="x")])))
    keep = ms.keep_types(str(tmp_path), 4, grid)
    assert keep == {"point": [coord((40, 50))], "tile": [coord((62, 6))]}

    ps = np.zeros((N, N))
    ps[40, 50] = 1  # detected as a point again, with a large halo
    md = masks_from_maps(ps, _objects(6), it=4, margin_fac=0.0, margin_min=4, tile_size=[24, 48], tile_pad=4)
    os.makedirs(tmp_path / "reuse")
    (tmp_path / "reuse" / "3_promote.json").write_text(json.dumps(dict(points=[coord((40, 50)), coord((62, 6))])))
    monkeypatch.setattr(ms, "load_old_posterior", lambda *a: (None, None))
    monkeypatch.setattr(ms, "halo_ratios", lambda sky, s, coords, r: [0.6, 0.0])
    mdl = dict(points=True, masks=dict(margin_min=4), tiles=dict(tile_size=[24, 48], tile_pad=4), promote=dict(enabled=True))
    out = ms.promote_tiles(md, ps, dict(objects={}, tiles={}, n=0), mdl, "", "", str(tmp_path), 4, grid, 1, [1.0], keep)
    log = json.loads((tmp_path / "reuse" / "4_promote.json").read_text())
    assert not log["halo_demoted"] and out[40, 50] == 1  # kept as a point despite its halo
    assert not log["kept"] and out[62, 6] == 0 and md["t0.4"].shape[0] == 1  # kept as a tile
    assert {e["rule"] for e in log["keep_type"]} == {"halo demotion", "hysteresis"}
