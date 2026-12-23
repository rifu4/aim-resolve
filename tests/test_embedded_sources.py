"""Compact sources embedded in extended objects: detection rule, conversion, model offsets, pre-fit targets."""

import importlib.util
import pathlib

import jax
import numpy as np
import pytest

from aim_resolve.agent_detect import (
    _Image,
    boxes_to_maps,
    check_submission,
    submission_to_maps,
)
from aim_resolve.detect_history import compare, decisions
from aim_resolve.model.components import ComponentModel
from aim_resolve.model.grid import SignalGrid
from aim_resolve.model.points import PointModel
from aim_resolve.model.signal import SignalModel
from aim_resolve.modeling import model_points

from .test_transition_zoom import FOV, PS, UBIK

jax.config.update("jax_enable_x64", True)


def _lobe(n=96, zoom=1):
    """A smooth elliptical lobe with a point source on top of it, and a free point source."""
    ii, jj = np.mgrid[0:n, 0:n] / zoom
    val = 1e-4 + 0.1 * np.exp(-((ii - 40) ** 2 / 300 + (jj - 40) ** 2 / 120))
    val[int(44 * zoom), int(38 * zoom)] += 0.5  # embedded point
    val[int(80 * zoom), int(80 * zoom)] += 0.3  # free point
    return val


def test_embedded_source_becomes_a_point_and_the_object_keeps_its_mask():
    val = _lobe()
    obj = [dict(i0=15, i1=66, j0=22, j1=59)]
    ps0, cl0 = boxes_to_maps(val, obj, [dict(i=80, j=80)])
    ps, cl = boxes_to_maps(val, obj, [dict(i=80, j=80)], embedded=[dict(i=45, j=39)])
    assert ps[44, 38] == 1 and ps[80, 80] == 1 and ps.sum() == 2  # snapped onto the peak
    assert ps0[44, 38] == 0  # without the rule the source is lost
    np.testing.assert_array_equal(cl, cl0)  # the object mask is complete and unchanged
    assert cl[0][44, 38] > 0
    # on a 2x zoomed image the embedded source is a point as well, independent of point_px
    val2 = _lobe(192, 2)
    obj2 = [dict(i0=30, i1=132, j0=44, j1=118)]
    ps2, cl2 = boxes_to_maps(val2, obj2, [], embedded=[dict(i=89, j=77)], point_px=2, snap_radius=6)
    assert ps2[88, 76] == 1 and ps2.sum() == 1 and cl2.shape[0] == 1


def test_local_contrast_separates_points_on_a_lobe_from_knots_in_a_filament():
    n = 96
    ii, jj = np.mgrid[0:n, 0:n]
    smooth = 1e-3 + 0.05 * np.exp(-((ii - 48) ** 2 + (jj - 48) ** 2) / 800)
    point = smooth.copy()
    point[48, 40] += 0.2
    filament = smooth.copy()
    filament[48, 20:80] += 0.05 * np.exp(-((np.arange(20, 80) - 50) ** 2) / 400)  # a knot along a thin filament
    filament[47:50, 20:80] += 0.02
    lc_point = _Image(point).local_contrast(48, 40, 3, 6)
    lc_knot = _Image(filament).local_contrast(48, 50, 3, 6)
    assert lc_point > 4 and lc_knot < 2.5
    cands = _Image(point).find_candidates(min_contrast=2.0, merge_dist=5.0)
    assert cands[0]["local"] == pytest.approx(lc_point, rel=0.01)


def test_submission_fields_and_history_status():
    val = _lobe()
    img = _Image(val)
    cands = img.find_candidates(min_contrast=2.0, merge_dist=5.0)
    k = next(c["id"] for c in cands if (c["i"], c["j"]) == (44, 38))
    obj = [dict(name="lobe", i0=15, i1=66, j0=22, j1=59, notes="")]
    sub = dict(objects=obj, groups=[], compact_ids=[], extra_compact=[], embedded_ids=[k], extra_embedded=[])
    check_submission(sub, cands)
    ps, _ = submission_to_maps(val, sub, cands)
    assert ps[44, 38] == 1
    old = dict(objects=obj, groups=[], compact_ids=[], extra_compact=[])  # an older submission without the fields
    check_submission(old, cands)
    with pytest.raises(ValueError, match="embedded and compact"):
        check_submission(dict(sub, compact_ids=[k]), cands)
    # history: inside the object before, embedded now: a type change
    d = compare(decisions(sub, cands, 1, 1.0), decisions(old, cands, 1, 1.0))
    assert [x["kind"] for x in d] == ["type"] and "embedded" in d[0]["text"]


def _model_script():
    path = pathlib.Path(__file__).parents[1] / "steering" / "scripts" / "model.py"
    spec = importlib.util.spec_from_file_location("model_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_step_offsets_above_the_local_level():
    ms = _model_script()
    n = 64
    rec_sub = np.zeros((n, n))
    rec_sub[10:40, 10:40] = 2.0  # the object's emission
    rec_sub[20, 20] += 50.0  # embedded point
    rec_sub[55, 55] = 30.0  # free point
    ps = np.zeros((n, n))
    ps[20, 20] = ps[55, 55] = 1
    obj = np.zeros((n, n))
    obj[10:40, 10:40] = 1.0
    masks = np.zeros((2, n, n))
    masks[0, 17:24, 17:24] = masks[1, 52:59, 52:59] = 1.0
    mask_dct = {"o0.3": obj, "p0.3": masks}
    levels = ms.embedded_levels(mask_dct, ps, rec_sub, 3, [1.0], 1)
    assert levels == [2.0, 0.0]
    grid = SignalGrid.build(space=[n, n], fov=[1.0, 1.0])
    plain = model_points(masks, ps, grid, [1.0], rec_sub)["offset"]
    local = model_points(masks, ps, grid, [1.0], rec_sub, levels=levels)["offset"]
    assert local[0] == pytest.approx(np.log(50.0), abs=0.05) and plain[0] > local[0]  # the lobe under the point is out
    assert local[1] == plain[1] == pytest.approx(np.log(30.0), abs=0.05)


def test_pre_fit_target_of_an_embedded_point_and_of_its_object():
    """The point is fitted above the local level, so its flux is recovered without the object's emission, and
    after subtracting the point the object's target no longer contains it (flux sums)."""
    from aim_resolve.transition import embedded_point_levels

    grid = dict(space=[32, 32], fov=FOV)
    bg = SignalModel.build(grid=grid, params=UBIK, prefix="bg.3", offset=6.0)
    obj = SignalModel.build(grid=dict(space=[16, 16], center=[0, 0], fov=[f / 2 for f in FOV]), params=UBIK,
                            prefix="o0.3", offset=8.0)
    points = PointModel.build(grid=grid, point_grid=dict(coordinates=[[0.5, 0.5], [12.5, 12.5]], n_copies=2),
                              params=PS, prefix="p0.3", offset=[10.0, 10.0])
    sky = ComponentModel(SignalGrid.build(**grid), bg, "sky.3", points, obj)
    rec_sub = np.zeros((32, 32))
    rec_sub[8:24, 8:24] = 10.0  # the object
    rec_sub[16, 16] += 100.0  # embedded point at coordinate (0.5, 0.5)
    rec_sub[28, 28] = 50.0  # free point at (12.5, 12.5), outside the object box
    pm = np.zeros((2, 32, 32))
    pm[0, 14:19, 14:19] = pm[1, 26:31, 26:31] = 1.0
    obj_mask = np.zeros((32, 32))
    obj_mask[8:24, 8:24] = 1.0  # the detection of the object
    out = embedded_point_levels(sky, rec_sub, {"p0.3": pm}, {"o0.3": obj_mask, "p0.3": pm})
    level, emb = out["p0.3"]
    assert emb[16, 16] and not emb[28, 28] and level[16, 16] == pytest.approx(10.0)
    target_pts = np.clip(rec_sub - level, 0, None)
    assert np.sum(target_pts[pm[0] > 0]) == pytest.approx(100.0)  # the point flux, without the object
    point_img = np.where(pm[0] > 0, target_pts, 0.0)  # a perfect point fit
    target_obj = np.clip(rec_sub - point_img, 0, None)
    assert np.sum(target_obj[8:24, 8:24]) == pytest.approx(10.0 * 16 * 16)  # the object keeps exactly its own flux


def test_the_rule_is_only_in_the_task_with_the_switch(tmp_path):
    from types import SimpleNamespace

    from aim_resolve.agent_detect import export_task

    rec = SimpleNamespace(val=_lobe())
    for on in (False, True):
        settings = dict(n_orders=5, view_px=256, min_contrast=2.0, merge_dist=5.0, pair_dist=40.0, pair_ratio=15.0)
        export_task(rec, str(tmp_path / str(on)), "rec.pkl", "sub.json", embedded=on, **settings)
        task = (tmp_path / str(on) / "task.md").read_text()
        template = (tmp_path / str(on) / "submission_template.json").read_text()
        assert ("Embedded compact sources" in task) is on and ("embedded_ids" in task) is on
        assert (" local=" in task) is on and ("embedded_ids" in template) is on


def test_embedded_source_off_the_object_is_a_normal_compact_source():
    """Only sources on an object's emission are embedded: one inside the box but away from the object gets its own
    mask like any compact source."""
    val = _lobe()
    val[9:12, 69:72] += 0.2  # a source of a few pixels in the box, outside the lobe's emission
    val[10, 70] += 0.2
    obj = [dict(i0=5, i1=70, j0=15, j1=75)]
    ps, cl = boxes_to_maps(val, obj, [], embedded=[dict(i=44, j=38), dict(i=10, j=70)])
    assert ps[44, 38] == 1 and ps[10, 70] == 0  # only the source on the lobe is a point
    assert cl.shape[0] == 2 and cl[0][10, 70] == 0 and cl[1][10, 70] > 0  # the other one has its own mask
