"""Detection over several iterations: comparison of the blind decisions with the history."""

import json
from types import SimpleNamespace

import numpy as np

from aim_resolve.detect_history import (
    check_changes,
    compare,
    compare_with_history,
    decisions,
    log_history,
    source_tracks,
)


def _cands(pos, zoom=1):
    return [dict(id=k, i=int(i * zoom), j=int(j * zoom), rel_flux=0.1, contrast=50.0, members=[dict(i=int(i * zoom), j=int(j * zoom))])
            for k, (i, j) in enumerate(pos)]


POS = [(20, 20), (40, 60), (80, 30), (85, 36), (60, 90)]


def _sub(compact=(0, 1), groups=(), objects=(), extra=()):
    return dict(
        objects=[dict(name=f"obj{k}", i0=b[0], i1=b[1], j0=b[2], j1=b[3]) for k, b in enumerate(objects)],
        groups=[dict(name=f"grp{k}", ids=list(g)) for k, g in enumerate(groups)],
        compact_ids=list(compact),
        extra_compact=[dict(i=i, j=j) for i, j in extra],
    )


def _dec(zoom=1, image_max=1.0, **kw):
    return decisions(_sub(**kw), _cands(POS, zoom), zoom, image_max)


def _scaled(sub, zoom):
    """The same submission on a grid zoomed by `zoom`."""
    out = json.loads(json.dumps(sub))
    for o in out["objects"]:
        for b in ("i0", "i1", "j0", "j1"):
            o[b] *= zoom
    for e in out["extra_compact"]:
        e["i"], e["j"] = e["i"] * zoom, e["j"] * zoom
    return out


def test_identical_and_box_only_changes_are_no_disagreements():
    prev = _dec(objects=[(50, 70, 80, 100)])
    assert compare(_dec(objects=[(50, 70, 80, 100)]), prev) == []
    assert compare(_dec(objects=[(48, 74, 78, 103)]), prev) == []  # a larger box of the same object


def test_new_missing_and_candidate_status():
    prev = _dec(compact=(0, 1))
    kinds = {d["kind"] for d in compare(_dec(compact=(0, 1, 4)), prev)}
    assert kinds == {"candidate status"}  # candidate 4 was a rejected candidate before
    d = compare(_dec(compact=(0, 1), extra=[(10, 100)]), prev)
    assert [x["kind"] for x in d] == ["new"] and "added by the agent" in d[0]["text"]
    d = compare(_dec(compact=(0,)), prev)
    assert [x["kind"] for x in d] == ["candidate status"]  # candidate 1 rejected now
    cur = decisions(_sub(compact=(0,)), _cands([p for k, p in enumerate(POS) if k != 1]), 1, 1.0)
    assert [x["kind"] for x in compare(cur, prev)] == ["missing"]  # no candidate at all any more


def test_grouping_type_and_objects():
    prev = _dec(compact=(0, 2, 3))
    d = compare(_dec(compact=(0,), groups=[(2, 3)]), prev)
    assert [x["kind"] for x in d] == ["grouping"] and "grp0" in d[0]["text"]
    # two compact sources inside a new object: one type disagreement, not one per source
    d = compare(_dec(compact=(0,), objects=[(70, 95, 20, 45)]), prev)
    assert [x["kind"] for x in d] == ["type"]
    # an object split into two, two objects merged
    one = _dec(compact=(0,), objects=[(50, 70, 80, 120)])
    two = _dec(compact=(0,), objects=[(50, 70, 80, 98), (50, 70, 100, 120)])
    assert [x["kind"] for x in compare(two, one)] == ["grouping"]
    assert "merge" in compare(one, two)[0]["text"]
    # an object that disappears entirely
    assert [x["kind"] for x in compare(_dec(compact=(0,)), one)] == ["missing"]


def test_zoom_change_matches_in_base_pixels():
    sub = _sub(compact=(0, 1), groups=[(2, 3)], objects=[(50, 70, 80, 100)], extra=[(10, 100)])
    prev = decisions(sub, _cands(POS), 1, 1.0)
    cur = decisions(_scaled(sub, 2), _cands(POS, 2), 2, 1.0)
    assert compare(cur, prev) == []


def test_tracks_flag_flip_flops_and_checks():
    decs = {1: _dec(compact=(0, 1)), 2: _dec(compact=(0,)), 3: _dec(compact=(0, 1))}
    tracks = source_tracks(decs, {}, {})
    flip = [t for t in tracks if t["flip_flop"]]
    assert len(flip) == 1 and flip[0]["status"] == {1: "compact", 2: "rejected", 3: "compact"}
    diffs = [dict(id="D1"), dict(id="D2")]
    final = dict(changes=[dict(id="D1", decision="blind", reason="")], keep_type=[dict(i=1, j=2, type="dot")])
    warn = check_changes(final, diffs)
    assert any("D2" in w for w in warn) and any("keep_type[0]" in w for w in warn)


def test_compare_with_history_writes_the_diff(tmp_path):
    odir = str(tmp_path)
    (tmp_path / "agent" / "1_task").mkdir(parents=True)
    (tmp_path / "agent" / "2_task").mkdir(parents=True)
    with open(tmp_path / "agent" / "1_submission.json", "w") as f:
        json.dump(_sub(compact=(0, 1)), f)
    with open(tmp_path / "agent" / "1_task" / "candidates.json", "w") as f:
        json.dump(dict(meta=dict(zoom=1, image_max=1.0), candidates=_cands(POS)), f)
    val = np.full((128, 128), 1e-4)
    for i, j in POS:
        val[i, j] = 0.1
    rec = SimpleNamespace(val=val)
    same = compare_with_history(odir, 2, rec, _sub(compact=(0, 1)), _cands(POS), (128, 128))
    assert same == [] and not (tmp_path / "agent" / "2_task" / "diff.md").exists()
    diffs = compare_with_history(odir, 2, rec, _sub(compact=(0, 1, 4)), _cands(POS), (128, 128))
    assert len(diffs) == 1
    md = (tmp_path / "agent" / "2_task" / "diff.md").read_text()
    assert "D1" in md and "it 2 (blind)" in md
    assert (tmp_path / "agent" / "2_task" / "diff" / "D1.png").exists()
    final = dict(_sub(compact=(0, 1, 4)), changes=[dict(id="D1", decision="blind", reason="sharp")])
    line = log_history(odir, 2, diffs, final)
    assert line["disagreements"] == 1 and line["kept_blind"] == 1


def _detect_script():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).parents[1] / "steering" / "scripts" / "detect.py"
    spec = importlib.util.spec_from_file_location("detect_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_two_phase_flow_of_the_detect_step(tmp_path):
    from aim_resolve.agent_detect import task_candidates

    det = _detect_script()
    odir, adir = str(tmp_path), str(tmp_path / "agent")
    val = np.full((128, 128), 1e-3)
    for i, j in [(20, 20), (40, 60), (90, 100)]:
        val[i, j] = 1.0
    rec = SimpleNamespace(val=val)
    settings = dict(min_contrast=5.0, n_orders=5)
    _, cands = task_candidates(rec, **settings)
    ids = [c["id"] for c in cands]
    # iteration 1 accepted all three sources
    (tmp_path / "agent" / "1_task").mkdir(parents=True)
    with open(tmp_path / "agent" / "1_submission.json", "w") as f:
        json.dump(dict(objects=[], groups=[], compact_ids=ids, extra_compact=[]), f)
    with open(tmp_path / "agent" / "1_task" / "candidates.json", "w") as f:
        json.dump(dict(meta=dict(zoom=1, image_max=1.0), candidates=cands), f)

    # phase 1: the task asks for the blind submission
    assert det.two_phase(rec, "rec.pkl", odir, adir, 2, dict(settings), (128, 128)) is False
    assert "2_submission_blind.json" in (tmp_path / "agent" / "2_task" / "task.md").read_text()
    # a blind decision that drops one source: phase 2 with diff.md
    blind = dict(objects=[], groups=[], compact_ids=ids[:2], extra_compact=[])
    with open(tmp_path / "agent" / "2_submission_blind.json", "w") as f:
        json.dump(blind, f)
    assert det.two_phase(rec, "rec.pkl", odir, adir, 2, dict(settings), (128, 128)) is False
    assert (tmp_path / "agent" / "2_task" / "diff.md").exists()
    final = dict(blind, compact_ids=ids, changes=[dict(id="D1", decision="previous", reason="still sharp")])
    with open(tmp_path / "agent" / "2_submission.json", "w") as f:
        json.dump(final, f)
    assert det.two_phase(rec, "rec.pkl", odir, adir, 2, dict(settings), (128, 128)) is True
    log = det.history_log(dict(submission=final), adir, odir, 2)
    assert log["submission_blind"] == blind and len(log["disagreements"]) == 1
    assert json.load(open(tmp_path / "agent" / "history.json"))[0]["took_previous"] == 1

    # iteration 3: a blind decision equal to the last one becomes the final one without phase 2
    with open(tmp_path / "agent" / "3_submission_blind.json", "w") as f:
        json.dump(dict(final, changes=[]), f)
    (tmp_path / "agent" / "2_task" / "candidates.json").write_text(
        json.dumps(dict(meta=dict(zoom=1, image_max=1.0), candidates=cands)))
    assert det.two_phase(rec, "rec.pkl", odir, adir, 3, dict(settings), (128, 128)) is True
    assert json.load(open(tmp_path / "agent" / "3_submission.json"))["changes"] == []
