"""Detection over several iterations: blind decision, then comparison with the history.

The agent first decides on the current reconstruction only (the blind submission). This module then
compares the blind decisions with the final decisions of all previous iterations (their submissions,
candidates and models) and writes the disagreements, the source tracks and hints from the previous
posterior to ``agent/{it}_task/diff.md`` with one image per disagreement. In phase 2 the agent settles
the disagreements and writes the final submission (see the detect rule in ``workflow/snakefile``).

All positions are compared in continuous base pixels: pixel p of the base grid covers [p, p + 1), so a
pixel q of a grid zoomed by z has its centre at (q + 0.5) / z. Iterations detected at different zooms
are thus compared directly.
"""

import json
import os
import shutil

import numpy as np

R_MATCH = 3.0  # matching radius of compact sources [base px]
OBJ_OVERLAP = 0.5  # objects are the same if their boxes overlap by this share of the smaller box
ACCEPTED = ("compact", "group", "embedded")


# ---------------------------------------------------------------------------
# decisions of one iteration


def base_pos(i, j, zoom):
    """Centre of pixel (i, j) of a grid zoomed by `zoom`, in continuous base pixels."""
    return np.array([(i + 0.5) / zoom, (j + 0.5) / zoom])


def base_box(obj, zoom):
    """Box [i0, i1) x [j0, j1) of a grid zoomed by `zoom` in continuous base pixels."""
    return np.array([obj["i0"], obj["i1"], obj["j0"], obj["j1"]], dtype="float64") / zoom


def _dist(p, q):
    return float(np.hypot(*(np.asarray(p, dtype="float64") - np.asarray(q, dtype="float64"))))


def _inside(p, box, pad=0.0):
    return box[0] - pad <= p[0] < box[1] + pad and box[2] - pad <= p[1] < box[3] + pad


def _area(box):
    return max(box[1] - box[0], 0.0) * max(box[3] - box[2], 0.0)


def _overlap(a, b):
    """Intersection of two boxes as a share of the smaller one."""
    inter = max(min(a[1], b[1]) - max(a[0], b[0]), 0.0) * max(min(a[3], b[3]) - max(a[2], b[2]), 0.0)
    small = min(_area(a), _area(b))
    return inter / small if small > 0 else 0.0


def decisions(submission, cands, zoom, image_max=None):
    """The decisions of a submission in base pixels.

    Returns a dict with ``objects`` (name, box), ``groups`` (name, candidate ids, member positions) and
    ``points``: every candidate with its status (``compact``: accepted alone, ``group``: member of a
    lobe group, ``rejected``) and every extra compact source (status ``compact``, ``extra``), each with
    position, id, relative flux, contrast and flux (``rel_flux * image_max``, None if not known).
    """
    by_id = {c["id"]: c for c in cands}
    objects = [
        dict(name=o.get("name") or f"object {k}", box=base_box(o, zoom)) for k, o in enumerate(submission["objects"])
    ]
    groups, member_of = [], {}
    for k, g in enumerate(submission["groups"]):
        name = g.get("name") or f"group {k}"
        ids = [i for i in g["ids"] if i in by_id]
        groups.append(dict(name=name, ids=ids, members=[base_pos(by_id[i]["i"], by_id[i]["j"], zoom) for i in ids]))
        member_of.update({i: name for i in ids})
    accepted = set(submission["compact_ids"]) - set(member_of)
    embedded = set(submission.get("embedded_ids", []))
    points = []
    for c in cands:
        status = ("compact" if c["id"] in accepted else "group" if c["id"] in member_of
                  else "embedded" if c["id"] in embedded else "rejected")
        points.append(
            dict(
                status=status,
                pos=base_pos(c["i"], c["j"], zoom),
                id=c["id"],
                group=member_of.get(c["id"]),
                rel_flux=c.get("rel_flux"),
                contrast=c.get("contrast"),
                flux=c["rel_flux"] * image_max if image_max and c.get("rel_flux") is not None else None,
                extra=False,
            )
        )
    for status, key in (("compact", "extra_compact"), ("embedded", "extra_embedded")):
        for e in submission.get(key, []):
            points.append(
                dict(status=status, pos=base_pos(e["i"], e["j"], zoom), id=None, group=None, rel_flux=None,
                     contrast=e.get("contrast"), flux=None, extra=True)
            )
    return dict(objects=objects, groups=groups, points=points, zoom=zoom, image_max=image_max)


def status_at(dec, p, r=R_MATCH):
    """Status of position `p` [base px] in a decision set and the decision it comes from.

    ``compact`` or ``group`` (an accepted source within `r`), ``object`` (inside an object box),
    ``rejected`` (a rejected candidate within `r`) or ``absent``.
    """
    near = sorted((q for q in dec["points"] if _dist(q["pos"], p) <= r), key=lambda q: _dist(q["pos"], p))
    for st in ACCEPTED:
        hit = [q for q in near if q["status"] == st]
        if hit:
            return st, hit[0]
    for o in dec["objects"]:
        if _inside(p, o["box"]):
            return "object", o
    hit = [q for q in near if q["status"] == "rejected"]
    if hit:
        return "rejected", hit[0]
    return "absent", None


# ---------------------------------------------------------------------------
# disagreements between the blind and the previous decisions


def _fmt_pos(p, zoom):
    """Position as pixel indices of a grid zoomed by `zoom` (the coordinates the agent works in)."""
    return f"({int(np.floor(p[0] * zoom))}, {int(np.floor(p[1] * zoom))})"


def _fmt_box(b, zoom):
    return "[{}:{}, {}:{}]".format(*(int(round(v * zoom)) for v in b))


def _describe(st, q):
    if q is None:
        return st
    if st == "object":
        return f"inside object '{q['name']}'"
    txt = {"compact": "accepted", "group": f"lobe group '{q.get('group')}'", "rejected": "rejected",
           "embedded": "embedded point source"}[st]
    if q.get("extra"):
        txt += " (added by the agent)"
    elif q.get("id") is not None:
        txt += f" (candidate {q['id']})"
    return txt


def _flux_change(qc, qp):
    if qc is None or qp is None:
        return None
    if qc.get("flux") and qp.get("flux"):
        return qc["flux"] / qp["flux"]
    return None


def compare(cur, prev, r=R_MATCH, contrast_at=None):
    """Disagreements between the blind decisions `cur` and the previous decisions `prev`.

    Pure box-size differences are not disagreements, nor are differences between ``object``,
    ``rejected`` and ``absent`` (none of them is a source of its own). Type changes made by the model
    step (promotion, tile class, points at zoom) never appear: only decisions are compared.

    Parameters
    ----------
    cur, prev : dict
        Decision sets (``decisions``).
    r : float
        Matching radius [base px].
    contrast_at : callable, optional
        Contrast of the current image at a base position, for sources added by the agent.

    Returns
    -------
    list of dict
        One entry per disagreement: ``id`` (D1, D2, ...), ``kind`` (new, missing, grouping, type,
        candidate status), ``text``, ``pos`` or ``box`` [base px], ``cur``, ``prev``.
    """
    zc = cur["zoom"]
    out, handled = [], []

    def add(kind, text, pos=None, box=None, **kw):
        out.append(dict(kind=kind, text=text, pos=None if pos is None else np.asarray(pos).tolist(),
                        box=None if box is None else np.asarray(box).tolist(), **kw))

    # objects: matched by overlap (box sizes do not matter)
    ov = np.array([[_overlap(a["box"], b["box"]) for b in prev["objects"]] for a in cur["objects"]]).reshape(
        len(cur["objects"]), len(prev["objects"])
    )
    for a, oa in enumerate(cur["objects"]):
        m = np.flatnonzero(ov[a] >= OBJ_OVERLAP)
        if len(m) >= 2:
            names = ", ".join(f"'{prev['objects'][b]['name']}'" for b in m)
            add("grouping", f"merge: blind object '{oa['name']}' {_fmt_box(oa['box'], zc)} covers the previous objects {names}",
                box=oa["box"], cur=oa["name"], prev=[prev["objects"][b]["name"] for b in m])
        elif len(m) == 0:
            inside = [q for q in prev["points"] if q["status"] in ACCEPTED and _inside(q["pos"], oa["box"])]
            if inside:
                add("type", f"blind object '{oa['name']}' {_fmt_box(oa['box'], zc)} holds {len(inside)} source(s) that were "
                    "compact sources or lobe groups before", box=oa["box"], cur=oa["name"],
                    prev=[_describe(q["status"], q) for q in inside])
                handled.append(oa["box"])
            else:
                add("new", f"new object '{oa['name']}' {_fmt_box(oa['box'], zc)}", box=oa["box"], cur=oa["name"], prev=None)
    for b, ob in enumerate(prev["objects"]):
        m = np.flatnonzero(ov[:, b] >= OBJ_OVERLAP)
        if len(m) >= 2:
            names = ", ".join(f"'{cur['objects'][a]['name']}'" for a in m)
            add("grouping", f"split: previous object '{ob['name']}' {_fmt_box(ob['box'], zc)} is the blind objects {names}",
                box=ob["box"], cur=[cur["objects"][a]["name"] for a in m], prev=ob["name"])
        elif len(m) == 0:
            inside = [q for q in cur["points"] if q["status"] in ACCEPTED and _inside(q["pos"], ob["box"])]
            if inside:
                add("type", f"previous object '{ob['name']}' {_fmt_box(ob['box'], zc)} is now {len(inside)} compact "
                    "source(s) or lobe group(s)", box=ob["box"], cur=[_describe(q["status"], q) for q in inside], prev=ob["name"])
                handled.append(ob["box"])
            else:
                add("missing", f"previous object '{ob['name']}' {_fmt_box(ob['box'], zc)} is not in the blind decision",
                    box=ob["box"], cur=None, prev=ob["name"])

    # lobe groups: the same members in one group, otherwise a grouping disagreement
    def group_check(dec_a, dec_b, label_a, label_b):
        for g in dec_a["groups"]:
            if not g["members"]:
                continue
            st = [status_at(dec_b, p, r) for p in g["members"]]
            names = {q.get("group") for s, q in st if s == "group"}
            same = len(names) == 1 and all(s == "group" for s, _ in st)
            if same:
                other = next(x for x in dec_b["groups"] if x["name"] in names)
                same = len(other["members"]) == len(g["members"])
            if same:
                continue
            if any(_dist(np.mean(g["members"], axis=0), np.asarray(h["pos"])) <= r for h in out if h["kind"] == "grouping" and h["pos"]):
                continue
            desc = "; ".join(_describe(s, q) for s, q in st)
            kind = "grouping" if any(s in ACCEPTED for s, _ in st) else ("new" if label_a == "blind" else "missing")
            add(kind, f"{label_a} lobe group '{g['name']}' ({len(g['members'])} members): {label_b}: {desc}",
                pos=np.mean(g["members"], axis=0), cur=g["name"] if label_a == "blind" else desc,
                prev=desc if label_a == "blind" else g["name"])
            handled.extend(("pos", p) for p in g["members"])

    group_check(cur, prev, "blind", "previously")
    group_check(prev, cur, "previous", "now")

    # compact sources and candidates, by position
    def is_handled(p):
        for h in handled:
            if isinstance(h, tuple) and _dist(h[1], p) <= r:
                return True
            if not isinstance(h, tuple) and _inside(p, h):
                return True
        return False

    seen = []
    for q in cur["points"] + prev["points"]:
        p = q["pos"]
        if any(_dist(p, s) <= r for s in seen):
            continue
        seen.append(p)
        if is_handled(p):
            continue
        (sc, qc), (sp, qp) = status_at(cur, p, r), status_at(prev, p, r)
        if sc == sp or (sc not in ACCEPTED and sp not in ACCEPTED):
            continue
        pos_txt = _fmt_pos(p, zc)
        fc = _flux_change(qc, qp)
        flux_txt = f", flux x{fc:.2f}" if fc else ""
        if sc in ACCEPTED and sp in ACCEPTED:
            add("type" if "embedded" in (sc, sp) else "grouping", f"{pos_txt}: blind {_describe(sc, qc)}, previously {_describe(sp, qp)}", pos=p,
                cur=_describe(sc, qc), prev=_describe(sp, qp))
        elif "object" in (sc, sp):
            add("type", f"{pos_txt}: blind {_describe(sc, qc)}, previously {_describe(sp, qp)}", pos=p,
                cur=_describe(sc, qc), prev=_describe(sp, qp))
        elif sp == "rejected" or sc == "rejected":
            add("candidate status", f"{pos_txt}: blind {_describe(sc, qc)}, previously {_describe(sp, qp)}{flux_txt}",
                pos=p, cur=_describe(sc, qc), prev=_describe(sp, qp), flux_change=fc)
        elif sp == "absent":
            note = ""
            if qc is not None and qc.get("extra"):
                con = contrast_at(p) if contrast_at else None
                note = f"; added by the agent (not a candidate){f', contrast {con:.1f}' if con else ''}"
            elif qc is not None and qc.get("contrast") is not None:
                note = f"; contrast {qc['contrast']}, not a candidate before"
            add("new", f"{pos_txt}: new source, blind {_describe(sc, qc)}{note}", pos=p, cur=_describe(sc, qc), prev=None)
        else:
            con = contrast_at(p) if contrast_at else None
            now = "not a candidate now" if sc == "absent" else _describe(sc, qc)
            add("missing", f"{pos_txt}: previously {_describe(sp, qp)}, not in the blind decision ({now}"
                + (f", contrast {con:.1f}" if con else "") + ")", pos=p, cur=sc, prev=_describe(sp, qp))
    for k, d in enumerate(out):
        d["id"] = f"D{k + 1}"
    return out


# ---------------------------------------------------------------------------
# previous iterations: decisions, models, promotions


def _json(path, default=None):
    if not os.path.isfile(path):
        return default
    with open(path) as f:
        return json.load(f)


def iteration_meta(odir, k, base_shape):
    """Zoom and image maximum of the detection of iteration `k` (from its candidates, its maps or its image)."""
    cj = _json(f"{odir}/agent/{k}_task/candidates.json", {}) or {}
    meta = dict(cj.get("meta") or {})
    if "zoom" not in meta:
        det = f"{odir}/files/{k}_det.npz"
        rec = f"{odir}/files/{k - 1}_rec.pkl"
        shape = None
        if os.path.isfile(det):
            with np.load(det) as d:
                shape = d["ps_map"].shape[-2:]
        meta["zoom"] = int(round(shape[0] / base_shape[0])) if shape else 1
        if "image_max" not in meta and os.path.isfile(rec):
            from .img_data import ImageData

            meta["image_max"] = float(np.nanmax(np.asarray(ImageData.load(rec, dtype="float32").val)))
    return meta, cj.get("candidates", [])


def model_components(mdl_file, k, base_shape):
    """Components of the model of iteration `k` (``files/{k}_mdl.yml``) in base pixels.

    Returns a list of dicts with ``prefix``, ``kind`` (point, tile, object) and ``pos`` (points) or
    ``box`` (tiles, objects); tiles also carry their ``size`` [base px].
    """
    from .optimize.yml import yaml_load

    if not os.path.isfile(mdl_file):
        return []
    secs = yaml_load(mdl_file)
    sky = secs.get(f"sky.{k}", {})
    half = np.asarray(base_shape, dtype="float64") / 2
    comps = []
    for key, ref in sky.items():
        if key in ("prefix", "background") or not isinstance(ref, str):
            continue
        sec = secs.get(ref.lstrip("="), {})
        if "point_grid" in sec:
            for n, c in enumerate(np.asarray(sec["point_grid"]["coordinates"], dtype="float64").reshape(-1, 2)):
                comps.append(dict(prefix=f"{key}[{n}]", kind="point", pos=c + half))
        elif "tile_grid" in sec:
            size = np.asarray(sec["tile_grid"]["space"], dtype="float64")
            for n, c in enumerate(np.asarray(sec["tile_grid"]["center"], dtype="float64").reshape(-1, 2)):
                lo = c + half - size / 2
                comps.append(dict(prefix=f"{key}[{n}]", kind="tile", size=int(size[0]),
                                  box=np.array([lo[0], lo[0] + size[0], lo[1], lo[1] + size[1]])))
        elif "grid" in sec and "center" in (sec["grid"] or {}):
            size = np.asarray(sec["grid"]["space"], dtype="float64")
            lo = np.asarray(sec["grid"]["center"], dtype="float64") + half - size / 2
            comps.append(dict(prefix=key, kind="object", box=np.array([lo[0], lo[0] + size[0], lo[1], lo[1] + size[1]])))
    return comps


def model_type_at(comps, p, r=1.5):
    """Model type of the component at base position `p`: point, tile (with its size), object or ''."""
    pts = [c for c in comps if c["kind"] == "point" and _dist(c["pos"], p) <= r]
    if pts:
        return "point"
    tiles = [c for c in comps if c["kind"] == "tile" and _inside(p, c["box"])]
    if tiles:
        return f"tile {tiles[0]['size']}"
    objs = [c for c in comps if c["kind"] == "object" and _inside(p, c["box"])]
    return "object" if objs else ""


def promotion_events(odir, k, base_shape):
    """Promotions and demotions of the model step of iteration `k` as (event, base position)."""
    log = _json(f"{odir}/reuse/{k}_promote.json", {}) or {}
    half = np.asarray(base_shape, dtype="float64") / 2
    ev = []
    for key, name in (("promoted", "promoted to a point"), ("halo_demoted", "demoted for its halo"),
                      ("demoted", "demoted to a tile (wide)")):
        for e in log.get(key, []):
            ev.append((name, np.asarray(e["coord"], dtype="float64") + half))
    return ev


# ---------------------------------------------------------------------------
# source tracks over all iterations


def source_tracks(decs, comps, events, r=R_MATCH):
    """One track per source over the iterations.

    Parameters
    ----------
    decs : dict
        {iteration: decision set}; the last iteration is the blind one.
    comps : dict
        {iteration: model components} (none for the blind iteration).
    events : dict
        {iteration: promotion events}.

    Returns
    -------
    list of dict
        ``pos`` [base px], ``status`` and ``type`` per iteration, ``flux`` per iteration (None if not
        known), ``events`` (text) and ``flip_flop``.
    """
    its = sorted(decs)
    centers = []
    for k in its:
        for q in decs[k]["points"]:
            # a track for every source accepted in some iteration (rejected candidates join existing tracks)
            if q["status"] in ACCEPTED and not any(_dist(q["pos"], c) <= r for c in centers):
                centers.append(q["pos"])
    tracks = []
    for c in centers:
        st, ty, fl, ev = {}, {}, {}, []
        for k in its:
            s, q = status_at(decs[k], c, r)
            st[k] = s
            ty[k] = model_type_at(comps.get(k, []), c) if k in comps else ""
            fl[k] = q.get("flux") if isinstance(q, dict) and s != "object" else None
            ev += [f"{name} in it {k}" for name, p in events.get(k, []) if _dist(p, c) <= r]
        acc = [st[k] in ACCEPTED + ("object",) for k in its if st[k] != "absent"]
        changes = sum(a != b for a, b in zip(acc[:-1], acc[1:], strict=True))
        tracks.append(dict(kind="point", pos=np.asarray(c).tolist(), status=st, type=ty, flux=fl, events=ev,
                           flip_flop=changes >= 2))

    # extended objects: linked by the overlap of their boxes
    boxes = []
    for k in its:
        for o in decs[k]["objects"]:
            if not any(_overlap(o["box"], b) >= OBJ_OVERLAP for b in boxes):
                boxes.append(o["box"])
    for b in boxes:
        st, ty = {}, {}
        for k in its:
            hit = [o for o in decs[k]["objects"] if _overlap(o["box"], b) >= OBJ_OVERLAP]
            st[k] = "object" if hit else "absent"
            ty[k] = (f"'{hit[0]['name']}'" + (f" +{len(hit) - 1}" if len(hit) > 1 else "")) if hit else ""
        acc = [st[k] == "object" for k in its]
        changes = sum(a != b for a, b in zip(acc[:-1], acc[1:], strict=True))
        tracks.append(dict(kind="object", pos=[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2], status=st, type=ty,
                           flux={k: None for k in its}, events=[], flip_flop=changes >= 2))
    return tracks


def _track_row(t, its, zoom):
    cells = []
    for k in its:
        s = {"compact": "acc", "group": "grp", "embedded": "emb", "object": "obj", "rejected": "rej",
             "absent": "-"}[t["status"][k]]
        if t["type"].get(k):
            s += f" ({t['type'][k]})"
        cells.append(s)
    fl = [t["flux"][k] for k in its if t["flux"].get(k)]
    flux = f"{fl[0]:.2g} -> {fl[-1]:.2g}" if len(fl) >= 2 else (f"{fl[0]:.2g}" if fl else "")
    notes = ", ".join(t["events"] + (["FLIP-FLOP"] if t["flip_flop"] else []))
    return f"| {_fmt_pos(t['pos'], zoom)} | " + " | ".join(cells) + f" | {flux} | {notes} |"


# ---------------------------------------------------------------------------
# hints from the previous posterior


def posterior_hints(odir, k, base_shape, zoom_cur=1, radius=2.0, halo_radius=6.0, halo_max=0.3, edge=0.1):
    """Hints for the agent from the posterior of iteration `k` (``files/{k}_rec_components.npz``), one line
    per component, with positions in pixel indices of the current reconstruction (zoom `zoom_cur`).

    Components that the copy guard refitted, tiles by their core share (point-like, or two peaks: possibly
    two sources), points with a background halo above `halo_max` (possibly resolved), and components within
    `edge` of the field size from the field edge.
    """
    notes, where = {}, {}

    def note(name, pos, txt):
        notes.setdefault(name, []).append(txt)
        where.setdefault(name, pos)

    def near_edge(p):
        return min(p[0], p[1], base_shape[0] - p[0], base_shape[1] - p[1]) < edge * min(base_shape)

    prefit = _json(f"{odir}/reuse/{k}_prefit.json", {}) or {}
    comps = {c["prefix"]: c for c in model_components(f"{odir}/files/{k}_mdl.yml", k, base_shape)}
    for name, d in prefit.items():
        if "latent mean" in str(d.get("reason", "")):
            c = comps.get(name)
            p = None
            if c is not None:
                b = c.get("box")
                p = c["pos"] if b is None else np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2])
            note(name, p, f"refitted by the copy guard in it {k} (latent mean far off its posterior mean): "
                          "check it for absorbed artefacts or background")
    path = f"{odir}/files/{k}_rec_components.npz"
    if os.path.isfile(path):
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            arrs = {key: f[key] for key in f.files if key != "meta"}
        zoom = meta.get("zoom", 1)  # zoom of the previous reconstruction (tile pixels)
        for prefix, cm in meta["components"].items():
            if cm["kind"] == "tile":
                for n, (tl, box) in enumerate(zip(arrs[prefix], cm["boxes"], strict=True)):
                    name, c = f"{prefix}[{n}]", np.array([(box[0] + box[1]) / 2, (box[2] + box[3]) / 2])
                    share, second = _core_share(tl, radius * zoom)
                    if share >= 0.9:
                        note(name, c, f"point-like (core share {share:.2f})")
                    if second:
                        note(name, c, f"two peaks (the second at {second:.2f} of the first): possibly two sources")
                    if near_edge(c):
                        note(name, c, "near the field edge")
            elif cm["kind"] == "point" and "bg" in arrs:
                for n, (p, fl) in enumerate(zip(cm["coords"], arrs[prefix], strict=True)):
                    name, p = f"{prefix}[{n}]", np.asarray(p)
                    ratio = _halo_ratio(arrs["bg"], meta.get("bg_zoom", zoom), p, float(fl), halo_radius)
                    if ratio is not None and ratio > halo_max:
                        note(name, p, f"background halo {ratio:.2f} of its flux: possibly resolved")
                    if near_edge(p):
                        note(name, p, "near the field edge")
    return [f"- {name}" + ("" if where[name] is None else f" at {_fmt_pos(where[name], zoom_cur)}") + ": "
            + "; ".join(txt) for name, txt in notes.items()]


def _core_share(tile, radius):
    """Share of a tile's flux within `radius` px of its peak, and the relative height of a second peak."""
    from scipy.ndimage import maximum_filter

    t = np.clip(np.asarray(tile, dtype="float64"), 0, None)
    tot = t.sum()
    if tot <= 0:
        return 0.0, None
    pk = np.unravel_index(np.argmax(t), t.shape)
    ii, jj = np.indices(t.shape)
    rr = np.hypot(ii - pk[0], jj - pk[1])
    share = float(t[rr <= radius].sum() / tot)
    loc = (t == maximum_filter(t, size=3)) & (rr > 3 * max(radius, 1.0)) & (t > 0.3 * t.max())
    second = float(t[loc].max() / t.max()) if loc.any() else None
    return share, second


def _halo_ratio(bg, bg_zoom, p, flux, radius):
    """Background above its local level within `radius` base px of `p`, relative to the point flux."""
    if flux <= 0:
        return None
    c = np.asarray(p) * bg_zoom
    ii, jj = np.indices(bg.shape)
    rr = np.hypot(ii + 0.5 - c[0], jj + 0.5 - c[1]) / bg_zoom
    ring = bg[(rr > radius) & (rr <= radius + 4)]
    if ring.size == 0:
        return None
    excess = np.clip(bg[rr <= radius] - np.median(ring), 0, None).sum()
    return float(excess / flux)


# ---------------------------------------------------------------------------
# images


def _crop(box, zoom, shape):
    i0, i1, j0, j1 = (int(np.floor(box[0] * zoom)), int(np.ceil(box[1] * zoom)),
                      int(np.floor(box[2] * zoom)), int(np.ceil(box[3] * zoom)))
    return max(i0, 0), min(i1, shape[0]), max(j0, 0), min(j1, shape[1])


def _region(d, pad=12.0, size=40.0):
    if d.get("box"):
        b = np.asarray(d["box"])
        return np.array([b[0] - pad, b[1] + pad, b[2] - pad, b[3] + pad])
    p = np.asarray(d["pos"])
    return np.array([p[0] - size / 2, p[0] + size / 2, p[1] - size / 2, p[1] + size / 2])


def _draw(ax, dec, region, zoom, color, ls):
    """Decisions in `region` on axes in pixel indices of a grid zoomed by `zoom` (x: i, y: j)."""
    from matplotlib.patches import Circle, Rectangle

    def xy(p):  # base position -> pixel index coordinates (pixel q has its centre at q)
        return p[0] * zoom - 0.5, p[1] * zoom - 0.5

    for o in dec["objects"]:
        b = o["box"]
        if _overlap(b, region) > 0 or _inside([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2], region):
            x0, y0 = xy([b[0], b[2]])
            ax.add_patch(Rectangle((x0, y0), (b[1] - b[0]) * zoom, (b[3] - b[2]) * zoom, fill=False, ec=color, ls=ls, lw=1.2))
    rad = max(3.0, 2.5 * zoom)
    for q in dec["points"]:
        if q["status"] in ACCEPTED and _inside(q["pos"], region):
            ax.add_patch(Circle(xy(q["pos"]), rad, fill=False, ec=color, ls=ls, lw=1.2))
        elif q["status"] == "rejected" and _inside(q["pos"], region):
            x, y = xy(q["pos"])
            ax.plot([x], [y], marker="x", color=color, ms=5, mew=1)
    for g in dec["groups"]:
        pts = [xy(p) for p in g["members"] if _inside(p, region)]
        if len(pts) >= 2:
            ax.plot(*np.array(pts).T, color=color, ls=ls, lw=1)


def _log_img(val, n_orders=5):
    v = np.asarray(val, dtype="float64")
    top = np.nanmax(v) if np.isfinite(v).any() else 1.0
    top = top if top > 0 else 1.0
    return np.log10(np.clip(v, top * 10.0 ** -n_orders, None))


def diff_image(path, d, cur_val, cur, prev, prev_val, prev_zoom, prev_comps=None, n_orders=5):
    """Image of one disagreement: the current reconstruction with the blind (cyan) and previous
    (magenta, dashed) decisions, and the previous fitted components (or reconstruction) in the same region."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    region = _region(d)
    zc = cur["zoom"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, val, zoom, title in (
        (axes[0], cur_val, zc, "current reconstruction: blind (cyan), previous (magenta)"),
        (axes[1], prev_val, prev_zoom, "previous fitted components" if prev_comps is not None
         else "reconstruction of the previous decision"),
    ):
        if val is None:
            ax.set_axis_off()
            continue
        crop = _crop(region, zoom, val.shape)
        sub = val[crop[0] : crop[1], crop[2] : crop[3]]
        ax.imshow(_log_img(sub, n_orders).T, origin="lower", cmap="inferno",
                  extent=(crop[0] - 0.5, crop[1] - 0.5, crop[2] - 0.5, crop[3] - 0.5))
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("i", fontsize=8)
        ax.set_ylabel("j", fontsize=8)
        ax.tick_params(labelsize=7)
        _draw(ax, prev, region, zoom, "magenta", "--")
        if ax is axes[0]:
            _draw(ax, cur, region, zoom, "cyan", "-")
        ax.set_xlim(crop[0] - 0.5, crop[1] - 0.5)
        ax.set_ylim(crop[2] - 0.5, crop[3] - 0.5)
    fig.suptitle(f"{d['id']} ({d['kind']}): {d['text']}", fontsize=8, wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# the comparison step


def compare_with_history(odir, it, rec, blind, cands, base_shape, contrast_at=None, n_orders=5, r=R_MATCH):
    """Compare the blind submission of iteration `it` with all previous iterations.

    Writes ``agent/{it}_task/diff.md`` and the images ``agent/{it}_task/diff/D*.png`` if there are
    disagreements, and returns the disagreements (an empty list means no phase 2).

    Parameters
    ----------
    odir : str
        Output directory of the run.
    it : int
        Current iteration.
    rec : ImageData
        Reconstruction the blind decision was made on (``files/{it-1}_rec.pkl``).
    blind : dict
        Blind submission.
    cands : list
        Current candidates.
    base_shape : tuple
        Shape of the base grid.
    """
    it = int(it)
    val = np.squeeze(np.asarray(rec.val, dtype="float64"))
    zoom = int(round(val.shape[0] / base_shape[0]))
    image_max = float(np.nanmax(val))
    cur = decisions(blind, cands, zoom, image_max)

    decs, comps, events = {}, {}, {}
    for k in range(1, it):
        sub = _json(f"{odir}/agent/{k}_submission.json")
        if sub is None:
            continue
        meta, cands_k = iteration_meta(odir, k, base_shape)
        decs[k] = decisions(sub, cands_k, meta.get("zoom", 1), meta.get("image_max"))
        comps[k] = model_components(f"{odir}/files/{k}_mdl.yml", k, base_shape)
        events[k] = promotion_events(odir, k, base_shape)
    task_dir = f"{odir}/agent/{it}_task"
    if not decs:
        return []
    last = max(decs)
    diffs = compare(cur, decs[last], r, contrast_at)
    if not diffs:
        return []

    decs[it] = cur
    tracks = source_tracks(decs, comps, events, r)
    its = sorted(decs)

    # images: the previous fitted components if saved, otherwise the previous reconstruction
    prev_val, prev_zoom, prev_comps = None, decs[last]["zoom"], None
    cpath = f"{odir}/files/{it - 1}_rec_components.npz"
    if os.path.isfile(cpath):
        with np.load(cpath) as f:
            meta = json.loads(str(f["meta"]))
            prev_val, prev_zoom, prev_comps = np.asarray(f["sum"], dtype="float64"), meta.get("zoom", 1), meta
    elif os.path.isfile(f"{odir}/files/{last - 1}_rec.pkl"):
        from .img_data import ImageData

        # the reconstruction the previous decision was made on
        prev_val = np.squeeze(np.asarray(ImageData.load(f"{odir}/files/{last - 1}_rec.pkl", dtype="float32").val, dtype="float64"))
        prev_zoom = int(round(prev_val.shape[0] / base_shape[0]))
    ddir = f"{task_dir}/diff"
    shutil.rmtree(ddir, ignore_errors=True)
    os.makedirs(ddir, exist_ok=True)
    for d in diffs:
        diff_image(f"{ddir}/{d['id']}.png", d, val, cur, decs[last], prev_val, prev_zoom, prev_comps, n_orders)

    hints = posterior_hints(odir, it - 1, base_shape, zoom)
    with open(f"{task_dir}/diff.md", "w") as f:
        f.write(diff_markdown(it, last, diffs, tracks, its, hints, zoom, task_dir))
    with open(f"{task_dir}/diff.json", "w") as f:
        json.dump(dict(it=it, previous=last, disagreements=diffs), f, indent=1)
    return diffs


def diff_markdown(it, last, diffs, tracks, its, hints, zoom, task_dir):
    """Text of ``diff.md``: the disagreements, the history table and the posterior hints."""
    lines = [
        f"# Phase 2: comparison with the previous iterations (iteration {it})",
        "",
        f"Your blind detection (`{it}_submission_blind.json`) was compared with the final decisions of the",
        f"previous iterations. Below are the {len(diffs)} places where it differs from iteration {last}, the",
        "history of every source that changed, and hints from the previous posterior. Coordinates are",
        "pixel indices of the current reconstruction.",
        "",
        "Decide every disagreement from the images: keep the blind decision, take the previous one, or",
        "something new. Neither side wins by default; if the evidence is unclear, keep the blind decision,",
        "because it is based on the newer reconstruction. Also check whether a previous component absorbed",
        "artefacts or background, a tile holds two sources, a box is too tight, or a lobe group is the",
        "continuation of a jet. Type changes made by the model step (point promotion, halo demotion, tile",
        "size, points at zoom) are history, not disagreements; you may override them with `keep_type`.",
        "",
        "Write the final submission with the same schema as the blind one plus:",
        '- `changes`: one entry per disagreement, `{"id": "D1", "decision": "blind" | "previous" | "new", '
        '"reason": "..."}`;',
        '- `keep_type` (optional): `{"i": I, "j": J, "type": "tile" | "point", "reason": "..."}` to keep a',
        "  source as a tile (e.g. a double) or as a point against the promotion rules of the model step.",
        "",
        "## Disagreements",
        "",
    ]
    for d in diffs:
        lines.append(f"- **{d['id']}** ({d['kind']}): {d['text']}. Image: `{task_dir}/diff/{d['id']}.png`")
    lines += ["", "## History of the sources that changed", ""]
    def changes(t):
        """Changes of a track after its first appearance (new sources that stay are no change)."""
        seq = [k for k in its if t["status"][k] != "absent"]
        later = its[its.index(seq[0]):] if seq else []
        types = {t["type"][k] for k in later[:-1] if t["type"][k]}
        return (len({t["status"][k] for k in later}) > 1 or t["events"] or t["flip_flop"]
                or (t["kind"] == "point" and len(types) > 1))

    changed = [t for t in tracks if changes(t)]
    if changed:
        lines.append("| position | " + " | ".join(f"it {k}" + (" (blind)" if k == it else "") for k in its) + " | flux | notes |")
        lines.append("|---" * (len(its) + 3) + "|")
        lines += [_track_row(t, its, zoom) for t in changed]
        lines.append("")
        lines.append("acc: accepted compact source, grp: lobe group, emb: embedded in an object, obj: inside an object box,")
        lines.append("rej: rejected candidate,")
        lines.append("-: not a candidate (or not added); in brackets the model component made of it. FLIP-FLOP: the")
        lines.append("decision changed back and forth between accepted and rejected.")
    else:
        lines.append("none")
    stable = [t for t in tracks if t not in changed]
    if stable:
        kinds = {}
        for t in stable:
            key = (t["status"][its[-1]], t["type"].get(its[-2], "") if len(its) > 1 and t["kind"] == "point" else "")
            kinds[key] = kinds.get(key, 0) + 1
        lines += ["", "Unchanged in every iteration: " + ", ".join(
            f"{n} x {s}" + (f" ({ty})" if ty else "") for (s, ty), n in sorted(kinds.items(), key=lambda x: -x[1]))]
    lines += ["", "## Hints from the previous posterior", ""]
    lines += hints or ["none"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# final submission and log


def check_changes(final, diffs):
    """Warnings for disagreements without an entry in ``changes`` and malformed ``keep_type`` entries."""
    warn = []
    ids = {c.get("id") for c in final.get("changes", []) if isinstance(c, dict)}
    missing = [d["id"] for d in diffs if d["id"] not in ids]
    if missing:
        warn.append(f"no decision in 'changes' for {', '.join(missing)}")
    for k, c in enumerate(final.get("keep_type", [])):
        if not (isinstance(c, dict) and isinstance(c.get("i"), int) and isinstance(c.get("j"), int)
                and c.get("type") in ("tile", "point")):
            warn.append(f"keep_type[{k}] needs integer i, j and type 'tile' or 'point'")
    return warn


def log_history(odir, it, diffs, final):
    """One line per iteration in ``agent/history.json``: disagreements and how they were decided."""
    path = f"{odir}/agent/history.json"
    hist = _json(path, []) or []
    hist = [h for h in hist if h.get("it") != int(it)]
    dec = [c.get("decision") for c in final.get("changes", []) if isinstance(c, dict)]
    hist.append(dict(
        it=int(it),
        disagreements=len(diffs),
        kinds={k: sum(d["kind"] == k for d in diffs) for k in sorted({d["kind"] for d in diffs})},
        kept_blind=dec.count("blind"),
        took_previous=dec.count("previous"),
        new=dec.count("new"),
        keep_type=len(final.get("keep_type", [])),
    ))
    with open(path, "w") as f:
        json.dump(sorted(hist, key=lambda h: h["it"]), f, indent=1)
    return hist[-1]


# ---------------------------------------------------------------------------
# component maps after a reconstruction


def _central(a, lead=0):
    """Central frequency of an array whose axis `lead` may be a frequency axis."""
    a = np.asarray(a, dtype="float64")
    return np.take(a, a.shape[lead] // 2, axis=lead) if a.ndim > 2 + lead else a


def save_components(sky, samples, path):
    """Posterior means of all components of a sky model, each on its own grid (``{it}_rec_components.npz``).

    Keys: ``bg`` (background on its grid), ``sum`` (sky minus background on the sky grid), and one array per
    component prefix: objects on their grid, tiles unmapped ``(n_tiles, ny, nx)``, points their fluxes
    ``(n_points,)``. ``meta`` (JSON) holds the zoom of the sky and the background, the base shape and for
    every component its kind and its box(es) or coordinates in continuous base pixels.
    """
    from .model import PointModel, TileModel

    lo = np.asarray(sky.grid.lims, dtype="float64")[:, 0]
    zoom = int(np.max(np.atleast_1d(sky.grid.factor)))
    bg = sky.models[0]
    sky_mean = _central(samples.mean(sky))
    bg_map = _central(samples.mean(lambda x: bg(x, map=True)))
    arrs = dict(bg=_central(samples.mean(bg)).astype("float32"), sum=np.clip(sky_mean - bg_map, 0, None).astype("float32"))
    meta = dict(zoom=zoom, bg_zoom=int(np.max(np.atleast_1d(bg.grid.factor))),
                base_shape=[int(round(s / zoom)) for s in np.asarray(sky.grid.shape)[-2:]], components={})
    for m in sky.models[1:]:
        if isinstance(m, TileModel):
            tiles = np.asarray(samples.mean(lambda x, m=m: m(x, map=False)), dtype="float64")
            if m.tiles.grid.n_copies == 1:
                tiles = tiles[None]
            tiles = _central(tiles, lead=1)
            lims = np.asarray(m.tiles.grid.lims, dtype="float64").reshape(-1, 2, 2)
            boxes = [[*(lm[0] - lo[0]), *(lm[1] - lo[1])] for lm in lims]
            arrs[m.prefix] = tiles.astype("float32")
            meta["components"][m.prefix] = dict(kind="tile", boxes=boxes)
        elif isinstance(m, PointModel):
            vals = np.asarray(samples.mean(lambda x, m=m: m(x, map=False)), dtype="float64")
            coords = np.asarray(m.points.grid.coordinates, dtype="float64").reshape(-1, 2)
            vals = vals.reshape(-1, len(coords)) if vals.size != len(coords) else vals.reshape(1, -1)
            arrs[m.prefix] = vals[vals.shape[0] // 2].astype("float32")
            meta["components"][m.prefix] = dict(kind="point", coords=(coords - lo).tolist())
        else:
            lm = np.asarray(m.grid.lims, dtype="float64").reshape(2, 2)
            arrs[m.prefix] = _central(samples.mean(m)).astype("float32")
            meta["components"][m.prefix] = dict(kind="object", box=[*(lm[0] - lo[0]), *(lm[1] - lo[1])])
    np.savez_compressed(path, meta=json.dumps(meta), **arrs)
    return meta
