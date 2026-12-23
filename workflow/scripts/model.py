"""Script for building the sky model from detected sources between reconstruction iterations."""

import copy
import json
import os
import pickle
import sys

import numpy as np

from aim_resolve import (
    ImageData,
    SetupKLConfig,
    SignalGrid,
    component_boxes,
    dynamic_limits,
    map_signal,
    masks_from_maps,
    model_background,
    model_objects,
    model_points,
    model_tiles,
    plot_panels,
    plot_style,
    remove_freq_axis,
    split_style,
    yaml_load,
)
from aim_resolve.mask import add_freq_axis, add_margin, tile_class, tile_sizes
from aim_resolve.reuse import component_masks, match_components, upsample_mask


def zoom_of_it(zoom, it):
    """Zoom factor of iteration `it` from a single factor or a list with one factor per iteration.

    The grids can only be refined by whole factors: every factor of the list has to be a multiple
    of the one before (e.g. [1, 2, 4] or [1, 1, 3], not [1, 2, 3], where 2 -> 3 is a step of 1.5).
    """
    if isinstance(zoom, list | tuple):
        zoom = [int(z) for z in zoom]
        for z0, z1 in zip(zoom[:-1], zoom[1:], strict=True):
            if z1 < z0 or z1 % z0:
                raise ValueError(f"zoom steps have to be whole factors, got {z0} -> {z1} in base_model.zoom {zoom}")
        return zoom[min(it, len(zoom) - 1)]
    return int(zoom)


def reuse_components(mask_dct, prev_secs, mdl_dct, odir, it, zoom, zoom_it, freq):
    """Match the new components with those of the previous iteration (base_model.reuse).

    A matched object or tile gets the mask of the old one (so box and mask stay the same) and is
    later written with the old box and offset. The kept components go to the section reuse.{it} of
    the model file (see write_reuse), all decisions with their values to {odir}/reuse/{it}_reuse.json.

    Tiles in several sizes (``base_model.tiles.tile_size`` a list): a kept tile goes to the class
    with the size of its old tile (with the old mask), so a source does not change class while it
    stays the same source; if that size is no longer configured, the tile is not kept.

    Returns
    -------
    dict
        ``objects``: {new prefix: old prefix}, ``tiles``: {new tile name: old tile name}
        (names ``'t1.5[3]'``), ``n``: number of kept components.
    """
    out = dict(objects={}, tiles={}, n=0)
    opts = dict(mdl_dct.get("reuse") or {})
    msk_file = f"{odir}/files/{it - 1}_msk.npz"
    if not opts.get("enabled", False) or it < 2 or not os.path.isfile(msk_file):
        return out

    def plain(v):
        return remove_freq_axis(np.asarray(v), freq)

    old = {k: upsample_mask(plain(v), zoom) for k, v in np.load(msk_file).items() if k.endswith(f".{it - 1}")}
    new = {k: plain(v) for k, v in mask_dct.items()}
    # the core of a new mask has to keep this margin inside the old box (base pixels, scaled with the zoom)
    margin = float(opts.get("fit_margin", 0.5)) * mdl_dct["masks"].get("margin_min", 2) * zoom_it
    match = match_components(
        component_masks(new, it), component_masks(old, it - 1), margin,
        iou_min=float(opts.get("iou_min", 0.7)), area_min=float(opts.get("area_min", 0.7)),
    )
    sizes = tile_sizes((mdl_dct.get("tiles") or {}).get("tile_size"))
    moved = {}  # new tile name -> (class, old mask, old tile name)
    for name, res in match.items():
        if res["old"] is None:
            continue
        po = res["old"].split("[")[0]
        if name.startswith("o") and f"sky_{res['old']}" in prev_secs:
            out["objects"][name] = res["old"]
            mask_dct[name] = old[res["old"]] if len(freq) == 1 else add_freq_axis(old[res["old"]], freq)
        elif name.startswith("t") and f"sky_{po}" in prev_secs:
            size = int(np.atleast_1d(prev_secs[f"sky_{po}"]["tile_grid"]["space"])[0])
            if size not in sizes:
                res["old"], res["reason"] = None, f"tile size {size} no longer configured"
                continue
            moved[name] = (sizes.index(size), old[po][int(res["old"].split("[")[1][:-1])], res["old"])
        else:
            res["old"], res["reason"] = None, "kind not handled (points)"
    if moved:
        # rebuild the tile classes: kept tiles in the class of their old size with the old mask, the
        # others where the new masks put them
        classes = [[] for _ in sizes]
        for k in sorted(k for k in mask_dct if k.startswith("t")):
            for i, m in enumerate(plain(mask_dct[k])):
                c, mask, old_name = moved.get(f"{k}[{i}]", (int(k.split(".")[0][1:]), m, None))
                classes[c].append((mask, old_name))
        for k in [k for k in mask_dct if k.startswith("t")]:
            del mask_dct[k]
        for c, tiles in enumerate(classes):
            if not tiles:
                continue
            arr = np.asarray([m for m, _ in tiles])
            mask_dct[f"t{c}.{it}"] = arr if len(freq) == 1 else add_freq_axis(arr, freq)
            for i, (_, old_name) in enumerate(tiles):
                if old_name is not None:
                    out["tiles"][f"t{c}.{it}[{i}]"] = old_name
        n_switch = sum(int(n.split(".")[0][1:]) != c for n, (c, *_) in moved.items())
        if n_switch:
            print(f"reuse: {n_switch} kept tiles moved to the class of their old tile size")
    out["n"] = len(out["objects"]) + len(out["tiles"])
    if out["n"]:
        # the masks changed: update the background mask
        mask_dct["sum"] = np.sum(
            [np.sum(v, axis=0) if v.ndim == 3 else v for k, v in mask_dct.items() if k not in ("sum", f"bg.{it}")], axis=0
        )
        mask_dct[f"bg.{it}"] = np.floor(1 - mask_dct["sum"]).clip(0, 1)
    print(f"reuse: {out['n']} of {len(match)} components kept from iteration {it - 1}")
    for name, res in match.items():
        print(f"  {name}: " + (f"= {res['old']}" if res["old"] else "new") + f" ({ {k: v for k, v in res.items() if k != 'old'} })")
    os.makedirs(f"{odir}/reuse", exist_ok=True)
    with open(f"{odir}/reuse/{it}_reuse.json", "w") as f:
        json.dump(dict(objects=out["objects"], tiles=dict(out["tiles"]), decisions=match), f, indent=1)
    return out


def core_shares(tm, samples, radius):
    """Flux share within `radius` pixels of the peak per tile of a tile model (own space, flux above the
    tile's edge level): ``(share of the posterior mean, smallest share over the samples, peak pixels)``."""
    def own(a):
        a = np.asarray(a, dtype="float64")
        a = a[None] if tm.tiles.grid.n_copies == 1 else a
        return a[:, a.shape[1] // 2] if a.ndim == 4 else a  # central frequency

    def shares(a):
        n = a.shape[-1]
        yy, xx = np.mgrid[:n, :n]
        edge = np.maximum(abs(yy - (n - 1) / 2), abs(xx - (n - 1) / 2)) >= n / 2 - 3
        out, peaks = [], []
        for t in a:
            f = np.clip(t - np.median(t[edge]), 0, None)
            i, j = np.unravel_index(np.argmax(f), f.shape)
            out.append(f[np.hypot(yy - i, xx - j) <= radius].sum() / max(f.sum(), 1e-300))
            peaks.append((i, j))
        return np.array(out), peaks

    mean, peaks = shares(own(samples.mean(lambda x: tm(x, map=False))))
    worst = mean.copy()
    for x in samples:
        worst = np.minimum(worst, shares(own(tm(x, map=False)))[0])
    return mean, worst, peaks


def _rebuild_tiles(mask_dct, it, freq, drop, kept):
    """Tile classes without the tiles in `drop` (names); the kept-tile names {new: old} re-indexed."""
    new_kept = {}
    for k in sorted(k for k in mask_dct if k.startswith("t")):
        arr = remove_freq_axis(np.asarray(mask_dct[k]), freq)
        keep = [i for i in range(arr.shape[0]) if f"{k}[{i}]" not in drop]
        for new_i, i in enumerate(keep):
            if f"{k}[{i}]" in kept:
                new_kept[f"{k}[{new_i}]"] = kept[f"{k}[{i}]"]
        if keep:
            a = arr[keep]
            mask_dct[k] = a if len(freq) == 1 else add_freq_axis(a, freq)
        else:
            del mask_dct[k]
    return new_kept


def load_old_posterior(base_yml, mdl_yml, odir, it):
    """Sky model and samples of the previous reconstruction (iteration it - 1)."""
    from aim_resolve import OptimizeKLConfig, get_builders

    sky = OptimizeKLConfig.from_file([base_yml, mdl_yml], get_builders).instantiate_sec(f"sky.{it - 1}")
    return sky, pickle.load(open(f"{odir}/opt/{it - 1}_rec/last.pkl", "rb"))[0]


def halo_ratios(sky_old, samples, coords, radius):
    """Background flux around point sources in a posterior, relative to the point flux: for every
    coordinate (a point source of `sky_old`), the background above its local level (median of a ring
    outside `radius`) within `radius` base pixels, divided by the point flux within 2 base pixels.
    None where there is no point component at the coordinate."""
    from aim_resolve.model.points import PointModel

    pms = [m for m in sky_old.models if isinstance(m, PointModel)]
    if not pms:
        return [None] * len(coords)
    g = sky_old.grid
    fac = int(getattr(g, "factor", 1) or 1)

    def central(a):
        a = np.squeeze(np.asarray(a, dtype="float64"))
        return a[a.shape[0] // 2] if a.ndim == 3 else a

    bg = sky_old.background
    bg.mask = None
    bg_img = central(samples.mean(bg))
    if bg.grid != g:
        bg_img = np.asarray(map_signal(bg.grid, g)(bg_img))
    pt_img = sum(central(samples.mean(lambda x, m=m: m(x, map=True))) for m in pms)
    r_h, r_p = radius * fac, 2 * fac
    h = int(np.ceil(r_h + 10 * fac))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    rr = np.hypot(yy, xx)
    out = []
    for c in coords:
        i, j = (int(v) for v in np.round((np.asarray(c, dtype="float64") - np.asarray(g.cen)) * np.asarray(g.fac) + 0.5 * (np.asarray(g.shp) - 1)))
        if not (h <= i < bg_img.shape[0] - h and h <= j < bg_img.shape[1] - h):
            out.append(None)
            continue
        b = bg_img[i - h:i + h + 1, j - h:j + h + 1]
        p = pt_img[i - h:i + h + 1, j - h:j + h + 1]
        pflux = p[rr <= r_p].sum()
        if pflux <= 0:
            out.append(None)
            continue
        level = np.median(b[(rr >= r_h + 4 * fac) & (rr <= r_h + 9 * fac)])
        out.append(float(np.clip(b - level, 0, None)[rr <= r_h].sum() / pflux))
    return out


def add_tile_mask(mask_dct, px, it, freq, zoom_it, margin, sizes, tile_pad, shape):
    """A compact detection footprint (disk of 3 base pixels plus the margin) at pixel `px` as a new tile,
    in the smallest tile class it fits (as masks_from_maps)."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    m = (np.hypot(yy - px[0], xx - px[1]) <= 3 * zoom_it).astype("float64")
    m = add_margin(m, margin, round=False)
    ii, jj = np.nonzero(m)
    width = max(np.ptp(ii), np.ptp(jj)) + 1
    c = next((k for k, s in enumerate(sizes) if width <= (s - tile_pad) * zoom_it), len(sizes) - 1)
    key = f"t{c}.{it}"
    arr = remove_freq_axis(np.asarray(mask_dct[key]), freq) if key in mask_dct else np.zeros((0,) + tuple(shape))
    arr = np.concatenate([arr, m[None]], axis=0)
    mask_dct[key] = arr if len(freq) == 1 else add_freq_axis(arr, freq)


def embedded_levels(mask_dct, ps_map, rec_sub, it, freq, zoom_it, r_in=3.0, r_out=6.0):
    """Local level under every point source (order of np.argwhere(ps_map == 1)): for a point inside the
    detection (core) of an object or tile mask, an embedded source, the median of rec_sub in the ring
    r_in < r <= r_out base pixels around it; 0 for free points."""
    from aim_resolve.reuse import CORE

    cores = [remove_freq_axis(np.asarray(v), freq) for k, v in mask_dct.items()
             if k.endswith(f".{it}") and k[0] in "ot"]
    img = np.asarray(rec_sub, dtype="float64")
    levels = []
    for i, j in np.argwhere(np.asarray(ps_map) == 1):
        if not any(np.any(m[..., i, j] >= CORE) for m in cores):
            levels.append(0.0)
            continue
        n = int(np.ceil(r_out * zoom_it))
        i0, i1, j0, j1 = max(i - n, 0), min(i + n + 1, img.shape[0]), max(j - n, 0), min(j + n + 1, img.shape[1])
        ii, jj = np.mgrid[i0:i1, j0:j1]
        rr = np.hypot(ii - i, jj - j) / zoom_it
        ring = img[i0:i1, j0:j1][(rr > r_in) & (rr <= r_out)]
        levels.append(float(np.median(ring)) if ring.size else 0.0)
    return levels


def residual_only(cfg, mask_dct, ps_map, res_pos, zoom, it, odir, freq):
    """Components of sources found only in the residual (``res_pos`` of the detection): their offsets from the
    flux of the residual peak (the sky does not contain them), and the section ``residual_only.{it}``
    ({component prefix: [copy indices]}) for the pre-fit, which leaves them at the prior median."""
    from aim_resolve.residual import flux_estimate
    from aim_resolve.reuse import CORE

    res_pos = np.asarray(res_pos, dtype="int64").reshape(-1, 2)
    if not len(res_pos):
        return {}
    res_file = f"{odir}/files/{int(it) - 1}_res.npz"
    pts = np.argwhere(np.asarray(ps_map) == 1)
    tiles = {k: remove_freq_axis(np.asarray(v), freq) for k, v in mask_dct.items() if k.startswith("t") and k.endswith(f".{it}")}
    out, log = {}, []
    for p in res_pos:
        q = np.asarray(p) * zoom + zoom // 2  # the detection grid -> the grid of this iteration
        flux = flux_estimate(res_file, int(p[0]), int(p[1])) if os.path.isfile(res_file) else None
        hit = None
        if len(pts):
            d = np.hypot(*(pts - q).T)
            if d.min() <= zoom:
                hit, val = (f"p0.{it}", int(np.argmin(d))), flux
        if hit is None:
            for prefix, arr in tiles.items():
                arr = arr.reshape((-1,) + arr.shape[-2:])
                for n, m in enumerate(arr):
                    if m[tuple(q)] >= CORE:
                        hit, val = (prefix, n), (flux / max(int((m > 0).sum()), 1) if flux else None)
                        break
                if hit:
                    break
        log.append(dict(pos=[int(x) for x in p], component=None if hit is None else f"{hit[0]}[{hit[1]}]", flux=flux))
        if hit is None:
            continue
        out.setdefault(hit[0], []).append(hit[1])
        sec = f"sky_{hit[0]}"
        if val and sec in cfg.sections:
            ofs = [float(x) for x in np.atleast_1d(cfg.sections[sec]["offset"])]
            ofs[hit[1]] = round(float(np.log(val)), 1)
            cfg.sections[sec]["offset"] = ofs
    if out:
        cfg.add_sec(f"residual_only.{it}", **{k: sorted(set(v)) for k, v in out.items()})
    os.makedirs(f"{odir}/reuse", exist_ok=True)
    with open(f"{odir}/reuse/{it}_residual.json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"{sum(len(v) for v in out.values())} component(s) from sources found only in the residual: {out}")
    return out


def keep_types(odir, it, rec_grid):
    """``keep_type`` entries of the final submission of iteration `it` (detection over several iterations):
    {'tile': [coord, ...], 'point': [coord, ...]} in grid coordinates (pixel indices of the detection grid
    `rec_grid` converted as in model_points)."""
    path = f"{odir}/agent/{it}_submission.json"
    out = {"tile": [], "point": []}
    if not os.path.isfile(path):
        return out
    with open(path) as f:
        entries = json.load(f).get("keep_type", [])
    for e in entries:
        if not isinstance(e, dict) or e.get("type") not in out:
            continue
        px = np.array([e["i"], e["j"]], dtype="float64")
        coord = (px - 0.5 * (np.asarray(rec_grid.shp) - 1)) / np.asarray(rec_grid.fac) + np.asarray(rec_grid.cen)
        out[e["type"]].append(coord.tolist())
    return out


def promote_tiles(mask_dct, ps_map, reuse, mdl_dct, base_yml, mdl_yml, odir, it, grid, zoom_it, freq, keep=None,
                  embedded_on=False):
    """Point promotion (base_model.promote): compact kept tiles become point sources.

    A kept tile becomes a point source at its peak if at least ``share`` of its flux lies within
    ``radius`` base pixels of the peak, in the posterior mean of the previous reconstruction and in
    every sample. Hysteresis: a new tile whose mask contains a point promoted before becomes that
    point again, unless its mask is wider than ``keep_width`` base pixels (default: the smallest tile
    size minus tile_pad), i.e. the detection says the source is extended (demotion to a tile).
    Halo demotion: a promoted point whose surroundings in the previous posterior hold more than
    ``halo_max`` of its flux in the background (within ``halo_radius`` base pixels, above the local
    level) is a resolved source: it becomes a tile again and is never promoted again (``no_promote``).
    The promoted points of every iteration go to {odir}/reuse/{it}_promote.json.
    ``keep`` ({'tile': coords, 'point': coords}, from ``keep_type`` of the submission) overrides the rules:
    a source kept as a tile is not promoted (and a point there becomes a tile again), a source kept as a
    point is not demoted.

    Returns the point-source map with the new points (masks, tile classes and ``reuse['tiles']``
    are updated in place).
    """
    opts = dict(mdl_dct.get("promote") or {})
    if not opts.get("enabled", False) or not mdl_dct.get("points"):
        return ps_map
    radius, share = float(opts.get("radius", 2.0)), float(opts.get("share", 0.9))
    halo_max, halo_radius = float(opts.get("halo_max", 0.3)), float(opts.get("halo_radius", 6.0))
    tiles_cfg = mdl_dct.get("tiles") or {}
    sizes = tile_sizes(tiles_cfg.get("tile_size"))
    keep_width = float(opts.get("keep_width", (sizes[0] - tiles_cfg.get("tile_pad", 0)) if sizes else 0)) * zoom_it
    margin = mdl_dct["masks"].get("margin_min", 2) * zoom_it

    def to_pixel(coord):
        c = (np.asarray(coord, dtype="float64") - np.asarray(grid.cen)) * np.asarray(grid.fac) + 0.5 * (np.asarray(grid.shp) - 1)
        return tuple(int(v) for v in np.round(c))

    plain = {k: remove_freq_axis(np.asarray(v), freq) for k, v in mask_dct.items() if k.startswith("t")}
    keep = keep or {"tile": [], "point": []}
    drop, new_points, log = set(), [], dict(promoted=[], kept=[], demoted=[], halo_demoted=[], keep_type=[])
    prev = f"{odir}/reuse/{it - 1}_promote.json"
    prev_log = json.load(open(prev)) if os.path.isfile(prev) else {}
    prev_points = prev_log.get("points", [])
    no_promote = [list(c) for c in prev_log.get("no_promote", [])]
    old = {}

    def old_posterior():
        if not old:
            old["sky"], old["samples"] = load_old_posterior(base_yml, mdl_yml, odir, it)
        return old["sky"], old["samples"]

    def near(coord, coords, tol):
        return any(np.hypot(*(np.asarray(coord, dtype="float64") - np.asarray(c, dtype="float64")) * np.asarray(grid.fac)) <= tol
                   for c in coords)

    # 0. halo demotion: promoted points with too much of their source in the background become tiles again
    ps_map = np.array(ps_map, dtype="float64")
    removed = False
    if prev_points:
        sky_old, samples = old_posterior()
        ratios = halo_ratios(sky_old, samples, prev_points, halo_radius)
        keep_pts = []
        obj_cores = [remove_freq_axis(np.asarray(v), freq) for k, v in mask_dct.items() if k.startswith("o")]

        def embedded(px):
            return embedded_on and any(
                all(0 <= p < n for p, n in zip(px, m.shape[-2:], strict=True)) and m[px] >= 1 - 1e-6 for m in obj_cores
            )

        for coord, r in zip(prev_points, ratios, strict=True):
            if r is None or r <= halo_max or embedded(to_pixel(coord)):
                # an embedded point sits on the emission of its object: its halo says nothing
                keep_pts.append(coord)
                continue
            if near(coord, keep["point"], 3 * zoom_it):
                keep_pts.append(coord)
                log["keep_type"].append(dict(coord=list(coord), type="point", rule="halo demotion", halo_ratio=float(r)))
                continue
            px = to_pixel(coord)
            # the detection's point at this source goes, a compact detection footprint goes to the tile classes
            win = 2 * zoom_it
            sl = tuple(slice(max(p - win, 0), p + win + 1) for p in px)
            ps_map[sl] = 0
            removed = True
            in_tile = any(m[px] > 0 for arr in plain.values() for m in arr if all(0 <= p < n for p, n in zip(px, m.shape, strict=True)))
            if not in_tile:
                add_tile_mask(mask_dct, px, it, freq, zoom_it, margin, sizes, tiles_cfg.get("tile_pad", 0), ps_map.shape)
            no_promote.append(list(coord))
            log["halo_demoted"].append(dict(coord=list(coord), halo_ratio=float(r), already_tile=bool(in_tile)))
        prev_points = keep_pts
        plain = {k: remove_freq_axis(np.asarray(v), freq) for k, v in mask_dct.items() if k.startswith("t")}

    # 1. kept tiles that are compact in the previous posterior
    if reuse["tiles"]:
        from aim_resolve.model.tiles import TileModel

        sky_old, samples = old_posterior()
        by = {m.prefix: m for m in sky_old.models if isinstance(m, TileModel)}
        res = {}
        for po, tm in by.items():
            fac = int(np.atleast_1d(np.asarray(tm.tiles.grid.factor)).flat[0]) if hasattr(tm.tiles.grid, "factor") else 1
            res[po] = (*core_shares(tm, samples, radius * fac), tm)
        for new, old in reuse["tiles"].items():
            po, j = old.split("[")[0], int(old.split("[")[1][:-1])
            if po not in res:
                continue
            mean, worst, peaks, tm = res[po]
            if min(mean[j], worst[j]) < share:
                continue
            lims = np.asarray(tm.tiles.grid.lims, dtype="float64").reshape(-1, 2, 2)[j]
            n = np.asarray(tm.tiles.grid.shape)[-2:]
            coord = lims[:, 0] + (np.asarray(peaks[j]) + 0.5) * (lims[:, 1] - lims[:, 0]) / n
            if near(coord, no_promote, 3 * zoom_it):
                continue  # resolved source (halo demotion before): stays a tile
            if near(coord, keep["tile"], 3 * zoom_it):
                log["keep_type"].append(dict(tile=new, coord=coord.tolist(), type="tile", rule="promotion"))
                continue
            drop.add(new)
            new_points.append(coord.tolist())
            log["promoted"].append(dict(tile=new, old=old, share=float(mean[j]), share_min=float(worst[j]), coord=coord.tolist()))

    # 2. hysteresis: points promoted before stay points while their detection is compact
    if prev_points:
        for coord in prev_points:
            px = to_pixel(coord)
            for k, arr in plain.items():
                for i, m in enumerate(arr):
                    name = f"{k}[{i}]"
                    if name in drop or not (0 <= px[0] < m.shape[0] and 0 <= px[1] < m.shape[1]) or m[px] <= 0:
                        continue
                    ii, jj = np.nonzero(m)
                    width = max(np.ptp(ii), np.ptp(jj)) + 1
                    if near(coord, keep["tile"], 3 * zoom_it):
                        log["keep_type"].append(dict(tile=name, coord=list(coord), type="tile", rule="hysteresis"))
                        continue
                    if width <= keep_width or near(coord, keep["point"], 3 * zoom_it):
                        if width > keep_width:
                            log["keep_type"].append(dict(tile=name, coord=list(coord), type="point", rule="width"))
                        drop.add(name)
                        new_points.append(list(coord))
                        log["kept"].append(dict(tile=name, coord=list(coord), width=int(width)))
                    else:
                        log["demoted"].append(dict(tile=name, coord=list(coord), width=int(width)))

    # 3. points promoted before that the detection gives as points again: nothing to change, but carried
    # along in the log, so that the hysteresis still knows them if a later detection makes them a tile again
    p_masks = [remove_freq_axis(np.asarray(v), freq) for k, v in mask_dct.items() if k.startswith("p")]
    log["carried"] = []
    for coord in prev_points:
        px = to_pixel(coord)
        if any(np.allclose(coord, c) for c in new_points) or not all(0 <= p < n for p, n in zip(px, ps_map.shape, strict=True)):
            continue
        if any((m[:, px[0], px[1]] if m.ndim == 3 else m[px]).any() for m in p_masks):
            log["carried"].append(list(coord))

    def write_log():
        log["points"] = [list(c) for c in new_points] + log["carried"]
        log["no_promote"] = no_promote
        os.makedirs(f"{odir}/reuse", exist_ok=True)
        with open(f"{odir}/reuse/{it}_promote.json", "w") as f:
            json.dump(log, f, indent=1)
        print(f"point promotion: {len(log['promoted'])} compact tiles promoted, {len(log['kept'])} points kept, "
              f"{len(log['demoted'])} demoted to tiles, {len(log['halo_demoted'])} demoted for their halo, "
              f"{len(log['carried'])} detected as points again "
              f"(radius {radius} px, share {share})")

    if not new_points and not removed:
        write_log()
        return ps_map
    # the tiles out, the points in (masks in the order of np.argwhere(ps_map), as masks_from_maps)
    reuse["tiles"] = _rebuild_tiles(mask_dct, it, freq, drop, reuse["tiles"])
    reuse["n"] = len(reuse["objects"]) + len(reuse["tiles"])
    for c in new_points:
        ps_map[to_pixel(c)] = 1
    coos = np.argwhere(ps_map == 1)
    pm = np.zeros((len(coos),) + ps_map.shape)
    for i, co in enumerate(coos):
        pm[i, co[0], co[1]] = 1
        pm[i] = add_margin(pm[i], margin, round=False)
    mask_dct[f"p0.{it}"] = pm if len(freq) == 1 else add_freq_axis(pm, freq)
    mask_dct["sum"] = np.sum(
        [np.sum(v, axis=0) if v.ndim == 3 else v for k, v in mask_dct.items() if k not in ("sum", f"bg.{it}")], axis=0
    )
    mask_dct[f"bg.{it}"] = np.floor(1 - mask_dct["sum"]).clip(0, 1)
    write_log()
    return ps_map


def write_reuse(cfg, reuse, it):
    """Section reuse.{it} of the model file: kept objects {new prefix: old prefix} and kept tiles as
    [new tile name, old tile name] pairs (read by the pre-fit, never built as a model)."""
    if reuse["n"]:
        cfg.add_sec(
            f"reuse.{it}",
            objects=dict(reuse["objects"]),
            tiles=[[k, j] for k, j in sorted(reuse["tiles"].items())],
        )


def reused_section(prev_secs, old_prefix, zoom_it):
    """Section of an object that keeps its old box: old grid (factor of the current zoom), prior, taper and offset."""
    dct = copy.deepcopy(prev_secs[f"sky_{old_prefix}"])
    dct.pop("prefix", None)
    dct["grid"] = dict(dct["grid"]) | dict(factor=zoom_it)
    return dct


def reuse_tiles(ti_dct, prefix, prev_secs, tiles):
    """Kept tiles of the tile component `prefix` get the center and offset of their old tile
    ({new tile name: old tile name})."""
    def as_list(v, nested):
        # a tile component with a single tile stores its center flat ([x, y]) and maybe a scalar offset
        v = copy.deepcopy(v)
        single = (not v or not isinstance(v[0], list)) if nested else not isinstance(v, list)
        return ([v] if single else v), single

    centers, flat_c = as_list(ti_dct["tile_grid"]["center"], True)
    offsets, flat_o = as_list(ti_dct["offset"], False)
    for n, o in tiles.items():
        if n.split("[")[0] != prefix:
            continue
        k = int(n.split("[")[1][:-1])
        po, j = o.split("[")[0], int(o.split("[")[1][:-1])
        old = prev_secs[f"sky_{po}"]
        centers[k] = as_list(old["tile_grid"]["center"], True)[0][j]
        offsets[k] = as_list(old["offset"], False)[0][j]
    ti_dct["tile_grid"]["center"] = centers[0] if flat_c else centers
    ti_dct["offset"] = offsets[0] if flat_o else offsets


def main():
    """Build sky model components from detection maps and update the configuration for the next iteration."""
    _, files = sys.argv[0], sys.argv[1:]
    mdl_yml, opt_pkl, det_npz, base_yml, it = files

    # load the model yaml-file from the previous iteration to the SetupKLConfig class and add one iteration
    cfg = SetupKLConfig.from_file(mdl_yml)
    prev_secs = {k: copy.deepcopy(v) for k, v in cfg.sections.items() if k.startswith("sky_") and k.endswith(f".{cfg.it}")}
    cfg.sections["opt"]["resume"] = cfg.sections["opt"]["odir"]
    cfg.sections["opt"]["odir"] = cfg.sections["opt"]["odir"].replace(
        f"{cfg.it}_rec", f"{cfg.it + 1}_rec"
    )
    cfg.add_it(fix_keys=["data"], del_comp=True)

    # load the base yaml-file and get the base modelling settings, output directory and iteration number
    base_dct = yaml_load(base_yml)
    mdl_dct = base_dct.pop("base_model")
    plt_dct = base_dct["base_plot"]
    theme, drange, pnl_dct = split_style(base_dct.get("base_style"))
    sky_dct = dict(
        dynamic_range=drange, vmin=plt_dct.get("vmin"), vmax=plt_dct.get("vmax"), cmap=plt_dct.get("cmap", "inferno")
    )
    odir = base_dct["base_opt"]["odir"]
    cfg.modify_sec(f"opt.{it}", base="base_opt.n")

    # zoom factor of this iteration: base_model.zoom is one factor for all iterations or a list with one
    # factor per iteration (the last entry holds for later iterations)
    zoom_it = zoom_of_it(mdl_dct["zoom"], int(it))

    # update fast-resolve kernels depending on the new resolution
    if cfg.sections[f"lh.{it}"]["mode"] == "fast":
        pkdir = "_".join(cfg.sections[f"lh.{it}"]["psf_kernel_fn"].split("_")[:-1])
        nkdir = "_".join(cfg.sections[f"lh.{it}"]["n_inv_kernel_fn"].split("_")[:-1])
        ksize = zoom_it * base_dct["grid_bg"]["space"][0]
        cfg.modify_sec(
            f"lh.{it}",
            psf_kernel_fn=f"{pkdir}_{ksize}.pkl",
            n_inv_kernel_fn=f"{nkdir}_{ksize}.pkl",
        )

    # load the reconstructed image and setup the model grid
    rec = ImageData.load(opt_pkl, dtype="float32")

    # load the detected point sources and extended objects
    det_dct = dict(np.load(det_npz))
    ps_map = det_dct["ps_map"].astype(float)
    cl_map = det_dct["cl_map"].astype(float)

    # adjust the zoom level of the sky model and zoom the reconstructed image if necessary
    if zoom_it < rec.grid.factor or zoom_it % rec.grid.factor:
        raise ValueError(
            f"zoom {zoom_it} of iteration {it} is not a whole multiple of the zoom {rec.grid.factor} of the previous one"
        )
    zoom = zoom_it // rec.grid.factor
    grid = rec.grid.refine(zoom)
    freq = cfg.sections[f"sky_bg.{it}"]["freq"]
    if zoom > 1:
        rec.val = map_signal(rec.grid, grid)(rec.val)
        ps_map = map_signal(rec.grid, grid)(ps_map)
        cl_map = map_signal(rec.grid, grid)(cl_map)

    # create a mask for the detected point sources and each extended object
    if mdl_dct["tiles"] and mdl_dct["tiles"]["tile_size"]:
        mdl_dct["masks"] |= {"tile_size": mdl_dct["tiles"]["tile_size"], "tile_pad": mdl_dct["tiles"].get("tile_pad", 0)}
    mask_dct = masks_from_maps(
        ps_map, cl_map, it, freq, zoom_it, **mdl_dct["masks"]
    )

    # stable boxes: new components that are the same source as an old one keep the old box (and offset)
    reuse = reuse_components(mask_dct, prev_secs, mdl_dct, odir, int(it), zoom, zoom_it, freq)
    # compact kept tiles become point sources (base_model.promote, off by default)
    keep = keep_types(odir, int(it), rec.grid)
    # compact sources embedded in objects (base_agent.embedded): exempt from the halo demotion, offsets above the local level
    embedded_on = bool(base_dct.get("base_agent", {}).get("embedded", False))
    ps_map = promote_tiles(mask_dct, ps_map, reuse, mdl_dct, base_yml, mdl_yml, odir, int(it), grid, zoom_it, freq, keep,
                           embedded_on)
    write_reuse(cfg, reuse, int(it))

    bg_dct = model_background(mask_dct[f"bg.{it}"], freq, rec.val)
    cfg.modify_sec(f"sky_bg.{it}", merge_base=True, **bg_dct)
    # optionally the background on the zoomed grid as well (otherwise only the components are refined)
    if mdl_dct.get("zoom_bg", False) and zoom_it > 1:
        bg_grid = SignalGrid.build(**base_dct["grid_bg"]).refine(zoom_it)
        cfg.modify_sec(f"sky_bg.{it}", grid=bg_grid.to_dict())
    rec_sub = rec.val - np.exp(bg_dct["offset"])
    rec_sub = rec_sub.clip(0, None)

    if mdl_dct["points"]:
        for pi in filter(lambda x: "p" in x, mask_dct):
            # embedded points (inside an object or tile detection): offsets from the flux above the local level
            levels = embedded_levels(mask_dct, ps_map, rec_sub, it, freq, zoom_it) if embedded_on else None
            if levels and any(lv > 0 for lv in levels):
                print(f"{sum(lv > 0 for lv in levels)} embedded point source(s)")
            pi_dct = model_points(mask_dct[pi], ps_map, grid, freq, rec_sub, levels=levels)
            if pi_dct:
                cfg.add_sec(f"sky_{pi}", prefix=pi, **pi_dct)
                cfg.modify_sec(f"sky.{it}", **{pi: f"=sky_{pi}"})

    if mdl_dct["objects"]:
        for oi in filter(lambda x: "o" in x, mask_dct):
            if oi in reuse["objects"]:
                oi_dct = reused_section(prev_secs, reuse["objects"][oi], zoom_it)
            else:
                oi_dct = model_objects(
                    mask_dct[oi], grid, freq, rec_sub, **mdl_dct["objects"]
                )
            if oi_dct:
                cfg.add_sec(f"sky_{oi}", prefix=oi, **oi_dct)
                cfg.modify_sec(f"sky.{it}", **{oi: f"=sky_{oi}"})

    if mdl_dct["tiles"]:
        # one tile component per tile size (t0: the smallest), see masks_from_maps
        ti_kw = {k: v for k, v in mdl_dct["tiles"].items() if k != "tile_pad"}
        for ti in filter(lambda x: x.startswith("t"), mask_dct):
            ti_dct = model_tiles(mask_dct[ti], grid, freq, rec_sub, **(ti_kw | {"tile_size": tile_class(ti, ti_kw["tile_size"])}))
            if ti_dct and reuse["tiles"]:
                reuse_tiles(ti_dct, ti, prev_secs, reuse["tiles"])
            if ti_dct:
                cfg.add_sec(f"sky_{ti}", prefix=ti, **ti_dct)
                cfg.modify_sec(f"sky.{it}", **{ti: f"=sky_{ti}"})

    # sources found only in the residual: offsets from their residual flux, left at the prior median by the pre-fit
    residual_only(cfg, mask_dct, ps_map, det_dct.get("res_pos", np.zeros((0, 2))), zoom, it, odir, freq)

    # get the positions of the detected point sources and the boxes of the extended objects and plot them as markers
    px, py = np.argwhere(ps_map == 1).T
    # plot the model components: circles around the point sources, thin boxes around tiles and objects
    radius = max(4.0, 0.006 * max(rec.val.shape))
    tiles, objects = component_boxes(cfg.sections, grid, it)
    vmin, vmax = dynamic_limits(rec.val, sky_dct["dynamic_range"], sky_dct["vmin"], sky_dct["vmax"])
    overlay = dict(circles=[(x, y, radius) for x, y in zip(px, py, strict=True)], boxes=tiles + objects)
    with plot_style(**theme):
        plot_panels(
            [
                dict(
                    arrays=[rec.val],
                    labels=[
                        f"{len(px)} points, {len(objects)} objects, {len(tiles)} tiles"
                        + (f" ({reuse['n']} kept)" if reuse["n"] else "")
                    ],
                    overlays=[overlay],
                    cmap=sky_dct["cmap"],
                    vmin=vmin,
                    vmax=vmax,
                )
            ],
            name=f"{it}_mdl.png",
            odir=f"{odir}/plots",
            step=f"model · it {it}",
            **pnl_dct,
        )

        # the masks are plotted by the pre-fit (trans/{it}_masks.png, loaded from files/{it}_msk.npz)
    np.savez(f"{odir}/files/{it}_msk", **mask_dct)

    # save the new model yaml-file
    cfg.to_file(f"{odir}/files/{it}_mdl.yml")


if __name__ == "__main__":
    from aim_resolve.monitor import track_step

    # wall-clock time, peak GPU memory, GPU use and peak RAM of the step (logs/{it}_model.json)
    with track_step(sys.argv, "model"):
        main()
