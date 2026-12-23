"""Reuse of unchanged components between pipeline iterations (stable boxes, part B of PLAN_reuse.md).

The model step compares the masks of the new detection with the masks of the previous iteration
(``files/{it-1}_msk.npz``). A new component that is the same source as an old one keeps the old box:
same grid (space and center, the factor of the current zoom), prior, taper and offset, plus a
``reuse`` marker with the old prefix. The pre-fit (part C) can then copy or zoom-fit it.

Masks are on the grid of the current iteration. A mask is the detection (value 1) plus a margin
that falls off below 1 (``add_margin``): the core (>= 1) is the detected source, the support (> 0)
the region of its box.
"""

import numpy as np

CORE = 1.0 - 1e-6


def upsample_mask(mask, factor):
    """Mask on a grid refined by the whole factor `factor` (each pixel becomes factor x factor pixels)."""
    factor = int(factor)
    if factor == 1:
        return np.asarray(mask)
    mask = np.asarray(mask)
    return np.repeat(np.repeat(mask, factor, axis=-2), factor, axis=-1)


def bbox(mask):
    """Bounding box (i0, i1, j0, j1), inclusive, of the non-zero pixels of a 2D mask (None if empty)."""
    idx = np.argwhere(np.asarray(mask) > 0)
    if idx.size == 0:
        return None
    (i0, j0), (i1, j1) = idx.min(axis=0), idx.max(axis=0)
    return int(i0), int(i1), int(j0), int(j1)


def _area(box):
    return (box[1] - box[0] + 1) * (box[3] - box[2] + 1)


def _inside(box, outer):
    return box[0] >= outer[0] and box[1] <= outer[1] and box[2] >= outer[2] and box[3] <= outer[3]


def same_source(new, old, margin, iou_min=0.7, area_min=0.7):
    """Compare a new and an old component mask (same grid).

    Parameters
    ----------
    new, old : np.ndarray
        2D masks with margins (core = 1, margin < 1).
    margin : float
        Margin in pixels that the core of the new mask has to keep inside the box of the old mask.
    iou_min, area_min : float
        Minimum intersection over union of the supports and minimum ratio of the box areas
        (new box / old box).

    Returns
    -------
    ok : bool
        True if the new mask is the same source and fits the old box.
    stats : dict
        The measured values (iou, area ratio, fits) and, if not ok, the reason.
    """
    new_sup, old_sup = np.asarray(new) > 0, np.asarray(old) > 0
    union = np.logical_or(new_sup, old_sup).sum()
    iou = float(np.logical_and(new_sup, old_sup).sum() / union) if union else 0.0
    new_box, old_box, core_box = bbox(new_sup), bbox(old_sup), bbox(np.asarray(new) >= CORE)
    if new_box is None or old_box is None or core_box is None:
        return False, dict(iou=iou, reason="empty mask")
    m = int(np.ceil(margin))
    grown = (core_box[0] - m, core_box[1] + m, core_box[2] - m, core_box[3] + m)
    fits = _inside(grown, old_box)
    area = _area(new_box) / _area(old_box)
    stats = dict(iou=round(iou, 3), area=round(area, 3), fits=bool(fits))
    if iou < iou_min:
        return False, stats | dict(reason=f"iou {iou:.2f} < {iou_min}")
    if not fits:
        return False, stats | dict(reason="does not fit the old box")
    if area < area_min:
        return False, stats | dict(reason=f"box area ratio {area:.2f} < {area_min}")
    return True, stats


def match_components(new, old, margin, iou_min=0.7, area_min=0.7):
    """Match new components to old ones.

    Parameters
    ----------
    new, old : dict
        ``{name: (kind, mask)}`` with kind 'object', 'tile' or 'point' and 2D masks on the same grid
        (tiles and points one entry per copy, e.g. ``'t0.3[4]'``).
    margin, iou_min, area_min : float
        See ``same_source``.

    Returns
    -------
    dict
        ``{new name: {'old': old name or None, ...stats, 'reason': ...}}``. Sources are compared by
        their cores (the detections, without margins), so that nested or touching components (a
        compact source in a jet box, neighbouring tiles) do not count; those are the overlap groups
        of the pre-fit. A new component is matched one-to-one within its kind: its core overlaps the
        core of exactly one old component of the same kind (otherwise a merge), that one overlaps no
        other new core of the kind (otherwise a split), and ``same_source`` holds. A core that only
        overlaps old components of another kind is a type change.
    """
    new_core = {k: np.asarray(m) >= CORE for k, (_, m) in new.items()}
    old_core = {k: np.asarray(m) >= CORE for k, (_, m) in old.items()}
    hits = {n: [o for o in old_core if np.logical_and(new_core[n], old_core[o]).any()] for n in new_core}
    out = {}
    for n, (kind, mask) in new.items():
        same = [o for o in hits[n] if old[o][0] == kind]
        if not same:
            other = [o for o in hits[n] if old[o][0] != kind]
            reason = f"type changed ({old[other[0]][0]} -> {kind})" if other else "new source"
            out[n] = dict(old=None, reason=reason)
            continue
        if len(same) > 1:
            out[n] = dict(old=None, reason=f"covers {len(same)} old {kind}s (merge)")
            continue
        o = same[0]
        split = [m for m in hits if new[m][0] == kind and o in hits[m]]
        if len(split) > 1:
            out[n] = dict(old=None, reason=f"old {o} covered by {len(split)} new {kind}s (split)")
            continue
        ok, stats = same_source(mask, old[o][1], margin, iou_min, area_min)
        out[n] = dict(old=o if ok else None, **stats) | ({} if ok else {"candidate": o})
    return out


def component_masks(mask_dct, it):
    """``{name: (kind, mask)}`` of the objects, tiles and points of iteration `it` in a mask dictionary."""
    out = {}
    for k, v in mask_dct.items():
        if not k.endswith(f".{it}") or k.startswith("bg"):
            continue
        v = np.asarray(v)
        if k.startswith("o"):
            out[k] = ("object", v)
        elif k.startswith(("t", "p")):
            kind = "tile" if k.startswith("t") else "point"
            for i, m in enumerate(v if v.ndim == 3 else v[None]):
                out[f"{k}[{i}]"] = (kind, m)
    return out


# ---------------------------------------------------------------------------------------------------
# Pre-fit (part C): which kept components are copied, overlap groups, renamed latent parameters
# ---------------------------------------------------------------------------------------------------


def box_regions(sky, grid):
    """Pixel regions of the boxes of the objects and tiles of a sky model on `grid`.

    Returns
    -------
    dict
        ``{name: bool array}`` with names as in the reuse section: object prefixes (``'o0.3'``) and
        tile copies (``'t0.3[4]'``).
    """
    from .model.signal import SignalModel
    from .model.tiles import TileModel

    lims0 = np.asarray(grid.lims, dtype="float64")[:, 0]
    fac = np.asarray(grid.fac, dtype="float64")
    shape = tuple(grid.shape)

    def region(lim):
        lim = np.asarray(lim, dtype="float64").reshape(2, 2)
        i0, j0 = np.floor((lim[:, 0] - lims0) * fac).astype(int)
        i1, j1 = np.ceil((lim[:, 1] - lims0) * fac).astype(int)
        r = np.zeros(shape, dtype=bool)
        r[max(i0, 0) : max(i1, 0), max(j0, 0) : max(j1, 0)] = True
        return r

    out = {}
    for m in getattr(sky, "components", ()):
        if isinstance(m, TileModel):
            for k, lim in enumerate(np.asarray(m.tiles.grid.lims, dtype="float64").reshape(-1, 2, 2)):
                out[f"{m.prefix}[{k}]"] = region(lim)
        elif isinstance(m, SignalModel):
            out[m.prefix] = region(m.grid.lims)
    return out


def overlap_groups(regions):
    """Groups of names whose regions overlap, chained (union-find); isolated names form groups of one."""
    names = list(regions)
    parent = {n: n for n in names}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if np.logical_and(regions[names[a]], regions[names[b]]).any():
                parent[find(names[a])] = find(names[b])
    groups = {}
    for n in names:
        groups.setdefault(find(n), []).append(n)
    return list(groups.values())


def kept_pairs(reuse_sec, new_tile_prefix, old_tile_prefix):
    """``{new name: old name}`` of the kept objects and tiles of a reuse section (``reuse.{it}``).

    Tiles are ``[new name, old name]`` pairs (``['t1.5[3]', 't0.4[7]']``, several tile sizes) or,
    in the format of one tile component, ``[new index, old index]`` of the given tile prefixes.
    """
    pairs = dict((reuse_sec or {}).get("objects", {}))
    for k, j in (reuse_sec or {}).get("tiles", []):
        if isinstance(k, str):
            pairs[k] = j
        else:
            pairs[f"{new_tile_prefix}[{int(k)}]"] = f"{old_tile_prefix}[{int(j)}]"
    return pairs


def tile_copies(names):
    """``{new tile prefix: {new index: (old tile prefix, old index)}}`` of ``{new tile name: old tile name}``."""
    out = {}
    for n, o in names.items():
        pn, kn = n.split("[")
        po, ko = o.split("[")
        out.setdefault(pn, {})[int(kn[:-1])] = (po, int(ko[:-1]))
    return out


def copy_plan(new_regions, old_regions, pairs, same_grid, unstable=None):
    """Decide per new component: 'copy', 'zoom' or 'refit', by overlap groups.

    A group is taken over only if every member is kept (has an old counterpart in `pairs`), has the
    same grid as its counterpart or the same box refined by a whole zoom factor (`same_grid[name]`),
    and no old component in the group's region was dropped (all old components overlapping the group
    are counterparts of its members). Members of a taken-over group on the same grid are copied, the
    zoomed ones are zoom-fitted (fitted to their own old component on the finer grid).

    `same_grid[name]`: True or ``'same'`` (same grid), ``'zoom'`` (refined by a whole factor), False
    (another grid: refit).

    `unstable`: new names whose old counterpart is not reliable as a start position (its latent mean
    gives an image far off its posterior mean); their groups are refitted.

    Returns
    -------
    dict
        ``{name: {'action': 'copy' | 'zoom' | 'refit', 'group': [...], 'reason': ...}}``.
    """
    mapped = set(pairs.values())
    out = {}
    for group in overlap_groups(new_regions):
        reason = None
        for n in group:
            if n not in pairs:
                reason = f"{n} is new"
            elif same_grid.get(n, False) not in (True, "same", "zoom"):
                reason = f"{n} has another grid"
            elif unstable and n in unstable:
                reason = f"{pairs[n]}: latent mean far off its posterior mean"
            if reason:
                break
        if reason is None:
            area = np.any([new_regions[n] for n in group], axis=0)
            dropped = [o for o, r in old_regions.items() if o not in mapped and np.logical_and(r, area).any()]
            if dropped:
                reason = f"old {', '.join(dropped)} dropped in the group's region"
        for n in group:
            action = "refit" if reason else ("zoom" if same_grid.get(n) == "zoom" else "copy")
            out[n] = dict(action=action, group=sorted(group)) | ({"reason": reason} if reason else {})
    return out


def renamed_latents(tree, old_prefix, new_prefix):
    """Latent parameters of an old component under the prefix of the new one."""
    return {new_prefix + k[len(old_prefix):]: v for k, v in tree.items() if k.startswith(old_prefix + " ")}


def tile_slices(tree, old_prefix, new_prefix, new_tree, copies, n_copies=None):
    """Copy single tiles: ``copies = {new index: old index}`` (all from `old_prefix`) or ``{new index:
    (old prefix, old index)}`` (from several old tile components; `old_prefix` is then ignored).

    Every tile parameter has the copies on axis 0, except for a tile component with a single tile,
    which is built without the copy axis: ``n_copies = {prefix: number of tiles}`` names those
    (default: every component has the copy axis).

    `new_tree` holds the (fitted or initial) parameters of the new tile component, which are
    overwritten at the kept indices. Returns the updated parameters of the new tile component.
    """
    copies = {kn: (ko if isinstance(ko, tuple) else (old_prefix, ko)) for kn, ko in copies.items()}
    n_copies = n_copies or {}

    def single(prefix):
        return n_copies.get(prefix, 2) == 1

    out = {}
    for k, v in new_tree.items():
        if not k.startswith(new_prefix + " "):
            continue
        v = np.array(v, copy=True)
        for kn, (po, ko) in copies.items():
            old = np.asarray(tree[po + k[len(new_prefix):]])
            old = old if single(po) else old[ko]
            if single(new_prefix):
                v = np.array(old, copy=True)
            else:
                v[kn] = old
        out[k] = v
    return out
