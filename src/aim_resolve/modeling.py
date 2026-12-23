"""Sky-model construction utilities for multi-component reconstruction."""

import jax
import jax.numpy as jnp
import numpy as np

from .mask import remove_freq_axis
from .model.grid import PointGrid, SignalGrid
from .model.map import map_signal
from .model.points import PointModel
from .model.signal import SignalModel
from .model.tiles import TileModel
from .model.util import to_shape

# floor of the brightness for the component offsets (get_offset), relative to the maximum in the mask
OFFSET_FLOOR = 1e-5


def model_background(
    bg_mask,
    freq,
    rec_val,
):
    """Create a background model configuration dictionary.

    Parameters
    ----------
    bg_mask : np.ndarray
        Binary mask for the background region.
    freq : list
        List of frequencies.
    rec_val : np.ndarray
        Reconstruction values to derive the offset from.

    Returns
    -------
    bg_dct : dict
        Background model dictionary with an ``offset`` entry.
    """
    bg_dct = dict(
        offset=get_offset("background", rec_val, bg_mask, freq),
    )
    return bg_dct


def model_points(
    ps_masks,
    ps_map,
    grid,
    freq,
    rec_sub,
    levels=None,
):
    """Create a point-source model configuration dictionary.

    Extracts point-source locations from the detection map, converts
    pixel coordinates to grid coordinates and computes initial offsets.

    Parameters
    ----------
    ps_masks : np.ndarray
        Masks for the individual point sources.
    ps_map : np.ndarray
        Binary point-source detection map.
    grid : SignalGrid
        Reference grid for coordinate conversion.
    freq : list
        List of frequencies.
    rec_sub : np.ndarray
        Background-subtracted reconstruction for offset calculation.
    levels : list of float or None, optional
        Local level under each point source (in the order of ``np.argwhere(ps_map == 1)``), e.g. the
        emission of the object an embedded point sits on: the offset is the log of the flux above it
        within the point's mask. None (default) or 0: the flux above the background.

    Returns
    -------
    ps_dct : dict or False
        Point-source model dictionary, or ``False`` if no sources found.
    """
    ps_coos = np.argwhere(ps_map == 1).astype("float64")

    # check if there are any point sources to extract, if not return empty list
    if ps_coos.size == 0:
        return False

    # convert the pixel values of the point sources to coordinates on the grid
    ps_coos -= 0.5 * (grid.shp - 1)
    ps_coos /= grid.fac
    ps_coos += grid.cen
    point_grid = PointGrid.build(
        coordinates=ps_coos, factor=grid.factor, n_copies=ps_coos.shape[0]
    )

    # create point model dictionary
    ps_dct = dict(
        point_grid=point_grid.to_dict(),
        grid=grid.to_dict("center"),
        freq=freq,
        params=dict(
            base="params_ps",
        ),
        offset=get_offset("point", rec_sub, ps_masks, freq),
    )
    if levels is not None and np.any(np.asarray(levels) > 0):
        rec2d = np.asarray(remove_freq_axis(np.asarray(rec_sub), freq), dtype="float64")
        masks = np.asarray(remove_freq_axis(np.asarray(ps_masks), freq), dtype=bool).reshape((-1,) + rec2d.shape[-2:])
        ofs = [float(v) for v in np.atleast_1d(ps_dct["offset"])]  # plain floats for the yaml file
        for k, (m, lv) in enumerate(zip(masks, levels, strict=True)):
            if lv and lv > 0:
                excess = np.clip(rec2d - lv, 0, None)[m].sum()
                ofs[k] = round(float(np.log(max(excess, 1e-30))), 1)
        ps_dct["offset"] = ofs
        print("point offsets above the local level:", ofs)
    return ps_dct


def _taper(gaussian):
    """Gaussian taper (``cov_x``, ``cov_y``) from ``mean_fac`` and ``std_fac``.

    A prior ``[mean_fac, std_fac]``, or the constant ``mean_fac`` if ``std_fac`` is
    missing, None or 0 (fixed taper).
    """
    std = gaussian.get("std_fac")
    cov = float(gaussian["mean_fac"]) if not std else [float(gaussian["mean_fac"]), float(std)]
    return dict(cov_x=cov, cov_y=cov)


def model_objects(
    oj_mask,
    grid,
    freq,
    rec_sub,
    gaussian=None,
    params_sf="params_sf",
    params_mf="params_mf",
):
    """Create an extended-object model configuration dictionary.

    Determines the bounding box from the mask, builds a sub-grid and
    computes initial offsets.

    Parameters
    ----------
    oj_mask : np.ndarray
        Binary mask for the extended object.
    grid : SignalGrid
        Reference grid for coordinate conversion.
    freq : list
        List of frequencies.
    rec_sub : np.ndarray
        Background-subtracted reconstruction for offset calculation.
    gaussian : dict or None, optional
        Gaussian smoothing parameters (``mean_fac``, ``std_fac``; without ``std_fac`` fixed).
        Default is None.
    params_sf, params_mf : str, optional
        Config sections of the prior parameters for one or several frequencies (e.g. a
        component prior with a narrower zero mode than the background). Default is
        ``'params_sf'`` and ``'params_mf'``.

    Returns
    -------
    oj_dct : dict
        Object model dictionary with grid, frequency and offset entries.
    """
    pix = np.argwhere(remove_freq_axis(oj_mask, freq) > 0)
    lim = np.array([pix.min(axis=0) - 1, pix.max(axis=0) + 1])
    lim = lim.clip(0, grid.shp - 1)
    shp = 1 + lim[1] - lim[0]
    shp[shp % 2 != 0] += 1
    cen = lim.mean(axis=0).astype("int64")
    spc = shp / grid.fac
    cen = (cen - 0.5 * (grid.shp - 1)) / grid.fac + grid.cen

    oj_grid = SignalGrid.build(space=spc, center=cen, factor=grid.factor)

    # create object model dictionary
    oj_dct = dict(
        grid=oj_grid.to_dict(),
        freq=freq,
        params=dict(
            base=params_mf if len(freq) > 1 else params_sf,
        ),
        offset=get_offset("object", rec_sub, oj_mask, freq),
    )

    if gaussian:
        oj_dct["gaussian"] = _taper(gaussian)

    return oj_dct


def model_tiles(
    ts_masks,
    grid,
    freq,
    rec_sub,
    tile_size=32,
    gaussian=None,
    params_sf="params_sf",
    params_mf="params_mf",
):
    """Create a tile model configuration dictionary.

    Computes tile centres from the provided masks and builds a tile grid.

    Parameters
    ----------
    ts_masks : np.ndarray
        Array of binary tile masks.
    grid : SignalGrid
        Reference grid for coordinate conversion.
    freq : list
        List of frequencies.
    rec_sub : np.ndarray
        Background-subtracted reconstruction for offset calculation.
    tile_size : int, optional
        Spatial size of each tile in pixels. Default is 32.
    gaussian : dict or None, optional
        Gaussian smoothing parameters (``mean_fac``, ``std_fac``; without ``std_fac`` fixed).
        Default is None.
    params_sf, params_mf : str, optional
        Config sections of the prior parameters for one or several frequencies (e.g. a
        component prior with a narrower zero mode than the background). Default is
        ``'params_sf'`` and ``'params_mf'``.

    Returns
    -------
    ts_dct : dict
        Tile model dictionary with grid, frequency and offset entries.
    """
    tile_size = to_shape(tile_size, (2,), "int64")

    ts_cen = []
    for tm in ts_masks:
        pix = np.argwhere(remove_freq_axis(tm, freq) > 0)
        lim = np.array([pix.min(axis=0) - 1, pix.max(axis=0) + 1])
        cen = lim.mean(axis=0).astype("int64")
        cen = cen.clip(
            tile_size * grid.fac // 2, grid.shp - (tile_size * grid.fac // 2) - 1
        )
        cen = (cen - 0.5 * (grid.shp - 1)) / grid.fac + grid.cen
        ts_cen.append(cen.tolist())

    tile_grid = SignalGrid.build(
        space=tile_size, center=ts_cen, factor=grid.factor, n_copies=len(ts_cen)
    )

    # create tile model dictionary
    ts_dct = dict(
        tile_grid=tile_grid.to_dict(),
        grid=grid.to_dict("center"),
        freq=freq,
        params=dict(
            base=params_mf if len(freq) > 1 else params_sf,
        ),
        offset=get_offset("tile", rec_sub, ts_masks, freq),
    )

    if gaussian:
        ts_dct["gaussian"] = _taper(gaussian)

    return ts_dct


def get_offset(
    model,
    rec_sub,
    mask,
    freq,
):
    """Compute the log-scale offset for a model component.

    The offset is derived from the reconstruction within the masked
    region and depends on the model type.

    Parameters
    ----------
    model : str or Model
        Model instance or descriptive string (e.g. ``'point'``,
        ``'background'``, ``'tile'``).
    rec_sub : np.ndarray
        Background-subtracted reconstruction values.
    mask : np.ndarray
        Boolean mask selecting the relevant region.
    freq : list
        List of frequencies (used to strip the frequency axis).

    Returns
    -------
    offset : float or list of float
        Log-scale offset(s) for the component.
    """
    rec_sub = remove_freq_axis(rec_sub, freq)
    mask = remove_freq_axis(mask, freq).astype(bool)

    if isinstance(model, PointModel) or (isinstance(model, str) and "point" in model):
        log_sum = np.log(
            np.sum(np.broadcast_to(rec_sub, mask.shape), axis=(1, 2), where=mask)
        )
        offset = [round(float(ri), 1) for ri in log_sum]

    elif isinstance(model, SignalModel) or (isinstance(model, str) and "background" in model):
        # the offset is the mean of the log field over the mask: the mean of log(brightness / taper), with the taper of
        # objects at its prior median (1 for the background). The brightness is floored at OFFSET_FLOOR times its maximum,
        # so empty or clipped pixels do not dominate. The log of the mean would lie higher by about var(log) / 2.
        rec = np.asarray(np.broadcast_to(rec_sub, mask.shape), dtype="float64")
        rec = np.maximum(rec, OFFSET_FLOOR * np.max(rec, where=mask, initial=0.0))
        log_field = np.log(rec, where=rec > 0, out=np.full(rec.shape, -np.inf))
        if isinstance(model, SignalModel) and model.gaussian is not None:
            x0 = jax.tree_util.tree_map(jnp.zeros_like, model.gaussian.init(jax.random.PRNGKey(0)))
            log_field = log_field - np.log(np.asarray(model.gaussian(x0), dtype="float64")).reshape(log_field.shape[-2:])
        mean_log = np.mean(log_field, where=mask & (rec > 0))
        offset = round(float(mean_log), 1)

    elif isinstance(model, str) and any(m in model for m in ("signal", "object")):
        # without the model the taper is unknown: log of the mean, as before
        log_mean = np.log(np.mean(rec_sub, where=mask))
        offset = round(float(log_mean), 1)
        print(f"{model}: no taper given, offset from the log of the mean")

    elif isinstance(model, TileModel) or (isinstance(model, str) and "tile" in model):
        log_mean = np.log(
            np.mean(np.broadcast_to(rec_sub, mask.shape), axis=(1, 2), where=mask)
        )
        offset = [round(float(ri), 1) for ri in log_mean]

    if isinstance(model, str):
        print(f"{model} offset:", offset)
    else:
        print(f"{model.prefix} offset:", offset)

    return offset


def draw_boxes(cfg_sections, grid, it):
    """Draw bounding boxes of tile and object components on a map.

    Parameters
    ----------
    cfg_sections : dict
        Configuration sections containing component grid definitions.
    grid : SignalGrid
        Reference grid that defines the output map size.
    it : int
        Iteration number used to filter relevant sections.

    Returns
    -------
    box_map : np.ndarray
        2-D map with component outlines drawn as ones.
    """
    box_map = np.zeros(grid.shape)

    for k, v in cfg_sections.items():
        if "sky_t" in k and f".{it}" in k:
            grd_i = SignalGrid.build(**v["tile_grid"])
            val_i = np.ones((grd_i.n_copies,) + grd_i.shape)
            val_i[:, 1:-1, 1:-1] = 0
            box_map += np.squeeze(map_signal(grd_i, grid)(val_i))
        elif "sky_o" in k and f".{it}" in k:
            grd_i = SignalGrid.build(**v["grid"])
            val_i = np.ones(grd_i.shape)
            val_i[1:-1, 1:-1] = 0
            box_map += np.array(map_signal(grd_i, grid)(val_i))

    return box_map.clip(0, 1)
