"""Skip path of the reuse pre-fit: nothing changed -> every component and the background are copied."""

import jax
import numpy as np
from nifty.re import Vector

from aim_resolve.optimize.samples import MySamples, domain_tree
from aim_resolve.transition import _skip_tree

from .test_transition_zoom import UBIK, _sky

jax.config.update("jax_enable_x64", True)

COPIED_TILES = {"t0.3": {0: ("t0.2", 0), 1: ("t0.2", 1)}}  # {new tile prefix: {new: (old prefix, old)}}


def _old():
    sky = _sky(1, UBIK, "2")
    pos = Vector(sky.init(jax.random.PRNGKey(7)))
    return sky, MySamples(pos=pos, samples=None, keys=None), dict(pos.tree)


def test_unchanged_model_is_copied_with_the_old_offsets():
    sky_old, samples, tree = _old()
    sky_new = _sky(1, UBIK, "3")
    # the model step sets new offsets for the background and the points every iteration
    sky_new.background.set_offset(7.5)
    sky_new.points[0].set_offset([12.0, 10.0])
    out = _skip_tree(samples, sky_old, sky_new, {}, COPIED_TILES, tree)
    assert out is not None
    new_tree, ofs = out
    assert set(new_tree) == set(domain_tree(sky_new))
    assert ofs["bg.3"] == 6.0 and ofs["p0.3"] == [11.0, 11.0] and ofs["t0.3"] == [9.0, 7.0]
    # the new sky at the copied latents is the old sky
    np.testing.assert_allclose(np.asarray(sky_new(Vector(new_tree))), np.asarray(sky_old(samples.pos)), rtol=1e-12)


def test_dropped_tile_or_moved_point_is_no_skip():
    sky_old, samples, tree = _old()
    assert _skip_tree(samples, sky_old, _sky(1, UBIK, "3"), {}, {"t0.3": {0: ("t0.2", 0)}}, tree) is None  # a tile not copied
    sky_new = _sky(1, UBIK, "3")
    coos = np.array(sky_new.points[0].points.grid.coordinates, dtype="float64")
    coos[0] += 1.0  # a point source moved
    sky_new.points[0].points.grid.coordinates = coos
    assert _skip_tree(samples, sky_old, sky_new, {}, COPIED_TILES, tree) is None


def test_other_prior_is_rejected_and_the_offsets_are_restored():
    sky_old, samples, tree = _old()
    prior = dict(UBIK, zero_mode=[3, 1])  # same shapes, another prior: the copied sky differs
    sky_new = _sky(1, prior, "3")
    sky_new.background.set_offset(7.5)
    assert _skip_tree(samples, sky_old, sky_new, {}, COPIED_TILES, tree) is None
    assert float(np.asarray(sky_new.background.offset)) == 7.5


def test_reanchoring_keeps_the_image_and_zeroes_the_zero_mode():
    from aim_resolve.transition import reanchor_offsets

    sky = _sky(1, UBIK, "3")
    tree = dict(Vector(sky.init(jax.random.PRNGKey(11))).tree)
    tree["bg.3 i0 zeromode"] = np.asarray(2.5)
    tree["t0.3 i0 zeromode"] = np.asarray([-3.0, 1.5])  # a drifted zero mode per tile
    img = np.asarray(sky(Vector(tree)))
    # whole background, only tile 0
    new_tree, ofs = reanchor_offsets(sky, tree, {}, {"bg.3": None, "t0.3": [0]})
    np.testing.assert_allclose(np.asarray(sky(Vector(new_tree))), img, rtol=1e-10)
    assert float(new_tree["bg.3 i0 zeromode"]) == 0.0
    assert np.asarray(new_tree["t0.3 i0 zeromode"]).tolist() == [0.0, 1.5]
    assert ofs["bg.3"] != 6.0 and ofs["t0.3"][1] == 7.0 and ofs["t0.3"][0] != 9.0
    # the input tree is not changed
    assert float(tree["bg.3 i0 zeromode"]) == 2.5
