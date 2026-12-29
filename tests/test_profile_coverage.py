"""CCP cross sections must distinguish missing coverage from zero amplitude."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pyglimer.ccp.plot_utils.plot_cross_section import plot_cross_section
from pyglimer.utils.SphericalNN import SphericalNN


def test_nearest_neighbour_respects_distance():
    tree = SphericalNN(np.array([0., 0.]), np.array([0., 1.]))
    query = tree.interpolator(np.array([0., 0.]), np.array([0.1, 8.]),
                              maximum_distance=0.5, no_weighting=True)
    np.testing.assert_allclose(query(np.array([7, 9])), [7, np.nan])


def _section(hits, values, **limits):
    x = np.arange(3.)
    profile = (x, x, x, x, x, x, x, np.array(hits, dtype=float),
               np.array(values, dtype=float), 1.)
    stack = SimpleNamespace(get_profile=lambda *a, **kw: profile)
    return plot_cross_section(stack, x, x, ddeg=1., mapplot=False, **limits)


@pytest.mark.parametrize("fill", [0., np.nan])
def test_no_coverage(fill):
    with pytest.raises(ValueError, match="coverage"):
        _section(np.full((3, 3), fill), np.zeros((3, 3)), vmin=-1, vmax=1)


@pytest.mark.parametrize("value", [-0.5, 0., 0.5])
def test_partial_and_one_sided(value):
    """Uncovered bins must not influence either colour limit."""
    hits = np.array([[1., 1., np.nan]] * 3)
    values = np.array([[value, value, 100.]] * 3)
    with plt.rc_context():
        ax, _ = _section(hits, values)
        try:
            image = ax.images[0]
            assert np.ma.getmaskarray(image.get_array())[:, 2].all()
            assert not np.ma.getmaskarray(image.get_array())[:, :2].any()
            lo, hi = image.get_clim()
            assert lo < 0 < hi
            assert hi <= 1
        finally:
            plt.close(ax.figure)


def test_profile_boundary():
    """Out-of-range samples must not erase the neighbouring covered bin."""
    from pyglimer.ccp.ccp import CCPStack

    stack = SimpleNamespace(
        binrad=0.25, coords_new=(np.array([0., 0.]), np.array([0., 0.2])),
        z=np.array([0., 1., 2.]), ccp=np.ones((2, 3)), hits=np.ones((2, 3)))
    profile = CCPStack.get_profile(
        stack, np.array([0., 0.]), np.array([0., 2.]), ddeg=0.01)
    lon, hits = profile[4], profile[7]
    assert np.all(hits[:, lon < 0.69] == 1)
    assert np.all(hits[:, lon > 0.71] == 0)
