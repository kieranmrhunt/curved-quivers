"""Run with python -m unittest. Cartopy tests are optional."""

import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from numpy.testing import assert_allclose

from curved_quivers import curved_quiver, interpgrid

try:
    import cartopy.crs as ccrs
except ImportError:
    ccrs = None


def path_length(q):
    """Sum the centreline lengths, including the portion under each head."""
    transform = q.lines.get_transform()
    return sum(np.hypot(*np.diff(transform.transform(p), axis=0).T).sum()
               for p in q.trajectories)


def key_length(key):
    path = key.vector.get_paths()[0]
    return np.ptp(key.vector.get_transform().transform(path.vertices)[:, 0])


class TestCurvedQuiver(unittest.TestCase):
    def setUp(self):
        self.fig = Figure(figsize=(7, 4))
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.subplots()
        self.x = np.linspace(0, 1, 5)
        self.u = np.ones((5, 5))
        self.v = np.zeros_like(self.u)

    def test_legacy_import(self):
        from modplot import velovect

        self.assertIs(velovect, curved_quiver)

    def test_interpolation_last_cell_and_upper_edge(self):
        a = np.arange(9).reshape(3, 3)
        self.assertEqual(interpgrid(a, 1.5, 1.5), 6)
        self.assertEqual(interpgrid(a, 2, 2), 8)
        assert_allclose(interpgrid(a, np.array([1.5, 2]), np.array([1.5, 2])), [6, 8])

    def test_no_vectors(self):
        for u, options in [(self.v, {}), (self.u * np.nan, {}),
                           (np.ma.masked_all((5, 5)), {}),
                           (self.u, {'start_points': []})]:
            q = curved_quiver(self.ax, self.x, self.x, u, self.v, color=self.u,
                              linewidth=self.u, **options)
            self.fig.canvas.draw()
            self.assertEqual(q.lines.get_segments(), [])
            self.assertEqual(q.lines.get_array().size, 0)
            self.assertEqual(q.arrows.get_paths(), [])
            q.remove()

    def test_mask_and_edge(self):
        u = np.ma.array(self.u, mask=False)
        u[:, 2] = np.ma.masked
        q = curved_quiver(self.ax, self.x, self.x, u, self.v, grains=2,
                          start_points=[[0, 0], [.5, .5], [1, 1]])
        self.fig.canvas.draw()
        # The first shaft stops before missing data. Other seeds are masked
        # or pointing out of the grid, so none gets a misleading head.
        self.assertEqual(len(q.lines.get_segments()), 1)
        self.assertLess(q.lines.get_segments()[0][-1, 0], .5)
        self.assertEqual(q.arrows.get_paths(), [])

    def test_inward_from_upper_corner_ends_on_boundary(self):
        q = curved_quiver(self.ax, self.x, self.x, -self.u, self.v, grains=1,
                          start_points=[[1, 1]])
        self.fig.canvas.draw()
        self.assertEqual(len(q.arrows.get_paths()), 1)
        assert_allclose(q.trajectories[0][[0, -1]], [[1, 1], [0, 1]],
                        atol=1e-12)

    def test_filled_head_covers_shaft_end(self):
        q = curved_quiver(self.ax, self.x, self.x, self.u, self.v, linewidth=3,
                          arrowsize=2, grains=4, start_points=[[.25, .5]])
        for dpi in (72, 300):
            self.fig.set_dpi(dpi)
            self.fig.canvas.draw()
            shaft, = q.lines.get_segments()
            head, = q.arrows.get_paths()
            join = self.ax.transData.transform(shaft[-1])
            tip = self.ax.transData.transform([.5, .5])
            assert_allclose(head.vertices[1], tip)
            self.assertLess(join[0], tip[0])
            for sign in (-1, 1):
                self.assertTrue(head.contains_point(join + [0, sign * 1.5 * dpi / 72]))

    def test_tiny_head_has_no_protruding_shaft(self):
        q = curved_quiver(self.ax, self.x, self.x, self.u, self.v,
                          scale=.04, start_points=[[.4, .5]], color=self.u,
                          linewidth=self.u)
        self.fig.canvas.draw()
        self.assertEqual(q.lines.get_segments(), [])
        head, = q.arrows.get_paths()
        self.assertAlmostEqual(np.ptp(head.vertices[:, 0]), path_length(q))

    def test_grid_roundoff_does_not_truncate_arrows(self):
        for n in (5, 101, 301):
            u = np.ones((2, n))
            q = curved_quiver(self.ax, np.linspace(0, 1, n), [0, 1], u, 0 * u)
            self.assertEqual(len(q.arrows.get_paths()), 14 * 15)
            q.remove()

    def test_descending_mesh_and_variable_styles(self):
        x, y = np.meshgrid([1, .8, 0], [1, .25, 0])
        q = curved_quiver(self.ax, x, y, 1 + y, 0 * y, color=x, linewidth=1 + y,
                          cmap='plasma', start_points=[[.2, .5]], arrowstyle='fancy')
        self.fig.colorbar(q.lines, ax=self.ax)
        self.fig.canvas.draw()
        assert_allclose(q.lines.get_linewidths(), 1.5)
        self.assertAlmostEqual(q.lines.get_array()[0], .2)
        assert_allclose(q.lines.get_colors()[-1], q.arrows.get_facecolors()[0])
        self.assertAlmostEqual(path_length(q), self.ax.bbox.width * .75 / 15)

    def test_key_uses_seed_speed_not_average_along_path(self):
        x, y = np.meshgrid(self.x, self.x)
        # Flow accelerates from 1.25 at the seed to a maximum of 2.
        q = curved_quiver(self.ax, x, y, 1 + x, 0 * y, start_points=[[.25, .5]],
                          scale=1.3, grains=4)
        key = self.ax.quiverkey(q, .5, .9, 1.25, '1.25')
        for width in (7, 4):
            self.fig.set_size_inches(width, 5)
            self.fig.canvas.draw()
            expected = self.ax.bbox.width * 1.3 / 4 * 1.25 / 2
            self.assertAlmostEqual(path_length(q), expected)
            self.assertAlmostEqual(key_length(key), expected)
            tip_x = q.arrows.get_paths()[0].vertices[:, 0].max()
            self.assertAlmostEqual(tip_x - self.ax.transData.transform((.25, .5))[0],
                                   expected)

    def test_short_arrows_and_integer_inputs(self):
        u = np.full((2, 2), 40000, dtype=np.uint16)
        q = curved_quiver(self.ax, [0, 1], [0, 1], u, 0 * u,
                          scale=.01, arrowstyle='fancy', start_points=[[.4, .5]])
        key = self.ax.quiverkey(q, .5, .9, 40000, '40000')
        self.fig.canvas.draw()
        self.assertEqual(len(q.arrows.get_paths()), 1)
        self.assertGreater(path_length(q), 0)
        self.assertAlmostEqual(path_length(q), key_length(key))

    def test_arc_length_in_rectangular_axes(self):
        x, y = np.meshgrid(self.x, self.x)
        q = curved_quiver(self.ax, x, y, .5 - y, x - .5, grains=3,
                          start_points=[[.75, .5]])
        key = self.ax.quiverkey(q, .5, .9, .25, '0.25')
        self.fig.canvas.draw()
        path, = q.trajectories
        self.assertGreater(path[-1, 1], .5)
        assert_allclose(np.hypot(*(path - .5).T), .25, atol=1e-5)
        self.assertAlmostEqual(key_length(key), path_length(q))

    def test_invalid_inputs(self):
        for kw in [dict(start_points=[[2, 0]]), dict(start_points=[0, 1]),
                   dict(grains=0), dict(grains=1.1), dict(scale=np.inf),
                   dict(linewidth=-1), dict(color=np.ones((2, 2)))]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                curved_quiver(self.ax, self.x, self.x, self.u, self.v, **kw)
        for x in [[0], [0, 0], [0, 1, .5], [0, np.nan]]:
            with self.assertRaises(ValueError):
                curved_quiver(self.ax, x, self.x, self.u, self.v)


@unittest.skipIf(ccrs is None, 'Cartopy is optional')
class TestCartopy(unittest.TestCase):
    def setUp(self):
        self.fig = Figure()
        FigureCanvasAgg(self.fig)
        self.source = ccrs.PlateCarree()
        self.u = np.ones((3, 5))

    def test_projected_direction_and_key(self):
        ax = self.fig.add_subplot(projection=ccrs.NorthPolarStereo())
        ax.set_extent([-180, 180, 40, 90], crs=self.source)
        q = curved_quiver(ax, np.linspace(-180, 180, 5), [90, 60, 30],
                          self.u, 0 * self.u, transform=self.source,
                          start_points=[[90, 60]], grains=10)
        key = ax.quiverkey(q, .5, .9, 1, '1')
        self.fig.canvas.draw()
        path, = q.trajectories
        # East at 90E points up on this map and follows a latitude circle.
        self.assertGreater(path[-1, 1], path[0, 1])
        self.assertLess(path[-1, 0], path[0, 0])
        assert_allclose(np.hypot(*path.T), np.hypot(*path[0]), rtol=1e-4)
        self.assertAlmostEqual(path_length(q), key_length(key))

    def test_map_seam_and_hidden_points(self):
        for projection in (ccrs.PlateCarree(), ccrs.Orthographic()):
            self.fig.clear()
            ax = self.fig.add_subplot(projection=projection)
            ax.set_global()
            q = curved_quiver(ax, np.linspace(0, 360, 5), [-60, 0, 60],
                              self.u, 0 * self.u, transform=self.source,
                              start_points=[[176, 0]])
            self.fig.canvas.draw()
            self.assertLess(path_length(q), ax.bbox.width * .02)
            self.assertEqual(q.arrows.get_paths(), [])


if __name__ == '__main__':
    unittest.main()
