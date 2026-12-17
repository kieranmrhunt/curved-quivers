"""Curved quivers for rectilinear 2-D vector fields."""

from numbers import Real

import matplotlib as mpl
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import Normalize, is_color_like
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path
from matplotlib.quiver import Quiver
from matplotlib.transforms import Affine2D, IdentityTransform
import numpy as np


def _floats(a):
    """Convert integers before doing arithmetic and preserve missing values."""
    return np.ma.asarray(a, dtype=float).filled(np.nan)


def _axis(a, name):
    a = _floats(a)
    if a.ndim == 2 and a.size:
        line = a[0] if name == 'x' else a[:, 0]
        if not np.allclose(a, line if name == 'x' else line[:, None]):
            raise ValueError(f"'{name}' must form a rectilinear meshgrid")
        a = line
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all():
        raise ValueError(f"'{name}' must contain at least two finite coordinates")
    if not (np.all(np.diff(a) > 0) or np.all(np.diff(a) < 0)):
        raise ValueError(f"'{name}' must be strictly monotonic")
    return a.copy()


def interpgrid(a, xi, yi):
    """Bilinear interpolation at fractional (column, row) grid indices."""
    ny, nx = a.shape[:2]
    x = np.clip(np.floor(xi).astype(int), 0, nx - 2)
    y = np.clip(np.floor(yi).astype(int), 0, ny - 2)
    tx, ty = xi - x, yi - y
    if a.ndim == 3:
        tx, ty = tx[..., None], ty[..., None]

    def lerp(left, right, t):
        # A missing neighbour with zero weight must not mask a valid node.
        return np.where(t == 0, left, np.where(t == 1, right,
                        left * (1 - t) + right * t))

    return lerp(lerp(a[y, x], a[y, x + 1], tx),
                lerp(a[y + 1, x], a[y + 1, x + 1], tx), ty)


class _Field:
    def __init__(self, x, y, u, v, color, linewidth):
        self.x, self.y = _axis(x, 'x'), _axis(y, 'y')
        shape = (self.y.size, self.x.size)
        for a in (x, y):
            if np.ndim(a) == 2 and np.shape(a) != shape:
                raise ValueError(f"Coordinate meshgrids must have shape {shape}")
        arrays = []
        for name, a in [('u', u), ('v', v), ('color', color),
                        ('linewidth', linewidth)]:
            if a is None and name in ('color', 'linewidth'):
                continue
            a = _floats(a)
            if a.shape != shape:
                raise ValueError(f"'{name}' must have shape {shape}")
            arrays.append(a)
        self.values = np.stack(arrays, axis=-1)
        if self.x[0] > self.x[-1]:
            self.x, self.values = self.x[::-1], self.values[:, ::-1]
        if self.y[0] > self.y[-1]:
            self.y, self.values = self.y[::-1], self.values[::-1]
        self.values[~np.isfinite(self.values)] = np.nan
        speed = np.hypot(self.values[..., 0], self.values[..., 1])
        self.maxspeed = np.max(speed, where=np.isfinite(speed), initial=0.)
        self.low = np.array([self.x[0], self.y[0]])
        self.high = np.array([self.x[-1], self.y[-1]])
        self.indices = np.arange(self.x.size), np.arange(self.y.size)

    def seeds(self, start_points, grains):
        if start_points is None:
            # Cell centres also give a useful seed for grains=1.
            f = (np.arange(grains) + .5) / grains
            x, y = self.low[:, None] + (self.high - self.low)[:, None] * f
            return np.column_stack((np.tile(x, grains), np.repeat(y, grains)))
        points = _floats(start_points)
        if points.shape == (0,):
            return np.empty((0, 2))
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("'start_points' must have shape (N, 2)")
        if not np.all((points >= self.low) & (points <= self.high)):
            raise ValueError("Starting point outside of data boundaries")
        return points.copy()

    def sample(self, points):
        i = np.interp(points[:, 0], self.x, self.indices[0])
        j = np.interp(points[:, 1], self.y, self.indices[1])
        return interpgrid(self.values, i, j)

    def step(self, points, uv):
        """Resolve curvature and never step across an entire grid cell."""
        distances = []
        for axis, p, v in zip((self.x, self.y), points.T, uv.T):
            # Aim no farther than the middle of the next cell. Stopping
            # exactly on every grid line creates zero-length steps when
            # the preceding step lands within roundoff of that line.
            left = np.searchsorted(axis, p, side='right') - 1
            right = np.searchsorted(axis, p, side='left')
            i = np.where(v > 0, right, left)
            j = (i + np.where(v > 0, 1, -1)).clip(0, len(axis) - 1)
            distances.append(abs(axis[i] - p) + .5 * abs(axis[j] - axis[i]))
        limit = np.minimum(np.column_stack(distances), (self.high - self.low) / 300)
        with np.errstate(divide='ignore', invalid='ignore'):
            direction = uv / np.max(abs(uv), axis=1, keepdims=True)
            dt = np.where(direction == 0, np.inf, limit / abs(direction))
            step = direction * dt.min(axis=1, keepdims=True)
            return np.where(np.isfinite(step), step, 0.)


def _trace(field, seeds, transform, lengths):
    """Trace active seeds together, measuring arc length in display units.

    Integrate in the *source* coordinate system. Projecting both endpoints
    of each step also rotates the tangent, including on a Cartopy GeoAxes.
    """
    active = np.flatnonzero(np.isfinite(lengths) & (lengths > 0))
    points = seeds[active]
    remaining = lengths[active]
    display = transform.transform(points)
    values = field.sample(points)
    segments, samples, owners, ends = [], [], [], []

    # Bound work even on closed orbits or near projection singularities.
    for _ in range(max(1200, 4 * max(field.values.shape[:2]))):
        if not active.size:
            break
        uv = values[:, :2]
        delta = field.step(points, uv)
        mid = field.sample(points + .5 * delta)
        # Midpoint RK2. Stop at stagnation points, masks and reversals.
        step = field.step(points, mid[:, :2])
        trial = np.clip(points + step, field.low, field.high)
        trial_values = field.sample(trial)
        projected = transform.transform(trial)
        with np.errstate(invalid='ignore'):
            diff = projected - display
            size = np.hypot(*diff.T)
            valid = (np.isfinite(size) & (size > 0)
                     & np.isfinite(mid).all(axis=1)
                     & np.isfinite(trial_values).all(axis=1)
                     & ((delta * step).sum(axis=1) > 0))
            if not transform.is_affine:
                # Across a map seam one half of a tiny step jumps by almost
                # the entire map width. Never draw a chord over the seam.
                half = transform.transform((points + trial) / 2)
                error = np.hypot(*(half - (display + projected) / 2).T)
                valid &= error < .4 * size
        if not valid.any():
            break

        # Take the exact fractional final step, including sub-step arrows.
        # Accumulated roundoff at the boundary must not drop the head or
        # leave a near-zero last segment with an unreliable tangent.
        done = size >= remaining - 1e-12 * lengths[active]
        fraction = np.minimum(1., remaining[valid] / size[valid])
        end = display[valid] + diff[valid] * fraction[:, None]
        segments.append(np.stack((display[valid], end), axis=1))
        samples.append(values[valid])
        owners.append(active[valid])
        ends.append(done[valid])
        keep = valid & ~done
        points, display = trial[keep], projected[keep]
        values = trial_values[keep]
        active = active[keep]
        remaining = remaining[keep] - size[keep]

    if not segments:
        return (np.empty((0, 2, 2)), np.empty((0, field.values.shape[2])),
                np.empty(0, dtype=int), np.empty(0, dtype=bool))
    # Keep each path's segments contiguous, in the original seed order.
    owners = np.concatenate(owners)
    order = np.argsort(owners, kind='stable')
    return (np.concatenate(segments)[order], np.concatenate(samples)[order],
            owners[order], np.concatenate(ends)[order])


def _shaft(path, inset):
    """Cut a display-space polyline by arc length, starting at its tip."""
    if inset <= 0:
        return path
    backwards = path[::-1]
    distance = np.r_[0., np.cumsum(np.hypot(*np.diff(backwards, axis=0).T))]
    if inset >= distance[-1]:
        return path[:1]
    i = np.searchsorted(distance, inset)
    fraction = (inset - distance[i - 1]) / (distance[i] - distance[i - 1])
    join = backwards[i - 1] + fraction * (backwards[i] - backwards[i - 1])
    return np.vstack((path[:-i], join))


class StreamplotSet(Quiver):
    """Curved field artist with the standard Matplotlib Quiver scale contract."""

    def __init__(self, axes, field, seeds, transform, scale, grains, color,
                 linewidth, cmap, norm, arrowsize, arrowstyle, zorder):
        self._field = field
        self._seeds = seeds
        self._source = transform
        self._multicolor = color is None
        self._variable_width = linewidth is None
        self._arrowsize = arrowsize
        # Use the real Quiver implementation for Axes.quiverkey. A width
        # in inches keeps the key shaft thickness in points on resize.
        width = mpl.rcParams['lines.linewidth'] if linewidth is None else linewidth
        width = max(width, .01)
        head = 4 * arrowsize / width
        uv = field.sample(seeds)[:, :2]
        super().__init__(axes, *seeds.T, *uv.T, transform=transform,
                         scale=(field.maxspeed or 1.) * grains / scale,
                         scale_units='width', units='inches',
                         width=width / 72, minlength=0, headwidth=head,
                         headlength=head, headaxislength=head,
                         color='black' if color is None else color, zorder=zorder)
        self._speed = np.hypot(*uv.T)
        # Make one template in points. A zero stroke puts the tip exactly
        # at the endpoint; resizing this path also handles tiny 'fancy' heads.
        template = FancyArrowPatch(
            (-6, 0), (0, 0), arrowstyle=arrowstyle, mutation_scale=10,
            linewidth=0, shrinkA=0, shrinkB=0)
        self._head = template.get_path()
        self._filled = self._head.codes is not None and Path.CLOSEPOLY in self._head.codes
        style = template.get_arrowstyle()
        self._inset = 0.
        self._span = 6.
        if self._filled and getattr(style, 'fillend', True):
            if isinstance(style, mpl.patches.ArrowStyle.CurveFilledB):
                # Keep just the triangle, dropping the template's line.
                start = np.flatnonzero(self._head.codes == Path.MOVETO)[-1]
                self._head = Path(self._head.vertices[start:], self._head.codes[start:])
                self.headlength = self.headaxislength = 10 * style.head_length * arrowsize / width
                self.headwidth = 20 * style.head_width * arrowsize / width
            self._span = -self._head.vertices[:, 0].min()
            self._inset = .75 * getattr(style, 'head_length', .6) * 10
        self.lines = LineCollection([], transform=axes.transData, zorder=zorder,
                                    linewidths=linewidth, capstyle='butt')
        if self._multicolor:
            self.lines.set_cmap(cmap)
            self.lines.set_norm(norm)
        else:
            self.lines.set_color(color)
        self.arrows = PatchCollection([], transform=IdentityTransform(),
                                       zorder=zorder)
        for collection in (self.lines, self.arrows):
            collection.set_figure(axes.figure)
            collection.axes = axes
            collection.set_clip_path(axes.patch)

    def _update_paths(self, pixels_per_point):
        lengths = self._speed / self.scale * self.axes.bbox.width
        segments, values, owners, ends = _trace(
            self._field, self._seeds, self._source, lengths)
        to_data = self.axes.transData.inverted().transform
        self.trajectories = []
        shafts, heads, head_indices = [], [], []
        visible = np.zeros(len(segments), dtype=bool)
        boundaries = np.r_[0, np.flatnonzero(np.diff(owners)) + 1, len(owners)]
        for first, stop in zip(boundaries[:-1], boundaries[1:]):
            if first == stop:
                continue
            path = np.vstack((segments[first, 0], segments[first:stop, 1]))
            self.trajectories.append(to_data(path))
            if ends[stop - 1]:
                # A full-width line reaching the tip sticks out through
                # both sides of a tapered head. Join it inside the head,
                # orienting the head along the chord from join to tip.
                tip = path[-1]
                length = lengths[owners[first]]
                size = self._arrowsize * pixels_per_point
                if not self._inset:
                    size = min(size, length / self._span)
                elif length <= size * self._span:
                    path = path[:1]  # A short arrow consists of the head alone.
                    size = np.hypot(*(tip - path[0])) / self._span
                else:
                    path = _shaft(path, size * self._inset)
                join = path[-1] if self._inset else path[-2]
                dx, dy = tip - join
                tr = Affine2D().scale(size).rotate(np.arctan2(dy, dx)).translate(*tip)
                heads.append(PathPatch(self._head, transform=tr))
                head_indices.append(first + max(0, len(path) - 2))
            if len(path) > 1:
                data = to_data(path)
                if self._variable_width or self._multicolor:
                    shafts.extend(np.stack((data[:-1], data[1:]), axis=1))
                    visible[first:first + len(path) - 1] = True
                else:
                    shafts.append(data)

        self.lines.set_segments(shafts)
        if self._variable_width:
            self.lines.set_linewidth(values[visible, -1])
        if self._multicolor:
            self.lines.set_array(values[visible, 2])
            colors = self.lines.to_rgba(values[head_indices, 2])
        else:
            colors = self.lines.get_colors()
        self.arrows.set_paths(heads)
        self.arrows.set_color(colors)
        # Open heads (e.g. '->') need a stroke. Filled heads need no
        # outline, which would extend beyond the scaled length.
        widths = values[head_indices, -1] if self._variable_width else self.lines.get_linewidth()
        self.arrows.set_linewidth(0 if self._filled else widths)
        if not self._filled:
            self.arrows.set_facecolor('none')

    def draw(self, renderer):
        if not self.get_visible():
            return
        # Layout, aspect, DPI and map extent can all change after curved_quiver().
        self._update_paths(renderer.points_to_pixels(1))
        self.lines.draw(renderer)
        self.arrows.draw(renderer)
        self.stale = False


def curved_quiver(axes, x, y, u, v, linewidth=None, color=None,
                  cmap=None, norm=None, arrowsize=1, arrowstyle='-|>',
                  transform=None, zorder=None, start_points=None,
                  scale=1.0, grains=15):
    """Plot curved arrows and return a handle suitable for ax.quiverkey.

    x and y are strictly monotonic coordinate vectors or rectilinear
    meshgrids. u and v have shape (ny, nx) and give the components along
    the source grid axes. Non-finite and masked vectors terminate a path.
    On Cartopy GeoAxes, pass the source CRS as transform.

    grains sets the number of starting points along each axis. Override
    them with an (N, 2) array of start_points in source coordinates.
    The largest grid speed corresponds to an arc length of scale / grains
    times the axes width. Other lengths are proportional to speed at the
    seed. Paths truncated by a boundary or mask have no arrowhead.

    color and linewidth may be scalars or arrays shaped like u. cmap and
    norm apply to color arrays. arrowsize scales the Matplotlib arrowstyle.
    The returned artist exposes lines (a LineCollection for colorbars) and
    arrows (a PatchCollection of heads). Use trajectories for the complete
    centreline paths in axes data coordinates, including the tips. All
    three are updated at draw time.
    """
    if not isinstance(grains, (int, np.integer)) or grains < 1:
        raise ValueError("'grains' must be a positive integer")
    for name, value in [('scale', scale), ('arrowsize', arrowsize)]:
        if not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"'{name}' must be positive and finite")
    if transform is None:
        transform = axes.transData
    elif hasattr(transform, '_as_mpl_transform'):
        transform = transform._as_mpl_transform(axes)
    if zorder is None:
        zorder = mpl.lines.Line2D.zorder
    if color is None:
        color = axes._get_lines.get_next_color()
    if linewidth is None:
        linewidth = mpl.rcParams['lines.linewidth']
    if np.ndim(linewidth) == 0 and not np.isfinite(float(linewidth)):
        raise ValueError("Scalar 'linewidth' must be finite")
    if np.any(np.ma.asarray(linewidth) < 0):
        raise ValueError("'linewidth' cannot be negative")

    color_grid = None if is_color_like(color) else color
    width_grid = None if np.ndim(linewidth) == 0 else linewidth
    field = _Field(x, y, u, v, color_grid, width_grid)
    seeds = field.seeds(start_points, grains)
    if color_grid is not None:
        color = None
        if norm is None:
            norm = Normalize()
        norm.autoscale_None(np.ma.masked_invalid(field.values[..., 2]))
    if width_grid is not None:
        linewidth = None

    result = StreamplotSet(axes, field, seeds, transform, scale, grains, color,
                           linewidth, cmap, norm, arrowsize, arrowstyle, zorder)
    axes.add_artist(result)
    # Autoscale from the input grid, even for an entirely calm field.
    if transform.contains_branch(axes.transData):
        if transform is axes.transData:
            bounds = np.stack((field.low, field.high))
        else:
            grid = np.column_stack([a.ravel() for a in np.meshgrid(field.x, field.y)])
            bounds = (transform - axes.transData).transform(grid)
            bounds = bounds[np.isfinite(bounds).all(axis=1)]
        if bounds.size:
            axes.update_datalim(bounds)
            result.sticky_edges.x[:] = [bounds[:, 0].min(), bounds[:, 0].max()]
            result.sticky_edges.y[:] = [bounds[:, 1].min(), bounds[:, 1].max()]
            axes.autoscale_view()
    result._update_paths(axes.figure.dpi / 72)
    return result
