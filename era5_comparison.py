"""Compare Matplotlib and curved quivers on two ERA5 wind fields.

See README.md for the necessary ERA5 NetCDF inputs.
"""

import argparse
from pathlib import Path

import cartopy.crs as ccrs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import netCDF4 as nc
import numpy as np
from scipy.ndimage import distance_transform_edt

from modplot import velovect


CRS = ccrs.PlateCarree()
INK = '#102b3d'
SPEED = LinearSegmentedColormap.from_list(
    'wind', ['#f7fbff', '#cdeaf1', '#78c9cf', '#77d2ad',
             '#e6e99e', '#ffc478', '#f4815c'])
SPEED.set_bad('#d5d7d8')


def read_field(path, name, bounds, *, cyclone=False):
    """Read one analysis or average 30 Julys on the ERA5 quarter-degree grid."""
    west, east, south, north = bounds
    with nc.Dataset(path) as ds:
        lon, lat = ds['longitude'][:], ds['latitude'][:]
        ix = (lon >= west) & (lon <= east)
        iy = (lat >= south) & (lat <= north)
        if (not np.array_equal(lon[ix], np.arange(west, east + .25, .25))
                or not np.array_equal(lat[iy], np.arange(north, south - .25, -.25))):
            raise ValueError(f'Expected the full 0.25° ERA5 grid over {bounds}')
        time = ds['valid_time'] if 'valid_time' in ds.variables else ds['time']
        dates = nc.num2date(time[:], time.units)
        if cyclone:
            times = [i for i, d in enumerate(dates)
                     if (d.year, d.month, d.day, d.hour) == (2020, 5, 18, 12)]
            if len(times) != 1:
                raise ValueError('Expected a single analysis for 18 May 2020 at 12 UTC')
        else:
            times = [i for i, d in enumerate(dates)
                     if 1991 <= d.year <= 2020 and d.month == 7]
            if sorted(dates[i].year for i in times) != list(range(1991, 2021)):
                raise ValueError('Expected one July mean per year for 1991–2020')
        if name == 'sp':
            if ds[name].units != 'Pa':
                raise ValueError('Surface pressure must be in Pa')
            data = ds[name][times, iy, ix]
        else:
            level = 'pressure_level' if 'pressure_level' in ds.variables else 'level'
            index, = np.flatnonzero(ds[level][:] == 850)
            data = ds[name][times, index, iy, ix]
        field = np.ma.filled(data.astype(float), np.nan).mean(axis=0)
        return np.asarray(lon[ix]), np.asarray(lat[iy]), field


def load_winds(analysis, u_monthly, v_monthly, pressure):
    # Retain a halo so arrows at the map margins can be integrated fully.
    region = (80, 93, 9, 19)
    x, y, u = read_field(analysis, 'u', region, cyclone=True)
    _, _, v = read_field(analysis, 'v', region, cyclone=True)
    storm = x, y, u, v
    region = (40, 115, -12, 44)
    x, y, u = read_field(u_monthly, 'u', region)
    _, _, v = read_field(v_monthly, 'v', region)
    _, _, sp = read_field(pressure, 'sp', region)
    # Average components before taking the magnitude in row(). Mask places
    # where the pressure level lies below the mean surface.
    below_ground = ~np.isfinite(sp) | (sp < 85000)
    u[below_ground] = v[below_ground] = np.nan
    return storm, (x, y, u, v)


def row(fig, data, bottom, *, storm):
    lon, lat, u, v = data
    speed = np.hypot(u, v)
    if storm:
        title = '(a)  Cyclone Amphan'
        subtitle = 'Bay of Bengal   ·   18 May 2020, 12 UTC'
        extent = (83.25, 89.25, 11.75, 16.25)
        xticks = np.arange(84, 90)
        yticks = np.arange(12, 17)
        dx, dy, vmax, reference = .5, .5, 50, 30
    else:
        title = '(b)  Indian summer monsoon'
        subtitle = 'July mean   ·   1991–2020'
        extent = (47, 103, -6, 36)
        xticks = np.arange(50, 101, 10)
        yticks = np.arange(0, 31, 10)
        dx, dy, vmax, reference = 5, 3.5, 25, 15

    left, right, width, height = .059, .488, .409, .345
    header = bottom + height + .023
    fig.text(left, header, title, size=15, weight='bold', va='center')
    fig.text(.345, header, subtitle, size=11, va='center', color='#43586a')
    axes = []
    for x in [left, right]:
        ax = fig.add_axes([x, bottom, width, height], projection=CRS)
        axes.append(ax)
        ax.set_extent(extent, crs=CRS)
        # Interpolate the shading only. Both sets of arrows start at ERA5 nodes.
        image = ax.imshow(speed, origin='upper', transform=CRS,
                          extent=(lon[0] - .125, lon[-1] + .125,
                                  lat[-1] - .125, lat[0] + .125),
                          vmin=0, vmax=vmax, cmap=SPEED, interpolation='bilinear')
        if not storm:
            ax.coastlines('50m', color='#526476', linewidth=.65)
        ax.set_xticks(xticks, crs=CRS)
        ax.set_yticks(yticks, crs=CRS)
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelleft=x == left, left=x == left, labelsize=9,
                       length=3, width=.65, pad=5)
        ax.spines['geo'].set(linewidth=.65, edgecolor='#607886')
        ax.gridlines(xlocs=xticks, ylocs=yticks, linewidth=.4,
                     color=INK, alpha=.17, linestyle=':')

    bar = fig.colorbar(image, cax=fig.add_axes([.916, bottom, .013, height]),
                       ticks=np.linspace(0, vmax, 6))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, width=.6, length=3)
    bar.set_label('Wind speed (m s$^{-1}$)', size=10, labelpad=6)

    west, east, south, north = extent
    xs, ys = np.meshgrid(np.arange(west + dx / 2, east, dx),
                         np.arange(south + dy / 2, north, dy))
    if not storm:
        xs[::2] += 1
        xs[1::2] -= 1
    i = np.searchsorted(lon, xs)
    j = np.searchsorted(-lat, -ys)
    np.testing.assert_array_equal(xs, lon[i])
    np.testing.assert_array_equal(ys, lat[j])
    valid = np.isfinite(speed[j, i])
    if not storm:
        # Leave six grid cells between the seeds and high terrain so that
        # both methods have space to draw complete arrows.
        valid &= distance_transform_edt(np.isfinite(speed))[j, i] > 6
    xs, ys, i, j = (a[valid] for a in (xs, ys, i, j))
    straight = axes[0].quiver(xs, ys, u[j, i], v[j, i], transform=CRS, color=INK)
    # Matplotlib computes its default scale and width only on first draw.
    fig.canvas.draw()
    width_pt = straight.width * axes[0].bbox.width * 72 / fig.dpi
    curved = velovect(axes[1], lon, lat, u, v, color=INK, transform=CRS,
                      grains=1, scale=np.nanmax(speed) / straight.scale,
                      start_points=np.column_stack((xs, ys)),
                      linewidth=width_pt, arrowsize=width_pt * .94)
    key = axes[1].quiverkey(curved, .806, header, reference,
                            f'{reference} m s$^{{-1}}$', labelpos='E',
                            coordinates='figure', labelsep=.08, fontproperties={'size': 11})
    fig.canvas.draw()
    # Check the actual key and all curved paths against the default scale.
    key_path = key.vector.get_transform().transform(key.vector.get_paths()[0].vertices)
    np.testing.assert_allclose(np.ptp(key_path[:, 0]),
                               reference * axes[0].bbox.width / straight.scale)
    paths = curved.lines.get_segments()
    lengths = [np.linalg.norm(np.diff(axes[1].transData.transform(p), axis=0),
                              axis=1).sum() for p in paths]
    np.testing.assert_allclose(lengths, speed[j, i] * axes[0].bbox.width / straight.scale,
                               rtol=1e-6)
    print(f'{title}: {len(xs)} seeds, {len(curved.arrows.get_paths())} complete '
          f'curves, maximum {np.nanmax(speed):.2f} m/s')


def plot(storm, monsoon):
    """Return the paired comparison with a shared key for each row."""
    fig = plt.figure(figsize=(13, 13 * .409 * .75 / .345))
    fig.text(.059, .955, '850 hPa winds', size=22, weight='bold', va='center')
    fig.text(.96, .955, 'ERA5   /   0.25° grid', size=12, color='#43586a',
             ha='right', va='center')
    for x, text in [(.2635, 'Matplotlib quiver'), (.6925, 'Curved quivers')]:
        fig.text(x, .903, text, size=15, weight='semibold', ha='center')
    row(fig, storm, .506, storm=True)
    row(fig, monsoon, .067, storm=False)
    fig.text(.059, .014, 'Arrows start at the same grid points in each pair. '
             'Curved arrow length is measured along the path.', size=9, color='#43586a')
    fig.text(.96, .014, 'Grey indicates mean surface pressure below 850 hPa.', size=9,
             color='#43586a', ha='right')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('analysis', 'u_monthly', 'v_monthly', 'pressure', 'output_dir'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = load_winds(args.analysis, args.u_monthly, args.v_monthly, args.pressure)
    with plt.rc_context({'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42}):
        fig = plot(*data)
        args.output_dir.mkdir(exist_ok=True, parents=True)
        for ext in ['png', 'pdf']:
            fig.savefig(args.output_dir / f'curved_quivers_era5_850hPa.{ext}', dpi=300)


if __name__ == '__main__':
    main()
