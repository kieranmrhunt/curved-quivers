# Curved quivers

`curved_quiver` draws short streamlines with lengths proportional to vector
speed. It requires NumPy and Matplotlib. Run `python wrapper.py` to compare
curved arrows, straight arrows and streamlines on a rotating field.

```python
import matplotlib.pyplot as plt
import numpy as np
from curved_quivers import curved_quiver

x = y = np.linspace(-3, 3, 101)
X, Y = np.meshgrid(x, y)
fig, ax = plt.subplots()
ax.set(aspect='equal', ylim=(-3, 3.75))
q = curved_quiver(ax, x, y, -Y, X, grains=15, scale=1.3, color=np.hypot(X, Y))
ax.quiverkey(q, .45, .945, 2, '2 units', labelpos='E')
fig.colorbar(q.lines, ax=ax, label='Speed')
plt.show()
```

For standalone use, copy `curved_quivers.py` alongside your script. Existing
scripts using `from modplot import velovect` still work when both modules
are present. The arguments and return value are unchanged.

## Reading the key

Compare the **arc length** of an arrow, from its starting point to its tip,
with the straight key. The length represents the speed at that starting point.
The direction follows the local vector field along the curve. Resizing the
plot or changing its aspect ratio preserves the length comparison.

```text
arc length = axes width × (scale / grains) × (starting speed / maximum grid speed)
```

The key takes a speed in the same units as `u` and `v`. For example, if the
maximum speed is 20 m/s, `scale=1` and `grains=10`, a 10 m/s key spans 5%
of the axes width. Fields with different maxima have different scales. To
compare panels directly, keep `scale / (grains * maximum_speed)` and the axes
width the same across panels.

Earlier versions averaged speeds along the curve and rounded lengths to
integration steps. The new scaling can change existing plots. Default seeds
now sit at the centres of a `grains` by `grains` grid. Pass `start_points` as
an array of shape `(N, 2)` to set their locations. `grains` still sets the
length scale when supplying seeds.

## Grids and missing data

- Supply strictly increasing or decreasing 1-D coordinates, or a rectilinear
  `np.meshgrid`. Components must have shape `(len(y), len(x))` for 1-D inputs.
  Curvilinear grids need regridding first.
- Zero-speed, masked and non-finite starting vectors are skipped. A shaft
  that stops early at the data boundary, a mask or a projection seam has
  no arrowhead. Only complete arrows should be measured against the key.
- `color` and `linewidth` each accept a constant or a grid shaped like `u`.
  Gridded values vary along the path. Use `q.lines` for a colorbar and
  `q.arrows` to access the arrowhead collection.
- Filled arrowheads cover the ends of the shafts. To measure a full path
  including the tip, use `q.trajectories` after drawing. These centreline
  arrays are in axes data coordinates. Apply `ax.transData.transform` to
  measure their arc lengths in display units.

## Cartopy

Pass the grid's source CRS as `transform`. The axes projection sets the
display projection. Coordinates and any explicit seeds stay in the source
CRS. This example needs Cartopy and uses no downloaded map features.

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from curved_quivers import curved_quiver

lon = np.linspace(-180, 180, 181)
lat = np.linspace(85, 45, 41)
u = 20 * np.cos(np.deg2rad(lat[:, None])) * np.ones_like(lon)
v = np.zeros_like(u)

source = ccrs.PlateCarree()
fig, ax = plt.subplots(subplot_kw={'projection': ccrs.NorthPolarStereo()})
ax.set_extent([-180, 180, 30, 90], crs=source)
ax.gridlines()
q = curved_quiver(ax, lon, lat, u, v, transform=source, grains=16, scale=1.4)
ax.quiverkey(q, .17, .93, 10, '10 m/s', labelpos='E')
plt.show()
```

Components give directions along the source grid axes. The integrator
follows those directions in source coordinates and projects the resulting
paths. It does not calculate geodesic trajectories. Without `transform`,
coordinates are interpreted in the axes'
own data system. Paths stop at the input grid edges even on global maps.

## Reproducing the ERA5 comparison

`era5_comparison.py` compares the default Matplotlib arrows with curved
arrows at the same locations. The script reads the scale chosen by
`ax.quiver` separately for each case and checks the displayed arc lengths
and keys against it. The example also needs Cartopy, SciPy and netCDF4.

```sh
python era5_comparison.py analysis.nc monthly_u.nc monthly_v.nc monthly_sp.nc figures
```

Use NetCDF files from the Copernicus Climate Data Store on the 0.25° grid
with latitude decreasing north to south. Larger domains are fine.

- For [Cyclone Amphan](https://www.pib.gov.in/PressReleasePage.aspx?PRID=1624992),
  supply [ERA5 hourly pressure-level winds](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels)
  (`u` and `v` at 850 hPa) in the first file. Include 18 May 2020 at 12 UTC
  and cover 77–93°E, 8–21°N.
- For the monsoon, supply [monthly pressure-level winds](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels-monthly-means)
  (`u` and `v` at 850 hPa) and [monthly surface pressure](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means)
  (`sp` in Pa) for July in each year from 1991 through 2020. Cover
  40–115°E, 12°S–44°N. If both components share one file, pass it twice.

The script shades the magnitude of the July mean wind vector and masks
locations with mean surface pressure below 850 hPa in the monsoon panels.
It saves the four-panel comparison in PNG and PDF formats.

## Tests

Run `python -m unittest -v`. The map tests skip automatically when Cartopy
is unavailable.
