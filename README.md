**This repo is just for internal CRS usage**


This package replicates the 4MOST Cosmology Redshift Survey target selection and test systematics.
The reference paper for this package is: https://doi.org/10.1093/mnras/staf2116

# To install 
```bash
git clone https://github.com/4most-crs/4MOST_CRS_tools.git 
cd 4MOST_CRS_tools
python -m pip install -e . --user
```

# Sky maps and survey footprints: `CRStools/skymap.py`

Mollweide footprint plots and footprint masks, separate from `utils.py`. The
showcase notebook is `CRStools/skymap_showcase.ipynb`.

```python
from CRStools import skymap as sm
fig, ax = sm.skymap_axes()
ax, handles, labels, _ = sm.plot_moll(ax=ax, rot=100, galactic_disc=True, lsst_fp=True,
                                      full_crs_fp=True, desi_footprint=True,
                                      euclid_fp='full', fill_scale=0.6)
fig.legend(handles, labels, loc='outside lower center', ncol=4)

sm.in_polygon(ra, dec, ['full_crs_ngc_footprint.npy', 'full_crs_sgc_footprint.npy'])
sm.in_lsst(ra, dec, regions='wfd')
```

* **LSST.** `mask_fp/lsst_footprint_rubin_nside128.fits` is the Rubin scheduler's footprint
  (`rubin_scheduler.scheduler.utils.get_current_footprint`), with one region code per pixel. It was
  written by `scripts/make_lsst_footprint.py`; rerun that script when Rubin updates its footprint.
  `lsst_regions='wfd'` keeps only the Wide-Fast-Deep regions.
* **Euclid.** `mask_fp/euclid_wide_dr_nside512.npz` holds the Wide Survey DR1–3 coverage.
  `euclid_fp='full'` draws the whole footprint (union of DR1–3), `'dr'` each release in its own
  colour, `1`/`2`/`3` the area up to that release; `euclid_outline` turns the boundary on or off.
  `euclid_footprint()` and `in_euclid()` give the mask.
* **Gaia stars.** `stardens=True` (off by default) adds the Milky Way as a soft grey background: the
  Gaia stellar density (`STARDENS` in `data/pixweight-dr10-128-new.fits`), smoothed by 1 deg, fading in
  on a log scale over `stardens_range=(3000, 50000)` stars/deg2.
* **Opacity.** `fill_scale=0.5` halves the opacity of every filled footprint;
  `fill_alpha={'LSST': 0.2}` sets single ones (defaults in `skymap.FILL_ALPHA`).
* **Polygon centres.** The `mask_fp/*.npy` polygons are stored in map coordinates for a centre RA
  that differs between files (0°, 110° or 115°). `skymap.POLYGON_CENTRES` records the centre of
  each file, and every function uses it. When adding a polygon (see `polygon_from_healpix` and
  `polygon_from_radec_box`), add its `ra_center` to that table.
* plotastro sets the style if it is installed; the module also works without it.
