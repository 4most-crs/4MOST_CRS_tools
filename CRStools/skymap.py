"""Sky-map tools: Mollweide footprint plots and survey masks.

New home of the plotting code from ``plot_foorprint_with_surveys.ipynb`` and
of the polygon-making notebooks, kept apart from ``utils.py`` (which is left
untouched). Nothing here imports ``utils``.

    from CRStools import skymap          # or `import skymap` from CRStools/
    fig, ax = skymap.skymap_axes()
    ax, handles, labels, _ = skymap.plot_moll(ax=ax, rot=100, lsst_fp=True,
                                              full_crs_fp=True, desi_footprint=True)

Coordinates
-----------
Map coordinates are radians: x = -(RA - rot) wrapped to [-pi, pi) (East to
the left), y = Dec. Polygons in ``mask_fp/*.npy`` are stored in the same way
for some centre RA; that centre is not stored in the file, and the files were
made with different centres. ``POLYGON_CENTRES`` lists the centre of every
polygon file, each checked against independent data (target catalogues,
published field boundaries, the Euclid and ACT HEALPix maps), and every
function here uses it, so a polygon is always drawn where it belongs whatever
``rot`` is. A polygon missing from the table raises an error rather than
being guessed.

HEALPix footprints
------------------
LSST: ``lsst_footprint_rubin_nside128.fits``, written by
``scripts/make_lsst_footprint.py`` from the Rubin scheduler's own footprint
(``rubin_scheduler.scheduler.utils.get_current_footprint``): one region code
per pixel, names in ``LSST_REGIONS``.
Euclid: ``euclid_wide_dr_nside512.npz``, the fractional coverage of the Wide
Survey DR1, DR2 and DR3 (nested ordering, stored as uint8 in units of 1/24).
"""
from pathlib import Path as _P
import warnings

import astropy.units as u
import healpy as hp
import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from matplotlib.patches import Patch, Polygon
from matplotlib.path import Path

try:
    import plotastro as pa
except ImportError:          # plotastro only sets the style; everything works without it
    pa = None

MASK_DIR = _P(__file__).resolve().parent / 'mask_fp'
DATA_DIR = _P(__file__).resolve().parent / 'data'
# Gaia stellar density (STARDENS, stars/deg2, HEALPix NESTED nside 128, full sky),
# from the Legacy Surveys DR10 pixweight map.
STARDENS_FILE = 'pixweight-dr10-128-new.fits'

# Centre RA [deg] each polygon file was saved with (see module docstring).
POLYGON_CENTRES = {
    'qso_dr10_sgc_poly.npy': 0,
    'qso_sgc_poly.npy': 0,
    'atlas_ngc_poly.npy': 115,
    'atlas_sgc_poly.npy': 115,
    'full_crs_ngc_footprint.npy': 115,
    'full_crs_sgc_footprint.npy': 115,
    '4most_ngc_newfootprint.npy': 115,
    '4most_ngc_newfootprint_cut_dec20.npy': 115,
    '4most_sgc_newfootprint.npy': 115,
    '4most_sgc_oldfootprint.npy': 115,
    'act_dr6_ngc_footprint.npy': 115,
    'act_dr6_sgc_footprint.npy': 115,
    'SPT-3G.npy': 110,
    'WAVES_wide_NGC.npy': 110,
    'WAVES_wide_SGC.npy': 110,
    'WAVES_ddf_WD01.npy': 110,
    'WAVES_ddf_WD02.npy': 110,
    'WAVES_ddf_WD03.npy': 110,
    'WAVES_ddf_WD10.npy': 110,
    'euclid_ngc_high_footprint.npy': 110,
    'euclid_ngc_low_footprint.npy': 110,
    'euclid_sgc_high_footprint.npy': 110,
    'euclid_sgc_low_footprint.npy': 110,
}

LSST_FILE = 'lsst_footprint_rubin_nside128.fits'
# Regions of the Rubin footprint; the code in the map is the index + 1 (0 = not observed).
LSST_REGIONS = ('lowdust', 'euclid_overlap', 'virgo', 'bulgy', 'LMC_SMC',
                'nes', 'dusty_plane', 'scp')
# The Wide-Fast-Deep part, as Rubin's metrics define it; the rest (North Ecliptic Spur,
# Galactic plane, South Celestial Pole) gets fewer visits.
LSST_WFD = ('lowdust', 'euclid_overlap', 'virgo', 'bulgy', 'LMC_SMC')
# NB: Rubin's 'euclid_overlap' is NOT the LSST-Euclid overlap. It is a ~90 deg2 extension of
# the WFD south of Dec -70 (the low-dust limit), added so the WFD reaches Euclid's southern
# area. For the area both surveys cover, use `lsst_euclid_overlap` / plot_moll(lsst_euclid_fp=...).

EUCLID_FILE = 'euclid_wide_dr_nside512.npz'

_C = pa.COLORS if pa is not None else {
    'blue': '#377eb8', 'orange': '#ff7f00', 'green': '#4daf4a', 'pink': '#f781bf', 'purple': '#984ea3',
    'red': '#e41a1c', 'lightblue': '#a2c8ec', 'lightorange': '#ffbc79'}
COLORS_SURVEY = {
    'CRS': 'darkblue',
    'DESI': _C['lightblue'],
    'DESI_ext': _C['lightblue'],
    'DES': _C['pink'],
    # Euclid full footprint = the DR3 look (same area): pastel green fill, dark green boundary
    'euclid': '#ccebc5', 'euclid_edge': '#1b7837',
    # Euclid data releases (euclid_fp='dr'): pastel fills, dark outlines (unlike ACT red / SPT blue)
    'euclid_dr1': '#fbb4ae', 'euclid_dr2': '#b3cde3', 'euclid_dr3': '#ccebc5',
    'euclid_dr1_edge': '#b2182b', 'euclid_dr2_edge': '#2166ac', 'euclid_dr3_edge': '#1b7837',
    'LSST': _C['lightorange'],
    'LSST_edge': _C['orange'],
    'LSST_euclid': '#1f9e89', 'LSST_euclid_edge': '#0b5e52',
    'qso': _C['pink'],
    'qso_atlas': _C['purple'],
    'qso_dr10': _C['red'],
    'waves': _C['purple'],
    'fourhs': 'olivedrab',
    'SPT3G': _C['blue'],
    'act': _C['red'],
}

# Default opacity of each filled footprint in plot_moll; change one with
# plot_moll(fill_alpha={'LSST': 0.2}) or all at once with plot_moll(fill_scale=0.5).
FILL_ALPHA = {
    'LSST': 0.2,
    'LSST_euclid': 0.5,
    'euclid': 0.6,
    'euclid_dr': 0.6,
    'CRS': 0.1,
    'waves': 0.2,
    'act': 0.05,
    'SPT3G': 0.15,
    'qso_atlas': 0.15,
    'qso_dr10': 0.15,
    'qso': 0.15,
    'galactic_disc': 0.2,
}


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------

def wrap(x):
    """Angles [rad] wrapped to [-pi, pi)."""
    return np.remainder(np.asarray(x, dtype=float) + np.pi, 2 * np.pi) - np.pi


def projection_ra(ra, ra_center=0):
    """RA [deg] -> map x [rad] on a map centred on `ra_center`, East to the left."""
    return -wrap(np.radians(np.asarray(ra, dtype=float) - ra_center))


def projection_dec(dec):
    """Dec [deg] -> map y [rad]."""
    return np.radians(np.asarray(dec, dtype=float))


def unprojection_ra(x, ra_center=0):
    """Inverse of `projection_ra`: map x [rad] -> RA [deg] in [0, 360)."""
    return np.remainder(ra_center - np.degrees(np.asarray(x, dtype=float)), 360)


def recentre(x, ra_from, ra_to):
    """Map x [rad] of a map centred on `ra_from` -> x on a map centred on `ra_to`."""
    return wrap(np.asarray(x, dtype=float) + np.radians(ra_to - ra_from))


# ---------------------------------------------------------------------------
# polygons
# ---------------------------------------------------------------------------

def polygon_centre(name):
    """Centre RA the polygon file `name` was saved with (see POLYGON_CENTRES)."""
    name = _P(name).name
    if name not in POLYGON_CENTRES:
        raise KeyError(f'{name}: stored centre unknown. Add it to skymap.POLYGON_CENTRES '
                       '(the ra_center used when the file was made).')
    return POLYGON_CENTRES[name]


def load_polygon(name, rot=None, mask_dir=None, ra_center=None):
    """Vertices (x, y) [rad] of a polygon file, re-centred on `rot`.

    `name` is a file in `mask_dir` (default ``mask_fp/``) or a path. `rot=None`
    returns the vertices as stored. `ra_center` overrides POLYGON_CENTRES.
    """
    path = _P(name) if _P(name).is_file() else _P(mask_dir or MASK_DIR) / name
    xy = np.asarray(np.load(path, allow_pickle=True), dtype=float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    if rot is not None:
        x = recentre(x, polygon_centre(path) if ra_center is None else ra_center, rot)
    return x, y


def in_polygon(ra, dec, names, mask_dir=None):
    """True for (RA, Dec) [deg] inside any of the polygon files `names`."""
    names = [names] if isinstance(names, (str, _P)) else names
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    inside = np.zeros(ra.shape, bool)
    for name in names:
        x, y = load_polygon(name, mask_dir=mask_dir)
        pts = np.column_stack([projection_ra(ra, polygon_centre(name)), projection_dec(dec)])
        inside |= Path(np.column_stack([x, y])).contains_points(pts)
    return inside


def plot_polygon(ax, x, y, color, lw=1.0, ls='-', zorder=2, fill_alpha=None):
    """Outline (and optional fill) of a polygon in map coordinates [rad].

    The outline is broken where it jumps across the map edge and each piece is
    filled on its own, so nothing is drawn across the whole map.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    jumps = np.flatnonzero(np.abs(np.diff(x)) > 1.0) + 1
    ax.plot(np.insert(x, jumps, np.nan), np.insert(y, jumps, np.nan),
            color=color, lw=lw, ls=ls, zorder=zorder)
    if fill_alpha:
        for xs, ys in zip(np.split(x, jumps), np.split(y, jumps)):
            if len(xs) >= 3:
                ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True, facecolor=color,
                                     edgecolor='none', alpha=fill_alpha, zorder=zorder))


# ---------------------------------------------------------------------------
# HEALPix footprints
# ---------------------------------------------------------------------------

def lsst_footprint(regions=None, mask_dir=None):
    """Rubin/LSST footprint as a boolean HEALPix map (RING, nside 128).

    regions : None (whole survey), 'wfd' (Wide-Fast-Deep regions, LSST_WFD),
              or a list of names from LSST_REGIONS.
    """
    codes = lsst_region_map(mask_dir)
    if regions is None:
        return codes > 0
    regions = LSST_WFD if isinstance(regions, str) and regions.lower() == 'wfd' else regions
    regions = [regions] if isinstance(regions, str) else regions
    bad = set(regions) - set(LSST_REGIONS)
    if bad:
        raise ValueError(f'unknown LSST regions {bad}; choose from {LSST_REGIONS}')
    return np.isin(codes, [LSST_REGIONS.index(r) + 1 for r in regions])


def lsst_region_map(mask_dir=None):
    """HEALPix map (RING) of LSST region codes: 0 outside, i + 1 for LSST_REGIONS[i]."""
    path = _P(mask_dir or MASK_DIR) / LSST_FILE
    with fits.open(path) as f:
        hdr = f[1].header
        names = tuple(hdr[f'REGION{i + 1}'] for i in range(len(LSST_REGIONS)))
        if names != LSST_REGIONS:
            raise ValueError(f'{path.name} regions {names} != skymap.LSST_REGIONS')
        codes = np.asarray(f[1].data['REGION']).ravel()
    return codes


def _lsst_text(regions):
    if regions is None:
        return 'LSST'
    if isinstance(regions, str) and regions.lower() == 'wfd':
        return 'LSST WFD'
    return 'LSST (' + ', '.join(np.atleast_1d(regions)) + ')'


def lsst_euclid_overlap(regions='wfd', dr='full', mask_dir=None):
    """Area inside both LSST and Euclid, as a boolean HEALPix map (NESTED, nside 512).

    regions : LSST part, as in `lsst_footprint` (None = whole survey, 'wfd', or a list).
    dr      : Euclid part, as in `euclid_footprint` ('full', 1, 2 or 3).
    Made on Euclid's nside-512 grid; each pixel takes the LSST region of its centre.
    Not Rubin's 'euclid_overlap' region (see the note at LSST_WFD).
    """
    eu = euclid_footprint(dr, mask_dir)
    ls = lsst_footprint(regions, mask_dir)
    ra, dec = hp.pix2ang(hp.npix2nside(eu.size), np.arange(eu.size), nest=True, lonlat=True)
    return eu & ls[hp.ang2pix(hp.npix2nside(ls.size), ra, dec, lonlat=True)]


def in_lsst(ra, dec, regions=None, mask_dir=None):
    """True for (RA, Dec) [deg] inside the LSST footprint (see `lsst_footprint`)."""
    m = lsst_footprint(regions, mask_dir)
    return m[hp.ang2pix(hp.npix2nside(m.size), np.atleast_1d(ra), np.atleast_1d(dec), lonlat=True)]


def euclid_coverage(dr=3, mask_dir=None):
    """Fractional coverage (0..1) of the Euclid Wide Survey DR `dr`, HEALPix NESTED nside 512."""
    f = np.load(_P(mask_dir or MASK_DIR) / EUCLID_FILE)
    return f[f'WIDE_SURVEY_DR{dr}'] / float(f['denominator'])


def euclid_footprint(dr='full', mask_dir=None):
    """Euclid Wide Survey footprint as a boolean HEALPix map (NESTED, nside 512).

    dr : 'full' -> union of DR1, DR2 and DR3 (the whole footprint on file);
         1, 2 or 3 -> the area released by that DR (each release contains the
         previous ones, so 'full' and 3 are the same area today).
    """
    if dr == 'full':
        return np.logical_or.reduce([euclid_coverage(r, mask_dir) > 0 for r in (1, 2, 3)])
    return euclid_coverage(int(dr), mask_dir) > 0


def gaia_star_density(data_dir=None):
    """Gaia stellar density [stars/deg2] as a HEALPix map (NESTED, nside 128).

    The STARDENS column of the Legacy Surveys DR10 pixweight map in ``data/``
    (full sky: Milky Way disc and bulge, LMC, SMC stand out).
    """
    import fitsio
    return fitsio.read(_P(data_dir or DATA_DIR) / STARDENS_FILE, columns=['STARDENS'])['STARDENS']


def in_euclid(ra, dec, dr='full', mask_dir=None):
    """True for (RA, Dec) [deg] inside the Euclid footprint (see `euclid_footprint`)."""
    m = euclid_footprint(dr, mask_dir)
    return m[hp.ang2pix(hp.npix2nside(m.size), np.atleast_1d(ra), np.atleast_1d(dec), lonlat=True,
                        nest=True)]


def healpix_on_grid(hmap, rot=0, nest=False, step=0.25):
    """Sample a HEALPix map on a regular map-coordinate grid.

    Returns x_edges, y_edges, x_centres, y_centres [rad] and the values
    (shape len(y), len(x)); feed edges to pcolormesh or centres to contour.
    """
    hmap = np.asarray(hmap)
    nside = hp.npix2nside(hmap.size)
    x_edges = np.radians(np.arange(-180, 180 + step / 2, step))
    y_edges = np.radians(np.arange(-90, 90 + step / 2, step))
    xc, yc = 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * (y_edges[1:] + y_edges[:-1])
    pix = hp.ang2pix(nside, unprojection_ra(xc, rot)[None, :], np.degrees(yc)[:, None],
                     lonlat=True, nest=nest)
    return x_edges, y_edges, xc, yc, hmap[pix]


class _GreyToAlpha:
    """agg_filter: an opaque greyscale layer (white..black) becomes `color` with
    opacity rising from 0 (white) to `alpha` (black), so it fades out smoothly."""

    def __init__(self, color, alpha):
        self.rgb = np.asarray(mpl.colors.to_rgb(color))
        self.alpha = alpha

    def __call__(self, img, dpi):
        out = np.empty_like(img)
        out[..., :3] = self.rgb
        out[..., 3] = img[..., 3] * (1 - img[..., 0]) * self.alpha
        return out, 0, 0


def plot_star_density(ax, rot, lo=3000, hi=50000, smooth=1.0, color='0.15', alpha=0.8,
                      zorder=-1, data_dir=None):
    """Gaia stellar density as a soft grey background (the Milky Way, LMC, SMC).

    Opacity rises with log(density) from 0 at `lo` to `alpha` at `hi` stars/deg2,
    after smoothing log(density) with a Gaussian of FWHM `smooth` deg (0: none),
    so the band fades out instead of ending in a ragged edge.
    """
    logd = hp.reorder(np.log10(np.clip(gaia_star_density(data_dir), 1, None)), n2r=True)
    if smooth:
        logd = hp.smoothing(logd, fwhm=np.radians(smooth))
    x_edges, y_edges, _, _, val = healpix_on_grid(logd, rot)
    t = np.clip((val - np.log10(lo)) / (np.log10(hi) - np.log10(lo)), 0, 1)
    mesh = ax.pcolormesh(x_edges, y_edges, t, cmap='gray_r', vmin=0, vmax=1, edgecolor='none',
                         lw=0, antialiased=False, rasterized=True, zorder=zorder)
    mesh.set_agg_filter(_GreyToAlpha(color, alpha))
    return mesh


class _LayerAlpha:
    """agg_filter that makes a whole rendered layer `alpha` transparent at once."""

    def __init__(self, alpha):
        self.alpha = alpha

    def __call__(self, img, dpi):
        img = img.copy()
        img[..., 3] *= self.alpha
        return img, 0, 0


def mesh_layer(ax, x_edges, y_edges, values, alpha=1.0, **kw):
    """pcolormesh drawn opaque, then made `alpha` transparent as one layer.

    A semi-transparent pcolormesh on a Mollweide axis is not uniform: near the
    poles the cells become slivers whose edges overlap and add up. Drawing the
    cells opaque and applying the transparency to the finished layer avoids it.
    The layer is rasterised (also in PDF output).
    """
    mesh = ax.pcolormesh(x_edges, y_edges, values, edgecolor='none', lw=0, antialiased=False,
                         rasterized=True, **kw)
    if alpha is not None and alpha < 1:
        mesh.set_agg_filter(_LayerAlpha(alpha))
    return mesh


def contour_lines(xc, yc, val, level):
    """Contour lines of a gridded map at `level`, as a list of (N, 2) arrays.

    Done with contourpy, off any axes: matplotlib's own contour() on a
    Mollweide axis returns one compound path, and the projection joins its
    pieces with straight lines across the map.
    """
    import contourpy
    return [seg for seg in contourpy.contour_generator(xc, yc, val).lines(level) if len(seg) >= 2]


def _loop_area(seg):
    """Area [deg2] enclosed by a closed line in map coordinates (NaN if not closed)."""
    if not np.allclose(seg[0], seg[-1]):
        return np.nan
    x, s = seg[:, 0], np.sin(seg[:, 1])
    return abs(np.sum(x[:-1] * np.diff(s) - np.diff(x) * s[:-1])) / 2 * np.degrees(1) ** 2


def plot_healpix_region(ax, mask, rot, color, nest=False, alpha=0.25, outline=True, lw=0.8,
                        zorder=0, step=0.25, edgecolor=None, min_area=0):
    """Fill (and outline) the True pixels of a boolean HEALPix map.

    alpha     : fill opacity (0 or None: no fill).
    outline   : draw the boundary, in `edgecolor` (default `color`).
    min_area  : leave out boundary loops enclosing less than this [deg2]: the
                small holes and islands of a patchy map (the fill keeps them).
    """
    x_edges, y_edges, xc, yc, val = healpix_on_grid(np.asarray(mask, dtype=float), rot, nest, step)
    if alpha:
        mesh_layer(ax, x_edges, y_edges, np.ma.masked_less(val, 0.5), alpha,
                   cmap=mpl.colors.ListedColormap([color]), vmin=0, vmax=1, zorder=zorder)
    if outline:
        for seg in contour_lines(xc, yc, val, 0.5):
            if min_area and _loop_area(seg) < min_area:
                continue
            ax.plot(seg[:, 0], seg[:, 1], color=edgecolor or color, lw=lw, zorder=zorder + 0.1)


# ---------------------------------------------------------------------------
# planes
# ---------------------------------------------------------------------------

def _sgr_to_galactic_matrix():
    """Rotation Sgr -> Galactic (Law & Majewski 2010 Euler angles, as utils.SGR_MATRIX)."""
    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    def rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])

    phi, theta, psi = np.radians([180 + 3.75, 90 - 13.46, 180 + 14.111534])
    gal_to_sgr = np.diag([1., 1., -1.]) @ rz(psi) @ rx(theta) @ rz(phi)
    return gal_to_sgr.T


def sky_circle(lat, frame='galactic', n=720):
    """(RA, Dec) [deg] of the line of constant latitude `lat` [deg] in `frame`.

    frame : 'galactic', 'ecliptic' or 'sgr' (Sagittarius stream, Law & Majewski 2010).
    """
    lon = np.linspace(0, 2 * np.pi, n)
    lat = np.full(n, np.radians(lat))
    if frame == 'sgr':
        v = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        v = _sgr_to_galactic_matrix() @ v
        lon, lat = np.arctan2(v[1], v[0]), np.arcsin(np.clip(v[2], -1, 1))
        frame = 'galactic'
    if frame == 'galactic':
        c = SkyCoord(l=lon * u.rad, b=lat * u.rad, frame='galactic')
    elif frame == 'ecliptic':
        c = SkyCoord(lon=lon * u.rad, lat=lat * u.rad, distance=1 * u.Mpc,
                     frame='heliocentrictrueecliptic')
    else:
        raise ValueError(f'unknown frame {frame!r}')
    c = c.icrs
    return c.ra.deg, c.dec.deg


def sky_line(lat, frame, rot):
    """`sky_circle` in map coordinates [rad], sorted in x (no jump across the map)."""
    ra, dec = sky_circle(lat, frame)
    x, y = projection_ra(ra, rot), projection_dec(dec)
    order = np.argsort(x)
    return x[order], y[order]


def plot_galactic_disc(ax, rot, b_width=10, color='grey', alpha=FILL_ALPHA['galactic_disc'],
                       zorder=1):
    """Shade |b| < `b_width` [deg]."""
    grid = np.linspace(-np.pi, np.pi, 1441)
    upper = np.interp(grid, *sky_line(b_width, 'galactic', rot))
    lower = np.interp(grid, *sky_line(-b_width, 'galactic', rot))
    ax.fill_between(grid, lower, upper, color=color, alpha=alpha, lw=0, zorder=zorder)


# ---------------------------------------------------------------------------
# axes
# ---------------------------------------------------------------------------

def set_radec_ticklabels(ax, rot):
    """RA labels for a map centred on `rot`; Dec labels in degrees."""
    ra_labels = np.remainder(np.array([150, 120, 90, 60, 30, 0, -30, -60, -90, -120, -150]) + rot, 360)
    ax.set_xticks(np.radians(np.arange(-150, 151, 30)))
    ax.set_xticklabels([f'{lab:.0f}°' for lab in ra_labels], zorder=6,
                       path_effects=[pe.withStroke(linewidth=2, foreground='white')])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, pos: f'{np.degrees(y):.0f}°'))


def skymap_axes(width=1.0, aspect=0.62, size='full'):
    """Figure and Mollweide axis. With plotastro the size follows its style
    (`size` 'full' or 'column', `width` a fraction of it)."""
    if pa is not None:
        figsize = pa.figsize(size, fraction=width, aspect=aspect)
    else:
        figsize = (7.0 * width, 7.0 * width * aspect)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='mollweide')
    return fig, ax


# ---------------------------------------------------------------------------
# plot_moll
# ---------------------------------------------------------------------------

def plot_moll(ax=None, hmap=None, whmap=None, min=None, max=None, nest=False, rot=115,
              cmap='RdYlBu_r', mask_dir=None, hmap_alpha=0.6,
              # planes
              galactic_plane=True, galactic_disc=False, b_width=10, ecliptic_plane=False,
              sgr_plane=False, stream_plane=False,
              # survey footprints
              stardens=False, stardens_range=(3000, 50000), stardens_smooth=1.0,
              stardens_color='0.15', stardens_alpha=0.8,
              lsst_fp=False, lsst_regions=None, lsst_outline=True, lsst_label=None,
              lsst_euclid_fp=False, lsst_euclid_label=None,
              full_crs_fp=False, fourmost_footprint=False, fourmost_dec_cut=False,
              qso_fp=False, qso_dr10_fp=False, atlas_fp=False,
              desi_footprint=False, desi_footprint_ext=False, des_footprint=False,
              euclid_fp=False, euclid_outline=True, waves_fp=False, act_fp=False, fourhs_fp=False,
              spt3g_fp=False,
              # opacity of the filled footprints
              fill_alpha=None, fill_scale=1.0, outline_min_area=3,
              # colorbar / legend / output
              show_cbar=False, label=r'[$\#$ deg$^{-2}$]', ticks=None, tick_labels=None,
              xpad=.5, labelpad=5, ycb_pos=-0.07, show_legend=False, title='', filename=None):
    """HEALPix map (optional) and survey footprints on a Mollweide sky map.

    Same switches as the notebook version, plus:

    lsst_fp       : draw the Rubin/LSST footprint (filled, from the scheduler map).
    lsst_regions  : None = whole survey, 'wfd' = Wide-Fast-Deep only, or a list of
                    LSST_REGIONS names.
    lsst_outline  : outline the LSST region too.
    lsst_label    : legend text for the LSST footprint, e.g. 'LSST low-dust WFD';
                    None = made from lsst_regions ('LSST', 'LSST WFD', 'LSST (lowdust)').
    lsst_euclid_fp: draw the area inside both LSST and the full Euclid footprint
                    (`lsst_euclid_overlap`): True = whole LSST, 'wfd' = WFD only, or a
                    list of LSST_REGIONS names, e.g. ['lowdust']. Independent of lsst_fp
                    and euclid_fp. (Rubin's own 'euclid_overlap' region is something else.)
    lsst_euclid_label : legend text for it; None = e.g. 'LSST WFD $\\cap$ Euclid'.
    euclid_fp     : Euclid Wide Survey, from the HEALPix coverage maps:
                    True or 'full' -> the whole footprint (union of DR1-3), one colour;
                    'dr'           -> DR1, DR2 and DR3 in their own colours (area
                                      first released in each);
                    1, 2 or 3      -> the area released up to that DR, one colour.
    euclid_outline: draw the Euclid boundary (for 'dr', the boundary of each DR).
    fill_alpha    : dict overriding the opacity of some fills, keys as in FILL_ALPHA
                    ('LSST', 'LSST_euclid', 'euclid', 'euclid_dr', 'CRS', 'waves', 'act', 'SPT3G',
                    'qso_atlas', 'qso_dr10', 'qso', 'galactic_disc'); e.g. {'LSST': 0.15}.
    fill_scale    : multiplies every fill opacity (0.5 = everything half as opaque).
    outline_min_area : boundary loops of LSST/Euclid enclosing less than this [deg2]
                    are not drawn (the patchy edges of the maps); 0 draws all.
    fourmost_dec_cut : use the 4MOST NGC footprint cut at Dec < 20.
    b_width       : half-width [deg] of the shaded Galactic disc.
    stardens      : draw the Gaia stellar density (Milky Way, LMC, SMC) as a soft grey
                    background under all footprints. Off by default.
    stardens_range: (lo, hi) stars/deg2: transparent at lo, full `stardens_alpha` at hi
                    (log scale), so the band fades out smoothly.
    stardens_smooth: FWHM [deg] of the smoothing of log(density); 0 for none.
    stardens_color, stardens_alpha : colour and maximum opacity.

    hmap / whmap  : HEALPix map (or weighted map, plotted as whmap/hmap); pixels <= 0 are masked.
    rot           : RA [deg] at the map centre.
    ax            : Mollweide axis; a new one from `skymap_axes()` if None.

    Returns (ax, handles, labels, mesh); mesh is None without hmap. Legend
    entries follow the drawing order.
    """
    mask_dir = _P(mask_dir or MASK_DIR)
    handles, labels = [], []
    unknown = set(fill_alpha or {}) - set(FILL_ALPHA)
    if unknown:
        raise ValueError(f'fill_alpha keys {unknown} not in {tuple(FILL_ALPHA)}')

    def alpha(key):
        return float(np.clip({**FILL_ALPHA, **(fill_alpha or {})}[key] * fill_scale, 0, 1))

    def region_handle(color, a, edgecolor=None, lw=0.8):
        return Patch(facecolor=mpl.colors.to_rgba(color, a), edgecolor=edgecolor or 'none', lw=lw)

    def add_legend(handle, text):
        handles.append(handle)
        labels.append(text)

    def line(color, **kw):
        return mlines.Line2D([], [], color=color, **kw)

    def polygons(names, color, legend, lw=1.0, zorder=3, fill=None, ls='-'):
        for name in names:
            plot_polygon(ax, *load_polygon(name, rot, mask_dir), color=color, lw=lw, ls=ls,
                         zorder=zorder, fill_alpha=alpha(fill) if fill else None)
        add_legend(line(color, lw=lw, ls=ls), legend)

    if ax is None:
        _, ax = skymap_axes()

    # --- healpix map --------------------------------------------------------
    mesh = None
    if hmap is not None:
        m = np.asarray(hmap, dtype=float) if whmap is None else np.asarray(whmap) / np.asarray(hmap)
        with np.errstate(invalid='ignore'):
            m = np.where(np.isfinite(m) & (m > 0) & (m != hp.UNSEEN), m, np.nan)
        x_edges, y_edges, _, _, val = healpix_on_grid(m, rot, nest)
        mesh = mesh_layer(ax, x_edges, y_edges, np.ma.masked_invalid(val), hmap_alpha, vmin=min,
                          vmax=max, cmap=cmap, zorder=1)
        if show_cbar and label is not None:
            from mpl_toolkits.axes_grid1.inset_locator import inset_axes
            ax_cb = inset_axes(ax, width='30%', height='4%', loc='lower left',
                               bbox_to_anchor=(0.346, ycb_pos, 1.0, 1.0),
                               bbox_transform=ax.transAxes, borderpad=0)
            cb = plt.colorbar(mesh, cax=ax_cb, orientation='horizontal', ticks=ticks)
            cb.outline.set_visible(False)
            cb.set_label(label, x=xpad, labelpad=labelpad)
            if tick_labels is not None:
                cb.ax.set_xticklabels(tick_labels)
            cb.ax.tick_params(size=0)

    # --- Gaia stars (background) ------------------------------------------
    if stardens:
        plot_star_density(ax, rot, *stardens_range, smooth=stardens_smooth, color=stardens_color,
                          alpha=stardens_alpha)   # background only: no legend entry

    # --- planes -------------------------------------------------------------
    if galactic_plane:
        ax.plot(*sky_line(0, 'galactic', rot), ls='-', lw=0.6, color='black', alpha=0.5)
    if galactic_disc:
        plot_galactic_disc(ax, rot, b_width=b_width, alpha=alpha('galactic_disc'))
    if ecliptic_plane:
        ax.plot(*sky_line(0, 'ecliptic', rot), ls=':', lw=0.8, color='slategrey')
        add_legend(line('slategrey', ls=':', lw=0.8), 'Ecliptic plane')
    if sgr_plane:
        ax.plot(*sky_line(0, 'sgr', rot), ls='--', lw=0.8, color='navy')
        add_legend(line('navy', ls='--', lw=0.8), 'Sgr. plane')
        if stream_plane:
            for beta in (20, -15):
                ax.plot(*sky_line(beta, 'sgr', rot), ls=':', lw=0.8, color='navy')

    # --- survey footprints --------------------------------------------------
    if lsst_fp:
        edge = COLORS_SURVEY['LSST_edge'] if lsst_outline else None
        plot_healpix_region(ax, lsst_footprint(lsst_regions, mask_dir), rot, COLORS_SURVEY['LSST'],
                            alpha=alpha('LSST'), outline=lsst_outline, edgecolor=edge, lw=0.6,
                            zorder=0, min_area=outline_min_area)
        text = lsst_label if lsst_label is not None else _lsst_text(lsst_regions)
        add_legend(region_handle(COLORS_SURVEY['LSST'], alpha('LSST'), edge, lw=0.6), text)

    if euclid_fp is not False and euclid_fp is not None:
        if isinstance(euclid_fp, str) and euclid_fp.lower() == 'dr':
            # the area first released in DR1, DR2, DR3 (each release contains the previous ones)
            covered = [euclid_footprint(r, mask_dir) for r in (1, 2, 3)]
            for r, (now, before) in enumerate(zip(covered, [None] + covered[:-1]), start=1):
                shell = now if before is None else now & ~before
                plot_healpix_region(ax, shell, rot, COLORS_SURVEY[f'euclid_dr{r}'], nest=True,
                                    alpha=alpha('euclid_dr'), outline=False, zorder=2)
            for r, m in enumerate(covered, start=1):
                edge = COLORS_SURVEY[f'euclid_dr{r}_edge'] if euclid_outline else None
                if euclid_outline:
                    plot_healpix_region(ax, m, rot, edge, nest=True, alpha=0, lw=0.7, zorder=2,
                                        min_area=outline_min_area)
                add_legend(region_handle(COLORS_SURVEY[f'euclid_dr{r}'], alpha('euclid_dr'), edge, 0.7),
                           f'Euclid DR{r}')
        else:
            dr = 'full' if euclid_fp is True or euclid_fp == 'full' else int(euclid_fp)
            color, edge = COLORS_SURVEY['euclid'], COLORS_SURVEY['euclid_edge']
            plot_healpix_region(ax, euclid_footprint(dr, mask_dir), rot, color, nest=True,
                                alpha=alpha('euclid'), outline=euclid_outline, edgecolor=edge,
                                lw=0.7, zorder=2, min_area=outline_min_area)
            add_legend(region_handle(color, alpha('euclid'), edge if euclid_outline else None, 0.7),
                       'Euclid' if dr == 'full' else f'Euclid DR{dr}')

    if lsst_euclid_fp is not False and lsst_euclid_fp is not None:
        regions = None if lsst_euclid_fp is True else lsst_euclid_fp
        color, edge = COLORS_SURVEY['LSST_euclid'], COLORS_SURVEY['LSST_euclid_edge']
        plot_healpix_region(ax, lsst_euclid_overlap(regions, 'full', mask_dir), rot, color,
                            nest=True, alpha=alpha('LSST_euclid'), edgecolor=edge, lw=0.7,
                            zorder=2.5, min_area=outline_min_area)
        text = (lsst_euclid_label if lsst_euclid_label is not None
                else _lsst_text(regions) + r' $\cap$ Euclid')
        add_legend(region_handle(color, alpha('LSST_euclid'), edge, 0.7), text)

    if qso_dr10_fp:
        polygons(['qso_dr10_sgc_poly.npy'], COLORS_SURVEY['qso_dr10'], 'CRS-QSO DR10', zorder=10,
                 fill='qso_dr10')

    if atlas_fp:
        polygons(['atlas_ngc_poly.npy', 'atlas_sgc_poly.npy'], COLORS_SURVEY['qso_atlas'],
                 'CRS-QSO ATLAS', zorder=10, fill='qso_atlas')

    if full_crs_fp:
        polygons(['full_crs_ngc_footprint.npy', 'full_crs_sgc_footprint.npy'], COLORS_SURVEY['CRS'],
                 '4MOST-CRS', lw=1.5, fill='CRS')

    if desi_footprint_ext:
        d = Table.read(mask_dir / 'DESI_ext_fp.txt', format='ascii.ecsv')
        for cap in ['NGC', 'SGC']:
            sel = d['CAP'] == cap
            ax.scatter(projection_ra(d['RA'][sel], rot), projection_dec(d['DEC'][sel]),
                       color=COLORS_SURVEY['DESI_ext'], s=0.1, zorder=2, alpha=0.2)
        add_legend(line(COLORS_SURVEY['DESI_ext'], lw=1, alpha=0.6), 'DESI-extension')

    if fourmost_footprint:
        ngc = '4most_ngc_newfootprint_cut_dec20.npy' if fourmost_dec_cut else '4most_ngc_newfootprint.npy'
        polygons([ngc, '4most_sgc_newfootprint.npy'], COLORS_SURVEY['CRS'],
                 '4MOST-CRS (BG & LRG)', lw=1.5, fill='CRS')

    if qso_fp:
        polygons(['atlas_ngc_poly.npy', 'qso_sgc_poly.npy'], COLORS_SURVEY['qso'],
                 '4MOST-CRS (QSO)', lw=1.5, fill='qso')

    if des_footprint:   # stored as (RA, Dec) in degrees, not as map coordinates
        ra, dec = np.asarray(np.load(mask_dir / 'des_footprint.npy', allow_pickle=True), dtype=float)
        plot_polygon(ax, projection_ra(ra, rot), projection_dec(dec), COLORS_SURVEY['DES'],
                     lw=1, zorder=100)
        add_legend(line(COLORS_SURVEY['DES'], lw=1), 'DES')

    if waves_fp:
        polygons(sorted(n for n in POLYGON_CENTRES if n.startswith('WAVES_')),
                 COLORS_SURVEY['waves'], '4MOST-WAVES', zorder=6, fill='waves')

    if act_fp:
        polygons(['act_dr6_ngc_footprint.npy', 'act_dr6_sgc_footprint.npy'], COLORS_SURVEY['act'],
                 'ACT DR6', zorder=2, fill='act')

    if desi_footprint:
        d = Table.read(mask_dir / 'desi-14k-footprint-dark.ecsv')
        for cap in ['NGC', 'SGC']:
            sel = d['CAP'] == cap
            plot_polygon(ax, projection_ra(d['RA'][sel], rot), projection_dec(d['DEC'][sel]),
                         COLORS_SURVEY['DESI'], lw=1.5, zorder=2)
        add_legend(line(COLORS_SURVEY['DESI'], lw=1.5), 'DESI')

    if fourhs_fp:   # 4HS: celestial equator (Dec = 0)
        ax.plot(np.linspace(-np.pi, np.pi, 512), np.zeros(512), ls='--', lw=1.,
                color=COLORS_SURVEY['fourhs'], zorder=3)
        add_legend(line(COLORS_SURVEY['fourhs'], ls='--', lw=1.5), '4HS')

    if spt3g_fp:
        polygons(['SPT-3G.npy'], COLORS_SURVEY['SPT3G'], 'SPT-3G', zorder=5, fill='SPT3G')

    # --- axes cosmetics -----------------------------------------------------
    if show_legend and handles:
        ax.legend(handles, labels, ncol=2, loc='upper left', bbox_to_anchor=(0.6, 0.7, 0, 0.4))
    set_radec_ticklabels(ax, rot)
    ax.minorticks_off()
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    if title:
        ax.set_title(title)
    if filename is not None:
        if pa is not None:
            pa.savefig(filename, fig=ax.figure, formats=('pdf', 'png'))
        else:
            ax.figure.savefig(f'{filename}.pdf', bbox_inches='tight')
            ax.figure.savefig(f'{filename}.png', bbox_inches='tight', dpi=200)

    return ax, handles, labels, mesh


# ---------------------------------------------------------------------------
# making polygons (from the polygon_from_*.ipynb notebooks)
# ---------------------------------------------------------------------------

def catalogue_to_healpix(ra, dec, nside=256, nest=False, weight=None):
    """Counts (or summed `weight`) of objects per HEALPix pixel."""
    pix = hp.ang2pix(nside, ra, dec, lonlat=True, nest=nest)
    return np.bincount(pix, weights=weight, minlength=hp.nside2npix(nside)).astype(float)


def healpix_in_sgc(nside, nest=False):
    """True for pixels with Galactic latitude b < 0 (the SGC)."""
    ra, dec = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), nest=nest, lonlat=True)
    return SkyCoord(ra * u.deg, dec * u.deg).galactic.b.deg < 0


def polygon_from_healpix(hmap, ra_center, threshold=0.1, nest=False, cap=None, nside=256,
                         step=0.1, keep='largest'):
    """Polygon(s) around the pixels of `hmap` above `threshold`, in map coordinates.

    The map is degraded to `nside`, optionally limited to one Galactic cap
    (`cap` = 'ngc' or 'sgc'), sampled on a `step`-degree grid of a map centred
    on `ra_center` and contoured at `threshold` (matplotlib, no ligo.skymap
    needed). Pick `ra_center` so the region does not cross RA = ra_center + 180,
    or it is cut in two at the map edge.

    keep : 'largest' -> one (N, 2) array; 'all' -> list of arrays, largest first.
    Save with `save_polygon`, and add the file and `ra_center` to POLYGON_CENTRES.
    """
    m = np.asarray(hmap, dtype=float)
    if hp.npix2nside(m.size) != nside:
        m = hp.ud_grade(m, nside, order_in='NESTED' if nest else 'RING', order_out='RING')
        nest = False
    if cap is not None:
        in_sgc = healpix_in_sgc(nside, nest=nest)
        m = np.where(in_sgc if cap.lower() == 'sgc' else ~in_sgc, m, 0)
    _, _, xc, yc, val = healpix_on_grid(m, ra_center, nest, step)
    paths = [p for p in contour_lines(xc, yc, val, threshold) if len(p) >= 3]
    if not paths:
        raise ValueError('nothing above threshold')
    # equal-area size (x, sin y) to rank pieces
    area = [abs(np.sum(p[:-1, 0] * np.diff(np.sin(p[:, 1])) - np.diff(p[:, 0]) * np.sin(p[:-1, 1]))) / 2
            for p in paths]
    paths = [paths[i] for i in np.argsort(area)[::-1]]
    return paths[0] if keep == 'largest' else paths


def polygon_from_radec_box(ra_min, ra_max, dec_min, dec_max, ra_center, n_edge_pts=200):
    """(N, 2) polygon of an RA/Dec box [deg] in map coordinates centred on `ra_center`."""
    ra = np.concatenate([np.linspace(ra_min, ra_max, n_edge_pts), np.full(n_edge_pts, ra_max),
                         np.linspace(ra_max, ra_min, n_edge_pts), np.full(n_edge_pts, ra_min)])
    dec = np.concatenate([np.full(n_edge_pts, dec_min), np.linspace(dec_min, dec_max, n_edge_pts),
                          np.full(n_edge_pts, dec_max), np.linspace(dec_max, dec_min, n_edge_pts)])
    return np.column_stack([projection_ra(ra, ra_center), projection_dec(dec)])


def save_polygon(path, vertices, ra_center):
    """Save an (N, 2) polygon as .npy and say which POLYGON_CENTRES entry it needs."""
    np.save(path, np.asarray(vertices, dtype=float))
    name = _P(path).with_suffix('.npy').name
    if POLYGON_CENTRES.get(name) != ra_center:
        warnings.warn(f"add  '{name}': {ra_center},  to skymap.POLYGON_CENTRES", stacklevel=2)
