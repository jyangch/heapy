"""Mollweide sky-map figure class for GBM localization visualization.

Provides ``gbmSkyMap``, a cartopy + matplotlib figure that renders
sky-localization information (Earth occultation, detector pointings,
Sun position, Galactic plane, HEALPix probability maps) in a Mollweide
equal-area projection.

Example:
    from heapy.geos.skymap import gbmSkyMap
    sm = gbmSkyMap()
    sm.plot_galactic()
    sm.add_healpix(hpx)
    sm.save('skymap.pdf')
"""

import warnings

from astropy.coordinates import SkyCoord
import astropy.units as u
import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from ..util.plot import DARK_COLORS, LIGHT_COLORS, use_plt_rc
from .detector import gbmDetector


class gbmSkyMap:
    """Mollweide projection sky map figure for GBM event visualization.

    Wraps a ``matplotlib`` figure with a ``cartopy`` Mollweide projection
    axis and provides convenience methods for overlaying detector
    pointings, Earth occultation, Sun position, Galactic plane, point
    sources, and HEALPix probability maps with credible-level contours.

    Attributes:
        fig: The underlying ``matplotlib`` Figure instance.
        ax: The ``GeoAxes`` with Mollweide projection.
        central_longitude: Central meridian of the projection in degrees.
        flipped: Whether the RA axis is displayed increasing right-to-left
            (astronomical convention).
    """

    _EARTH_COLOR = '#8ECAE6'
    _DET_COLOR = LIGHT_COLORS[15]
    _HIGHLIGHT_COLOR = DARK_COLORS[3]
    _DET_RADIUS_DEG = 10.0
    _KM_PER_DEG = 111.3195
    _DEFAULT_CLEVELS = (0.997, 0.955, 0.683)

    @use_plt_rc
    def __init__(self, figsize=(7.0, 3.5), central_longitude=180, flipped=True):
        """Create a new sky-map figure.

        Args:
            figsize: Width and height of the figure in inches.
            central_longitude: Central meridian of the Mollweide
                projection in degrees.
            flipped: If ``True``, invert the x-axis so that RA increases
                right-to-left, matching the astronomical convention.
        """

        self.central_longitude = central_longitude
        self.flipped = flipped

        self.fig = plt.figure(figsize=figsize, dpi=300)
        self.ax = self.fig.add_subplot(
            1, 1, 1, projection=ccrs.Mollweide(central_longitude=central_longitude)
        )
        self.ax.set_facecolor('#f5eddf')
        self._setup_gridlines()

    def _setup_gridlines(self):

        self.ax.gridlines(
            xlocs=range(-180, 181, 30),
            ylocs=range(-90, 91, 15),
            color='0.45',
            linewidth=0.45,
            alpha=0.45,
            linestyle='--',
        )
        self.ax.set_global()

        if self.flipped:
            self.ax.invert_xaxis()

        lons = np.arange(0, 360, 30)
        for lon in lons:
            if lon == self.central_longitude - 180 or lon == self.central_longitude + 180:
                continue
            self.ax.text(
                lon,
                0,
                f'{lon}$^\\circ$',
                transform=ccrs.Geodetic(),
                ha='center',
                va='center',
                fontsize=6,
                alpha=0.6,
            )

        lats = np.arange(-75, 76, 15)
        for lat in lats:
            if lat == 0:
                continue

            self.ax.text(
                self.central_longitude,
                lat,
                f'{lat}$^\\circ$',
                transform=ccrs.Geodetic(),
                ha='center',
                va='center',
                fontsize=6,
                alpha=0.6,
            )

    def _draw_tissot(self, rad_deg, lon, lat, facecolor, edgecolor, alpha=0.5, zorder=1):

        self.ax.tissot(
            rad_km=rad_deg * self._KM_PER_DEG,
            lons=[lon],
            lats=[lat],
            facecolor=facecolor,
            alpha=alpha,
            zorder=zorder,
            edgecolor=edgecolor,
        )

    def _draw_detector_marker(self, ra, dec, det, color):

        self._draw_tissot(self._DET_RADIUS_DEG, ra, dec, facecolor=color, edgecolor=color, zorder=2)
        self.ax.text(
            ra,
            dec,
            str(det).lower(),
            transform=ccrs.Geodetic(),
            ha='center',
            va='center',
            color=color,
            fontsize=6.5,
            fontweight='bold',
            zorder=3,
        )

    @use_plt_rc
    def plot_earth(self, geom, met):
        """Draw the Earth occultation disk on the sky map.

        Queries the geocenter position and Earth angular radius from
        ``geom`` at time ``met`` and renders a filled Tissot circle.

        Args:
            geom: A geometry object exposing ``get_geocenter_radec`` and
                ``get_earth_angular_radius`` methods.
            met: Mission Elapsed Time in seconds used to evaluate the
                geometry.
        """

        ra, dec = geom.get_geocenter_radec(met)
        radius = geom.get_earth_angular_radius(met)

        self._draw_tissot(
            radius, ra, dec, facecolor=self._EARTH_COLOR, edgecolor=self._EARTH_COLOR, zorder=1
        )

    @use_plt_rc
    def plot_detector(self, geom, met, det, color=_DET_COLOR):
        """Draw a single GBM detector pointing on the sky map.

        Renders a filled Tissot circle of fixed 10-degree radius centered
        on the detector boresight, labelled with the detector name.

        Args:
            geom: A geometry object exposing ``get_detector_pointing``.
            met: Mission Elapsed Time in seconds.
            det: Detector name string (e.g., ``'n0'``, ``'b1'``).
            color: Fill and label color as a matplotlib color string.
        """

        ra, dec = geom.get_detector_pointing(det, met)
        self._draw_detector_marker(ra, dec, det, color=color)

    @use_plt_rc
    def plot_all_detectors(self, geom, met, highlight_dets=None):
        """Draw all 14 GBM detectors on the sky map.

        Plots NaI detectors n0-nb and BGO detectors b0-b1.  Detectors
        listed in ``highlight_dets`` are rendered in orange; the rest are
        rendered in grey.

        Args:
            geom: A geometry object passed through to ``plot_detector``.
            met: Mission Elapsed Time in seconds.
            highlight_dets: Optional list of detector name strings to
                highlight in orange (e.g., ``['n0', 'n3']``).
        """

        highlight_dets = highlight_dets or []

        for det in gbmDetector.get_all_names():
            color = self._HIGHLIGHT_COLOR if det in highlight_dets else self._DET_COLOR
            self.plot_detector(geom, met, det, color=color)

    @use_plt_rc
    def plot_sun(self, geom, met):
        """Plot the Sun position on the sky map.

        Args:
            geom: A geometry object exposing ``get_sun_location``.
            met: Mission Elapsed Time in seconds.
        """

        ra, dec = geom.get_sun_location(met)

        self.ax.scatter(ra, dec, transform=ccrs.Geodetic(), s=35, c='gold', marker='o', zorder=4)

    @use_plt_rc
    def plot_galactic(self):
        """Plot the Galactic plane and Galactic center on the sky map.

        Samples 360 points along Galactic latitude ``b = 0`` and
        transforms them to GCRS coordinates for plotting.  The Galactic
        center (``l = 0``, ``b = 0``) is marked with a larger point.
        """

        gal_l = np.linspace(0, 360, 360)
        gal_b = np.zeros_like(gal_l)

        plane = SkyCoord(l=gal_l * u.deg, b=gal_b * u.deg, frame='galactic').transform_to('gcrs')

        self.ax.scatter(
            plane.ra.degree,
            plane.dec.degree,
            transform=ccrs.Geodetic(),
            s=2.5,
            color='0.15',
            alpha=0.3,
            zorder=0,
        )

        center = SkyCoord(l=0 * u.deg, b=0 * u.deg, frame='galactic').transform_to('gcrs')

        self.ax.scatter(
            center.ra.degree,
            center.dec.degree,
            transform=ccrs.Geodetic(),
            s=16,
            color='0.15',
            alpha=0.5,
            zorder=1,
        )

    @use_plt_rc
    def add_source(self, ra, dec, name=None, marker='*', color=DARK_COLORS[1], size=45):
        """Mark a sky position with a scatter point and optional label.

        Args:
            ra: Right ascension in degrees.
            dec: Declination in degrees.
            name: Optional text label placed 3 degrees above the marker.
            marker: Matplotlib marker style string.
            color: Marker and label color as a matplotlib color string.
            size: Marker size.
        """

        self.ax.scatter(
            ra,
            dec,
            transform=ccrs.Geodetic(),
            s=size,
            c=color,
            marker=marker,
            zorder=5,
            linewidths=0,
        )
        if name:
            self.ax.text(
                ra,
                dec + 3,
                name,
                transform=ccrs.Geodetic(),
                ha='center',
                va='bottom',
                fontsize=6.5,
                color=color,
                zorder=5,
            )

    def _plot_healpix_gradient(self, hpx, grid_pix, ra_axis, dec_axis):
        """Render HEALPix probability density as an alpha-faded pcolormesh layer."""

        prob_grid = hpx.prob[grid_pix] / hpx.pixel_area

        base_cmap = plt.colormaps.get_cmap('RdPu')
        color_array = base_cmap(np.linspace(0, 1, 256))
        color_array[:, -1] = np.linspace(0.0, 1.0, 256)

        cmap = mcolors.ListedColormap(color_array)
        cmap.set_bad(alpha=0.0)

        ra_grid, dec_grid = np.meshgrid(ra_axis, dec_axis)
        vmin = float(np.nanmin(prob_grid))
        vmax = float(np.nanmax(prob_grid))
        norm = (
            mcolors.PowerNorm(gamma=0.3, vmin=vmin, vmax=vmax)
            if vmax > vmin
            else mcolors.Normalize(vmin=vmin, vmax=vmin + 1e-12)
        )

        self.ax.pcolormesh(
            ra_grid,
            dec_grid,
            prob_grid,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            shading='auto',
            zorder=2,
        )

    def _plot_healpix_contours(self, hpx, grid_pix, ra_axis, dec_axis, clevels):
        """Draw credible-level contours for a HEALPix map."""

        sig_grid = 1.0 - hpx.sig[grid_pix]
        for level in clevels:
            vertices_list = hpx._extract_sig_contours(sig_grid, ra_axis, dec_axis, level)
            for vertices in vertices_list:
                self.ax.plot(
                    vertices[:, 0],
                    vertices[:, 1],
                    transform=ccrs.Geodetic(),
                    color='0.15',
                    linewidth=1.0,
                    alpha=0.9,
                    zorder=4,
                )

    def _plot_healpix_meta(self, hpx):
        """Overlay Sun, Earth occultation, and detector pointings stored on ``hpx``."""

        sun_loc = getattr(hpx, 'sun_location', None)
        if sun_loc:
            sun_ra, sun_dec = sun_loc
            self.ax.scatter(
                sun_ra, sun_dec, transform=ccrs.Geodetic(), s=35, c='gold', marker='o', zorder=4
            )

        geo_loc = getattr(hpx, 'geo_location', None)
        if geo_loc:
            geo_ra, geo_dec = geo_loc
            geo_rad = getattr(hpx, 'geo_radius', 67.5)
            self._draw_tissot(
                geo_rad,
                geo_ra,
                geo_dec,
                facecolor=self._EARTH_COLOR,
                edgecolor=self._EARTH_COLOR,
                zorder=1,
            )

        for det in gbmDetector.get_all_names():
            pointing_attr = f'{det}_pointing'
            if hasattr(hpx, pointing_attr):
                det_ra, det_dec = getattr(hpx, pointing_attr)
                self._draw_detector_marker(det_ra, det_dec, det, color=self._DET_COLOR)

    @use_plt_rc
    def add_healpix(self, hpx, gradient=True, clevels=None, plot_meta=True):
        """Overlay a HEALPix probability map with credible-level contours.

        Optionally renders a gradient probability density image using a
        power-law normalized colormap, then draws contours at each level
        in ``clevels``.  When ``plot_meta`` is ``True``, also overlays
        the Sun, Earth occultation disk, and detector pointings stored
        in the ``hpx`` headers.

        Args:
            hpx: A ``HealPix`` (or ``gbmHealPix``) instance to overlay.
            gradient: If ``True``, render the probability density as a
                colour-mapped ``pcolormesh`` image.
            clevels: List of credible levels at which to draw contours.
                Defaults to ``[0.997, 0.955, 0.683]`` (3-, 2-, 1-sigma
                equivalents for a Gaussian).
            plot_meta: If ``True``, overlay Sun position, Earth
                occultation disk, and detector pointings from ``hpx``
                metadata when available.
        """

        if clevels is None:
            clevels = list(self._DEFAULT_CLEVELS)

        approx_res = np.sqrt(hpx.pixel_area)
        num_ra = int(np.clip(np.floor(360.0 / approx_res), 720, 2880))
        num_dec = int(np.clip(np.floor(180.0 / approx_res), 360, 1440))

        has_clevels = len(clevels) > 0
        if gradient or has_clevels:
            grid_pix, phi, theta = hpx._build_mesh_grid(num_ra, num_dec)
            ra_axis = hpx._phi_to_ra(phi)
            dec_axis = hpx._theta_to_dec(theta)
            if gradient:
                self._plot_healpix_gradient(hpx, grid_pix, ra_axis, dec_axis)
            if has_clevels:
                self._plot_healpix_contours(hpx, grid_pix, ra_axis, dec_axis, clevels)

        if plot_meta:
            self._plot_healpix_meta(hpx)

    @use_plt_rc
    def show(self):
        """Display the figure in an interactive window."""

        # Cartopy evaluates Tissot circle approximations lazily at draw time
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Approximating coordinate system')
            self.fig.tight_layout()
            plt.show()

    @use_plt_rc
    def save(self, filename, dpi=500):
        """Save the figure to a file.

        Args:
            filename: Output file path.  The format is inferred from the
                file extension (e.g., ``.pdf``, ``.png``).
            dpi: Resolution in dots per inch.
        """

        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Approximating coordinate system')
            self.fig.tight_layout()
            self.fig.savefig(filename, bbox_inches='tight', pad_inches=0.1, dpi=dpi)
        plt.close(self.fig)
