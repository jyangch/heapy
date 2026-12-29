"""Regression tests for dual-backend plotting and JSON export in ``heapy.pipe``."""

import inspect
import json

from astropy.io import fits
import matplotlib as mpl
import numpy as np
import plotly.graph_objs as go
import pytest

from heapy.pipe import pipe_util
from heapy.pipe.batpipe import batPipe
from heapy.pipe.event import Event, gbmTTE
from heapy.pipe.image import Image, epImage
from heapy.pipe.pipe_util import plot_pipe_curves, plot_pipe_rebin_curve
from heapy.util.plot import DARK_COLORS, LIGHT_COLORS, check_ploter


def _load_strict_json(path):
    """Parse JSON while rejecting non-standard ``NaN`` and ``Infinity`` tokens."""

    def reject_constant(token):

        raise ValueError(f'non-standard JSON token: {token}')

    return json.loads(path.read_text(), parse_constant=reject_constant)


def _write_synthetic_gbm_tte(path, n_events=800):
    """Write a minimal valid GBM-like TTE FITS file for light-curve plotting tests."""

    rng = np.random.default_rng(123)
    times = np.sort(
        np.concatenate(
            [
                rng.uniform(0.0, 20.0, size=n_events // 2),
                rng.normal(10.0, 1.5, size=n_events // 2),
            ]
        )
    )
    times = times[(times >= 0.0) & (times <= 20.0)]
    phas = rng.integers(0, 4, size=len(times), dtype=np.int16)

    ebounds = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=np.arange(4, dtype=np.int16)),
            fits.Column(name='E_MIN', format='E', array=np.array([8.0, 20.0, 50.0, 150.0])),
            fits.Column(name='E_MAX', format='E', array=np.array([20.0, 50.0, 150.0, 500.0])),
        ],
        name='EBOUNDS',
    )
    events = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=times),
            fits.Column(name='PHA', format='I', array=phas),
        ],
        name='EVENTS',
    )
    events.header['CHANTYPE'] = 'PHA'
    gti = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=np.array([0.0])),
            fits.Column(name='STOP', format='D', array=np.array([20.0])),
        ],
        name='GTI',
    )
    primary = fits.PrimaryHDU()
    primary.header['DETNAM'] = 'NAI_00'
    primary.header['TELESCOP'] = 'GLAST'
    primary.header['INSTRUME'] = 'GBM'
    fits.HDUList([primary, ebounds, events, gti]).writeto(path, overwrite=True)


def _write_synthetic_ep_image_fits(path):
    """Write a minimal EP-like imaging event FITS file plus source/bkg region files."""

    rng = np.random.default_rng(7)
    n_evt = 400
    times = np.sort(rng.uniform(0.0, 20.0, size=n_evt))
    xs = rng.normal(500.0, 20.0, size=n_evt)
    ys = rng.normal(500.0, 20.0, size=n_evt)
    pis = rng.integers(50, 200, size=n_evt, dtype=np.int16)

    events = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=times),
            fits.Column(name='X', format='E', array=xs),
            fits.Column(name='Y', format='E', array=ys),
            fits.Column(name='PI', format='I', array=pis),
        ],
        name='EVENTS',
    )
    events.header['TSTART'] = 0.0
    events.header['TSTOP'] = 20.0
    events.header['EXPOSURE'] = 20.0
    gti = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=np.array([0.0])),
            fits.Column(name='STOP', format='D', array=np.array([20.0])),
        ],
        name='GTI',
    )
    evt_path = path / 'ep_evt.fits'
    fits.HDUList([fits.PrimaryHDU(), events, gti]).writeto(evt_path, overwrite=True)

    src_reg = path / 'src.reg'
    bkg_reg = path / 'bkg.reg'
    src_reg.write_text('circle(500,500,30)\n')
    bkg_reg.write_text('circle(620,620,30)\n')

    return evt_path, src_reg, bkg_reg


def _assert_truetype_pdf(pdf_path):
    """Assert ``pdf_path`` embeds TrueType fonts without Type3 or Serif leaks."""

    raw = pdf_path.read_bytes()
    assert raw.startswith(b'%PDF-')
    assert b'/Subtype /CIDFontType2' in raw
    assert b'/Subtype /Type3' not in raw
    assert b'Serif' not in raw


def test_check_ploter_and_pipe_dual_backend_helpers(tmp_path, monkeypatch):
    """Verify check_ploter, gap breaks, loglog edge handling, and rc isolation.

    Captures live Plotly and Matplotlib figures passed into ``save_pipe_fig``
    to confirm that disjoint ``tranges`` retain ``NaN`` gap breaks, negative
    values on ``loglog=True`` become ``NaN`` in both backends, and zero-edge
    positive bins retain their first horizontal step segment on log x-axes.
    """

    check_ploter('plotly')
    check_ploter('matplotlib')
    with pytest.raises(ValueError, match='unsupported ploter'):
        check_ploter('both')

    captured = []
    orig_save = pipe_util.save_pipe_fig

    def spy_save(fig, fig_data, ploter, *, save_stem=None, show=False):

        if ploter == 'plotly':
            traces = [
                (
                    tr.mode,
                    np.asarray(tr.x, dtype=float).copy(),
                    np.asarray(tr.y, dtype=float).copy(),
                )
                for tr in fig.data
            ]
        else:
            ax = fig.axes[0]
            traces = [
                (
                    'line',
                    np.asarray(line.get_xdata(), dtype=float).copy(),
                    np.asarray(line.get_ydata(), dtype=float).copy(),
                )
                for line in ax.lines
            ]
        captured.append((ploter, save_stem, traces))

        return orig_save(fig, fig_data, ploter, save_stem=save_stem, show=show)

    monkeypatch.setattr(pipe_util, 'save_pipe_fig', spy_save)

    rebin_list = np.array([[0.0, 2.0], [2.0, 4.0], [7.0, 10.0], [10.0, 12.8]])
    retime = np.mean(rebin_list, axis=1)
    retime_err = 0.5 * (rebin_list[:, 1] - rebin_list[:, 0])
    rerate = np.array([-5.0, 20.0, 80.0, 15.0])
    rerate_err = np.array([3.0, 4.0, 9.0, 4.0])

    for ploter, ext in (('plotly', 'html'), ('matplotlib', 'pdf')):
        for step, loglog, tag in (
            (True, False, 'step_lin'),
            (True, True, 'step_log'),
            (False, False, 'line_lin'),
            (False, True, 'line_log'),
        ):
            captured.clear()
            stem = str(tmp_path / f'{ploter}_{tag}')
            plot_pipe_rebin_curve(
                rebin_list,
                retime,
                retime_err,
                rerate,
                rerate_err,
                'Time (s)',
                'Counts per second',
                ploter=ploter,
                step=step,
                line_when_no_step=not step,
                loglog=loglog,
                save_stem=stem,
            )
            assert (tmp_path / f'{ploter}_{tag}.{ext}').exists()
            data = _load_strict_json(tmp_path / f'{ploter}_{tag}.json')
            assert set(data['net'].keys()) == {'x', 'x_e', 'y', 'y_e', 'rebin_list'}
            assert len(data['net']['x']) == 4
            if ext == 'pdf':
                _assert_truetype_pdf(tmp_path / f'{ploter}_{tag}.pdf')

            # Verify NaN gap breaks remain present in the rendered trace arrays.
            _, _, traces = captured[-1]
            line_x, line_y = traces[-1][1], traces[-1][2]
            if step:
                # Gap sits between bin 1 (right=4.0) and bin 2 (left=7.0).
                assert np.isnan(line_x[4]) and np.isnan(line_y[4])
                assert line_x[3] == 4.0 and line_x[5] == 7.0
            else:
                # Gap sits between bin 1 (center=3.0) and bin 2 (center=8.5).
                assert np.isnan(line_x[2]) and np.isnan(line_y[2])
                assert line_x[1] == 3.0 and line_x[3] == 8.5

            # On loglog=True, neither backend may leave non-positive values in traces.
            if loglog:
                for _, tx, ty in traces:
                    finite_x = tx[np.isfinite(tx)]
                    finite_y = ty[np.isfinite(ty)]
                    assert np.all(finite_x > 0.0)
                    assert np.all(finite_y > 0.0)

    # First bin starting at x=0 with positive rate must keep its step segment on loglog=True.
    zero_bins = np.array([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]])
    zero_t = np.mean(zero_bins, axis=1)
    zero_te = 0.5 * (zero_bins[:, 1] - zero_bins[:, 0])
    zero_r = np.array([5.0, 7.0, 10.0])
    zero_re = np.array([1.0, 1.0, 1.0])
    for ploter in ('plotly', 'matplotlib'):
        captured.clear()
        plot_pipe_rebin_curve(
            zero_bins,
            zero_t,
            zero_te,
            zero_r,
            zero_re,
            'Time (s)',
            'Counts per second',
            ploter=ploter,
            step=True,
            loglog=True,
            save_stem=str(tmp_path / f'zero_edge_{ploter}'),
        )
        step_x, step_y = captured[-1][2][-1][1], captured[-1][2][-1][2]
        assert np.isfinite(step_x[0]) and step_x[0] == pytest.approx(0.5)
        assert step_x[1] == pytest.approx(2.0)
        assert step_y[0] == pytest.approx(5.0) and step_y[1] == pytest.approx(5.0)

    # Global rcParams must remain untouched when plot_pipe_curves uses matplotlib.
    with mpl.rc_context({'font.family': 'serif', 'font.size': 14.0, 'pdf.fonttype': 3}):
        plot_pipe_curves(
            [{'x': [1.0, 2.0, 3.0], 'y': [4.0, 5.0, 6.0], 'mode': 'lines', 'name': 'curve'}],
            'Time (s)',
            'Rate',
            ploter='matplotlib',
            save_stem=str(tmp_path / 'isolated'),
            fig_data={'c': {'x': [1.0, 2.0, 3.0], 'y': [4.0, 5.0, 6.0]}},
        )
        assert mpl.rcParams['font.family'] == ['serif']
        assert mpl.rcParams['font.size'] == 14.0
        assert mpl.rcParams['pdf.fonttype'] == 3
    _assert_truetype_pdf(tmp_path / 'isolated.pdf')


def test_loglog_all_nonpositive_rates_save_cleanly_in_both_backends(tmp_path):
    """Verify loglog=True with all non-positive rates saves valid JSON and plots."""

    rebin_list = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])
    retime = np.mean(rebin_list, axis=1)
    retime_err = np.full(5, 0.5)
    rerate = np.array([-1.0, -2.0, 0.0, -1.0, -2.0])
    rerate_err = np.full(5, 1.0)

    for ploter, ext in (('plotly', 'html'), ('matplotlib', 'pdf')):
        for step, line_no_step, tag in (
            (True, False, 'step'),
            (False, True, 'line'),
            (False, False, 'markers'),
        ):
            stem = str(tmp_path / f'nonpos_{ploter}_{tag}')
            plot_pipe_rebin_curve(
                rebin_list,
                retime,
                retime_err,
                rerate,
                rerate_err,
                'Time (s)',
                'Counts per second',
                ploter=ploter,
                step=step,
                line_when_no_step=line_no_step,
                loglog=True,
                save_stem=stem,
            )
            assert (tmp_path / f'nonpos_{ploter}_{tag}.{ext}').exists()
            parsed = _load_strict_json(tmp_path / f'nonpos_{ploter}_{tag}.json')
            assert parsed['net']['y'] == [-1.0, -2.0, 0.0, -1.0, -2.0]
            if ext == 'pdf':
                _assert_truetype_pdf(tmp_path / f'nonpos_{ploter}_{tag}.pdf')


def test_pipe_json_sanitizes_nonfinite_values_and_saves_before_show(tmp_path, monkeypatch):
    """Verify strict JSON null conversion and save-before-show for Plotly."""

    raw_y = np.array([2.0, 3.0, -1.0, np.nan, np.inf, 8.0])
    raw_x = np.array([0.5, 1.5, 2.5, 4.0, 5.5, 6.5])
    seen_before_show = {}

    def failing_show(self, *args, **kwargs):

        seen_before_show['json'] = (tmp_path / 'gap_lc.json').exists()
        seen_before_show['html'] = (tmp_path / 'gap_lc.html').exists()
        raise RuntimeError('headless renderer unavailable')

    monkeypatch.setattr(go.Figure, 'show', failing_show)

    with pytest.raises(RuntimeError, match='headless renderer'):
        plot_pipe_curves(
            [{'x': raw_x, 'y': raw_y, 'mode': 'lines', 'name': 'net'}],
            'Time (s)',
            'Rate',
            ploter='plotly',
            save_stem=str(tmp_path / 'gap_lc'),
            show=True,
            fig_data={'net': {'x': raw_x, 'y': raw_y}},
        )

    assert seen_before_show == {'json': True, 'html': True}
    assert (tmp_path / 'gap_lc.json').exists()
    assert (tmp_path / 'gap_lc.html').exists()

    # Original caller arrays must remain unmutated.
    assert np.isnan(raw_y[3]) and np.isinf(raw_y[4])

    # Saved JSON must conform to strict RFC 8259 JSON (null instead of bare NaN/Infinity).
    parsed = _load_strict_json(tmp_path / 'gap_lc.json')
    assert parsed['net']['y'] == [2.0, 3.0, -1.0, None, None, 8.0]


def test_event_extract_curve_and_rebin_dual_backend_and_json(tmp_path):
    """Verify Event curve and rebin plotting support dual backends and JSON."""

    tte_path = tmp_path / 'gbm.fits'
    _write_synthetic_gbm_tte(tte_path)
    tte = gbmTTE(str(tte_path))
    tte.filter_time(timezero=0.0)
    tte.lc_t1t2 = [0.0, 20.0]
    tte.lc_binsize = 1.0
    tte.bs_deg = 0

    assert 'ploter' not in inspect.signature(Event.extract_spectrum).parameters

    with pytest.raises(ValueError, match='unsupported ploter'):
        tte.extract_curve(savepath=str(tmp_path / 'bad'), ploter='svg')
    with pytest.raises(ValueError, match='unsupported ploter'):
        tte.extract_rebin_curve(savepath=str(tmp_path / 'bad'), ploter='svg')

    # save=False must not write HTML/PDF or JSON files
    no_save_dir = tmp_path / 'no_save'
    tte.extract_curve(savepath=str(no_save_dir), autobs=False, save=False, ploter='matplotlib')
    assert not no_save_dir.exists()

    for ploter, ext in (('plotly', 'html'), ('matplotlib', 'pdf')):
        out_dir = tmp_path / f'event_{ploter}'
        tte.extract_curve(savepath=str(out_dir), autobs=True, save=True, ploter=ploter)
        assert (out_dir / f'lc.{ext}').exists()
        assert (out_dir / 'lc.json').exists()
        assert (out_dir / f'cum_lc.{ext}').exists()
        assert (out_dir / 'cum_lc.json').exists()

        lc_json = _load_strict_json(out_dir / 'lc.json')
        assert set(lc_json.keys()) == {'src', 'bkg'}
        cum_json = _load_strict_json(out_dir / 'cum_lc.json')
        assert set(cum_json.keys()) == {'cum'}

        tte.extract_rebin_curve(
            tranges=[[0.0, 6.0], [12.0, 20.0]],
            min_evt=10,
            savepath=str(out_dir),
            step=True,
            ploter=ploter,
        )
        assert (out_dir / f'rebin_lc.{ext}').exists()
        assert (out_dir / 'rebin_lc.json').exists()
        rebin_json = _load_strict_json(out_dir / 'rebin_lc.json')
        assert 'net' in rebin_json and 'rebin_list' in rebin_json['net']

        if ext == 'pdf':
            _assert_truetype_pdf(out_dir / 'lc.pdf')
            _assert_truetype_pdf(out_dir / 'cum_lc.pdf')
            _assert_truetype_pdf(out_dir / 'rebin_lc.pdf')


def test_image_dual_backend_image_curve_rebin_and_psf(tmp_path, monkeypatch):
    """Verify Image plotting methods support dual backends and strict JSON."""

    evt_path, src_reg, bkg_reg = _write_synthetic_ep_image_fits(tmp_path)

    def fake_xselect(self, commands):

        for cmd in commands:
            if cmd.startswith('save events '):
                target = cmd.split('save events ', 1)[1].strip()
                with fits.open(evt_path) as hdul:
                    hdul.writeto(target, overwrite=True)
            elif cmd.startswith('save curve ') or cmd.startswith('save spectrum '):
                target = cmd.split(' ', 2)[2].strip()
                spec_hdu = fits.BinTableHDU.from_columns(
                    [fits.Column(name='CHANNEL', format='I', array=np.array([0], dtype=np.int16))],
                    name='SPECTRUM',
                )
                spec_hdu.header['BACKSCAL'] = 1.0
                fits.HDUList([fits.PrimaryHDU(), spec_hdu]).writeto(target, overwrite=True)
            elif cmd.startswith('save image '):
                target = cmd.split('save image ', 1)[1].strip()
                fits.PrimaryHDU(data=np.zeros((8, 8))).writeto(target, overwrite=True)

        return '', ''

    monkeypatch.setattr(Image, '_run_xselect', fake_xselect)

    img = epImage(str(evt_path), str(src_reg), str(bkg_reg))
    img.filter_time(timezero=0.0)
    img.lc_t1t2 = [0.0, 20.0]
    img.lc_binsize = 2.0

    with pytest.raises(ValueError, match='unsupported ploter'):
        img.extract_image(savepath=str(tmp_path / 'bad_img'), ploter='bad')
    with pytest.raises(ValueError, match='unsupported ploter'):
        img.extract_curve(savepath=str(tmp_path / 'bad_lc'), sig=False, ploter='bad')
    with pytest.raises(ValueError, match='unsupported ploter'):
        img.extract_rebin_curve(savepath=str(tmp_path / 'bad_rebin'), ploter='bad')
    with pytest.raises(ValueError, match='unsupported ploter'):
        img.check_pileup(ploter='bad')

    for ploter, ext in (('plotly', 'html'), ('matplotlib', 'pdf')):
        out_dir = tmp_path / f'img_{ploter}'
        img.extract_image(savepath=str(out_dir), ploter=ploter)
        assert (out_dir / f'image.{ext}').exists()
        img_json = _load_strict_json(out_dir / 'image.json')
        assert set(img_json['image'].keys()) == {'x', 'y', 'z'}

        img.extract_curve(savepath=str(out_dir), sig=False, ploter=ploter)
        assert (out_dir / f'lc.{ext}').exists()
        assert (out_dir / 'lc.json').exists()
        assert (out_dir / f'cum_lc.{ext}').exists()
        assert (out_dir / 'cum_lc.json').exists()
        lc_json = _load_strict_json(out_dir / 'lc.json')
        assert set(lc_json.keys()) == {'src', 'bkg', 'net'}

        img.extract_rebin_curve(
            tranges=[[0.0, 8.0], [12.0, 20.0]],
            min_evt=5,
            savepath=str(out_dir),
            step=True,
            ploter=ploter,
        )
        assert (out_dir / f'rebin_lc.{ext}').exists()
        assert (out_dir / 'rebin_lc.json').exists()

        # Direct _plot_psf_pileup verification including r_min == 0 and QDP NaN row
        r_edges = np.array([0.0, 2.0, 6.0, 15.0, 40.0])
        r_c = 0.5 * (r_edges[:-1] + r_edges[1:])
        r_hw = 0.5 * (r_edges[1:] - r_edges[:-1])
        eef = np.array([0.25, 0.55, np.nan, 0.98])
        psf = np.array([8.0, 2.5, np.nan, 0.05])
        qdp = np.column_stack(
            [r_c, r_hw, np.zeros(4), np.zeros(4), eef, 0.05 * eef, eef, psf, 0.1 * psf, psf]
        )
        rad = np.logspace(np.log10(r_c[0]), np.log10(r_c[-1]), 20)
        psf_dir = out_dir / 'psf'
        psf_dir.mkdir(exist_ok=True)
        Image._plot_psf_pileup(qdp, rad, 8.0 / (1.0 + rad) ** 1.5, str(psf_dir), False, ploter)
        assert (psf_dir / f'psf.{ext}').exists()
        psf_json = _load_strict_json(psf_dir / 'psf.json')
        assert set(psf_json.keys()) == {'eef', 'psf'}
        assert psf_json['eef']['y'][2] is None

        if ext == 'pdf':
            _assert_truetype_pdf(out_dir / 'image.pdf')
            _assert_truetype_pdf(out_dir / 'lc.pdf')
            _assert_truetype_pdf(out_dir / 'cum_lc.pdf')
            _assert_truetype_pdf(out_dir / 'rebin_lc.pdf')
            _assert_truetype_pdf(psf_dir / 'psf.pdf')


def test_batpipe_extract_curve_and_rebin_dual_backend_and_json(tmp_path, monkeypatch):
    """Verify batPipe curve and rebin methods support dual backends and JSON."""

    bat_evt = tmp_path / 'bat_evt.fits'
    bat_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name='TIME', format='D', array=np.array([7.0e8]))],
        name='EVENTS',
    )
    bat_hdu.header['UTCFINIT'] = 0.0
    fits.HDUList([fits.PrimaryHDU(), bat_hdu]).writeto(bat_evt, overwrite=True)

    pipe = batPipe.__new__(batPipe)
    pipe._ufevtfile = str(bat_evt)
    pipe._timezero = 7.0e8
    pipe._lc_binsize = 1.0
    pipe._lc_t1t2 = [0.0, 10.0]
    pipe._lc_ebins = [15, 150]
    pipe._lc_dets = None
    pipe._extracted_lc_params = pipe._lc_params
    monkeypatch.setattr(pipe, '_extract_curve', lambda std=False: None)

    edges = np.arange(11, dtype=float)
    pipe.lc_bins = edges
    pipe.lc_bin_list = np.column_stack((edges[:-1], edges[1:]))
    pipe.lc_time = 0.5 * (edges[:-1] + edges[1:])
    pipe.lc_net_rate = np.array([1.0, 2.0, 15.0, np.nan, 20.0, 5.0, 2.0, 1.0, 1.0, 1.0])
    pipe.lc_net_rate_err = np.full(10, 0.5)
    pipe.lc_net_cts = np.where(np.isfinite(pipe.lc_net_rate), pipe.lc_net_rate, 0.0)
    pipe.lc_net_cts_err = pipe.lc_net_rate_err.copy()
    pipe.lc_net_crate = np.nancumsum(pipe.lc_net_rate)

    with pytest.raises(ValueError, match='unsupported ploter'):
        pipe.extract_curve(savepath=str(tmp_path / 'bad'), sig=False, ploter='bad')
    with pytest.raises(ValueError, match='unsupported ploter'):
        pipe.extract_rebin_curve(savepath=str(tmp_path / 'bad'), ploter='bad')

    for ploter, ext in (('plotly', 'html'), ('matplotlib', 'pdf')):
        out_dir = tmp_path / f'bat_{ploter}'
        pipe.extract_curve(savepath=str(out_dir), sig=False, ploter=ploter)
        assert (out_dir / f'lc.{ext}').exists()
        lc_json = _load_strict_json(out_dir / 'lc.json')
        assert lc_json['net']['y'][3] is None
        assert (out_dir / f'cum_lc.{ext}').exists()
        assert (out_dir / 'cum_lc.json').exists()

        for step_flag in (False, True):
            sub_dir = out_dir / f'step_{int(step_flag)}'
            pipe.extract_rebin_curve(
                tranges=[[0.0, 3.0], [6.0, 10.0]],
                min_sigma=1.0,
                savepath=str(sub_dir),
                step=step_flag,
                ploter=ploter,
            )
            assert (sub_dir / f'rebin_lc.{ext}').exists()
            _load_strict_json(sub_dir / 'rebin_lc.json')
            if ext == 'pdf':
                _assert_truetype_pdf(sub_dir / 'rebin_lc.pdf')

        if ext == 'pdf':
            _assert_truetype_pdf(out_dir / 'lc.pdf')
            _assert_truetype_pdf(out_dir / 'cum_lc.pdf')

    assert DARK_COLORS[0] == '#2166AC'
    assert LIGHT_COLORS[0] == '#4393C3'
