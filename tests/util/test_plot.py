"""Regression tests for ``heapy.util.plot`` and standalone plotter isolation."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objs as go

from heapy.auto.signal_util import SignalPlotter
from heapy.geos.skymap import gbmSkyMap
from heapy.pipe.pipe_util import build_rebin_line_xy, build_rebin_step_xy
from heapy.temp.temp_util import CwtPlotter, LagPlotter, MvtPlotter, TxxPlotter
from heapy.util.plot import (
    DARK_COLORS,
    LIGHT_COLORS,
    PLT_RCPARAMS,
    apply_axes_ticks,
    apply_plotly_layout,
    apply_plt_legend,
    color_to_rgba,
    plt_rc_context,
)


def test_plot_palettes_and_rc_context_isolation():
    """Verify palettes, paper typography defaults, and non-mutating rc_context."""

    assert len(DARK_COLORS) == 24
    assert len(LIGHT_COLORS) == 24
    assert PLT_RCPARAMS['font.family'] == 'sans-serif'
    assert PLT_RCPARAMS['font.sans-serif'] == ['Arial', 'Helvetica']
    assert PLT_RCPARAMS['mathtext.fontset'] == 'stixsans'
    assert PLT_RCPARAMS['font.size'] == 7
    assert PLT_RCPARAMS['pdf.fonttype'] == 42
    assert PLT_RCPARAMS['ps.fonttype'] == 42
    assert PLT_RCPARAMS['savefig.dpi'] == 500
    assert PLT_RCPARAMS['legend.frameon'] is False

    orig_font_size = mpl.rcParams['font.size']
    orig_dpi = mpl.rcParams['savefig.dpi']
    with plt_rc_context({'font.size': 9}):
        assert mpl.rcParams['font.size'] == 9
        assert mpl.rcParams['mathtext.fontset'] == 'stixsans'
        assert mpl.rcParams['savefig.dpi'] == 500

    assert mpl.rcParams['font.size'] == orig_font_size
    assert mpl.rcParams['savefig.dpi'] == orig_dpi


def test_apply_axes_ticks_legend_placement_and_plotly_layout():
    """Verify inward tick styling, inline vs outside-right legend bbox, and Plotly layout."""

    with plt_rc_context():
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        ax.plot([0, 1], [0, 1], label='series 0')
        apply_axes_ticks(ax, labelbottom=False)
        apply_plt_legend(ax, inline_max=8)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_bbox = ax.get_window_extent(renderer)
        inline_legend = ax.get_legend()
        assert inline_legend is not None
        assert inline_legend.get_frame_on() is False
        inline_bbox = inline_legend.get_window_extent(renderer)
        assert inline_bbox.x0 >= ax_bbox.x0
        assert inline_bbox.x1 <= ax_bbox.x1

        ax_right = ax.twinx()
        apply_axes_ticks(ax_right, right_axis=True)
        assert ax_right.yaxis.get_ticks_position() == 'right'

        for i in range(1, 10):
            ax.plot([0, 1], [i, i + 1], label=f'series {i}')
        apply_plt_legend(ax, inline_max=8)
        fig.canvas.draw()
        overflow_legend = ax.get_legend()
        assert overflow_legend is not None
        assert overflow_legend.get_frame_on() is False
        overflow_bbox = overflow_legend.get_window_extent(renderer)
        assert overflow_bbox.x0 >= ax_bbox.x1
        plt.close(fig)

    assert color_to_rgba(DARK_COLORS[0], 0.5) == 'rgba(33, 102, 172, 0.500000)'

    pfig = go.Figure()
    apply_plotly_layout(pfig, height=500, width=700)
    assert pfig.layout.height == 500
    assert pfig.layout.width == 700
    assert list(pfig.layout.colorway) == list(LIGHT_COLORS)
    assert pfig.layout.legend.xanchor == 'right'
    assert pfig.layout.legend.yanchor == 'bottom'


def test_standalone_plotters_and_skymap_enforce_shared_rc_without_leaking(tmp_path):
    """Verify standalone Plotter classes and gbmSkyMap stay immune to caller global rcParams."""

    dirty_rc = {
        'font.family': 'serif',
        'font.size': 14.0,
        'axes.labelsize': 14.0,
        'legend.frameon': True,
        'pdf.fonttype': 3,
    }
    time = np.linspace(0.0, 10.0, 20)
    vals = np.sin(time) + 5.0
    edges = np.array([0.0, 5.0, 10.0])

    with mpl.rc_context(dirty_rc):
        sp = SignalPlotter()
        sp.plot_curve(time, vals, vals, bak=np.ones_like(time))
        sp.plot_block(edges, np.array([5.0, 5.0]), np.array([4.0, 4.0]))
        sp.plot_snr(edges, np.array([1.0, 4.0]), 3.0)
        assert sp.ax_top.yaxis.label.get_fontsize() == 7.0
        assert sp.ax_top.get_legend().get_frame_on() is False
        assert sp.ax_bot_twinx.get_legend().get_frame_on() is False
        sp.save(str(tmp_path / 'signal.pdf'))

        tp = TxxPlotter()
        tp.plot_curve(time, vals, bak=np.ones_like(time))
        tp.plot_ccts(time, np.cumsum(vals), np.arange(len(time)))
        assert tp.ax_top.yaxis.label.get_fontsize() == 7.0
        assert tp.ax_top.get_legend().get_frame_on() is False
        tp.save(str(tmp_path / 'txx.pdf'))

        lp = LagPlotter()
        lp.plot_curves(time, vals, vals * 0.9)
        assert lp.ax_top.yaxis.label.get_fontsize() == 7.0
        assert lp.ax_top.get_legend().get_frame_on() is False
        lp.save(str(tmp_path / 'lag.pdf'))

        mp = MvtPlotter()
        mp.plot_curve(time, vals)
        assert mp.ax_top.yaxis.label.get_fontsize() == 7.0
        mp.save(str(tmp_path / 'mvt.pdf'))

        cp = CwtPlotter()
        cp.plot_curve(time, vals)
        assert cp.ax_top.yaxis.label.get_fontsize() == 7.0
        cp.save(str(tmp_path / 'cwt.pdf'))

        sm = gbmSkyMap()
        sm.add_source(120.0, 30.0, name='SRC')
        src_texts = [txt for txt in sm.ax.texts if txt.get_text() == 'SRC']
        assert len(src_texts) == 1
        assert src_texts[0].get_fontfamily() == ['sans-serif']
        sm.save(str(tmp_path / 'skymap.pdf'))

        # Global rcParams inside caller context must remain unmodified.
        assert mpl.rcParams['font.family'] == ['serif']
        assert mpl.rcParams['font.size'] == 14.0
        assert mpl.rcParams['legend.frameon'] is True
        assert mpl.rcParams['pdf.fonttype'] == 3

    for stem in ('signal', 'txx', 'lag', 'mvt', 'cwt', 'skymap'):
        pdf_bytes = (tmp_path / f'{stem}.pdf').read_bytes()
        assert b'/Subtype /CIDFontType2' in pdf_bytes
        assert b'/Subtype /Type3' not in pdf_bytes
        assert b'Serif' not in pdf_bytes


def test_rebin_plot_xy_breaks_across_discontinuous_tranges_only():
    """Verify gap insertion breaks disjoint tranges while preserving contiguous high-MET grids."""

    disjoint = np.array([[0.0, 2.0], [2.0, 4.0], [7.0, 10.0], [10.0, 12.8]])
    times = np.mean(disjoint, axis=1)
    rates = np.array([10.0, -30.0, 60.0, 20.0])
    errs = np.array([1.0, 2.0, 3.0, 1.5])

    step_x, step_y = build_rebin_step_xy(disjoint, rates)
    nan_idx = np.flatnonzero(np.isnan(step_x))
    assert nan_idx.tolist() == [4]
    assert np.isnan(step_y[4])
    assert step_x[3] == 4.0 and step_x[5] == 7.0

    line_x, line_y, line_yerr = build_rebin_line_xy(disjoint, times, rates, errs)
    assert np.flatnonzero(np.isnan(line_x)).tolist() == [2]
    assert np.isnan(line_y[2]) and np.isnan(line_yerr[2])

    # Contiguous 1 ms bins at high MET must not insert false NaN breaks.
    met_edges = 7.0e8 + np.arange(5, dtype=float) * 0.001
    met_rebin = np.column_stack((met_edges[:-1], met_edges[1:]))
    met_step_x, _ = build_rebin_step_xy(met_rebin, np.ones(4))
    assert not np.any(np.isnan(met_step_x))
