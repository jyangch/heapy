"""Shared publication-grade plotting style and helpers for HEAPY.

Aligns HEAPY's Matplotlib and Plotly styling with ``bayspec.util.plot``:
curated 24-color dark/light palettes, Arial/Helvetica sans-serif with
``stixsans`` mathtext, compact single-column typography (7 pt labels,
inward mirrored ticks, capless error bars, frameless legends, TrueType
type-42 PDF/PS embedding at 500 dpi), and consistent Plotly layouts.
"""

import functools

import matplotlib as mpl
import matplotlib.pyplot as plt

DARK_COLORS = (
    '#2166AC',
    '#B2182B',
    '#147A6E',
    '#D4720C',
    '#762A83',
    '#238443',
    '#C51B7D',
    '#8C510A',
    '#253494',
    '#66A61E',
    '#C84B31',
    '#5E4FA2',
    '#0E7C9E',
    '#A6761D',
    '#9E1F63',
    '#4D4D4D',
    '#3B5B92',
    '#882255',
    '#1B7837',
    '#B35806',
    '#6A3D9A',
    '#7F7F26',
    '#A65628',
    '#737373',
)

LIGHT_COLORS = (
    '#4393C3',
    '#D6604D',
    '#44AA99',
    '#F09436',
    '#9970AB',
    '#5AAE61',
    '#DE77AE',
    '#BF812D',
    '#5C78C4',
    '#91C73E',
    '#F46D43',
    '#8073AC',
    '#38A3C7',
    '#D4A64A',
    '#CC6677',
    '#7F7F7F',
    '#6BAED6',
    '#B85A88',
    '#41AB5D',
    '#E08214',
    '#9E7CC1',
    '#B5B552',
    '#CD8456',
    '#A6A6A6',
)

PLT_RCPARAMS = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica'],
    'font.size': 7,
    'font.weight': 'normal',
    'text.color': '0.15',
    'text.usetex': False,
    'text.antialiased': True,
    'mathtext.fontset': 'stixsans',
    'figure.dpi': 300,
    'figure.facecolor': 'white',
    'figure.titlesize': 7,
    'figure.titleweight': 'normal',
    'axes.spines.top': True,
    'axes.spines.right': True,
    'axes.spines.bottom': True,
    'axes.spines.left': True,
    'axes.facecolor': 'white',
    'axes.edgecolor': '0.15',
    'axes.linewidth': 0.55,
    'axes.grid': False,
    'axes.axisbelow': True,
    'axes.labelcolor': '0.15',
    'axes.labelsize': 7,
    'axes.labelweight': 'normal',
    'axes.labelpad': 4,
    'axes.titlesize': 7,
    'axes.titleweight': 'normal',
    'axes.titlelocation': 'center',
    'axes.titlepad': 4,
    'axes.unicode_minus': True,
    'axes.formatter.use_mathtext': True,
    'axes.prop_cycle': mpl.cycler(color=DARK_COLORS[:8]),
    'xtick.color': '0.15',
    'ytick.color': '0.15',
    'xtick.labelcolor': '0.15',
    'ytick.labelcolor': '0.15',
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.minor.width': 0.35,
    'ytick.minor.width': 0.35,
    'xtick.major.pad': 3,
    'ytick.major.pad': 3,
    'xtick.top': True,
    'ytick.right': True,
    'lines.linewidth': 0.5,
    'lines.markeredgewidth': 0.5,
    'lines.solid_capstyle': 'butt',
    'lines.antialiased': True,
    'errorbar.capsize': 0,
    'patch.linewidth': 0.5,
    'patch.antialiased': True,
    'legend.fontsize': 6.5,
    'legend.title_fontsize': 6.5,
    'legend.labelcolor': '0.15',
    'legend.frameon': False,
    'legend.handlelength': 1.5,
    'legend.handletextpad': 0.5,
    'legend.borderaxespad': 0.5,
    'legend.labelspacing': 0.36,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 500,
    'savefig.facecolor': 'white',
    'savefig.transparent': False,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
}


def check_ploter(ploter, supported=('plotly', 'matplotlib')):
    """Validate that ``ploter`` is one of ``supported`` backend names.

    Args:
        ploter: Plotting backend name to validate.
        supported: Allowed backend names.

    Raises:
        ValueError: If ``ploter`` is not in ``supported``.
    """

    if ploter not in supported:
        raise ValueError(f'unsupported ploter: {ploter}, expected one of {supported}')


def apply_plt_rcparams():
    """Apply the shared paper matplotlib style globally."""

    mpl.rcParams.update(PLT_RCPARAMS)


def plt_rc_context(overrides=None):
    """Return a context manager applying the shared paper matplotlib style.

    Keeps the caller's global ``matplotlib.rcParams`` untouched outside the
    ``with`` block while guaranteeing consistent Arial/Helvetica typography,
    inward tick geometry, and TrueType (type-42) PDF/PS embedding.

    Args:
        overrides: Optional mapping of extra ``rcParams`` entries merged on
            top of :data:`PLT_RCPARAMS`.

    Returns:
        A :class:`matplotlib.RcParams` context manager.
    """

    rc = PLT_RCPARAMS if overrides is None else {**PLT_RCPARAMS, **overrides}

    return plt.rc_context(rc)


def use_plt_rc(func):
    """Wrap ``func`` so it runs inside :func:`plt_rc_context`.

    Ensures standalone plotter methods apply the shared paper typography,
    tick, legend, and PDF settings without mutating global ``rcParams``.

    Args:
        func: Callable to decorate.

    Returns:
        Wrapped callable preserving ``func``'s metadata.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):

        with plt_rc_context():
            return func(*args, **kwargs)

    return wrapper


def apply_axes_ticks(ax, labelbottom=True, right_axis=False):
    """Apply the shared inward, mirrored minor-tick style to ``ax``.

    Args:
        ax: Matplotlib ``Axes`` to configure in place.
        labelbottom: When ``True``, display bottom x-axis tick labels.
        right_axis: Set ``True`` for a right-hand ``twinx`` axis so ticks
            and labels appear only on the right spine.
    """

    ax.minorticks_on()

    if right_axis:
        ax.yaxis.set_ticks_position('right')
        ax.tick_params(axis='y', which='both', direction='in', labelleft=False, labelright=True)
    else:
        ax.xaxis.set_ticks_position('both')
        ax.yaxis.set_ticks_position('both')
        ax.tick_params(
            axis='x', which='both', direction='in', labeltop=False, labelbottom=labelbottom
        )
        ax.tick_params(axis='y', which='both', direction='in', labelleft=True, labelright=False)


def apply_plt_legend(ax, inline_max=8, max_rows=40, **kwargs):
    """Place a frameless legend inside ``ax``, or outside right when crowded.

    Mirrors ``bayspec.util.plot.apply_plt_legend``: keeps the legend inside
    the axes when the entry count is at most ``inline_max`` and moves it to
    the right edge wrapped into columns when larger.

    Args:
        ax: Matplotlib ``Axes`` whose legend handles are rendered.
        inline_max: Maximum number of legend entries kept inside ``ax``.
        max_rows: Maximum rows per column when moved outside ``ax``.
        **kwargs: Optional keyword overrides forwarded to ``ax.legend``.
    """

    handles, labels = ax.get_legend_handles_labels()

    if not labels:
        return

    if len(labels) <= inline_max:
        ax.legend(**kwargs)
    else:
        ncol = -(-len(labels) // max_rows)
        defaults = {
            'loc': 'upper left',
            'bbox_to_anchor': (1.01, 1.0),
            'ncol': ncol,
            'fontsize': 'x-small',
            'columnspacing': 0.8,
            'handletextpad': 0.4,
            'labelspacing': 0.3,
            'borderaxespad': 0.0,
            'frameon': False,
        }
        defaults.update(kwargs)
        ax.legend(handles, labels, **defaults)


def color_to_rgba(color, opacity=1.0):
    """Convert a matplotlib color plus opacity into a Plotly ``rgba`` string.

    Args:
        color: Any color specification accepted by ``matplotlib.colors.to_rgba``.
        opacity: Alpha opacity in ``[0, 1]``.

    Returns:
        CSS ``rgba(r, g, b, a)`` string.
    """

    rgba = mpl.colors.to_rgba(color)
    r, g, b = (int(channel * 255) for channel in rgba[:3])

    return f'rgba({r}, {g}, {b}, {opacity:f})'


def apply_plotly_layout(fig, height=600, width=800):
    """Apply the shared white template, colorway, size, and legend anchor to ``fig``.

    Args:
        fig: Plotly ``Figure`` instance updated in place.
        height: Figure height in pixels.
        width: Figure width in pixels.
    """

    fig.update_layout(
        template='plotly_white',
        colorway=list(LIGHT_COLORS),
        height=height,
        width=width,
        legend=dict(x=1, y=1, xanchor='right', yanchor='bottom'),
    )
