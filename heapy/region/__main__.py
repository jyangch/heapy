"""Command-line entry point for ``heapy-region`` and ``python -m heapy.region``."""

import argparse

from .app import _EXPORT_COORD_SYSTEMS, select_region


def _build_cli_parser():
    """Construct the ``argparse`` parser for ``heapy-region``."""

    parser = argparse.ArgumentParser(
        prog='heapy-region',
        description='Launch the HEAPY interactive X-ray region selector.',
    )
    parser.add_argument('file', help='Path to the X-ray EVENTS FITS file (.evt/.evt.gz/.fits).')
    parser.add_argument('--src', default=None, help='Initial source .reg file and save target.')
    parser.add_argument('--bkg', default=None, help='Initial background .reg file and save target.')
    parser.add_argument(
        '--arm',
        default=None,
        help='Optional WXT pure-exclusion arm.reg file (external exclusion only).',
    )
    parser.add_argument(
        '--overlay',
        action='append',
        default=None,
        help='Read-only reference .reg overlay path (repeatable).',
    )
    parser.add_argument(
        '--coord-sys',
        choices=_EXPORT_COORD_SYSTEMS,
        default='physical',
        help='Default export coordinate system.',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=0,
        help='Loopback TCP port (default: 0 for automatic free port).',
    )
    parser.add_argument(
        '--no-browser',
        action='store_true',
        help='Do not automatically open a browser window.',
    )
    parser.add_argument(
        '--allow-browse-dir',
        default=None,
        help='Directory root allowed for read-only .reg browsing.',
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Directory root allowed for saving source/background .reg files.',
    )

    return parser


def main(argv=None):
    """Run the ``heapy-region`` command-line interface."""

    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    selection = select_region(
        args.file,
        regfile=args.src,
        bkregfile=args.bkg,
        overlays=args.overlay,
        armregfile=args.arm,
        arm=args.arm is not None,
        coord_sys=args.coord_sys,
        port=args.port,
        open_browser=False if args.no_browser else 'auto',
        allow_browse_dir=args.allow_browse_dir,
        output_dir=args.output_dir,
    )
    if selection['saved']:
        print(f'Saved source: {selection["regfile"]}')
        print(f'Saved background: {selection["bkregfile"]}')
    else:
        print('Exited without saving region files.')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
