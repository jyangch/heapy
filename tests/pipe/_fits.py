"""Create small FITS observations and emulate XSELECT for pipeline tests."""

from astropy.io import fits
import numpy as np


def write_img_evt_fits(path, times, pis, gtis, tstart=None, xrtvsub=None):
    """Write an imaging event list with GTIs and optional Swift substrate bias."""

    times = np.asarray(times, dtype=np.float64)
    pis = np.asarray(pis, dtype=np.int16)
    xs = np.full(len(times), 500.0, dtype=np.float32)
    ys = np.full(len(times), 500.0, dtype=np.float32)

    ev_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=times),
            fits.Column(name='PI', format='I', array=pis),
            fits.Column(name='X', format='E', array=xs),
            fits.Column(name='Y', format='E', array=ys),
        ],
        name='EVENTS',
    )
    ev_hdu.header['TSTART'] = float(times[0] if tstart is None and len(times) else (tstart or 0.0))
    ev_hdu.header['UTCFINIT'] = -20.0
    if xrtvsub is not None:
        ev_hdu.header['XRTVSUB'] = xrtvsub

    gti_arr = np.asarray(gtis, dtype=np.float64).reshape(-1, 2)
    gti_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='START', format='D', array=gti_arr[:, 0]),
            fits.Column(name='STOP', format='D', array=gti_arr[:, 1]),
        ],
        name='GTI',
    )
    fits.HDUList([fits.PrimaryHDU(), ev_hdu, gti_hdu]).writeto(path, overwrite=True)


def _write_pi_fits(path, backscal):
    """Write a minimal SPECTRUM FITS file."""

    sp_hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='CHANNEL', format='I', array=np.array([0, 1], dtype=np.int16)),
            fits.Column(name='COUNTS', format='J', array=np.array([10, 20], dtype=np.int32)),
        ],
        name='SPECTRUM',
    )
    sp_hdu.header['BACKSCAL'] = float(backscal)
    fits.HDUList([fits.PrimaryHDU(), sp_hdu]).writeto(path, overwrite=True)


def write_corr_fits(path, times, corrfacts):
    """Write a minimal Swift LCCORRFACT FITS file."""

    hdu = fits.BinTableHDU.from_columns(
        [
            fits.Column(name='TIME', format='D', array=np.asarray(times, dtype=np.float64)),
            fits.Column(name='CORRFACT', format='D', array=np.asarray(corrfacts, dtype=np.float64)),
        ],
        name='LCCORRFACT',
    )
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def write_bat_ufevt(path, tstart=1000.0, tstop=1100.0, trigtime=1010.0):
    """Write a minimal Swift BAT unfiltered event FITS file."""

    ev_hdu = fits.BinTableHDU.from_columns(
        [fits.Column(name='TIME', format='D', array=np.array([tstart, tstop]))],
        name='EVENTS',
    )
    ev_hdu.header['RA_OBJ'] = 123.4
    ev_hdu.header['DEC_OBJ'] = -45.6
    ev_hdu.header['UTCFINIT'] = -20.0
    ev_hdu.header['TRIGTIME'] = trigtime
    ev_hdu.header['TSTART'] = tstart
    ev_hdu.header['TSTOP'] = tstop
    fits.HDUList([fits.PrimaryHDU(), ev_hdu]).writeto(path, overwrite=True)


def install_fake_xselect(monkeypatch, cls, src_times, bkg_times, src_bs=1.0, bkg_bs=4.0):
    """Install a mock xselect runner on ``cls``."""

    state = {'calls': [], 'src_bs': src_bs, 'bkg_bs': bkg_bs}

    def fake_run_xselect(commands, **kwargs):

        state['calls'].append(list(commands))
        for cmd in commands:
            if cmd.startswith('save spectrum '):
                out = cmd[len('save spectrum ') :]
                bs = (
                    state['bkg_bs']
                    if out.endswith('bkg.pi') or out.endswith('.bkg')
                    else state['src_bs']
                )
                _write_pi_fits(out, bs)
            elif cmd.startswith('save events ') or cmd.startswith('save event '):
                out = cmd.split()[-1]
                ts = bkg_times if out.endswith('bkg.evt') else src_times
                write_img_evt_fits(out, ts, np.full(len(ts), 100), [[ts[0], ts[-1]]])
            elif cmd.startswith('save curve '):
                out = cmd[len('save curve ') :]
                fits.HDUList([fits.PrimaryHDU()]).writeto(out, overwrite=True)

        return '', ''

    monkeypatch.setattr(cls, '_run_xselect', staticmethod(fake_run_xselect))

    return state
