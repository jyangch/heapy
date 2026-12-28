# MVT Test Notes

This directory contains local regression tests and saved diagnostics for
the `heapy.temp.mvt` Haar minimum variability timescale implementation.

## Test Coverage

- `test_mvt.py` checks the Haar core, wrappers, plotting defaults, and the
  upstream `grb_lc.txt.gz` reference result.
- `test_real_grb_validation.py` checks saved real-GRB pgSignal and direct
  MVT artifacts under `tests/temp/output` for the retained validation set:
  `080730B`, `110213A`, `120119A`, `211211A`, and `230307A`.

## Reference Contract

- The algorithm follows `nrbutler/mvt` with the upstream scale filter
  `pspec0 > 0`.
- There is no `drop_nonfinite` parameter and no local noise-spike
  filtering in the algorithm path.
- Saved MVT diagnostics must not contain legacy filtering keys:
  `drop_nonfinite`, `first_dropped_tau`, or `first_noise_spike_tau`.
- `plot_haar_scaleogram` and `MVT.save` default to `max_dt=100.0`, matching
  the upstream README demonstration extent.
- `tests/temp/input/grb_lc.txt.gz` is the upstream reference light curve.
  With README parameters, the expected result is:

```text
MVT = 2.2057059239612933
err = 0.2193568573572868
T_beta = 0.8705091340741593
```

## NumPy 2 Compatibility

The upstream code computes `scl2 = scl**2` where `scl` can be a NumPy
`int32` scalar. Under NumPy 2, large scales such as `65536` can overflow
in that scalar operation. The port casts the scale to a Python integer and
computes the square in floating point before division.

## Running Tests

```bash
PYTHONPYCACHEPREFIX=/private/tmp/heapy_pycache \
MPLCONFIGDIR=/private/tmp/heapy_mplconfig \
NUMBA_CACHE_DIR=/private/tmp/heapy_numba_cache \
pytest tests/temp -q
```
