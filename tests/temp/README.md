# Haar MVT reference tests

The temporal suite includes regression tests for the `heapy.temp.mvt`
Haar minimum variability timescale implementation.

## Test Coverage

- `test_mvt.py` checks the Haar core, wrappers, plotting defaults, and the
  upstream `grb_lc.txt.gz` reference result.
- `test_real_grb_validation.py` runs the bundled reference curve and a
  synthetic high-MET burst. The optional `local_data` cases also compare
  recomputed results for `080730B`, `110213A`, `120119A`, `211211A` and
  `230307A` with saved diagnostics.

## Reference Contract

- The algorithm follows `nrbutler/mvt` with the upstream scale filter
  `pspec0 > 0`.
- There is no `drop_nonfinite` parameter and no local noise-spike
  filtering in the algorithm path.
- Saved MVT diagnostics must not contain legacy filtering keys:
  `drop_nonfinite`, `first_dropped_tau`, or `first_noise_spike_tau`.
- `plot_haar_scaleogram` and `MVT.save` default to `max_dt=100.0`, matching
  the upstream README demonstration extent.
- [grb_lc.txt.gz](input/grb_lc.txt.gz) comes from the
  [nrbutler/mvt example](https://github.com/nrbutler/mvt).
  The regression tests use a 0.0001 s sample interval and compare the
  following values with relative tolerance `1e-6`.

```text
MVT = 2.205705540343821 s
err = 0.21935702713108172 s
T_beta = 0.8705088152093676 s
```

An earlier reference run gave MVT = 2.2057059239612933 s,
err = 0.2193568573572868 s and T_beta = 0.8705091340741593 s. All three
values agree with the regression targets above within the stated tolerance.

## NumPy 2 Compatibility

The upstream code computes `scl2 = scl**2` where `scl` can be a NumPy
`int32` scalar. Under NumPy 2, large scales such as `65536` can overflow
in that scalar operation. The port casts the scale to a Python integer and
computes the square in floating point before division.

## Running Tests

```bash
python -m pytest tests/temp -q -rs
python -m pytest tests/temp -q -rs -m local_data
```

Each optional case reads `pgsignal_background_arrays.npz`,
`pgsignal_mvt_summary.json` and `mvt/mvt_res.json` from
`tests/temp/output/<GRB>/pgsignal_current/`. The arrays select which
cases to run. Once present, both corresponding JSON files are required.
