# Testing HEAPY

Run the suite from the repository root with Python 3.10 or later. Use a
virtual environment so the tests exercise the checkout and its dependencies.

```bash
python -m pip install -e . pytest ruff
python -m pytest -q -rs
```

The standard tests use synthetic event files, bundled reference data and
simulated mission tools. They do not require a HEASoft installation or a
Swift archive download. HTTP tests need permission to bind a temporary
loopback port. Run as a regular user so file-permission tests are meaningful.

## Selecting checks

| Goal | Command |
| --- | --- |
| Run just the self-contained suite | `python -m pytest -q -m "not local_data"` |
| Recompute available local GRB benchmarks | `python -m pytest -q -rs -m local_data` |
| Check Swift retrieval and the index builder offline | `python -m pytest -q tests/data/test_retrieve.py tests/scripts` |
| Check pipeline light-curve state | `python -m pytest -q tests/pipe -k curve_state` |
| Check region handling and the loopback server | `python -m pytest -q tests/region tests/pipe/test_image_region.py` |
| Check example notebooks, links, redaction and dual-MIME outputs | `python -m pytest -q tests/test_examples.py` |

The [Haar reference curve](temp/README.md) runs on every checkout. The
`local_data` tests also recompute estimates from any available saved GRB
arrays. A fresh checkout reports one explicit skip for this group. Local
diagnostics under `tests/temp/output/` stay outside version control.

## Matching CI

GitHub Actions runs the suite on Linux with Python 3.10 and 3.12. For a
headless run, set `MPLBACKEND=Agg`. Run these additional checks from a POSIX
shell with Node.js available for the JavaScript syntax check.

```bash
ruff check heapy tests scripts setup.py examples
ruff format --check heapy tests scripts setup.py
for module in heapy/region/ui/*.js; do
  node --input-type=module --check < "$module" || exit 1
done
```

The [wheel check](../.github/workflows/ci.yml) runs outside the checkout in
a separate virtual environment that reuses the runner's dependencies. It
verifies the installed import path, compares the Swift index and UI files
with their sources, checks for development files and runs both CLI entry
points. The workflow does not regenerate the [Swift index](../scripts/README.md).
