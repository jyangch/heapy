# HEAPY Examples

This directory contains runnable tutorials and mission-pipeline notebooks
covering HEAPY's core capabilities — from offline synthetic timing analysis and
interactive X-ray region selection to public multi-mission reduction of
**`GRB 241025A` (`EP241025a`)** and joint spectral fitting with
[BaySpec](https://github.com/jyangch/bayspec).

## Notebook Catalog

| Notebook | Topic / Mission | Prerequisites | Network | External Tools | Committed Outputs |
| --- | --- | --- | --- | --- | --- |
| [basics/signal_and_baseline.ipynb](basics/signal_and_baseline.ipynb) | `Baseline`, `Polynomial`, `pgSignal`, `ppSignal`, `ggSignal` | `heapyx` | None | None | Static PNG |
| [basics/temporal_analysis.ipynb](basics/temporal_analysis.ipynb) | `Txx` (`T90`), `Lag`, `MVT` (Haar), `CWT` | `heapyx` | None | None | Static PNG |
| [basics/region_selector.ipynb](basics/region_selector.ipynb) | Synthetic X-ray `EVENTS`, DS9 regions, `heapy.region` diagnostics & browser selector | `heapyx` | None | None | Static PNG |
| [gbm/gbm.ipynb](gbm/gbm.ipynb) | Fermi-GBM (`bn241025067`): geometry, light curves, `T90`, OGIP spectra + DRMs | `heapyx`, `gbm_drm_gen` | HEASARC | `gbm_drm_gen` | Dual-MIME Plotly + PNG |
| [gbm/gbm_search.ipynb](gbm/gbm_search.ipynb) | Fermi-GBM multi-detector search + 30-orbit `fermi_utc_goback` comparison | `heapyx` | HEASARC | None | Static PNG / Dual-MIME |
| [swift/swift_bat.ipynb](swift/swift_bat.ipynb) | Swift-BAT (`01262165000`): offline GRB index, auto-download, light curves, `T90`, pre-slew PHA + DRM | `heapyx` | UKSSDC | HEASoft + Swift CALDB | Dual-MIME Plotly + PNG |
| [swift/swift_xrt.ipynb](swift/swift_xrt.ipynb) | Swift-XRT (`01262165000`): PC 2-D imaging/PSF/`xrtlccorr`/spectrum & WT 1-D strip-scaled quick-look diagnostics | `heapyx` | UKSSDC | **HEASoft >= 6.35** + Swift CALDB | Dual-MIME Plotly + PNG |
| [ep/ep_wxt.ipynb](ep/ep_wxt.ipynb) | Einstein Probe WXT (`EP241025a`) reduction template | `heapyx`, local EP data | None | HEASoft | None (proprietary template) |
| [ep/ep_fxt.ipynb](ep/ep_fxt.ipynb) | Einstein Probe FXT (`EP241025a`) follow-up template (RMF-derived PI bounds, overlays) | `heapyx`, local EP data | None | HEASoft | None (proprietary template) |
| [bayspec/joint_spectral_fit.ipynb](bayspec/joint_spectral_fit.ipynb) | Joint Fermi-GBM (`pgstat`) + Swift-BAT (`gstat`) fit in BaySpec | `heapyx`, `bayspec`, `corner` (`kaleido` + Chrome/Chromium for `bayspec <= 0.4.6` Plotly PDF export) | None (reads local GBM + BAT outputs) | None | Dual-MIME Plotly + PNG |

## Unified Showcase Burst: `GRB 241025A` (`EP241025a`)

All mission notebooks share the same reference epoch
`T0_UTC = '2024-10-25T01:36:26.890'` (the Fermi-GBM `bn241025067` trigger):

- **Fermi-GBM** (`bn241025067`) and **Swift-BAT** (`01262165000`, whose FITS
  `TRIGTIME + UTCFINIT` is `+23.689 s` after `T0_UTC`) both extract the shared
  pre-slew prompt slice `[0, 45] s` (`p0d00_p45d00`, strictly prior to BAT slew
  onset at `+47.098 s`) so single-pointing DRMs remain valid.
- Run [gbm/gbm.ipynb](gbm/gbm.ipynb) and [swift/swift_bat.ipynb](swift/swift_bat.ipynb)
  before executing [bayspec/joint_spectral_fit.ipynb](bayspec/joint_spectral_fit.ipynb),
  which reads `../gbm/output/spectrum/<det>/` and `../swift/output/bat/spectrum/`
  directly and verifies UTC overlap and PHA statistical columns from the FITS headers.
- The [ep/](ep/) templates reference public GCN 37864 timing for `EP241025a` with
  placeholder observation IDs and intentionally contain no executed outputs.
- **Swift-XRT HEASoft requirement:** Running [swift/swift_xrt.ipynb](swift/swift_xrt.ipynb)
  requires **HEASoft >= 6.35** (older HEASoft 6.34 `xrtlccorr`/`xrtinstrmap`
  had a 20-byte `DATE-OBS`/`DATE-END` buffer limit triggered by modern 24-character
  UKSSDC `reproc` Swift-XRT event headers, officially fixed in HEASoft 6.35).

## Data Cache, Environment Setup, and Output Tiers

HEAPY separates runtime files into three tiers so the repository stays small and clean:

1. **Mission archive cache (`$HEAPY_DATA_DIR` or `~/Data`)** — downloaded public
   Fermi/Swift archives and authorized local EP observations live outside this repo.
   Set `HEAPY_DATA_DIR` in your shell or copy [`.env.example`](../.env.example) to
   a local gitignored `.env` when storing archives on an external drive or shared
   server.
2. **In-place pipeline intermediates** — decompressed `.evt` files, BAT
   mask-weighted event files, and `xselect`/`xrtlccorr` working files are written
   inside the mission data directory.
3. **Example deliverables (`./output/`)** — every notebook writes its plots,
   tables, synthetic FITS/region files, and extracted OGIP spectra to a local
   `./output/` subfolder ignored by [`.gitignore`](../.gitignore).

## Plotting Backends and Regenerating Published Notebooks

HEAPY keeps `ploter='plotly'` as the default backend for interactive inspection
in VS Code and JupyterLab, and supports `ploter='matplotlib'` for publication
PDFs, 2-D count maps, and compact multi-panel grids.

Because GitHub strips Plotly MIME payloads when previewing `.ipynb` files,
maintainers regenerate published notebooks with Kaleido installed and a
temporary environment variable so each Plotly output embeds both
`application/vnd.plotly.v1+json` and a static `image/png` fallback:

```bash
PLOTLY_RENDERER=plotly_mimetype+png \
  jupyter nbconvert --to notebook --execute --inplace <notebook.ipynb>
```

Do **not** set `PLOTLY_RENDERER=plotly_mimetype+png` globally for daily
interactive research work; standard `ploter='plotly'` avoids unnecessary PNG
rendering overhead.
