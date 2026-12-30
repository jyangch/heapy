# Maintaining the Swift GRB index

HEAPY ships a [catalog snapshot](../heapy/refs/swift/grb_obsids.json).
`swiftRetrieve.query_obsids()` reads it offline. Rebuilding the snapshot
requires Python, Astropy and network access to the public catalogs.

## Build a candidate

From the repository root, write to a separate file first. The default
command without `--output` replaces the bundled snapshot on success.

```bash
work_dir=$(mktemp -d)
python scripts/build_swift_grb_index.py --output "$work_dir/grb_obsids.json"
diff -u heapy/refs/swift/grb_obsids.json "$work_dir/grb_obsids.json"
```

The script prints the accepted and rejected supplemental target counts
and the reasons for rejections. A difference in `generated_utc` alone is
expected when building on another UTC date. To reproduce a published
analysis exactly, use the snapshot from the corresponding HEAPY commit.

## How observations are associated

- The [UKSSDC XRT GRB list](https://www.swift.ac.uk/xrt_curves/grb.list)
  and the HEASARC `swiftgrbba` table associate GRB names with eight-digit
  Target IDs. A GRB can have multiple targets. Each eleven-digit ObsID
  starts with one Target ID. Keep leading zeros in both identifiers.
- The [builder](build_swift_grb_index.py) documents reviewed exceptions in
  `TARGET_GRB_OVERRIDES`. Unresolved catalog conflicts stop the build.
  Only explicitly reviewed bare dates in `HISTORICAL_GRB_ALIASES` resolve
  to names ending in A.
- The HEASARC `swiftmastr` table supplies visits and candidate follow-up
  targets. The script queries both HEASARC tables through the
  [TAP endpoint](https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync).
  It checks for conflicting names and visits more than two days before
  the burst date. For Swift and Ground Analysis triggers with coordinates,
  it also rejects supplemental targets with offsets above one degree.
- Distinct visits are ordered across targets by earliest known start time
  in MJD, then by ObsID. Visits with unknown times sort last. Check
  instrument mode and source coverage separately before extracting data.

## Review an update

1. Inspect added and removed GRBs, changes in target ownership, visit order,
   aliases and rejection reasons. Investigate unexpected losses even if the
   total number of visits increases.
2. Document the source for any new override or alias. Regenerate the
   candidate after changing the rules.
3. Once reviewed, replace the snapshot and update the independent counts
   and expectations in [the retrieval tests](../tests/data/test_retrieve.py)
   for intentional changes only. Run both test groups and inspect the diff.

```bash
python -m pytest -q tests/scripts tests/data/test_retrieve.py
git diff -- scripts heapy/refs/swift tests/scripts tests/data/test_retrieve.py
```
