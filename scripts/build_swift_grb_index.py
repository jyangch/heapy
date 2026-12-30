"""Build the static Swift GRB-to-ObsID reference index for HEAPY.

Combine curated GRB-to-Target-ID associations from the UKSSDC XRT GRB
index and the NASA HEASARC Swift Burst Advocate table (``swiftgrbba``),
validate supplemental follow-up Target IDs from ``swiftmastr``, and
resolve archived 11-digit ObsIDs sorted by observation start
time.

Usage:
    python scripts/build_swift_grb_index.py
    python scripts/build_swift_grb_index.py --output candidate.json
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import os
import re
import tempfile
import urllib.parse
from urllib.request import Request, urlopen

from astropy.coordinates import SkyCoord
from astropy.io.votable import parse as parse_votable
from astropy.time import Time
import astropy.units as u

UKSSDC_GRB_LIST_URL = 'https://www.swift.ac.uk/xrt_curves/grb.list'
HEASARC_TAP_URL = 'https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync'
REQUEST_TIMEOUT_SEC = 60
TAP_BATCH_SIZE = 100
TAP_MAX_WORKERS = 4
PRE_BURST_TOLERANCE_DAYS = 2.0
SWIFT_TRIGGER_MAX_SEP_DEG = 1.0

STRICT_GRB_RE = re.compile(r'^GRB\s*[_-]?\s*(\d{6}[A-Za-z]?)$', re.IGNORECASE)
OBSID_RE = re.compile(r'^\d{11}$')
SWIFT_TRIGGER_OBS_RE = re.compile(r'(?:swift|ground analysis)(?:\s+\d+)?', re.IGNORECASE)

# Generic Swift placeholder names assigned to external-trigger follow-ups before
# target renaming; they do not indicate a distinct scientific object.
GENERIC_PLACEHOLDER_NAMES = frozenset({'grb discovered elsewhere'})

# Verified overrides resolving 8 cross-catalog Target ID conflicts between UKSSDC
# grb.list and HEASARC swiftgrbba, plus 1 standalone historical normalization:
# - 00282073: misattributed to GRB 070612A in UKSSDC grb.list; GCN Report 64.1 and
#   UKSSDC XRT positions (RA=261.72, Dec=-8.75) confirm GRB 070612B (00282066 is 070612A).
# - 7 cross-catalog bare-YYMMDD vs canonical YYMMDDA conflicts (00332851..00352190).
# - 00020014: standalone historical normalization of UKSSDC GRB 050714 to GRB 050714A
#   per GCN 3649 and swiftgrbba (no numeric target_id in swiftgrbba; GRB 050714B exists).
TARGET_GRB_OVERRIDES = {
    '00282073': 'GRB070612B',
    '00020014': 'GRB050714A',
    '00332851': 'GRB081028A',
    '00334112': 'GRB081109A',
    '00337115': 'GRB081211A',
    '00345551': 'GRB090307A',
    '00345777': 'GRB090308A',
    '00345945': 'GRB090309A',
    '00352190': 'GRB090516A',
}

# Verified bare-YYMMDD aliases retained from UKSSDC grb.list after unifying the 8
# historical bare/A Target IDs above to canonical YYMMDDA names. Misattributed names
# (such as UKSSDC GRB070612A for 00282073) are intentionally excluded.
HISTORICAL_GRB_ALIASES = {
    'GRB050714': 'GRB050714A',
    'GRB081028': 'GRB081028A',
    'GRB081109': 'GRB081109A',
    'GRB081211': 'GRB081211A',
    'GRB090307': 'GRB090307A',
    'GRB090308': 'GRB090308A',
    'GRB090309': 'GRB090309A',
    'GRB090516': 'GRB090516A',
}


def is_swift_trigger_obs(trigger_obs):
    """Return whether ``trigger_obs`` is a Swift or Ground Analysis trigger."""

    return bool(SWIFT_TRIGGER_OBS_RE.fullmatch(str(trigger_obs).strip()))


def parse_strict_grb_name(raw_name):
    """Parse a strictly anchored GRB identifier into ``'GRBYYMMDD[L]'`` form.

    Args:
        raw_name: Raw GRB name string from an archive catalog.

    Returns:
        Normalized uppercase GRB key (e.g. ``'GRB241025A'``), or ``None``
        when ``raw_name`` does not strictly match a GRB designation.
    """

    match = STRICT_GRB_RE.match(str(raw_name).strip())

    if match is None:
        return None

    return 'GRB' + match.group(1).upper()


def parse_grb_date_mjd(grb_name):
    """Convert the ``YYMMDD`` date component of a GRB name to UTC midnight MJD."""

    year = 2000 + int(grb_name[3:5])
    month = int(grb_name[5:7])
    day = int(grb_name[7:9])

    return Time(f'{year:04d}-{month:02d}-{day:02d}T00:00:00', format='isot', scale='utc').mjd


def query_heasarc_tap(adql):
    """Execute a synchronous ADQL query against HEASARC TAP and validate status.

    Args:
        adql: ADQL query string.

    Returns:
        An Astropy ``Table`` decoded from the returned VOTable payload.

    Raises:
        RuntimeError: If the VOTable ``QUERY_STATUS`` is missing, not ``'OK'``,
            or indicates truncation (``'OVERFLOW'``).
    """

    payload = urllib.parse.urlencode(
        {'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable', 'QUERY': adql}
    ).encode('utf-8')
    request = Request(HEASARC_TAP_URL, data=payload)
    with urlopen(request, timeout=REQUEST_TIMEOUT_SEC) as response:
        votable = parse_votable(io.BytesIO(response.read()))

    statuses = []
    for info in votable.infos:
        if info.name == 'QUERY_STATUS':
            statuses.append((info.value, info.content or ''))
    for resource in votable.resources:
        for info in resource.infos:
            if info.name == 'QUERY_STATUS':
                statuses.append((info.value, info.content or ''))
        for table in resource.tables:
            for info in table.infos:
                if info.name == 'QUERY_STATUS':
                    statuses.append((info.value, info.content or ''))

    if not statuses:
        raise RuntimeError('HEASARC TAP response missing QUERY_STATUS metadata')
    for value, detail in statuses:
        if value != 'OK':
            raise RuntimeError(f'HEASARC TAP returned QUERY_STATUS={value!r}: {detail}')

    return votable.get_first_table().to_table()


def _parse_optional_float(raw_value):
    """Read a numeric catalog cell, treating missing values and NaN as absent."""

    text = str(raw_value).strip()

    if not text or text == '--' or text.lower() == 'nan':
        return None

    return float(text)


def fetch_ukssdc_grb_targets():
    """Fetch and parse the UKSSDC GRB-to-Target-ID index table."""

    with urlopen(UKSSDC_GRB_LIST_URL, timeout=REQUEST_TIMEOUT_SEC) as response:
        lines = [
            line.strip()
            for line in response.read().decode('utf-8', 'replace').splitlines()
            if line.strip()
        ]

    tid_to_grbs = defaultdict(set)
    for line in lines:
        parts = line.split('\t') if '\t' in line else line.rsplit(None, 1)
        if len(parts) != 2 or not parts[1].strip().isdigit():
            raise ValueError(f'unexpected UKSSDC grb.list line: {line!r}')
        grb_name = parse_strict_grb_name(parts[0])
        if grb_name is None:
            raise ValueError(f'cannot parse UKSSDC GRB name: {parts[0]!r}')
        tid = parts[1].strip().zfill(8)
        tid_to_grbs[tid].add(grb_name)

    return tid_to_grbs


def fetch_swiftgrbba_catalog():
    """Fetch curated GRB Trigger/Target-ID metadata from HEASARC ``swiftgrbba``."""

    table = query_heasarc_tap('SELECT name, target_id, trigger_obs, ra, dec FROM swiftgrbba')

    tid_to_grbs = defaultdict(set)
    grb_meta = {}
    for row in table:
        grb_name = parse_strict_grb_name(row['name'])
        if grb_name is None:
            raise ValueError(f'cannot parse swiftgrbba GRB name: {row["name"]!r}')
        grb_meta[grb_name] = (
            str(row['trigger_obs']).strip(),
            _parse_optional_float(row['ra']),
            _parse_optional_float(row['dec']),
        )
        tid_raw = str(row['target_id']).strip()
        if tid_raw.isdigit():
            tid_to_grbs[tid_raw.zfill(8)].add(grb_name)

    return tid_to_grbs, grb_meta


def resolve_curated_target_map(uk_tid_to_grbs, ba_tid_to_grbs):
    """Merge UKSSDC and ``swiftgrbba`` Target-ID maps with explicit conflict checks.

    Raises:
        ValueError: If any Target ID maps to multiple GRB names without an
            explicit verified entry in ``TARGET_GRB_OVERRIDES``.
    """

    all_tids = sorted(set(uk_tid_to_grbs) | set(ba_tid_to_grbs))
    tid_to_grb = {}
    unresolved = []

    for tid in all_tids:
        names = uk_tid_to_grbs.get(tid, set()) | ba_tid_to_grbs.get(tid, set())
        if tid in TARGET_GRB_OVERRIDES:
            tid_to_grb[tid] = TARGET_GRB_OVERRIDES[tid]
        elif len(names) == 1:
            tid_to_grb[tid] = next(iter(names))
        else:
            unresolved.append((tid, sorted(names)))

    if unresolved:
        details = '; '.join(f'{tid}: {names}' for tid, names in unresolved)
        raise ValueError(f'unresolved Target ID conflicts across curated sources: {details}')

    return tid_to_grb


def fetch_swiftmastr_by_target_ids(target_ids):
    """Batch-query ``swiftmastr`` archived observations for a list of Target IDs."""

    obs_col_candidates = ('DataLinkID', 'obsid')
    batches = [
        target_ids[i : i + TAP_BATCH_SIZE] for i in range(0, len(target_ids), TAP_BATCH_SIZE)
    ]

    def fetch_batch(batch):
        """Extract visit metadata for a single TAP request."""

        in_clause = ','.join(str(int(tid)) for tid in batch)
        table = query_heasarc_tap(
            f'SELECT obsid, name, ra, dec, start_time FROM swiftmastr '
            f'WHERE target_id IN ({in_clause})'
        )
        obs_col = next(col for col in obs_col_candidates if col in table.colnames)
        records = []
        for row in table:
            records.append(
                (
                    str(row[obs_col]).strip(),
                    str(row['name']).strip(),
                    _parse_optional_float(row['ra']),
                    _parse_optional_float(row['dec']),
                    _parse_optional_float(row['start_time']),
                )
            )

        return records

    by_tid = defaultdict(list)
    with ThreadPoolExecutor(max_workers=TAP_MAX_WORKERS) as pool:
        for batch_records in pool.map(fetch_batch, batches):
            for obsid, name, ra, dec, start_mjd in batch_records:
                by_tid[obsid[:8]].append((obsid, name, ra, dec, start_mjd))

    return by_tid


def supplement_validated_mastr_targets(tid_to_grb, ba_grb_meta):
    """Find validated supplemental follow-up Target IDs from ``swiftmastr``.

    Only considers GRBs already present in the curated catalog union and
    rejects Target IDs with mixed object names, pre-burst observations, or
    large sky offsets from localized Swift triggers.

    Returns:
        Tuple ``(accepted_tid_to_grb, rejected_notes)``.
    """

    curated_tids = set(tid_to_grb)
    curated_grbs = set(tid_to_grb.values()) | set(ba_grb_meta)

    table = query_heasarc_tap("SELECT obsid, name FROM swiftmastr WHERE UPPER(name) LIKE 'GRB%'")
    obs_col = 'DataLinkID' if 'DataLinkID' in table.colnames else 'obsid'

    cand_tid_to_grbs = defaultdict(set)
    for row in table:
        grb_name = parse_strict_grb_name(row['name'])
        if grb_name is None or grb_name not in curated_grbs:
            continue
        obsid = str(row[obs_col]).strip()
        tid = obsid[:8]
        if tid not in curated_tids:
            cand_tid_to_grbs[tid].add(grb_name)

    cand_tids = sorted(cand_tid_to_grbs)
    cand_obs = fetch_swiftmastr_by_target_ids(cand_tids) if cand_tids else {}

    accepted = {}
    rejected = []
    for tid in cand_tids:
        grb_names = cand_tid_to_grbs[tid]
        if len(grb_names) != 1:
            rejected.append((tid, sorted(grb_names), 'multiple GRB names'))
            continue

        grb_name = next(iter(grb_names))
        grb_mjd = parse_grb_date_mjd(grb_name)
        records = cand_obs.get(tid, [])
        if not records:
            rejected.append((tid, grb_name, 'no swiftmastr observations'))
            continue

        other_names = sorted(
            {
                name
                for _, name, _, _, _ in records
                if name
                and name.strip().lower() not in GENERIC_PLACEHOLDER_NAMES
                and parse_strict_grb_name(name) != grb_name
            }
        )
        early_obs = [
            obsid
            for obsid, _, _, _, start_mjd in records
            if start_mjd is not None and start_mjd < grb_mjd - PRE_BURST_TOLERANCE_DAYS
        ]

        trig_obs, ba_ra, ba_dec = ba_grb_meta.get(grb_name, ('', None, None))
        max_sep_deg = None
        if ba_ra is not None and ba_dec is not None:
            ref_coord = SkyCoord(ba_ra * u.deg, ba_dec * u.deg)
            seps = [
                ref_coord.separation(SkyCoord(ra * u.deg, dec * u.deg)).deg
                for _, _, ra, dec, _ in records
                if ra is not None and dec is not None
            ]
            if seps:
                max_sep_deg = max(seps)

        reasons = []
        if other_names:
            reasons.append(f'other_names={other_names[:3]}')
        if early_obs:
            reasons.append(f'early_obs={len(early_obs)}')
        if (
            max_sep_deg is not None
            and is_swift_trigger_obs(trig_obs)
            and max_sep_deg > SWIFT_TRIGGER_MAX_SEP_DEG
        ):
            reasons.append(f'swift_trigger_sep={max_sep_deg:.2f}deg')

        if reasons:
            rejected.append((tid, grb_name, '; '.join(reasons)))
        else:
            accepted[tid] = grb_name

    return accepted, rejected


def _group_obsids_by_grb(tid_to_grb, obs_by_tid):
    """Sort distinct visits across targets by earliest known start time in MJD."""

    grb_records = defaultdict(dict)
    for tid, grb_name in tid_to_grb.items():
        for obsid, _, _, _, start_mjd in obs_by_tid.get(tid, []):
            if not OBSID_RE.match(obsid):
                raise ValueError(f'non-11-digit obsid returned by swiftmastr: {obsid!r}')
            prev = grb_records[grb_name].get(obsid)
            if prev is None or (start_mjd is not None and start_mjd < prev):
                grb_records[grb_name][obsid] = start_mjd

    grbs = {}
    all_obsids = set()
    for grb_name in sorted(grb_records):
        ordered = sorted(
            grb_records[grb_name].items(),
            key=lambda item: (item[1] is None, item[1] if item[1] is not None else 0.0, item[0]),
        )
        obsids = [obsid for obsid, _ in ordered]
        if not obsids:
            continue
        grbs[grb_name] = obsids
        all_obsids.update(obsids)

    return grbs, len(all_obsids)


def _validate_index(grbs, aliases):
    """Require unique Target ID ownership and unambiguous historical aliases."""

    seen_tid_owner = {}
    for grb_name, obsids in grbs.items():
        if len(obsids) != len(set(obsids)):
            raise ValueError(f'duplicate obsids detected for {grb_name}')
        for obsid in obsids:
            if not OBSID_RE.match(obsid):
                raise ValueError(f'invalid obsid {obsid!r} under {grb_name}')
            tid = obsid[:8]
            prev_owner = seen_tid_owner.get(tid)
            if prev_owner is not None and prev_owner != grb_name:
                raise ValueError(
                    f'Target ID {tid} assigned to multiple GRBs: {prev_owner} and {grb_name}'
                )
            seen_tid_owner[tid] = grb_name

    for alias_name, canonical_name in aliases.items():
        if alias_name in grbs:
            raise ValueError(f'alias {alias_name!r} collides with canonical grbs key')
        if canonical_name not in grbs:
            raise ValueError(f'alias {alias_name!r} targets missing GRB {canonical_name!r}')


def build_index_payload():
    """Fetch official catalogs, resolve conflicts, and build the index dict."""

    uk_tid_to_grbs = fetch_ukssdc_grb_targets()
    ba_tid_to_grbs, ba_grb_meta = fetch_swiftgrbba_catalog()

    tid_to_grb = resolve_curated_target_map(uk_tid_to_grbs, ba_tid_to_grbs)
    extra_tids, rejected_extra = supplement_validated_mastr_targets(tid_to_grb, ba_grb_meta)
    tid_to_grb.update(extra_tids)

    all_tids = sorted(tid_to_grb)
    obs_by_tid = fetch_swiftmastr_by_target_ids(all_tids)

    grbs, obsid_count = _group_obsids_by_grb(tid_to_grb, obs_by_tid)
    aliases = dict(sorted(HISTORICAL_GRB_ALIASES.items()))
    _validate_index(grbs, aliases)

    payload = {
        'meta': {
            'generated_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d'),
            'sources': [
                'UKSSDC xrt_curves/grb.list (https://www.swift.ac.uk/xrt_curves/grb.list)',
                'NASA HEASARC swiftgrbba (VO TAP)',
                'NASA HEASARC swiftmastr (VO TAP)',
            ],
            'acknowledgement': (
                'Built from public Swift catalog tables provided by the UK Swift Science '
                'Data Centre (UKSSDC, University of Leicester) and NASA HEASARC.'
            ),
            'grb_count': len(grbs),
            'obsid_count': obsid_count,
        },
        'aliases': aliases,
        'grbs': grbs,
    }

    return payload, len(extra_tids), rejected_extra


def format_index_json(payload):
    """Format the GRB index as readable JSON with one compact line per GRB."""

    meta_lines = json.dumps(payload['meta'], indent=2, ensure_ascii=True).splitlines()
    indented_meta = '\n'.join(
        f'  {line}' if idx > 0 else line for idx, line in enumerate(meta_lines)
    )

    alias_lines = json.dumps(payload['aliases'], indent=2, ensure_ascii=True).splitlines()
    indented_aliases = '\n'.join(
        f'  {line}' if idx > 0 else line for idx, line in enumerate(alias_lines)
    )

    grb_items = list(payload['grbs'].items())
    grb_lines = []
    for idx, (grb_name, obsids) in enumerate(grb_items):
        comma = ',' if idx + 1 < len(grb_items) else ''
        obs_json = json.dumps(obsids, ensure_ascii=True)
        grb_lines.append(f'    {json.dumps(grb_name, ensure_ascii=True)}: {obs_json}{comma}')

    parts = [
        '{',
        f'  "meta": {indented_meta},',
        f'  "aliases": {indented_aliases},',
        '  "grbs": {',
        *grb_lines,
        '  }',
        '}',
        '',
    ]

    return '\n'.join(parts)


def write_text_atomic(output_path, text):
    """Write ``text`` to ``output_path`` atomically using a sibling temp file."""

    abs_path = os.path.abspath(output_path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=parent, suffix='.tmp', delete=False
        ) as handle:
            temp_path = handle.name
            handle.write(text)
        os.chmod(temp_path, 0o644)
        os.replace(temp_path, abs_path)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.remove(temp_path)


def main(argv=None):
    """Build the local Swift GRB-ObsID index from online catalogs."""

    default_output = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'heapy',
        'refs',
        'swift',
        'grb_obsids.json',
    )
    parser = argparse.ArgumentParser(
        description='Build the static Swift GRB-to-ObsID reference index for HEAPY.'
    )
    parser.add_argument(
        '--output',
        default=default_output,
        help='Destination JSON path (defaults to heapy/refs/swift/grb_obsids.json).',
    )
    args = parser.parse_args(argv)

    payload, n_extra, rejected_extra = build_index_payload()
    text = format_index_json(payload)
    # Round-trip parse before writing to guarantee valid JSON.
    parsed = json.loads(text)
    if parsed != payload:
        raise ValueError('formatted JSON failed round-trip equality check')

    write_text_atomic(args.output, text)
    meta = payload['meta']
    print(
        f'Wrote {args.output}: {meta["grb_count"]} GRBs, {meta["obsid_count"]} ObsIDs '
        f'(supplemental Target IDs accepted={n_extra}, rejected={len(rejected_extra)})'
    )
    for item in rejected_extra:
        print(f'  rejected supplemental TID: {item}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
