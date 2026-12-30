"""Exercise the Swift catalog builder against offline archive snapshots."""

import importlib.util
from io import BytesIO
import json
from pathlib import Path

from astropy.table import Table
import pytest


@pytest.fixture(scope='module')
def builder():
    """Load the maintenance script directly from the repository checkout."""

    script_path = Path(__file__).resolve().parents[2] / 'scripts' / 'build_swift_grb_index.py'
    spec = importlib.util.spec_from_file_location('build_swift_grb_index', script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_parsing_and_conflict_rejection(builder):
    """Reject ambiguous names and unresolved cross-catalog conflicts."""

    assert builder.parse_strict_grb_name('GRB 241025a') == 'GRB241025A'
    assert builder.parse_strict_grb_name('GRB050126') == 'GRB050126'
    assert builder.parse_strict_grb_name('GRB060614host') is None
    assert builder.parse_strict_grb_name('GRB 131014A tiling') is None
    assert builder.parse_strict_grb_name('GRB Discovered Elsewhere') is None

    resolved = builder.resolve_curated_target_map(
        {'00282073': {'GRB070612A'}, '01262165': {'GRB241025A'}},
        {'00282073': {'GRB070612B'}, '01262165': {'GRB241025A'}},
    )
    assert resolved['00282073'] == 'GRB070612B'
    assert resolved['01262165'] == 'GRB241025A'

    with pytest.raises(ValueError, match='unresolved Target ID conflicts'):
        builder.resolve_curated_target_map(
            {'09999999': {'GRB200101A'}},
            {'09999999': {'GRB200101B'}},
        )

    assert builder.is_swift_trigger_obs('Swift')
    assert builder.is_swift_trigger_obs('Swift 100319')
    assert builder.is_swift_trigger_obs('Ground Analysis')
    assert builder.is_swift_trigger_obs('Ground Analysis 20127')
    assert not builder.is_swift_trigger_obs('Fermi')
    assert not builder.is_swift_trigger_obs('SVOM')
    assert 'grb discovered elsewhere' in builder.GENERIC_PLACEHOLDER_NAMES


def test_supplemental_filters(builder, monkeypatch):
    """Verify supplemental placeholder, mixed-name, and numbered-trigger filters."""

    cand_table = Table(
        {
            'DataLinkID': ['00020934002', '00060000001', '00020127001', '00021547001'],
            'name': ['GRB190823a', 'GRB041219a', 'GRB100216A', 'GRB230307A'],
        }
    )
    obs_by_tid = {
        '00020934': [
            ('00020934001', 'GRB Discovered Elsewhere', 279.75, -43.44, 58718.70),
            ('00020934002', 'GRB190823a', 279.69, -43.45, 58731.37),
        ],
        '00060000': [
            ('00060000001', 'GRB041219a', 345.26, 58.90, 53359.10),
            ('00060000002', 'CRAB_OFFSET_2022_1_redo', 52.97, 14.53, 59768.05),
        ],
        '00020127': [
            ('00020127001', 'GRB100216A', 156.25, 35.50, 55243.50),
        ],
        '00021547': [
            ('00021547001', 'GRB230307A', 60.76, -75.43, 60011.50),
        ],
    }

    monkeypatch.setattr(builder, 'query_heasarc_tap', lambda adql: cand_table)
    monkeypatch.setattr(
        builder,
        'fetch_swiftmastr_by_target_ids',
        lambda tids: {tid: obs_by_tid[tid] for tid in tids},
    )

    ba_meta = {
        'GRB190823A': ('MAXI', 279.28, -43.43),
        'GRB041219A': ('Swift 100319', 6.15, 62.85),
        'GRB100216A': ('Ground Analysis 20127', 154.25, 35.50),
        'GRB230307A': ('Fermi', 54.10, -76.60),
    }
    accepted, rejected = builder.supplement_validated_mastr_targets({}, ba_meta)
    assert accepted == {'00020934': 'GRB190823A', '00021547': 'GRB230307A'}
    rejected_map = {tid: reason for tid, _, reason in rejected}
    assert 'other_names' in rejected_map['00060000']
    assert 'swift_trigger_sep' in rejected_map['00020127']


def test_build_index_orders_interleaved_targets(builder, monkeypatch, tmp_path):
    """Order visits by start time across target IDs and keep the earliest duplicate."""

    grb = 'GRB190823A'
    observations = {
        '00020932': [
            ('00020932008', grb, 279.7, -43.4, 58719.0),
            ('00020932007', grb, 279.7, -43.4, 58720.0),
            ('00020932007', grb, 279.7, -43.4, 58718.5),
        ],
        '00020934': [
            ('00020934002', grb, 279.7, -43.4, 58731.0),
            ('00020934001', 'GRB Discovered Elsewhere', 279.7, -43.4, 58718.7),
        ],
    }
    candidates = Table({'obsid': ['00020934002'], 'name': [grb]})
    monkeypatch.setattr(builder, 'fetch_ukssdc_grb_targets', lambda: {'00020932': {grb}})
    monkeypatch.setattr(
        builder, 'fetch_swiftgrbba_catalog', lambda: ({}, {grb: ('MAXI', 279.7, -43.4)})
    )
    monkeypatch.setattr(builder, 'query_heasarc_tap', lambda adql: candidates)
    monkeypatch.setattr(
        builder,
        'fetch_swiftmastr_by_target_ids',
        lambda tids: {tid: observations[tid] for tid in tids},
    )
    monkeypatch.setattr(builder, 'HISTORICAL_GRB_ALIASES', {})
    output = tmp_path / 'grb_obsids.json'
    assert builder.main(['--output', str(output)]) == 0
    payload = json.loads(output.read_text(encoding='utf-8'))
    assert payload['grbs'] == {grb: ['00020932007', '00020934001', '00020932008', '00020934002']}
    assert payload['meta']['grb_count'] == 1
    assert payload['meta']['obsid_count'] == 4


@pytest.mark.parametrize('status', ['OVERFLOW', 'ERROR'])
def test_tap_rejects_incomplete_results(builder, monkeypatch, status):
    """Reject a failed final TAP status even when the response starts with OK."""

    votable = f"""<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
        <RESOURCE type="results">
            <INFO name="QUERY_STATUS" value="OK"/>
            <TABLE>
                <FIELD name="count" datatype="int"/>
                <DATA><TABLEDATA><TR><TD>1</TD></TR></TABLEDATA></DATA>
            </TABLE>
            <INFO name="QUERY_STATUS" value="{status}"/>
        </RESOURCE>
    </VOTABLE>"""
    monkeypatch.setattr(builder, 'urlopen', lambda request, timeout: BytesIO(votable.encode()))
    with pytest.raises(RuntimeError, match=status):
        builder.query_heasarc_tap('SELECT count(*) FROM swiftmastr')


def test_index_replace_failure_preserves_previous_snapshot(builder, monkeypatch, tmp_path):
    """Keep the previous snapshot and remove the failed temporary file."""

    output = tmp_path / 'grb_obsids.json'
    output.write_text('{}', encoding='utf-8')

    def fail_replace(source, destination):

        raise PermissionError('cannot replace index')

    monkeypatch.setattr(builder.os, 'replace', fail_replace)
    with pytest.raises(PermissionError, match='cannot replace index'):
        builder.write_text_atomic(output, '{"grbs": {}}')
    assert output.read_bytes() == b'{}'
    assert list(tmp_path.iterdir()) == [output]
