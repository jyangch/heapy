"""Validate example notebook layout, redaction, dual-MIME fallbacks and size."""

import base64
import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / 'examples'

EXPECTED_NOTEBOOKS = {
    'basics/signal_and_baseline.ipynb',
    'basics/temporal_analysis.ipynb',
    'basics/region_selector.ipynb',
    'gbm/gbm.ipynb',
    'gbm/gbm_search.ipynb',
    'swift/swift_bat.ipynb',
    'swift/swift_xrt.ipynb',
    'ep/ep_wxt.ipynb',
    'ep/ep_fxt.ipynb',
    'bayspec/joint_spectral_fit.ipynb',
}
EP_TEMPLATE_NOTEBOOKS = {'ep/ep_wxt.ipynb', 'ep/ep_fxt.ipynb'}
EXECUTED_NOTEBOOKS = EXPECTED_NOTEBOOKS - EP_TEMPLATE_NOTEBOOKS
INTERACTIVE_EXECUTED_NOTEBOOKS = {
    'gbm/gbm.ipynb',
    'swift/swift_bat.ipynb',
    'swift/swift_xrt.ipynb',
    'bayspec/joint_spectral_fit.ipynb',
}

MAX_NOTEBOOK_BYTES = 1024 * 1024
MAX_EXAMPLES_TOTAL_BYTES = 4 * 1024 * 1024
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
SKIP_DIR_NAMES = {'output', '.ipynb_checkpoints', 'pfiles'}
SKIP_FILE_PATTERNS = ('*.log', 'xsel_timefile.asc', 'xsel_*.xsl', 'xselect.xsl', '.DS_Store')
FORBIDDEN_PATH_TOKENS = ('/Users/', '/home/', 'ep13600003859')


def _iter_tracked_example_files():
    """Yield repository-managed files under examples/, skipping local runtime dirs."""

    files = []
    for path in sorted(EXAMPLES_DIR.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(EXAMPLES_DIR)
        if SKIP_DIR_NAMES.intersection(rel.parts):
            continue
        if any(path.match(pattern) for pattern in SKIP_FILE_PATTERNS):
            continue
        files.append((rel.as_posix(), path))

    return files


def _iter_rich_outputs(notebook):
    """Yield output dicts from display_data and execute_result across code cells."""

    for cell in notebook['cells']:
        if cell.get('cell_type') != 'code':
            continue
        for output in cell.get('outputs', []):
            if output.get('output_type') in {'display_data', 'execute_result'}:
                yield output


def _decode_png_field(raw_png):
    """Decode a notebook image/png payload (str or list of lines) into bytes."""

    encoded = ''.join(raw_png) if isinstance(raw_png, list) else raw_png

    return base64.b64decode(encoded)


def test_examples_layout_and_readme_links():
    """Keep examples/ limited to README.md plus the 10 expected notebooks."""

    managed = _iter_tracked_example_files()
    rel_paths = {rel for rel, _ in managed}
    expected_all = EXPECTED_NOTEBOOKS | {'README.md'}

    assert rel_paths == expected_all

    readme_path = EXAMPLES_DIR / 'README.md'
    readme_text = readme_path.read_text(encoding='utf-8')
    links = re.findall(r'\[[^\]]+\]\(([^)]+)\)', readme_text)
    assert links
    for target in links:
        if target.startswith(('http://', 'https://', '#')):
            continue
        resolved = (readme_path.parent / target.split('#', 1)[0]).resolve()
        assert resolved.exists(), f'broken link in examples/README.md: {target}'


def test_examples_notebook_schema_errors_and_size_budgets():
    """Enforce nbformat 4.5 schema, pure-Python cells, zero errors and size caps."""

    total_bytes = 0
    for rel, path in _iter_tracked_example_files():
        size = path.stat().st_size
        total_bytes += size
        if not rel.endswith('.ipynb'):
            continue

        assert size <= MAX_NOTEBOOK_BYTES, f'{rel} is {size} bytes (> {MAX_NOTEBOOK_BYTES})'
        nb = json.loads(path.read_text(encoding='utf-8'))
        assert nb.get('nbformat') == 4, rel
        assert nb.get('nbformat_minor', 0) >= 5, rel

        seen_ids = set()
        for idx, cell in enumerate(nb['cells']):
            cell_id = cell.get('id')
            assert isinstance(cell_id, str) and cell_id, f'{rel} cell {idx} missing id'
            assert cell_id not in seen_ids, f'duplicate cell id {cell_id} in {rel}'
            seen_ids.add(cell_id)

            if cell.get('cell_type') != 'code':
                continue
            source = ''.join(cell.get('source', []))
            compile(source, f'{rel}:cell[{idx}]', 'exec')
            for output in cell.get('outputs', []):
                assert output.get('output_type') != 'error', f'error output in {rel} cell {idx}'

    assert total_bytes <= MAX_EXAMPLES_TOTAL_BYTES, (
        f'total examples/ size {total_bytes} bytes exceeds {MAX_EXAMPLES_TOTAL_BYTES}'
    )


def test_examples_ep_templates_have_no_outputs_and_no_private_paths():
    """Keep EP templates unexecuted and forbid personal absolute paths in examples/."""

    for rel, path in _iter_tracked_example_files():
        raw = path.read_text(encoding='utf-8')
        for token in FORBIDDEN_PATH_TOKENS:
            assert token not in raw, f'forbidden token {token!r} found in examples/{rel}'

        if rel in EP_TEMPLATE_NOTEBOOKS:
            nb = json.loads(raw)
            code_cells = [c for c in nb['cells'] if c.get('cell_type') == 'code']
            assert code_cells
            for idx, cell in enumerate(code_cells):
                assert cell.get('outputs') == [], f'non-empty output in {rel} code cell {idx}'
                assert cell.get('execution_count') is None, f'execution_count set in {rel}'


def test_examples_executed_visuals_and_dual_mime_fallback():
    """Require PNG visuals on executed notebooks and PNG fallbacks for Plotly outputs."""

    for rel in sorted(EXPECTED_NOTEBOOKS):
        nb = json.loads((EXAMPLES_DIR / rel).read_text(encoding='utf-8'))
        png_count = 0
        dual_mime_count = 0

        for output in _iter_rich_outputs(nb):
            data = output.get('data', {})
            has_plotly = 'application/vnd.plotly.v1+json' in data
            has_png = 'image/png' in data
            if has_png:
                assert _decode_png_field(data['image/png']).startswith(PNG_MAGIC), (
                    f'invalid PNG payload in {rel}'
                )
                png_count += 1
            if has_plotly:
                assert has_png, f'Plotly output missing image/png fallback in {rel}'
                dual_mime_count += 1

        if rel in EXECUTED_NOTEBOOKS:
            assert png_count >= 1, f'executed notebook {rel} has no rendered PNG outputs'
        if rel in INTERACTIVE_EXECUTED_NOTEBOOKS:
            assert dual_mime_count >= 1, (
                f'interactive notebook {rel} has no dual-MIME Plotly+PNG outputs'
            )
