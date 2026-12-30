"""Download regressions with in-memory FTP and HTTPS servers."""

from collections import Counter
import ftplib
from html import escape
from io import BytesIO
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlparse
import warnings

import pytest

import heapy.data.filefinder as module
from heapy.data.filefinder import FileFinder
from heapy.data.retrieve import gbmRetrieve


class FakeFTP:
    """Serve in-memory FTP files and count directory listings and transfers."""

    def __init__(self, files):

        self.files = files
        self.listings = Counter()
        self.transfers = Counter()

    def nlst(self, path):

        self.listings[path] += 1

        return [name for name in self.files if str(Path(name).parent) == path]

    def voidcmd(self, command):

        return '200 OK'

    def retrbinary(self, command, callback, blocksize=8192):

        path = command.removeprefix('RETR ')
        self.transfers[path] += 1
        if path not in self.files:
            raise ftplib.error_perm('550 File not found')
        data = self.files[path]
        for start in range(0, len(data), blocksize):
            callback(data[start : start + blocksize])

    def quit(self):

        pass


class Response(BytesIO):
    """Model an HTTP response with a configurable advertised size."""

    def __init__(self, data, size=None):

        super().__init__(data)
        self.headers = {'Content-Length': str(len(data) if size is None else size)}
        self.status = 200


class FakeHTTPS:
    """Serve HTML listings and simulate interrupted or unavailable downloads."""

    def __init__(self, files):

        self.files = files
        self.requests = Counter()
        self.responses = []
        self.failures = {}
        self.indexes = {}

    def __call__(self, url, timeout):

        if not isinstance(url, str):
            url = url.full_url
        self.requests[url] += 1
        if self.failures.get(url) == 'unavailable':
            raise URLError('unavailable')
        if url.endswith('/'):
            directory = url.rstrip('/')
            links = ''.join(
                f'<a href="{escape(quote(Path(name).name))}">{escape(Path(name).name)}</a>'
                for name in self.files
                if str(Path(name).parent) == (urlparse(directory).path or '/')
            )
            data = self.indexes.get(url, '<html><body>' + links + '</body></html>').encode()
        else:
            path = unquote(urlparse(url).path)
            if path not in self.files:
                raise HTTPError(url, 404, 'Not Found', {}, None)
            data = self.files[path]
        response = Response(
            data, size=len(data) + 100 if self.failures.get(url) == 'truncated' else None
        )
        self.responses.append(response)

        return response


def _forbid_ftp(self):
    """Fail on any attempt to open FTP for an HTTPS or local hit."""

    raise AssertionError('HTTPS/local retrieval must not open FTP')


@pytest.mark.parametrize('https_available', [True, False])
def test_cross_midnight_retrieval_lists_each_day_once(tmp_path, monkeypatch, https_available):
    """List each daily archive only once across a midnight boundary."""

    files = {}
    for day, hour in [('19', '23'), ('20', '00')]:
        directory = f'/fermi/data/gbm/daily/2026/09/{day}/current'
        for detector in [
            'n0',
            'n1',
            'n2',
            'n3',
            'n4',
            'n5',
            'n6',
            'n7',
            'n8',
            'n9',
            'na',
            'nb',
            'b0',
            'b1',
        ]:
            files[f'{directory}/glg_tte_{detector}_2609{day}_{hour}z_v00.fit.gz'] = b'tte' * 100
        files[f'{directory}/glg_poshist_all_2609{day}_v00.fit'] = b'poshist' * 100
    ftp = FakeFTP(files)
    https = FakeHTTPS(
        {'/FTP' + name: data for name, data in files.items()} if https_available else {}
    )
    monkeypatch.setattr(module, 'urlopen', https)
    monkeypatch.setattr(
        FileFinder,
        '_ensure_ftp_connection',
        _forbid_ftp if https_available else lambda self: setattr(self, 'ftp_connection', ftp),
    )
    result = gbmRetrieve.from_utc('2026-09-20T00:00:54', -1800, 200, datapath=str(tmp_path)).rtv_res
    assert len(result['tte']) == 14
    assert all(
        len(paths) == 2 and all(Path(p).read_bytes() == b'tte' * 100 for p in paths)
        for paths in result['tte'].values()
    )
    assert len(result['poshist']) == 2
    assert all(Path(p).read_bytes() == b'poshist' * 100 for p in result['poshist'])
    if https_available:
        assert sum(https.requests.values()) == 32
        assert (
            https.requests[
                'https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily/2026/09/19/current/'
            ]
            == 1
        )
        assert (
            https.requests[
                'https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/daily/2026/09/20/current/'
            ]
            == 1
        )
        assert not ftp.listings
    else:
        assert https.requests
        assert dict(ftp.listings) == {
            '/fermi/data/gbm/daily/2026/09/19/current': 1,
            '/fermi/data/gbm/daily/2026/09/20/current': 1,
        }


@pytest.mark.parametrize('ftp_url', [None, 'ftp://example.org/data'])
def test_https_listing_and_download_need_no_ftp(tmp_path, monkeypatch, ftp_url):
    """Fetch a complete observation over HTTPS without connecting to FTP."""

    https = FakeHTTPS({'/web/first.fit': b'web' * 100})
    monkeypatch.setattr(module, 'urlopen', https)
    monkeypatch.setattr(FileFinder, '_ensure_ftp_connection', _forbid_ftp)
    finder = FileFinder(str(tmp_path), ftp_url, 'https://example.org/web')
    assert finder.find('first.fit') == [str(tmp_path / 'first.fit')]
    assert (tmp_path / 'first.fit').read_bytes() == b'web' * 100
    assert finder.ftp_connection is None
    assert all(response.closed for response in https.responses)


def test_local_match_avoids_all_remote_requests(tmp_path, monkeypatch):
    """Serve a local match without contacting either remote archive."""

    (tmp_path / 'local.fit').write_bytes(b'local' * 100)
    https = FakeHTTPS({})
    monkeypatch.setattr(module, 'urlopen', https)
    monkeypatch.setattr(FileFinder, '_ensure_ftp_connection', _forbid_ftp)
    finder = FileFinder(str(tmp_path), 'ftp://example.org/data', 'https://example.org/web')
    assert finder.find('local.fit') == [str(tmp_path / 'local.fit')]
    assert not https.requests


@pytest.mark.parametrize('failure', ['listing', 'missing', 'unavailable', 'truncated'])
def test_https_failure_falls_back_to_ftp(tmp_path, monkeypatch, failure):
    """Recover a failed HTTPS request through FTP."""

    https = FakeHTTPS({} if failure == 'missing' else {'/web/first.fit': b'web' * 100})
    if failure != 'missing':
        https.failures[
            'https://example.org/web/'
            if failure == 'listing'
            else 'https://example.org/web/first.fit'
        ] = 'unavailable' if failure == 'listing' else failure
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), 'ftp://example.org/data', 'https://example.org/web')
    finder.ftp_connection = FakeFTP({'/data/first.fit': b'ftp' * 100})
    if failure == 'missing':
        result = finder.find('first.fit')
    else:
        with pytest.warns(UserWarning, match='HTTPS'):
            result = finder.find('first.fit')
    assert result == [str(tmp_path / 'first.fit')]
    assert (tmp_path / 'first.fit').read_bytes() == b'ftp' * 100
    assert sorted(p.name for p in tmp_path.iterdir()) == ['first.fit']
    assert finder.ftp_connection.listings['/data'] == 1
    assert all(response.closed for response in https.responses)


def test_partial_https_success_is_preserved_during_ftp_fallback(tmp_path, monkeypatch):
    """Fetch only missing files over FTP after a partial HTTPS success."""

    https = FakeHTTPS({'/web/item_a.fit': b'web' * 100, '/web/item_b.fit': b'bad' * 100})
    https.failures['https://example.org/web/item_b.fit'] = 'truncated'
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), 'ftp://example.org/data', 'https://example.org/web')
    ftp = FakeFTP({'/data/item_a.fit': b'ftp' * 100, '/data/item_b.fit': b'good' * 100})
    finder.ftp_connection = ftp
    with pytest.warns(UserWarning):
        result = finder.find('item_*.fit')
    assert sorted(result) == [str(tmp_path / 'item_a.fit'), str(tmp_path / 'item_b.fit')]
    assert (tmp_path / 'item_a.fit').read_bytes() == b'web' * 100
    assert (tmp_path / 'item_b.fit').read_bytes() == b'good' * 100
    assert dict(ftp.transfers) == {'/data/item_b.fit': 1}


def test_https_index_filters_links_and_decodes_filename(tmp_path, monkeypatch):
    """Decode valid filenames while ignoring external links and nested paths."""

    https = FakeHTTPS({'/web/item space&name.fit': b'data' * 100})
    https.indexes['https://example.org/web/'] = """<html><body>
    <a href="../outside.fit">parent</a><a href="sub/inside.fit">nested</a>
    <a href="https://other.org/web/external.fit">external</a>
    <a href="?C=N;O=D">sort</a><a href="#top">anchor</a><a href="child/">directory</a>
    <a href="%2E%2E%2Fescape.fit">escaped traversal</a>
    <a href="item%20space%26name.fit">file</a>
    <a href="https://example.org/web/item%20space%26name.fit">duplicate</a>
    </body></html>"""
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), https_url='https://example.org/web')
    assert finder.find('item*.fit') == [str(tmp_path / 'item space&name.fit')]
    assert (tmp_path / 'item space&name.fit').read_bytes() == b'data' * 100
    assert len(https.requests) == 2


@pytest.mark.parametrize('protocol', ['ftp', 'https'])
def test_cached_listing_refreshes_when_new_file_is_requested(tmp_path, monkeypatch, protocol):
    """Refresh a cached listing when a new filename is requested."""

    files = {'/data/first.fit': b'a' * 200}
    ftp, https = FakeFTP(files), FakeHTTPS(files)
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), **{protocol + '_url': protocol + '://example.org/data'})
    finder.ftp_connection = ftp if protocol == 'ftp' else None
    assert finder.find('first.fit') == [str(tmp_path / 'first.fit')]
    files['/data/new.fit'] = b'b' * 200
    assert finder.find('new.fit') == [str(tmp_path / 'new.fit')]
    assert (tmp_path / 'new.fit').read_bytes() == b'b' * 200


def test_https_cache_is_keyed_by_url_and_failed_listings_are_not_cached(tmp_path, monkeypatch):
    """Cache successful listings by URL and retry failed requests."""

    https = FakeHTTPS({'/one/a.fit': b'a' * 200, '/two/b.fit': b'b' * 200})
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), https_url='https://example.org/one')
    https.failures['https://example.org/one/'] = 'unavailable'
    with pytest.warns(UserWarning):
        assert finder.find('a.fit') is None
    https.failures.clear()
    assert finder.find('a.fit') == [str(tmp_path / 'a.fit')]
    finder.https_url = 'https://example.org/two'
    assert finder.find('b.fit') == [str(tmp_path / 'b.fit')]
    assert (tmp_path / 'b.fit').read_bytes() == b'b' * 200


def test_failed_ftp_listing_is_not_cached(tmp_path):
    """Retry an FTP listing after a transient error."""

    ftp = FakeFTP({'/data/first.fit': b'a' * 200})
    finder = FileFinder(str(tmp_path), 'ftp://example.org/data')
    finder.ftp_connection = ftp
    original = ftp.nlst
    ftp.nlst = lambda path: (_ for _ in ()).throw(ftplib.error_temp('450 busy'))
    with pytest.warns(UserWarning):
        assert finder.find('first.fit') is None
    ftp.nlst = original
    assert finder.find('first.fit') == [str(tmp_path / 'first.fit')]


@pytest.mark.parametrize('protocol', ['ftp', 'https'])
def test_cached_replaced_version_is_refreshed_after_download_failure(
    tmp_path, monkeypatch, protocol
):
    """Refresh stale filenames when a remote version has been replaced."""

    files = {'/data/target_v00.fit': b'old' * 100, '/data/seed.fit': b'seed' * 100}
    ftp, https = FakeFTP(files), FakeHTTPS(files)
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), **{protocol + '_url': protocol + '://example.org/data'})
    finder.ftp_connection = ftp if protocol == 'ftp' else None
    finder.find('seed.fit')
    del files['/data/target_v00.fit']
    files['/data/target_v01.fit'] = b'new' * 100
    with pytest.warns(UserWarning):
        assert finder.find('target_v*fit') == [str(tmp_path / 'target_v01.fit')]
    assert (tmp_path / 'target_v01.fit').read_bytes() == b'new' * 100
    assert not (tmp_path / 'target_v00.fit').exists()
    assert (
        ftp.listings['/data'] if protocol == 'ftp' else https.requests['https://example.org/data/']
    ) == 2


def test_https_root_directory_is_supported(tmp_path, monkeypatch):
    """Resolve files listed at the HTTPS server root."""

    https = FakeHTTPS({'/first.fit': b'root' * 100})
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), https_url='https://example.org')
    assert finder.find('first.fit') == [str(tmp_path / 'first.fit')]
    assert (tmp_path / 'first.fit').read_bytes() == b'root' * 100


def test_partial_https_success_survives_ftp_reconnect_failure(tmp_path, monkeypatch):
    """Keep completed downloads when the fallback connection fails."""

    finder = FileFinder(str(tmp_path), 'ftp://example.org/data')
    finder.ftp_connection = FakeFTP(
        {'/data/seed.fit': b'seed' * 100, '/data/item_b.fit': b'ftp' * 100}
    )
    finder.find('seed.fit')
    https = FakeHTTPS({'/web/item_a.fit': b'web' * 100, '/web/item_b.fit': b'bad' * 100})
    https.failures['https://example.org/web/item_b.fit'] = 'unavailable'
    finder.https_url = 'https://example.org/web'
    monkeypatch.setattr(module, 'urlopen', https)

    connection_checks = []

    def disconnected():

        connection_checks.append(True)
        raise ConnectionError('FTP unavailable')

    monkeypatch.setattr(finder, '_ensure_ftp_connection', disconnected)
    with pytest.warns(UserWarning):
        assert finder.find('item_*.fit') == [str(tmp_path / 'item_a.fit')]
    assert (tmp_path / 'item_a.fit').read_bytes() == b'web' * 100
    assert not (tmp_path / 'item_b.fit').exists()
    assert len(connection_checks) == 1


@pytest.mark.parametrize('https_available', [True, False])
def test_gbm_burst_uses_https_with_ftp_fallback(tmp_path, monkeypatch, https_available):
    """Resolve a GBM burst with HTTPS first and FTP as a fallback."""

    directory = '/fermi/data/gbm/bursts/2018/bn180703949/current'
    detectors = ['n0', 'n1', 'n2', 'n3', 'n4', 'n5', 'n6', 'n7', 'n8', 'n9', 'na', 'nb', 'b0', 'b1']
    files = {f'{directory}/glg_tte_{det}_bn180703949_v00.fit': b'tte' * 100 for det in detectors}
    files[f'{directory}/glg_healpix_all_bn180703949_v00.fit'] = b'healpix' * 100
    ftp = FakeFTP(files)
    https = FakeHTTPS(
        {'/FTP' + name: data for name, data in files.items()} if https_available else {}
    )
    monkeypatch.setattr(module, 'urlopen', https)
    monkeypatch.setattr(
        FileFinder,
        '_ensure_ftp_connection',
        _forbid_ftp if https_available else lambda self: setattr(self, 'ftp_connection', ftp),
    )
    result = gbmRetrieve.from_burst('bn180703949', datapath=str(tmp_path)).rtv_res
    assert list(result['tte']) == detectors
    assert all(Path(path).read_bytes() == b'tte' * 100 for path in result['tte'].values())
    assert Path(result['healpix']).read_bytes() == b'healpix' * 100
    assert (
        https.requests[
            'https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/bursts/2018/bn180703949/current/'
        ]
        >= 1
    )
    if https_available:
        assert sum(https.requests.values()) == 16
        assert not ftp.listings
    else:
        assert dict(ftp.listings) == {directory: 1}


@pytest.mark.parametrize('unrecoverable_file', [False, True])
def test_combined_versions_are_sorted_on_all_return_paths(
    tmp_path, monkeypatch, unrecoverable_file
):
    """Return all versions in the same order across retrieval paths."""

    files = {'/data/item_v00.fit': b'old' * 100, '/data/item_v01.fit': b'new' * 100}
    if unrecoverable_file:
        files['/data/item_v02.fit'] = b'bad' * 100
    https = FakeHTTPS(files)
    https.failures['https://example.org/data/item_v00.fit'] = 'unavailable'
    if unrecoverable_file:
        https.failures['https://example.org/data/item_v02.fit'] = 'unavailable'
    ftp = FakeFTP({name: data for name, data in files.items() if not name.endswith('v02.fit')})
    if unrecoverable_file:
        original_listing = ftp.nlst
        ftp.nlst = lambda path: [*original_listing(path), '/data/item_v02.fit']
    finder = FileFinder(str(tmp_path), 'ftp://example.org/data', 'https://example.org/data')
    finder.ftp_connection = ftp
    monkeypatch.setattr(module, 'urlopen', https)
    with pytest.warns(UserWarning):
        result = finder.find('item_v*.fit')
    expected = [str(tmp_path / 'item_v00.fit'), str(tmp_path / 'item_v01.fit')]
    assert result == expected
    monkeypatch.setattr(finder, '_get_files_from_local', lambda: expected[::-1])
    assert finder.find('item_v*.fit') == expected


def test_burst_selects_latest_version_after_ftp_fallback(tmp_path, monkeypatch):
    """Select the newest burst file after switching to FTP."""

    directory = '/fermi/data/gbm/bursts/2018/bn180703949/current'
    old = directory + '/glg_healpix_all_bn180703949_v00.fit'
    new = directory + '/glg_healpix_all_bn180703949_v01.fit'
    files = {old: b'old' * 100, new: b'new' * 100}
    https = FakeHTTPS({'/FTP' + name: data for name, data in files.items()})
    https.failures['https://heasarc.gsfc.nasa.gov/FTP' + old] = 'unavailable'
    ftp = FakeFTP(files)
    monkeypatch.setattr(module, 'urlopen', https)
    monkeypatch.setattr(
        FileFinder, '_ensure_ftp_connection', lambda self: setattr(self, 'ftp_connection', ftp)
    )
    with pytest.warns(UserWarning):
        result = gbmRetrieve.from_burst('bn180703949', datapath=str(tmp_path), skip_tte=True)
    assert Path(result.rtv_res['healpix']).name == 'glg_healpix_all_bn180703949_v01.fit'
    assert Path(result.rtv_res['healpix']).read_bytes() == b'new' * 100


def test_unreachable_ftp_aborts_gbm_after_one_connection_retry_budget(tmp_path, monkeypatch):
    """Stop GBM retrieval after exhausting the FTP connection budget."""

    attempts = []

    def offline(*args, **kwargs):

        attempts.append(True)
        raise TimeoutError('FTP unavailable')

    monkeypatch.setattr(module.ftplib, 'FTP_TLS', offline)
    monkeypatch.setattr(module, 'urlopen', FakeHTTPS({}))
    with pytest.warns(UserWarning), pytest.raises(ConnectionError):
        gbmRetrieve.from_utc('2026-09-20T00:00:54', -1800, 200, datapath=str(tmp_path))
    assert len(attempts) == 5


def test_cached_ftp_listing_does_not_hide_reconnect_exhaustion(tmp_path, monkeypatch):
    """Surface a failed FTP reconnect even with a cached listing."""

    finder = FileFinder(str(tmp_path), 'ftp://example.org/data')
    finder.ftp_connection = FakeFTP(
        {'/data/seed.fit': b'seed' * 100, '/data/item.fit': b'item' * 100}
    )
    finder.find('seed.fit')
    finder.ftp_connection = None
    attempts = []

    def offline(*args, **kwargs):

        attempts.append(True)
        raise TimeoutError('FTP unavailable')

    monkeypatch.setattr(module.ftplib, 'FTP_TLS', offline)
    with pytest.warns(UserWarning), pytest.raises(ConnectionError):
        finder.find('item.fit')
    assert len(attempts) == 5
    assert not (tmp_path / 'item.fit').exists()


@pytest.mark.parametrize(
    'second_response',
    [
        'resume',
        'ignore_range',
        'changed_file',
        'invalid_range',
        'changed_etag',
        'no_validator',
        'invalid_end',
    ],
)
def test_https_retry_resumes_only_when_version_and_range_match(
    tmp_path, monkeypatch, second_response
):
    """Resume only when the response matches the cached version and byte range."""

    payload = b'old-prefix-' * 20000
    replacement = b'new-content-' * 20000
    requests = []
    responses = []

    class InterruptedResponse(Response):
        def __init__(self):

            super().__init__(payload)
            if second_response != 'no_validator':
                self.headers['ETag'] = '"original"'

        def read(self, size=-1):

            if self.tell():
                raise TimeoutError('interrupted read')

            return super().read(min(size, 65536))

        def read1(self, size=-1):

            return self.read(size)

    def open_url(request, timeout):

        requests.append(request)
        if len(requests) == 1:
            response = InterruptedResponse()
        elif second_response in ('ignore_range', 'no_validator'):
            response = Response(payload)
            response.headers['ETag'] = '"original"'
        elif second_response == 'changed_file':
            response = Response(replacement)
            response.headers['ETag'] = '"replacement"'
        else:
            response = Response(payload[65536:])
            response.status = 206
            start = 100 if second_response == 'invalid_range' else 65536
            response.headers['Content-Range'] = f'bytes {start}-{len(payload) - 1}/{len(payload)}'
            if second_response == 'invalid_end':
                response.headers['Content-Range'] = f'bytes {start}-70000/{len(payload)}'
                del response.headers['Content-Length']
            response.headers['ETag'] = (
                '"different"' if second_response == 'changed_etag' else '"original"'
            )
        responses.append(response)

        return response

    monkeypatch.setattr(module, 'urlopen', open_url)
    finder = FileFinder(str(tmp_path), https_url='https://example.org/data')
    target = tmp_path / 'item.fit'
    with pytest.warns(UserWarning):
        success = finder._download_file_from_https('/data/item.fit', str(target))
    assert len(requests) == 2
    if second_response != 'no_validator':
        assert requests[1].get_header('Range') == 'bytes=65536-'
        assert requests[1].get_header('If-range') == '"original"'
    else:
        assert requests[1].get_header('Range') is None
    if second_response in ('invalid_range', 'changed_etag', 'invalid_end'):
        assert not success
        assert not target.exists()
    else:
        assert success
        assert target.read_bytes() == (
            replacement if second_response == 'changed_file' else payload
        )
    assert all(response.closed for response in responses)
    assert not list(tmp_path.glob('*.part'))


@pytest.mark.parametrize('scheme', ['https', 'http'])
def test_https_timeout_does_not_refresh_a_cached_directory(tmp_path, monkeypatch, scheme):
    """Avoid refetching a directory on a file transfer timeout."""

    https = FakeHTTPS({'/data/seed.fit': b'seed' * 100, '/data/item.fit': b'item' * 100})
    monkeypatch.setattr(module, 'urlopen', https)
    finder = FileFinder(str(tmp_path), https_url=f'{scheme}://example.org/data')
    finder.find('seed.fit')
    https.failures[f'{scheme}://example.org/data/item.fit'] = 'unavailable'
    with pytest.warns(UserWarning):
        assert finder.find('item.fit') == []
    assert https.requests[f'{scheme}://example.org/data/'] == 1
    assert https.requests[f'{scheme}://example.org/data/item.fit'] == 2


@pytest.mark.parametrize('existing_file', [False, True])
def test_failed_ftp_transfer_never_publishes_a_partial_file(tmp_path, existing_file):
    """Keep incomplete transfers out of the final FTP destination."""

    class InterruptedFTP(FakeFTP):
        def retrbinary(self, command, callback, blocksize=8192):

            callback(b'partial' * 1000)
            raise TimeoutError('interrupted transfer')

    finder = FileFinder(str(tmp_path), 'ftp://example.org/data')
    finder.ftp_connection = InterruptedFTP({})
    target = tmp_path / 'item.fit'
    if existing_file:
        target.write_bytes(b'original')
    with pytest.warns(UserWarning):
        assert not finder._download_file_from_ftp('/data/item.fit', str(target))
    if existing_file:
        assert target.read_bytes() == b'original'
    else:
        assert not target.exists()
    assert not list(tmp_path.glob('*.part'))


@pytest.mark.parametrize(
    ('failures', 'expected_attempts', 'succeeds'),
    [
        ([True, True, False], 3, True),
        ([True, False, True, False, False], 5, True),
        ([True, False, False], 3, False),
        ([True] * 5, 5, False),
    ],
)
def test_https_repeated_interruptions_preserve_progress(
    tmp_path, monkeypatch, failures, expected_attempts, succeeds
):
    """Retain valid partial data across repeated interruptions."""

    # True: one chunk followed by timeout; False: connection timeout,
    # except the final False of a successful scenario, which completes.
    payload = bytes(range(256)) * 2000
    offsets = []

    class InterruptedResponse(Response):
        def read1(self, size=-1):

            if self.tell():
                raise TimeoutError('interrupted read')

            return super().read1(min(size, 65536))

    def open_url(request, timeout):

        offset = int(request.get_header('Range', 'bytes=0-')[6:-1])
        offsets.append(offset)
        attempt = len(offsets)
        complete = succeeds and attempt == len(failures)
        if not failures[attempt - 1] and not complete:
            raise TimeoutError('interrupted read')
        response = (Response if complete else InterruptedResponse)(payload[offset:])
        response.headers['ETag'] = '"stable"'
        if offset:
            assert request.get_header('If-range') == '"stable"'
            response.status = 206
            response.headers['Content-Range'] = f'bytes {offset}-{len(payload) - 1}/{len(payload)}'

        return response

    monkeypatch.setattr(module, 'urlopen', open_url)
    finder = FileFinder(str(tmp_path), https_url='https://example.org/data')
    target = tmp_path / 'item.fit'
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('default')
        success = finder._download_file_from_https('/data/item.fit', str(target))
    assert len(offsets) == expected_attempts
    assert offsets == [65536 * sum(failures[:i]) for i in range(expected_attempts)]
    assert success == succeeds
    assert len(recorded) == expected_attempts - int(succeeds)
    assert all('item.fit' in str(w.message) and 'attempt' in str(w.message) for w in recorded)
    if succeeds:
        assert target.read_bytes() == payload
    else:
        assert not target.exists()
    assert not list(tmp_path.glob('*.part'))


def test_https_ignored_ranges_do_not_count_repeated_bytes_as_progress(tmp_path, monkeypatch):
    """Count only new bytes when a server ignores range requests."""

    requests = []

    class InterruptedResponse(Response):
        def read1(self, size=-1):

            if self.tell():
                raise TimeoutError('interrupted read')

            return super().read1(min(size, 65536))

    def open_url(request, timeout):

        requests.append(request)
        response = InterruptedResponse(b'x' * 200000)
        response.headers['ETag'] = '"stable"'

        # 200 ignores Range and repeats the same prefix
        return response

    monkeypatch.setattr(module, 'urlopen', open_url)
    finder = FileFinder(str(tmp_path), https_url='https://example.org/data')
    target = tmp_path / 'item.fit'
    with pytest.warns(UserWarning):
        assert not finder._download_file_from_https('/data/item.fit', str(target))
    assert len(requests) == 3
    assert not target.exists()
    assert not list(tmp_path.glob('*.part'))


def test_filefinder_match_files_and_safe_ftp_cleanup(tmp_path):
    """Verify _match_files edge cases and safe cleanup when FTP quit() fails."""

    finder = FileFinder(str(tmp_path))
    files = ['/d/foo', '/d/foo_bar_foo', '/d/bar']
    assert finder._match_files(files, '') == []
    assert finder._match_files(files, 'foo') == ['/d/foo']
    assert finder._match_files(files, '*') == files

    class BrokenFTP:
        def quit(self):

            raise OSError('connection reset')

    ff_ftp = FileFinder(str(tmp_path), ftp_url='ftp://host1.example/a')
    ff_ftp.ftp_connection = BrokenFTP()
    ff_ftp.ftp_url = 'ftp://host2.example/b'
    assert ff_ftp.ftp_connection is None
    ff_ftp.ftp_connection = BrokenFTP()
    ff_ftp.__del__()
    assert ff_ftp.ftp_connection is None


def test_filefinder_https_redirect_latin1_small_file_and_auto_mkdir(tmp_path, monkeypatch):
    """Follow redirects and decode Latin-1 indexes in new local directories."""

    class RedirectLatin1Response(BytesIO):
        def __init__(self, data, url, content_type='text/html; charset=iso-8859-1'):

            super().__init__(data)
            self._url = url
            self.status = 200
            self.headers = {'Content-Length': str(len(data)), 'Content-Type': content_type}

        def geturl(self):

            return self._url

    small_payload = b'circle(10,20,5)\n'

    def fake_urlopen(req, timeout=30):

        url = req if isinstance(req, str) else req.full_url
        if url.endswith('/'):
            html = '<html><body>caf\xe9 <a href="tiny.reg">tiny.reg</a></body></html>'.encode(
                'iso-8859-1'
            )

            return RedirectLatin1Response(html, 'https://mirror.example.org/pub/data/')
        assert urlparse(url).netloc == 'mirror.example.org'

        return RedirectLatin1Response(small_payload, url, content_type='application/octet-stream')

    monkeypatch.setattr(module, 'urlopen', fake_urlopen)
    new_dir = tmp_path / 'auto_created_dir'
    ff_web = FileFinder(str(new_dir), https_url='https://origin.example.org/data')
    with pytest.warns(UserWarning):
        found = ff_web.find('tiny.reg')
    assert found == [str(new_dir / 'tiny.reg')]
    assert (new_dir / 'tiny.reg').read_bytes() == small_payload


def test_filefinder_ftp_basename_type_i_and_prefixed_paths(tmp_path):
    """Set FTP binary mode before querying sizes and resolve relative paths."""

    small_payload = b'circle(10,20,5)\n'

    class BasenameFTP:
        def __init__(self):

            self.retr_cmds = []

        def nlst(self, path):

            return ['small.reg']

        def voidcmd(self, cmd):

            return '200 OK'

        def size(self, path):

            assert path == '/remote/dir/small.reg'

            return len(small_payload)

        def retrbinary(self, cmd, callback):

            self.retr_cmds.append(cmd)
            assert cmd == 'RETR /remote/dir/small.reg'
            callback(small_payload)

        def quit(self):

            pass

    ftp_dir = tmp_path / 'auto_ftp_dir'
    ff_base = FileFinder(str(ftp_dir), ftp_url='ftp://ftp.example.org/remote/dir')
    ftp_srv = BasenameFTP()
    ff_base.ftp_connection = ftp_srv
    with pytest.warns(UserWarning):
        found_ftp = ff_base.find('small.reg')
    assert found_ftp == [str(ftp_dir / 'small.reg')]
    assert (ftp_dir / 'small.reg').read_bytes() == small_payload
    assert ftp_srv.retr_cmds == ['RETR /remote/dir/small.reg']
    assert 'pandas' not in sys.modules or not hasattr(module, 'pd')

    payload = b'BINARY_FITS_DATA'

    class PrefixedFTP:
        def __init__(self):

            self.cmds = []

        def nlst(self, path):

            return ['remote/dir/a.fit']

        def voidcmd(self, cmd):

            self.cmds.append(cmd)

            return '200 OK'

        def size(self, path):

            assert 'TYPE I' in self.cmds
            assert path == '/remote/dir/a.fit'

            return len(payload)

        def retrbinary(self, cmd, callback):

            assert cmd == 'RETR /remote/dir/a.fit'
            callback(payload)

        def quit(self):

            pass

    prefixed_dir = tmp_path / 'prefixed_ftp'
    ff_pref = FileFinder(str(prefixed_dir), ftp_url='ftp://ftp.example.org/remote/dir')
    ff_pref.ftp_connection = PrefixedFTP()
    with pytest.warns(UserWarning):
        found = ff_pref.find('a.fit')
    assert found == [str(prefixed_dir / 'a.fit')]
    assert (prefixed_dir / 'a.fit').read_bytes() == payload
