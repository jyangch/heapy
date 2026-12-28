"""Locate data files locally, over HTTPS, or on FTP servers.

Provides ``FileFinder``, a utility class that first searches a local
directory for files matching a glob-like feature string and, when no local
match is found, tries HTTPS directory listings and downloads before FTP.
Each protocol caches its own directory listings. An FTP_TLS connection is
opened only when needed, reused, and reconnected automatically on failure.

Example:
    from heapy.data.filefinder import FileFinder
    ff = FileFinder(local_dir='/data/gbm', ftp_url='ftp://host/path')
    files = ff.find('glg_tte_n0_bn*_v00.fit')
"""

from contextlib import suppress
import ftplib
from html.parser import HTMLParser
from http.client import HTTPException
import os
import re
import sys
import tempfile
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urljoin, urlparse
from urllib.request import Request, urlopen
import warnings

from tqdm import tqdm


class FileFinder:
    """Find data files locally or download them over HTTPS or FTP.

    Searches the configured local directory first.  If no match is found and
    a remote URL is set, queries that server and downloads matching files
    into the local directory. HTTPS is preferred, with FTP as an optional
    fallback. Either protocol can also be used independently.

    Attributes:
        local_files: List of local file paths found during the last
            ``find`` call, or ``None`` if ``find`` has not been called.
        ftp_files: List of FTP file paths found during the last ``find``
            call, or ``None`` if the FTP branch was not reached.
        https_files: List of file paths from the HTTPS directory index, or
            ``None`` if the HTTPS branch was not reached.
        ftp_connection: Active ``ftplib.FTP_TLS`` connection, or ``None``
            when disconnected.
    """

    _REQUEST_TIMEOUT_SEC = 30
    _HTTPS_CHUNK_BYTES = 64 * 1024
    _HTTPS_MAX_ATTEMPTS = 5
    _HTTPS_MAX_STALLED = 2
    _FTP_MAX_RETRIES = 5

    def __init__(self, local_dir, ftp_url=None, https_url=None):
        """Initialize FileFinder with a local directory and optional remote URLs.

        Args:
            local_dir: Path to the local directory used as the primary
                search location and download destination.
            ftp_url: Full FTP URL (e.g. ``'ftp://host/remote/path'``), or
                ``None`` to disable FTP fallback.
            https_url: Optional HTTPS directory with an HTML file index.
                HTTPS lists and downloads files without needing ``ftp_url``.
                When both are set, FTP is the fallback source. Update both
                URLs when changing directories, or set ``https_url=None``
                for FTP-only retrieval.
        """

        self._local_dir = os.path.abspath(local_dir)
        self._ftp_url = urlparse(ftp_url) if ftp_url else None
        self._https_url = urlparse(https_url) if https_url else None

        self.local_files = None
        self.ftp_files = None
        self.https_files = None
        self.ftp_connection = None

        self._ftp_listing_cache = {}
        self._https_listing_cache = {}
        self._https_resolved_dir = {}

    def _close_ftp_connection(self):
        """Close and clear the cached FTP connection if open."""

        if self.ftp_connection is not None:
            with suppress(Exception):
                self.ftp_connection.quit()
            self.ftp_connection = None

    @property
    def local_dir(self):

        return self._local_dir

    @local_dir.setter
    def local_dir(self, new_local_dir):

        self._local_dir = os.path.abspath(new_local_dir)

    @property
    def ftp_url(self):

        return self._ftp_url

    @ftp_url.setter
    def ftp_url(self, new_ftp_url):

        old_ftp_hostname = self._ftp_url.hostname if self._ftp_url else None

        self._ftp_url = urlparse(new_ftp_url) if new_ftp_url else None

        new_ftp_hostname = self._ftp_url.hostname if self._ftp_url else None

        if old_ftp_hostname and old_ftp_hostname != new_ftp_hostname:
            self._close_ftp_connection()

    @property
    def https_url(self):

        return self._https_url

    @https_url.setter
    def https_url(self, new_https_url):

        self._https_url = urlparse(new_https_url) if new_https_url else None

    def __del__(self):
        """Close the persistent FTP connection; HTTPS responses close after each transfer."""

        self._close_ftp_connection()

    @staticmethod
    def _match_files(files_in_dir, feature):
        """Match files against a ``*``-wildcard feature pattern."""

        if not files_in_dir or not feature:
            return []

        pattern = re.compile(
            '^' + '.*'.join(re.escape(part) for part in feature.split('*')) + '$',
            flags=re.DOTALL,
        )

        return [
            file_path for file_path in files_in_dir if pattern.match(os.path.basename(file_path))
        ]

    def _get_files_from_local(self):

        if not os.path.exists(self.local_dir):
            warnings.warn(
                f"Directory '{self.local_dir}' does not exist.", UserWarning, stacklevel=2
            )

            return []

        return [
            os.path.join(self.local_dir, filename)
            for filename in os.listdir(self.local_dir)
            if os.path.isfile(os.path.join(self.local_dir, filename))
        ]

    @staticmethod
    def _decode_response_text(response):
        """Decode an HTTP response body using its declared charset with safe fallback."""

        raw = response.read()
        charset = None
        headers = getattr(response, 'headers', None)
        if headers is not None:
            if hasattr(headers, 'get_content_charset'):
                charset = headers.get_content_charset()
            else:
                content_type = headers.get('Content-Type', '') or headers.get('content-type', '')
                match = re.search(r'charset=([^\s;]+)', content_type, flags=re.IGNORECASE)
                if match is not None:
                    charset = match.group(1).strip('"\'')

        charset = charset or 'utf-8'
        try:
            return raw.decode(charset, errors='replace')
        except LookupError:
            return raw.decode('utf-8', errors='replace')

    def _get_files_from_https(self, refresh=False):
        """Read same-directory file links from an HTTPS HTML index and cache them."""

        if not refresh and self.https_url in self._https_listing_cache:
            self.https_files = self._https_listing_cache[self.https_url]

            return self.https_files

        self.https_files = []
        directory = self.https_url._replace(
            path=self.https_url.path.rstrip('/') + '/', params='', query='', fragment=''
        )

        links = []

        def collect_links(tag, attrs):

            if tag == 'a':
                links.extend(value for name, value in attrs if name == 'href' and value)

        try:
            with urlopen(directory.geturl(), timeout=self._REQUEST_TIMEOUT_SEC) as response:
                final_url = response.geturl() if hasattr(response, 'geturl') else None
                if final_url:
                    parsed_final = urlparse(final_url)
                    directory = parsed_final._replace(
                        path=parsed_final.path.rstrip('/') + '/',
                        params='',
                        query='',
                        fragment='',
                    )
                parser = HTMLParser()
                parser.handle_starttag = collect_links
                parser.feed(self._decode_response_text(response))
            for href in links:
                link = urlparse(urljoin(directory.geturl(), href))
                if (link.scheme, link.netloc) != (directory.scheme, directory.netloc):
                    continue
                if link.query or link.fragment or link.params or link.path.endswith('/'):
                    continue
                if os.path.dirname(link.path) != (directory.path.rstrip('/') or '/'):
                    continue
                name = unquote(os.path.basename(link.path))
                if (
                    not name
                    or name in ('.', '..')
                    or any(char in name for char in ('/', '\\', '\x00'))
                ):
                    continue
                remote_path = os.path.join(unquote(directory.path), name)
                if remote_path not in self.https_files:
                    self.https_files.append(remote_path)
        except (OSError, HTTPException, ValueError) as exc:
            warnings.warn(f'HTTPS directory error: {exc!s}', UserWarning, stacklevel=2)

            return []

        self._https_listing_cache[self.https_url] = self.https_files
        self._https_resolved_dir[self.https_url] = directory

        return self.https_files

    @staticmethod
    def _prepare_https_response(
        response, local_file, pbar, offset, downloaded_bytes, expected_size, validator
    ):
        """Validate HTTP 200/206 response headers and update resume bookkeeping."""

        if response.status == 200:
            local_file.seek(0)
            local_file.truncate()
            downloaded_bytes = 0
            length = response.headers.get('Content-Length')
            expected_size = int(length) if length is not None else None
            etag = response.headers.get('ETag')
            validator = etag if etag and not etag.startswith('W/') else None
            pbar.reset(total=expected_size)

            return downloaded_bytes, expected_size, validator

        if response.status == 206:
            match = re.fullmatch(
                r'bytes (\d+)-(\d+)/(\d+)',
                response.headers.get('Content-Range', ''),
            )
            if not offset or match is None:
                raise ValueError('Unexpected partial HTTPS response')
            start, end, total = map(int, match.groups())
            if (
                start != offset
                or not start <= end < total
                or end != total - 1
                or (expected_size is not None and total != expected_size)
                or response.headers.get('ETag') != validator
            ):
                raise ValueError('HTTPS resume range or ETag does not match')
            length = response.headers.get('Content-Length')
            if length is not None and int(length) != end - start + 1:
                raise ValueError('HTTPS range length does not match')
            expected_size = total
            pbar.total = total

            return downloaded_bytes, expected_size, validator

        raise OSError(f'Unexpected HTTPS status: {response.status}')

    def _download_file_from_https(self, https_file_path, local_file_path):
        """Download atomically with bounded retries and strong ETag-validated resume."""

        base_url = self._https_resolved_dir.get(self.https_url, self.https_url)
        url = base_url._replace(
            path=base_url.path.rstrip('/') + '/' + quote(os.path.basename(https_file_path)),
            params='',
            query='',
            fragment='',
        ).geturl()
        temporary_path = None
        success = False
        downloaded_bytes = 0
        expected_size = None
        validator = None
        stalled_attempts = 0
        try:
            os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
            with (
                tempfile.NamedTemporaryFile(
                    dir=os.path.dirname(local_file_path), suffix='.part', delete=False
                ) as local_file,
                tqdm(
                    unit='B', unit_scale=True, desc=os.path.basename(local_file_path), leave=False
                ) as pbar,
            ):
                temporary_path = local_file.name
                for attempt in range(self._HTTPS_MAX_ATTEMPTS):
                    offset = downloaded_bytes if validator else 0
                    headers = {'Accept-Encoding': 'identity'}
                    if offset:
                        headers.update({'Range': f'bytes={offset}-', 'If-Range': validator})
                    try:
                        with urlopen(
                            Request(url, headers=headers), timeout=self._REQUEST_TIMEOUT_SEC
                        ) as response:
                            downloaded_bytes, expected_size, validator = (
                                self._prepare_https_response(
                                    response,
                                    local_file,
                                    pbar,
                                    offset,
                                    downloaded_bytes,
                                    expected_size,
                                    validator,
                                )
                            )
                            while True:
                                block = response.read1(self._HTTPS_CHUNK_BYTES)
                                if not block:
                                    break
                                local_file.write(block)
                                downloaded_bytes += len(block)
                                pbar.update(len(block))
                            if (
                                expected_size is not None and downloaded_bytes != expected_size
                            ) or (expected_size is None and downloaded_bytes == 0):
                                raise OSError(
                                    f'Incomplete download: {downloaded_bytes} bytes, '
                                    f'expected {expected_size}'
                                )
                        success = True
                        break
                    except (OSError, HTTPException, ValueError) as exc:
                        with tqdm.external_write_mode(file=sys.stderr):
                            warnings.warn(
                                f'HTTPS download error for {os.path.basename(local_file_path)} '
                                f'(attempt {attempt + 1}/{self._HTTPS_MAX_ATTEMPTS}, '
                                f'{downloaded_bytes} bytes): {exc!s}',
                                UserWarning,
                                stacklevel=2,
                            )
                        if isinstance(exc, ValueError):
                            break
                        if isinstance(exc, HTTPError):
                            if exc.code in (404, 410):
                                self._https_listing_cache.pop(self.https_url, None)
                                self._https_resolved_dir.pop(self.https_url, None)
                            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                                break
                        if validator and downloaded_bytes > offset:
                            stalled_attempts = 0
                        else:
                            stalled_attempts += 1
                        if (
                            stalled_attempts >= self._HTTPS_MAX_STALLED
                            or attempt + 1 == self._HTTPS_MAX_ATTEMPTS
                        ):
                            break
                        action = (
                            f'Resuming from {downloaded_bytes} bytes'
                            if downloaded_bytes and validator
                            else 'Retrying'
                        )
                        tqdm.write(
                            f'{action}: {os.path.basename(local_file_path)}', file=sys.stderr
                        )
            if success:
                os.replace(temporary_path, local_file_path)

            return success
        except OSError as exc:
            with tqdm.external_write_mode(file=sys.stderr):
                warnings.warn(f'HTTPS download error: {exc!s}', UserWarning, stacklevel=2)

            return False
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.remove(temporary_path)

    def _is_ftp_connection_alive(self):
        """Check if the FTP connection is alive."""

        try:
            self.ftp_connection.voidcmd('NOOP')

            return True
        except (ftplib.error_temp, ftplib.error_perm, ftplib.error_proto, OSError):
            return False

    def _ensure_ftp_connection(self, max_retries=_FTP_MAX_RETRIES, timeout=_REQUEST_TIMEOUT_SEC):
        """Open or refresh the FTP_TLS connection, retrying transient errors.

        Replaces a previous infinite-recursion retry loop with a bounded
        ``max_retries`` attempt counter; on persistent failure raises
        :class:`ConnectionError` so the caller fails fast instead of
        blowing the stack.
        """

        ftp_host = self.ftp_url.hostname
        ftp_user = self.ftp_url.username or 'anonymous'
        ftp_pass = self.ftp_url.password or ''

        for attempt in range(1, max_retries + 1):
            if self.ftp_connection is not None and self._is_ftp_connection_alive():
                return
            if self.ftp_connection is not None:
                with suppress(Exception):
                    self.ftp_connection.close()
                self.ftp_connection = None
                tqdm.write('FTP connection lost, reconnecting...', file=sys.stderr)

            try:
                self.ftp_connection = ftplib.FTP_TLS(ftp_host, timeout=timeout)
                self.ftp_connection.login(user=ftp_user, passwd=ftp_pass)
                self.ftp_connection.prot_p()
                tqdm.write(f'Connected to FTP: {ftp_host}', file=sys.stderr)

                return
            except ftplib.all_errors as exc:
                self.ftp_connection = None
                warnings.warn(
                    f'FTP connection attempt {attempt}/{max_retries} failed: {exc!s}',
                    UserWarning,
                    stacklevel=2,
                )

        raise ConnectionError(
            f'Could not establish FTP_TLS connection to {ftp_host} after {max_retries} attempts'
        )

    def _get_files_from_ftp(self, refresh=False):
        """Read an FTP directory listing, reusing this finder's cache by default."""

        if not refresh and self.ftp_url in self._ftp_listing_cache:
            self.ftp_files = self._ftp_listing_cache[self.ftp_url]

            return self.ftp_files

        self.ftp_files = []
        self._ensure_ftp_connection()
        try:
            self.ftp_files = self.ftp_connection.nlst(self.ftp_url.path)
        except ftplib.all_errors as exc:
            warnings.warn(f'FTP directory error: {exc!s}', UserWarning, stacklevel=2)

            return []

        self._ftp_listing_cache[self.ftp_url] = self.ftp_files

        return self.ftp_files

    def _download_file_from_ftp(self, ftp_file_path, local_file_path):
        """Download atomically; exhausted connection retries raise ConnectionError."""

        self._ensure_ftp_connection()
        if ftp_file_path.startswith('/') or not (self.ftp_url and self.ftp_url.path):
            remote_path = ftp_file_path
        else:
            prefix = self.ftp_url.path.strip('/')
            rel_path = ftp_file_path.lstrip('/')
            if prefix and (rel_path == prefix or rel_path.startswith(prefix + '/')):
                remote_path = '/' + rel_path
            else:
                remote_path = self.ftp_url.path.rstrip('/') + '/' + rel_path

        temporary_path = None
        try:
            os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
            if hasattr(self.ftp_connection, 'voidcmd'):
                with suppress(Exception):
                    self.ftp_connection.voidcmd('TYPE I')
            expected_size = None
            if hasattr(self.ftp_connection, 'size'):
                with suppress(Exception):
                    expected_size = self.ftp_connection.size(remote_path)

            with tempfile.NamedTemporaryFile(
                dir=os.path.dirname(local_file_path), suffix='.part', delete=False
            ) as local_file:
                temporary_path = local_file.name
                self.ftp_connection.retrbinary(f'RETR {remote_path}', local_file.write)

            actual_size = os.path.getsize(temporary_path)
            if (expected_size is not None and actual_size != expected_size) or (
                expected_size is None and actual_size == 0
            ):
                raise OSError(
                    f'Incomplete FTP download ({actual_size} bytes, expected {expected_size}): '
                    f'{local_file_path}'
                )
            os.replace(temporary_path, local_file_path)

            return True
        except ftplib.all_errors as exc:
            if isinstance(exc, ftplib.error_perm) and str(exc).startswith('550'):
                self._ftp_listing_cache.pop(self.ftp_url, None)
            with tqdm.external_write_mode(file=sys.stderr):
                warnings.warn(f'FTP download error: {exc!s}', UserWarning, stacklevel=2)

            return False
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.remove(temporary_path)

    def _download_from_source(
        self, url, cache, get_files, download_file, retry_download, feature, downloaded_files
    ):
        """Query one remote protocol, refreshing stale listings once, and download matches."""

        cached_listing = url in cache
        matching_files = self._match_files(get_files(), feature)
        if not matching_files and cached_listing:
            matching_files = self._match_files(get_files(refresh=True), feature)
            cached_listing = False

        found_match = False
        attempted_files = set()
        for listing_attempt in range(2):
            if not matching_files:
                break

            found_match = True
            with tqdm(matching_files) as pbar:
                for remote_file in pbar:
                    name = os.path.basename(remote_file)
                    if name in downloaded_files or remote_file in attempted_files:
                        continue
                    attempted_files.add(remote_file)
                    pbar.set_description(f'Downloading {name}')
                    local_file = os.path.join(self.local_dir, name)
                    success = download_file(remote_file, local_file)
                    if not success and retry_download:
                        tqdm.write(f'Retrying download {name}', file=sys.stderr)
                        success = download_file(remote_file, local_file)
                    if success:
                        downloaded_files[name] = local_file
                    else:
                        with tqdm.external_write_mode(file=sys.stderr):
                            warnings.warn(
                                f'Failed to download {name} via {url.scheme.upper()}.',
                                UserWarning,
                                stacklevel=3,
                            )

            if all(os.path.basename(path) in downloaded_files for path in matching_files):
                return found_match, True
            if listing_attempt or not cached_listing or url in cache:
                break
            matching_files = self._match_files(get_files(refresh=True), feature)

        return found_match, False

    def find(self, feature):
        """Find local files, then try HTTPS and finally FTP.

        Each remote protocol lists and downloads its own files. HTTPS can
        operate without an FTP URL. Failed listings, missing matches, or
        failed downloads fall back to FTP when configured; successful HTTPS
        downloads are retained. FTP retries once. HTTPS makes at most five
        attempts, resuming validated partial downloads when supported, and
        stops after two consecutive failures without resumable progress.

        Listings are cached per protocol and URL for this finder. A cached
        listing is refreshed once when matches are missing or the server reports
        that a listed file is no longer available, allowing newly added or
        replaced files to be found.

        Args:
            feature: Pattern supporting ``*`` as a wildcard.

        Returns:
            Absolute paths of successfully downloaded or matching local files,
            sorted by filename (including zero-padded GBM version numbers).
            Returns ``None`` (with a warning) when no remote or local file
            matches, or an empty list when every matching download fails.

        Raises:
            ConnectionError: FTP connection retries are exhausted and no files
                have been downloaded in this call. If some downloads completed,
                stop retrying and return those paths with a warning instead.
        """

        self.https_files = None
        self.ftp_files = None

        self.local_files = self._get_files_from_local()
        matching_local_files = self._match_files(self.local_files, feature)

        if matching_local_files:
            return sorted(matching_local_files)

        sources = [
            (
                self.https_url,
                self._https_listing_cache,
                self._get_files_from_https,
                self._download_file_from_https,
                False,
            ),
            (
                self.ftp_url,
                self._ftp_listing_cache,
                self._get_files_from_ftp,
                self._download_file_from_ftp,
                True,
            ),
        ]

        downloaded_files = {}
        found_remote_match = False

        for url, cache, get_files, download_file, retry_download in sources:
            if url is None:
                continue

            try:
                source_matched, all_completed = self._download_from_source(
                    url,
                    cache,
                    get_files,
                    download_file,
                    retry_download,
                    feature,
                    downloaded_files,
                )
                found_remote_match = found_remote_match or source_matched

                if all_completed:
                    return sorted(downloaded_files.values())
            except ConnectionError as exc:
                if not downloaded_files:
                    raise
                warnings.warn(
                    f'FTP connection unavailable; returning completed downloads: {exc!s}',
                    UserWarning,
                    stacklevel=2,
                )
                break

        if found_remote_match:
            return sorted(downloaded_files.values())

        warnings.warn(f'No files found matching the feature: {feature}', UserWarning, stacklevel=2)

        return None
