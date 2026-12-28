"""File-system utilities for reading, writing, copying, and searching files.

This module provides convenience wrappers around standard library I/O
operations, including displaying text files, copying or removing files and
directories with warning-based error handling, searching for files by glob
pattern or keyword list, and saving/loading 2-D data tables to and from
formatted plain-text files.
"""

import contextlib
import fnmatch
import os
from pathlib import Path
import shutil
import warnings

import numpy as np

from .data import pad_2d_matrix, transpose_2d_matrix


def cat_file(file_path, encoding='utf-8'):
    """Print the contents of a text file to the console.

    Args:
        file_path: Path to the text file to be displayed.
        encoding: Character encoding used to open the file.
            Defaults to ``'utf-8'``.

    Raises:
        FileNotFoundError: If ``file_path`` does not refer to an existing file.
    """

    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File '{file_path}' not found.")

    try:
        with open(file_path, encoding=encoding) as file_obj:
            for line in file_obj:
                print(line.rstrip())
    except UnicodeDecodeError:
        print(f"Error: Could not decode '{file_path}' using {encoding}. Try a different encoding.")
    except Exception as exc:
        print(f'An unexpected error occurred: {exc}')


def copy_file(src, dst):
    """Copy a file or directory from src to dst.

    Copies the source path to the destination. Directories are copied
    recursively. If ``src`` does not exist, a ``UserWarning`` is issued and
    no destination is created.

    Args:
        src: Source file or directory path to copy.
        dst: Destination path to copy the file or directory to.
    """

    src_path = Path(src)
    dst_path = Path(dst)

    if src_path.exists():
        try:
            if src_path.is_dir():
                shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
            else:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst_path)
        except Exception as e:
            warnings.warn(f'Copy failed from {src} to {dst}: {e}', UserWarning, stacklevel=2)

    else:
        msg = f'FILE NOT FOUND: {src}'
        warnings.warn(msg, UserWarning, stacklevel=2)


def remove_file(file_path):
    """Remove a file at the specified path.

    Issues a ``UserWarning`` if the file does not exist, a ``RuntimeWarning``
    if the file cannot be removed due to a permission error, and a
    ``RuntimeWarning`` for any other removal failure.

    Args:
        file_path: Path to the file to be removed.
    """

    path = Path(file_path)

    if path.is_file():
        try:
            path.unlink()
        except PermissionError:
            warnings.warn(
                f'PERMISSION DENIED: Could not remove {file_path}', RuntimeWarning, stacklevel=2
            )
        except Exception as e:
            warnings.warn(f'FAILED TO REMOVE {file_path}: {e}', RuntimeWarning, stacklevel=2)

    else:
        msg = f'FILE NOT FOUND: {file_path}'
        warnings.warn(msg, UserWarning, stacklevel=2)


def find_file(root_dir, pattern, recursive=True):
    """Search for files matching a pattern within a directory tree.

    Accepts a string pattern or a list of keyword strings. When ``pattern``
    is a string containing glob metacharacters (``*``, ``?``, ``[``), it is
    matched with :func:`fnmatch.fnmatch`; plain strings without wildcards
    match by substring containment for backward compatibility. When a list
    of strings is passed, all keywords must appear in the file name. Hidden
    files (names starting with ``.``) are excluded.

    Args:
        root_dir: Root directory to search within.
        pattern: Glob pattern string, plain substring, or list of keyword
            strings to match against file names.
        recursive: If ``True``, search subdirectories recursively.
            Defaults to ``True``.

    Returns:
        Sorted list of absolute path strings for all matching files, or
        ``None`` if no matches are found, the directory does not exist, or
        an error occurs during the search.
    """

    root = Path(root_dir)
    if not root.exists():
        warnings.warn(f'Path not found: {root_dir}', UserWarning, stacklevel=2)

        return None

    is_str = isinstance(pattern, str)
    is_glob = is_str and any(ch in pattern for ch in '*?[')
    keywords = None if is_str else list(pattern)

    search_func = root.rglob if recursive else root.glob
    matches = []

    try:
        for path in search_func('*'):
            if path.is_file():
                filename = path.name
                if filename.startswith('.'):
                    continue
                if is_glob:
                    matched = fnmatch.fnmatch(filename, pattern)
                elif is_str:
                    matched = pattern in filename
                else:
                    matched = all(kw in filename for kw in keywords)
                if matched:
                    matches.append(str(path.absolute()))

        if not matches:
            msg = f'No files found matching: {pattern} in {root_dir}'
            warnings.warn(msg, UserWarning, stacklevel=2)

            return None

        matches.sort()

        return matches

    except Exception as e:
        warnings.warn(f'Error during search: {e}', UserWarning, stacklevel=2)

        return None


def _normalize_table_fmt(fmt, n_rows, n_cols, trans=False, default_fmt=None):
    """Expand a scalar, 1-D, or 2-D table format specification to ``(n_rows, n_cols)``.

    Returns ``None`` after emitting a ``UserWarning`` when ``fmt`` is invalid.
    """

    if fmt is None:
        return None if default_fmt is None else [[default_fmt] * n_cols] * n_rows
    if isinstance(fmt, str):
        return [[fmt] * n_cols] * n_rows
    if isinstance(fmt, list) and len(fmt) > 0 and not isinstance(fmt[0], list):
        if len(fmt) != n_cols:
            suffix = '(after trans)' if trans else ''
            warnings.warn(f'the fmt length should equal to col{suffix}', UserWarning, stacklevel=3)

            return None

        return [fmt] * n_rows
    if isinstance(fmt, list) and len(fmt) > 0 and isinstance(fmt[0], list):
        fmt_grid = transpose_2d_matrix(fmt) if trans else fmt

        if len(fmt_grid) != n_rows or len(fmt_grid[0]) != n_cols:
            warnings.warn('the fmt shape should be same with data', UserWarning, stacklevel=3)

            return None

        return fmt_grid

    warnings.warn('wrong fmt', UserWarning, stacklevel=3)

    return None


def savetxt(file, data, fmt=None, trans=False, header=None):
    """Save a 2-D array or list to a formatted plain-text file.

    Writes ``data`` to ``file`` with column-aligned, fixed-width formatting.
    An optional header row and per-element format strings are supported. The
    data can be transposed before writing.

    Args:
        file: Path to the output file.
        data: 2-D array or list of lists to save. A 1-D input is promoted to
            a single-row 2-D structure with a warning.
        fmt: Format specifier(s) for the data elements. ``None`` formats
            everything as strings. A single string applies the same format to
            all elements. A 1-D list of strings of length equal to the number
            of columns (after optional transposition) applies one format per
            column. A 2-D list must match the shape of the (possibly
            transposed) data. Defaults to ``None``.
        trans: If ``True``, transpose ``data`` (and ``fmt`` if 2-D) before
            writing. Defaults to ``False``.
        header: Column header strings. Must have the same length as the number
            of columns (after optional transposition). Defaults to ``None``.

    Returns:
        ``True`` if the file was saved successfully, ``False`` if a format or
        header validation error occurred.
    """

    if isinstance(data, np.ndarray):
        if data.size == 0:
            data = []
        elif data.ndim == 1:
            warnings.warn('data is 1-D array or list', UserWarning, stacklevel=2)
            data = [data.tolist()]
        else:
            data = data.tolist()

    if data is None or len(data) == 0:
        with open(file, 'w+') as file_obj:
            file_obj.write('')

        return True
    if not isinstance(data[0], (list, np.ndarray)):
        warnings.warn('data is 1-D array or list', UserWarning, stacklevel=2)
        data = [list(data)]
    else:
        data = [list(row_item) for row_item in data]

    data = pad_2d_matrix(data, fillvalue='--')
    if data is False:
        return False
    if trans:
        data = transpose_2d_matrix(data)
    n_rows = len(data)
    n_cols = len(data[0])

    if n_cols == 0:
        with open(file, 'w+') as file_obj:
            for row_idx in range(n_rows):
                file_obj.write(''.join(data[row_idx]) + '\n')

        return True

    fmt_grid = _normalize_table_fmt(fmt, n_rows, n_cols, trans=trans, default_fmt='s')
    if fmt_grid is None:
        return False

    data = [
        [
            '--'
            if data[row_idx][col_idx] == '--'
            else ('%' + fmt_grid[row_idx][col_idx]) % data[row_idx][col_idx]
            for col_idx in range(n_cols)
        ]
        for row_idx in range(n_rows)
    ]

    if header is None:
        header_cells = []
        col_widths = [
            max(len(data[row_idx][col_idx]) for row_idx in range(n_rows))
            for col_idx in range(n_cols)
        ]
    else:
        if len(header) != n_cols:
            warnings.warn(
                'the header length should equal to col(after trans)', UserWarning, stacklevel=2
            )

            return False
        header_cells = [f'{col_header}' for col_header in header]
        col_widths = [
            max(
                [len(data[row_idx][col_idx]) for row_idx in range(n_rows)]
                + [len(header_cells[col_idx])]
            )
            for col_idx in range(n_cols)
        ]

    header_cells = [
        col_header + ' ' * (col_widths[col_idx] + 4 - len(col_header))
        for col_idx, col_header in enumerate(header_cells)
    ]
    data = [
        [
            data[row_idx][col_idx] + ' ' * (col_widths[col_idx] + 4 - len(data[row_idx][col_idx]))
            for col_idx in range(n_cols)
        ]
        for row_idx in range(n_rows)
    ]

    with open(file, 'w+') as file_obj:
        if header_cells:
            file_obj.write(''.join(header_cells) + '\n')
        for row_idx in range(n_rows):
            file_obj.write(''.join(data[row_idx]) + '\n')

    return True


def loadtxt(file, fmt=None, trans=False):
    """Load a plain-text file and return its contents as a 2-D list.

    Reads whitespace-delimited rows from ``file``. Each cell is automatically
    cast to ``int`` or ``float`` where possible; otherwise it remains a string.
    An optional format specifier can re-format the values after loading, and
    the result can be transposed before returning.

    Args:
        file: Path to the text file to load.
        fmt: Format specifier(s) applied to each element after type conversion.
            ``None`` skips re-formatting. A single string applies the same
            format to all elements. A 1-D list of strings of length equal to
            the number of columns applies one format per column. A 2-D list
            must match the shape of the loaded data. Defaults to ``None``.
        trans: If ``True``, transpose the loaded data before returning.
            Defaults to ``False``.

    Returns:
        Loaded data as a 2-D list of rows. Returns ``False`` if a format
        validation error occurs.
    """

    data = []
    with open(file) as file_obj:
        for line in file_obj:
            tokens = line.split()
            if tokens:
                data.append(tokens)

    if not data:
        return []

    n_rows = len(data)
    n_cols = len(data[0])

    for row_idx in range(n_rows):
        for col_idx in range(len(data[row_idx])):
            try:
                data[row_idx][col_idx] = int(data[row_idx][col_idx])
            except ValueError:
                with contextlib.suppress(ValueError):
                    data[row_idx][col_idx] = float(data[row_idx][col_idx])

    if fmt is not None:
        fmt_grid = _normalize_table_fmt(fmt, n_rows, n_cols, trans=False, default_fmt=None)
        if fmt_grid is None:
            return False

        for row_idx in range(n_rows):
            for col_idx in range(min(len(data[row_idx]), n_cols)):
                try:
                    data[row_idx][col_idx] = ('%' + fmt_grid[row_idx][col_idx]) % data[row_idx][
                        col_idx
                    ]
                except TypeError:
                    msg = f'format {fmt_grid[row_idx][col_idx]} is not suitable for data {data[row_idx][col_idx]}'
                    warnings.warn(msg, UserWarning, stacklevel=2)
    if trans:
        data = transpose_2d_matrix(data)

    return data
