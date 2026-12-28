"""Small utilities shared across the package.

Hosts scalar parameter validation (``validate_scalar``), the numpy-aware
JSON encoder, the index-plus-key dictionary, and the dependency-aware
memoization decorators (``memoized``, ``memoized_property``) with
content-hashed numpy fingerprinting.
"""

from collections import OrderedDict
from datetime import date, datetime
import functools
import hashlib
import inspect
from io import BytesIO
from itertools import islice
import json
import operator
import os

import matplotlib.pyplot as plt
import numpy as np

_MEMOIZED_PREFIX = '_memoized_'
_MEMOIZED_CACHE_SIZE = 10
_MEMOIZED_PROPERTY_PREFIX = '_cached_'
_MISSING = object()
_PLAIN_SCALAR_TYPES = frozenset({int, float, str, np.int64, np.float64})


def plt_rc_context():
    """Return the project's standard PDF-friendly matplotlib rc context.

    Bundles serif body text (STIX Two Text), STIX math, and TrueType
    (type-42) embedding for the ``pdf`` and ``ps`` backends so saved
    figures stay typographically consistent regardless of the global
    rcParams at call time. Use in a ``with`` block around any figure
    rendering that produces a saved artifact.

    Returns:
        A :class:`matplotlib.RcParams` context manager applying the
        preset overrides.
    """

    plt_rc = {
        'font.family': 'serif',
        'font.serif': ['STIX Two Text'],
        'mathtext.fontset': 'stix',
        'font.size': 12,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    }

    return plt.rc_context(plt_rc)


def format_message(msg, min_width=30):
    """Format a message as a bordered box string.

    Every input is reduced to a flat list of independent lines: a
    ``str`` is split on newlines; a list or tuple has each element
    coerced to ``str`` and then split on newlines as well.  Each
    resulting line is rendered as its own row, with a horizontal border
    separating consecutive rows in addition to the top and bottom.

    Args:
        msg: The message to format.  A ``str`` is split on newlines; a
            list or tuple has each element converted to a string and
            also split on newlines.  Any other type is converted with
            ``str()`` and split on newlines.
        min_width: Minimum total width of the box interior.  Default is
            ``30``.

    Returns:
        A multi-line string with ``+---+`` borders on top, bottom, and
        between each line, and ``| ... |`` side borders around the
        message content.  Returns an empty string if no non-empty lines
        are found.
    """

    items = [str(item) for item in msg] if isinstance(msg, (list, tuple)) else [str(msg)]

    lines = [line.strip() for item in items for line in item.split('\n') if line.strip()]

    if not lines:
        return ''

    content_width = max(max(len(line) for line in lines) + 2, min_width)

    horizontal_border = f'+{"-" * content_width}+'

    separator = f'\n{horizontal_border}\n'
    formatted_lines = separator.join(f'| {line.ljust(content_width - 2)} |' for line in lines)

    formatted_msg = '\n'.join(['', horizontal_border, formatted_lines, horizontal_border])

    return formatted_msg


def _is_real_scalar(value):
    """Return ``True`` for finite real numeric scalars (excluding booleans)."""

    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and bool(np.isfinite(value))
    )


def validate_scalar(
    name,
    value,
    dtype=float,
    *,
    allow_none=False,
    gt=None,
    ge=None,
    lt=None,
    le=None,
):
    """Validate a scalar parameter or config value against type and bounds.

    Args:
        name: Parameter or config key name used in error messages.
        value: Candidate value to validate.
        dtype: Expected scalar type (``bool``, ``int``, or ``float``).
        allow_none: Whether ``None`` is accepted and returned as-is.
        gt: Optional strict lower bound (``value > gt``).
        ge: Optional inclusive lower bound (``value >= ge``).
        lt: Optional strict upper bound (``value < lt``).
        le: Optional inclusive upper bound (``value <= le``).

    Returns:
        Normalized Python ``bool``, ``int``, ``float``, or ``None``.

    Raises:
        ValueError: If ``dtype`` or a bound is invalid, or ``value`` fails
            type, finiteness, or bound checks.
    """

    if dtype not in (bool, int, float):
        raise ValueError(f'unsupported scalar dtype {dtype!r}; expected bool, int, or float')
    if not isinstance(allow_none, (bool, np.bool_)):
        raise ValueError(f"flag 'allow_none' must be bool, got {allow_none!r}")

    bounds = (
        ('gt', gt, operator.gt, '>'),
        ('ge', ge, operator.ge, '>='),
        ('lt', lt, operator.lt, '<'),
        ('le', le, operator.le, '<='),
    )
    if dtype is bool and any(bound is not None for _, bound, _, _ in bounds):
        raise ValueError('numeric bounds are not supported when dtype is bool')

    if allow_none and value is None:
        return None

    if dtype is bool:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"'{name}' must be bool, got {value!r}")

        return bool(value)

    if dtype is int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"'{name}' must be an integer, got {value!r}")
        out = int(value)
    else:
        if not _is_real_scalar(value):
            raise ValueError(f"'{name}' must be a finite real number, got {value!r}")
        out = float(value)

    for bound_name, bound, holds, symbol in bounds:
        if bound is None:
            continue
        if not _is_real_scalar(bound):
            raise ValueError(f"bound '{bound_name}' must be a finite real number, got {bound!r}")
        if not holds(out, bound):
            raise ValueError(f"'{name}' must be {symbol} {bound}, got {value!r}")

    return out


class JsonEncoder(json.JSONEncoder):
    """JSON encoder that understands numpy, set, datetime, and ``todict``-ables.

    Falls back to the default encoder for anything else, so ``TypeError``
    is still raised on unsupported objects.
    """

    def default(self, obj):
        """Serialize numpy scalars/arrays, sets, dates, ``todict``-ables, and ``BytesIO``."""

        if isinstance(obj, np.generic):
            return obj.item()

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, set):
            return list(obj)

        if isinstance(obj, (datetime, date)):
            return obj.isoformat()

        if hasattr(obj, 'todict') and callable(obj.todict):
            return obj.todict()

        if isinstance(obj, BytesIO):
            return getattr(obj, 'name', None)

        return super().default(obj)


def json_dump(data, filepath, indent=4, ensure_ascii=False):
    """Write ``data`` to ``filepath`` as JSON using :class:`JsonEncoder`.

    Creates missing parent directories. Uses UTF-8 and leaves non-ASCII
    characters intact by default.

    Args:
        data: Serializable payload; may contain numpy and datetime values.
        filepath: Target path; parents are created if absent.
        indent: Indentation width for pretty-printing.
        ensure_ascii: When ``True``, escape non-ASCII characters.
    """

    dirpath = os.path.dirname(os.fspath(filepath))
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii, cls=JsonEncoder)


class SuperDict(OrderedDict):
    """``OrderedDict`` that also supports 1-based positional indexing.

    Integer keys are interpreted as ordinal positions; every other key
    type falls through to the underlying dictionary.
    """

    def __getitem__(self, key):
        """Look up by ordinal position when ``key`` is an integer, else by key.

        Booleans are not positions, so ``True`` is looked up as a key.

        Raises:
            IndexError: If an integer ``key`` is outside ``[1, len(self)]``.
        """

        if isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            real_index = int(key) - 1

            if real_index < 0 or real_index >= len(self):
                raise IndexError('index out of range')

            actual_key = next(islice(self.keys(), real_index, None))

            return super().__getitem__(actual_key)

        return super().__getitem__(key)


def get_fingerprint(x):
    """Recursively build a hashable fingerprint of ``x``.

    Used as cache-key material for :func:`memoized` and
    :func:`memoized_property`. The output is a nested tuple containing
    only hashable leaves, so it can be used directly as a ``dict`` key.

    Handling by type:
        - ``np.ndarray``: ``(tag, shape, dtype, blake2b(content))`` for
          numeric/fixed-width buffers (zero-copy when C-contiguous), or
          element-wise recursion when ``dtype.hasobject`` is true.
          Content hashing means identical buffers hit the cache and
          in-place modifications correctly invalidate it.
        - ``np.void``: recursed field-wise for structured scalars, else
          tagged raw bytes.
        - ``bool`` / ``np.bool_``: tagged, so ``True`` and ``1`` (equal
          and equally hashed) give different fingerprints.
        - Scalar ``NaN`` (``float`` / ``np.floating``): tagged as
          ``('float_nan',)`` so identical ``NaN`` keys match.
        - ``list`` / ``tuple``: recursed element-wise; the container
          type is preserved in the tag so a list and a tuple with the
          same items produce different fingerprints. A flat sequence of
          non-``NaN`` plain scalars skips recursion and gives the same
          result.
        - ``set`` / ``frozenset``: recursed element-wise into a
          ``frozenset``, so element order does not matter.
        - ``dict``: recursed key- and value-wise into a ``frozenset`` of
          pairs, so insertion order and mixed key types do not matter.
        - Anything else: returned as-is. The caller is responsible for
          ensuring it is hashable; unhashable values will raise when
          the fingerprint is used as a key.

    Args:
        x: Any object to fingerprint.

    Returns:
        A hashable (possibly nested) structure uniquely identifying
        ``x`` for caching purposes.
    """

    if isinstance(x, np.ndarray):
        if x.dtype.hasobject:
            return (
                'ndarray_obj',
                x.shape,
                x.dtype,
                tuple(get_fingerprint(elem) for elem in x.flat),
            )

        buf = x if x.flags.c_contiguous else np.ascontiguousarray(x)

        return (
            'ndarray',
            x.shape,
            x.dtype,
            hashlib.blake2b(buf, digest_size=16).digest(),
        )

    if isinstance(x, np.void):
        if x.dtype.names:
            return (
                'np_void',
                x.dtype,
                tuple(get_fingerprint(x[name]) for name in x.dtype.names),
            )
        return ('np_void', x.dtype, bytes(x))

    if isinstance(x, (bool, np.bool_)):
        return ('bool', bool(x))

    if isinstance(x, (float, np.floating)) and np.isnan(x):
        return ('float_nan',)

    if isinstance(x, (list, tuple)):
        if all(type(elem) in _PLAIN_SCALAR_TYPES and (elem == elem) for elem in x):
            return (type(x).__name__, tuple(x))
        return (type(x).__name__, tuple(get_fingerprint(elem) for elem in x))

    if isinstance(x, (set, frozenset)):
        return (type(x).__name__, frozenset(get_fingerprint(elem) for elem in x))

    if isinstance(x, dict):
        return (
            'dict',
            frozenset((get_fingerprint(k), get_fingerprint(v)) for k, v in x.items()),
        )

    return x


def memoized(func):
    """Memoize a method per instance, keyed on its call arguments.

    Each decorated method gets a per-instance LRU cache of at most
    ``_MEMOIZED_CACHE_SIZE`` entries, keyed on a fingerprint of the arguments
    normalized by the method signature. Equivalent positional, keyword, and
    omitted-default calls therefore share one entry. Numpy arrays are
    fingerprinted by content hash (BLAKE2b) along with shape and dtype, so
    identical contents hit the cache and in-place modifications correctly
    invalidate it. Apply it as ``@memoized``.

    Args:
        func: Method to memoize.

    Returns:
        The memoized method.
    """

    cache_attr = f'{_MEMOIZED_PREFIX}{func.__name__}'
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):

        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        fingerprint = tuple(
            (name, get_fingerprint(value)) for name, value in tuple(bound.arguments.items())[1:]
        )

        cache = getattr(self, cache_attr, None)
        if cache is None:
            cache = OrderedDict()
            setattr(self, cache_attr, cache)

        if fingerprint in cache:
            cache.move_to_end(fingerprint)

            return cache[fingerprint]

        result = func(self, *args, **kwargs)

        cache[fingerprint] = result
        if len(cache) > _MEMOIZED_CACHE_SIZE:
            cache.popitem(last=False)

        return result

    return wrapper


def clear_memoized(obj, *names):
    """Drop :func:`memoized` caches from ``obj``.

    Args:
        obj: Instance whose caches should be cleared.
        *names: Method names to clear; clears every memoized method when
            empty.
    """

    if names:
        for name in names:
            attr = f'{_MEMOIZED_PREFIX}{name}'
            if hasattr(obj, attr):
                delattr(obj, attr)
    else:
        for attr in list(vars(obj).keys()):
            if attr.startswith(_MEMOIZED_PREFIX):
                delattr(obj, attr)


def memoized_property(dep_getter=None):
    """Per-instance memoized-property decorator with optional dependency tracking.

    The property counterpart of :func:`memoized`. Apply it with parentheses,
    ``@memoized_property()`` or ``@memoized_property(dep_getter)``, since a
    ``dep_getter`` is itself a one-argument callable.

    On each access, ``dep_getter(self)`` is reduced to a fingerprint via
    :func:`get_fingerprint` (numpy arrays are content-hashed by BLAKE2b
    along with shape and dtype). When the fingerprint differs from the
    last observed one, the cache is invalidated and the method is re-run.

    Cache state lives on the instance as ``_cached_<name>`` and
    ``_cached_dep_<name>``; drop it with :func:`clear_memoized_property`.
    The ``_cached_`` prefix predates the rename from ``cached_property`` and
    is kept so that older pickles still restore.

    Args:
        dep_getter: Callable mapping ``self`` to the dependency value.
            When ``None``, the property caches forever after the first
            access.

    Returns:
        A ``property`` whose getter memoizes the underlying method.
    """

    if dep_getter is None:

        def dep_getter(self):
            return None

    def decorator(func):

        cache_attr = f'{_MEMOIZED_PROPERTY_PREFIX}{func.__name__}'
        dep_attr = f'{_MEMOIZED_PROPERTY_PREFIX}dep_{func.__name__}'

        @property
        @functools.wraps(func)
        def wrapper(self):
            current_dep = get_fingerprint(dep_getter(self))
            last_dep = getattr(self, dep_attr, _MISSING)

            if last_dep is _MISSING or last_dep != current_dep:
                value = func(self)
                setattr(self, cache_attr, value)
                setattr(self, dep_attr, current_dep)

            return getattr(self, cache_attr)

        return wrapper

    return decorator


def clear_memoized_property(obj, *names):
    """Drop :func:`memoized_property` caches from ``obj``.

    Args:
        obj: Instance whose caches should be cleared.
        *names: Property names to clear; clears every cached property
            when empty.
    """

    if names:
        for name in names:
            for attr in (
                f'{_MEMOIZED_PROPERTY_PREFIX}{name}',
                f'{_MEMOIZED_PROPERTY_PREFIX}dep_{name}',
            ):
                if hasattr(obj, attr):
                    delattr(obj, attr)
    else:
        for attr in list(vars(obj).keys()):
            if attr.startswith(_MEMOIZED_PROPERTY_PREFIX):
                delattr(obj, attr)
