"""Public Python API for fastdsu."""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, TypeVar, overload

from fastdsu import _core
from fastdsu._core import DSU

if TYPE_CHECKING:
    import polars as pl

    from fastdsu._core import Components, Edgelist

__version__ = version("fastdsu")

__all__ = ["DSU", "connected_components"]

T = TypeVar("T")


# Default output constructor for each input type, so "X in, X out" holds without
# importing anything: (package, class name) -> (package, constructor name).
_OUTPUTS: dict[tuple[str, str], tuple[str, str]] = {
    ("polars", "Series"): ("polars", "DataFrame"),
    ("pyarrow", "Array"): ("pyarrow", "record_batch"),
    ("pyarrow", "ChunkedArray"): ("pyarrow", "table"),
}


def _default_into(obj: object) -> Callable[[Components], Any] | None:
    """Find the output constructor registered for `obj`'s type, if any."""
    for cls in type(obj).__mro__:
        key = (cls.__module__.partition(".")[0], cls.__qualname__)
        if key in _OUTPUTS:
            package, name = _OUTPUTS[key]
            return getattr(sys.modules[package], name)
    return None


@overload
def connected_components(
    src: Edgelist, dst: Edgelist, into: Callable[[Components], T]
) -> T: ...
@overload
def connected_components(
    src: pl.Series, dst: pl.Series, into: None = None
) -> pl.DataFrame: ...
@overload
def connected_components(
    src: Edgelist, dst: Edgelist, into: None = None
) -> Components: ...
def connected_components(
    src: Edgelist, dst: Edgelist, into: Callable[[Components], Any] | None = None
) -> Any:
    """Union all edges from `src` and `dst` and return their components.

    A one-shot convenience wrapper equivalent to constructing a `DSU`,
    calling `union(src, dst)` once, then `components()`. Both inputs must be
    non-nullable, of equal length, and the same data type (any fixed-width
    integer type, `Int8` through `UInt64`). Any object implementing the Arrow
    PyCapsule Interface is accepted, including Polars Series.

    Args:
        src: Source keys of each edge.
        dst: Destination keys of each edge.
        into: Optional callable to convert the result, e.g. `pl.DataFrame` or
            `pa.table`. If omitted, the output matches the input library:
            Polars Series give a `pl.DataFrame`, PyArrow Arrays a
            `pa.RecordBatch`, and PyArrow ChunkedArrays a `pa.Table`. Other
            inputs return an Arrow-compatible two-column table.

    Returns:
        A two-column (`key`, `label`) table of components.

    Raises:
        TypeError: If `into` is omitted and `src` and `dst` would infer
            different output types.
    """
    if into is None:
        into = _default_into(src)
        if into != _default_into(dst):
            raise TypeError(
                "src and dst must be the same kind of array to infer the output "
                "type; pass `into=` to choose it explicitly"
            )

    result = _core.connected_components(src, dst)
    return result if into is None else into(result)
