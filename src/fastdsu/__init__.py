"""Public Python API for fastdsu."""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, TypeVar, overload

from fastdsu import _core
from fastdsu._core import DSU

if TYPE_CHECKING:
    from fastdsu._core import Components, Edgelist

__version__ = version("fastdsu")

__all__ = ["DSU", "connected_components"]

T = TypeVar("T")


@overload
def connected_components(
    src: Edgelist, dst: Edgelist, into: Callable[[Components], T]
) -> T: ...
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
            `pa.table`. If omitted, return the Arrow-compatible result.

    Returns:
        A two-column (`key`, `label`) table of components.
    """
    result = _core.connected_components(src, dst)
    return result if into is None else into(result)
