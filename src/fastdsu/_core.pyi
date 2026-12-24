from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Protocol, TypeAlias

if sys.version_info >= (3, 13):
    from types import CapsuleType as PyCapsule
elif TYPE_CHECKING:
    class PyCapsule: ...

else:
    class PyCapSule: ...

class SupportsArrowArray(Protocol):
    def __arrow_c_array__(
        self, requested_schema: object | None = None
    ) -> tuple[PyCapsule, PyCapsule]: ...

class SupportsArrowStream(Protocol):
    # Return typed loosely because producers such as Polars annotate it as `object`.
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...

Edgelist: TypeAlias = SupportsArrowArray | SupportsArrowStream
Components: TypeAlias = SupportsArrowArray

class DSU:
    def __init__(self) -> None: ...
    def union(self, src: Edgelist, dst: Edgelist) -> None: ...
    def preview_union(self, src: Edgelist, dst: Edgelist) -> Components: ...
    def components(self) -> Components: ...

def connected_components(src: Edgelist, dst: Edgelist) -> Components: ...
