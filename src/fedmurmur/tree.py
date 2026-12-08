"""Trees: nested dicts, lists and tuples whose leaves are numbers or arrays.

Model weights, updates and metrics are all trees. This module turns them into
flat vectors for the maths, and into bytes for the network. Decoding never runs
code, unlike pickle, so a hostile message can at worst be rejected.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .errors import SecurityError

type Tree = Any
type Path = tuple[str | int, ...]
type Vector = NDArray[np.float64]


def leaves(tree: Tree, path: Path = ()) -> Iterator[tuple[Path, Any]]:
    """Yield every leaf with its path. Dict keys are visited in sorted order."""
    if isinstance(tree, dict):
        for key in sorted(tree):
            yield from leaves(tree[key], (*path, key))
    elif isinstance(tree, list | tuple):
        for index, item in enumerate(tree):
            yield from leaves(item, (*path, index))
    else:
        yield path, tree


def at(tree: Tree, path: Path) -> Tree:
    """Follow a path. Each part of a tree has one valid path, so agents can track its use."""
    for key in path:
        by_name = isinstance(tree, dict) and isinstance(key, str)
        by_index = isinstance(tree, list | tuple) and type(key) is int and key >= 0
        if not (by_name or by_index):
            raise KeyError(f"Invalid path {path}")
        tree = tree[key]
    return tree


def tree_map(function: Callable[..., Any], first: Tree, *rest: Tree) -> Tree:
    """Apply `function` to matching leaves of one or more trees."""
    if isinstance(first, dict):
        return {k: tree_map(function, first[k], *(t[k] for t in rest)) for k in first}
    if isinstance(first, list | tuple):
        return type(first)(tree_map(function, *items) for items in zip(first, *rest, strict=True))
    return function(first, *rest)


def add(a: Tree, b: Tree, scale: float = 1.0) -> Tree:
    """Return `a + scale * b`."""
    return tree_map(lambda x, y: x + scale * y, a, b)


def subtract(a: Tree, b: Tree) -> Tree:
    return add(a, b, -1.0)


def shape_of(tree: Tree) -> Any:
    """The structure of a tree without its values, as plain JSON data."""
    if isinstance(tree, dict):
        return {"dict": {key: shape_of(tree[key]) for key in sorted(tree)}}
    if isinstance(tree, list | tuple):
        kind = "list" if isinstance(tree, list) else "tuple"
        return {kind: [shape_of(item) for item in tree]}
    return {"array": list(np.shape(tree))}


def ravel(tree: Tree) -> Vector:
    """Concatenate all leaves into one vector."""
    parts = [np.asarray(leaf, dtype=np.float64).ravel() for _, leaf in leaves(tree)]
    return np.concatenate(parts) if parts else np.zeros(0)


def unravel(vector: Vector, shape: Any) -> Tree:
    """Rebuild a tree from `ravel(tree)` and `shape_of(tree)`."""
    position = 0

    def build(node: Any) -> Tree:
        nonlocal position
        if "dict" in node:
            return {key: build(child) for key, child in node["dict"].items()}
        if "list" in node:
            return [build(child) for child in node["list"]]
        if "tuple" in node:
            return tuple(build(child) for child in node["tuple"])
        size = int(np.prod(node["array"], dtype=np.int64))
        chunk = vector[position : position + size]
        position += size
        return chunk.reshape(node["array"]).copy() if node["array"] else float(chunk[0])

    return build(shape)


_HEADER = struct.Struct(">I")

# An exact list, because NumPy's own parser for type names accepts far more than that.
_ARRAY_TYPES = frozenset(
    ["|b1", "|i1", "|u1", *(f"<{kind}{size}" for kind in "iuf" for size in (2, 4, 8))]
)


def encode(tree: Tree) -> bytes:
    """Serialize a tree whose leaves are None, str, bytes, numbers or numeric arrays."""
    buffers: list[bytes] = []

    def pack(node: Tree) -> Any:
        if node is None or isinstance(node, str | bool | int | float):
            return node
        if isinstance(node, bytes):
            buffers.append(node)
            return {"b": len(node)}
        if isinstance(node, dict):
            if not all(isinstance(key, str) for key in node):
                raise TypeError("Dict keys must be strings")
            return {"d": {key: pack(value) for key, value in node.items()}}
        if isinstance(node, list):
            return {"l": [pack(item) for item in node]}
        if isinstance(node, tuple):
            return {"t": [pack(item) for item in node]}
        if isinstance(node, np.ndarray | np.generic):
            array = np.asarray(node)
            array = array.astype(array.dtype.newbyteorder("<"))
            if array.dtype.str not in _ARRAY_TYPES:
                raise TypeError(f"Cannot send an array of type {array.dtype}")
            buffers.append(array.tobytes())
            return {"a": [array.dtype.str, list(array.shape)]}
        raise TypeError(f"Cannot send a value of type {type(node).__name__}")

    header = json.dumps(pack(tree)).encode()
    return b"".join([_HEADER.pack(len(header)), header, *buffers])


def decode(data: bytes) -> Tree:
    """Inverse of `encode`. Raises `SecurityError` on malformed input."""
    position = 0

    def take(size: int) -> bytes:
        nonlocal position
        if size < 0 or position + size > len(data):
            raise ValueError("truncated")
        chunk = data[position : position + size]
        position += size
        return chunk

    def unpack(node: Any) -> Tree:
        if not isinstance(node, dict):
            return node
        ((kind, body),) = node.items()
        if kind == "b":
            return take(body)
        if kind == "d":
            return {key: unpack(value) for key, value in body.items()}
        if kind == "l":
            return [unpack(item) for item in body]
        if kind == "t":
            return tuple(unpack(item) for item in body)
        if kind == "a":
            if body[0] not in _ARRAY_TYPES or any(type(n) is not int or n < 0 for n in body[1]):
                raise ValueError("bad array")
            dtype = np.dtype(body[0])
            size = dtype.itemsize
            for n in body[1]:
                size *= n
            return np.frombuffer(take(size), dtype=dtype).reshape(body[1]).copy()
        raise ValueError("unknown node")

    try:
        header = take(*_HEADER.unpack(take(_HEADER.size)))
        tree = unpack(json.loads(header))
        if position != len(data):
            raise ValueError("trailing bytes")
        return tree
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as error:
        raise SecurityError(f"Malformed message: {error}") from error
