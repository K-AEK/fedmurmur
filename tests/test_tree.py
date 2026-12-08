import contextlib

import numpy as np
import pytest

from fedmurmur import SecurityError
from fedmurmur.tree import at, decode, encode, ravel, shape_of, unravel


def test_ravel_round_trip():
    tree = {"b": [np.arange(6.0).reshape(2, 3), 4.0], "a": (np.zeros(0), np.ones(2))}
    back = unravel(ravel(tree), shape_of(tree))
    assert shape_of(back) == shape_of(tree)
    assert isinstance(back["a"], tuple)
    np.testing.assert_array_equal(back["b"][0], tree["b"][0])


def test_encode_round_trip():
    tree = {"x": np.arange(4, dtype=np.int32), "y": [b"\x00\xff", None, "é", True, (1, 2.5)]}
    back = decode(encode(tree))
    np.testing.assert_array_equal(back.pop("x"), tree.pop("x"))
    assert back == tree


def test_objects_are_never_serialized():
    with pytest.raises(TypeError):
        encode(np.array([object()]))
    with pytest.raises(TypeError):
        encode(lambda: None)


def test_malformed_bytes_are_rejected():
    good = encode({"x": np.arange(10.0), "y": [b"abc", 1]})
    rng = np.random.default_rng(0)
    for bad in (b"", good[:-1], good + b"!", b"\xff" * 40):
        with pytest.raises(SecurityError):
            decode(bad)
    for _ in range(20_000):
        damaged = bytearray(good)
        damaged[rng.integers(len(good))] = rng.integers(256)
        with contextlib.suppress(SecurityError):  # Any other exception fails the test.
            decode(bytes(damaged))


def test_a_part_of_a_tree_has_only_one_path():
    tree = {"a": [np.arange(3.0), 1.0]}
    assert at(tree, ("a", 1)) == 1.0
    for alias in (("a", -1), ("a", True), ("a", 0, 1)):
        with pytest.raises(KeyError):
            at(tree, alias)
