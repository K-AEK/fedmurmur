"""Secure aggregation: the coordinator learns a sum and nothing else.

This follows Bonawitz et al. (2017), in the variant that resists a coordinator
who lies about who dropped out:

1. advertise  Each agent signs a fresh masking key and a commitment to a seed.
2. share      Each agent secret-shares its key and seed among the group.
3. mask       Each agent uploads its vector plus masks that cancel in the sum.
4. consent    Survivors sign the list of survivors the coordinator announced.
5. unmask     Given enough matching signatures, agents hand over the shares
              that remove the leftover masks.

For any one agent, peers release either seed shares or key shares, never both.
Having both would expose that agent's vector.

`Party` runs inside an agent, `Coordinator` runs on the server. Both are plain
state machines with no knowledge of the network.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from numpy.typing import NDArray

from . import shamir
from .errors import ProtocolAborted, SecurityError
from .identity import Card, Identity, derive_key
from .tree import Vector, decode, encode

type Masked = NDArray[np.uint64]
type Advert = dict[str, bytes]

FRACTION_BITS = 24
RESOLUTION = 2.0**-FRACTION_BITS


def threshold_for(group_size: int) -> int:
    """More than two thirds, so two conflicting survivor lists cannot both be approved."""
    return 2 * group_size // 3 + 1


def to_fixed_point(vector: Vector, group_size: int) -> Masked:
    """Convert to integers, making sure that a sum over the group cannot overflow."""
    limit = 2.0 ** (62 - FRACTION_BITS) / group_size
    if not np.all(np.abs(vector) < limit):
        raise ValueError(f"Secure sums need finite values below {limit:.3g}")
    return np.rint(vector / RESOLUTION).astype(np.int64).astype(np.uint64)


def from_fixed_point(total: Masked) -> Vector:
    return total.astype(np.int64).astype(np.float64) * RESOLUTION


def expand(seed: bytes, size: int) -> Masked:
    """Stretch a one-time 32-byte seed into `size` random integers with ChaCha20."""
    stream = Cipher(algorithms.ChaCha20(seed, bytes(16)), mode=None).encryptor()
    return np.frombuffer(stream.update(bytes(8 * size)), dtype="<u8").astype(np.uint64)


def _pair_mask(key: X25519PrivateKey, peer_key: bytes, session: bytes, size: int) -> Masked:
    secret = key.exchange(X25519PublicKey.from_public_bytes(peer_key))
    return expand(derive_key(secret, b"pair/" + session), size)


def _check_advert(card: Card, session: bytes, advert: Advert) -> None:
    card.verify(advert["signature"], _advert_message(session, advert["key"], advert["commitment"]))


def _advert_message(session: bytes, key: bytes, commitment: bytes) -> bytes:
    return encode(["advert", session, key, commitment])


def _consent_message(session: bytes, survivors: Sequence[str]) -> bytes:
    return encode(["consent", session, sorted(survivors)])


class Party:
    """One agent's side of one secure sum."""

    def __init__(
        self,
        identity: Identity,
        card_of: Callable[[str], Card],
        session: bytes,
        group: Sequence[str],
        min_group: int,
    ) -> None:
        self._me = identity.card.name
        if self._me not in group or len(set(group)) != len(group):
            raise SecurityError("Invalid group for a secure sum")
        self._identity = identity
        self._card_of = card_of
        self._session = session
        self._numbers = {name: number for number, name in enumerate(sorted(group), start=1)}
        self._threshold = threshold_for(len(group))
        self._min_survivors = max(self._threshold, min_group)
        self._key = X25519PrivateKey.generate()
        self._seed = os.urandom(32)
        self._adverts: dict[str, Advert] = {}
        self._own_shares: dict[str, bytes] = {}
        self._shares: dict[str, dict[str, bytes]] = {}
        self._survivors: list[str] | None = None
        self._unmasked = False

    def advertise(self) -> Advert:
        key = self._key.public_key().public_bytes_raw()
        commitment = hashlib.sha256(self._seed).digest()
        signature = self._identity.sign(_advert_message(self._session, key, commitment))
        return {"key": key, "commitment": commitment, "signature": signature}

    def share(self, adverts: Mapping[str, Advert]) -> dict[str, bytes]:
        """Check everyone's keys, then return one sealed pair of shares per peer."""
        if self._adverts:
            raise SecurityError("Shares were already sent in this session")
        self._require(adverts)
        for name, advert in adverts.items():
            _check_advert(self._card_of(name), self._session, advert)
        if len({advert["key"] for advert in adverts.values()}) != len(adverts):
            raise SecurityError("Two agents advertised the same key")
        self._adverts = dict(adverts)

        count = len(self._numbers)
        seeds = shamir.split(self._seed, count, self._threshold)
        keys = shamir.split(self._key.private_bytes_raw(), count, self._threshold)
        outbox = {}
        for name in adverts:
            number = self._numbers[name]
            pair = {"seed": seeds[number], "key": keys[number]}
            if name == self._me:
                self._own_shares = pair
            else:
                context = encode(["shares", self._session, self._me, name])
                outbox[name] = self._identity.seal(self._card_of(name), encode(pair), context)
        return outbox

    def mask(self, inbox: Mapping[str, bytes], vector: Vector) -> Masked:
        """Hide `vector` under masks shared with everyone who sent us their shares."""
        if not self._adverts or self._shares:
            raise SecurityError("Out-of-order request to mask a value")
        senders = {*inbox, self._me}
        self._require(senders)
        if not senders <= self._adverts.keys():
            raise SecurityError("Received shares from an agent that never advertised")
        shares = {self._me: self._own_shares}
        for name, sealed in inbox.items():
            context = encode(["shares", self._session, name, self._me])
            shares[name] = decode(self._identity.open(self._card_of(name), sealed, context))

        masked = to_fixed_point(vector, len(self._numbers)) + expand(self._seed, vector.size)
        for name in inbox:
            pair = _pair_mask(self._key, self._adverts[name]["key"], self._session, vector.size)
            masked = masked + pair if self._me < name else masked - pair
        self._shares = shares
        return masked

    def consent(self, survivors: Sequence[str]) -> bytes:
        """Sign the survivor list. An agent signs only one list per session."""
        if self._survivors is not None:
            raise SecurityError("Already agreed to a list of survivors")
        self._require(survivors)
        if self._me not in survivors or not set(survivors) <= self._shares.keys():
            raise SecurityError("Invalid list of survivors")
        self._survivors = sorted(survivors)
        return self._identity.sign(_consent_message(self._session, self._survivors))

    @property
    def survivors(self) -> frozenset[str]:
        if self._survivors is None:
            raise SecurityError("Out-of-order request to unmask")
        return frozenset(self._survivors)

    def unmask(self, consents: Mapping[str, bytes]) -> dict[str, dict[str, bytes]]:
        """Hand over seed shares for survivors and key shares for agents that dropped out."""
        survivors = self.survivors
        if self._unmasked:
            raise SecurityError("Shares were already revealed in this session")
        if len(consents) < self._threshold or not consents.keys() <= survivors:
            raise ProtocolAborted("Too few agents agreed on who survived")
        message = _consent_message(self._session, sorted(survivors))
        for name, signature in consents.items():
            self._card_of(name).verify(signature, message)
        self._unmasked = True
        return {
            "seeds": {name: self._shares[name]["seed"] for name in survivors},
            "keys": {n: pair["key"] for n, pair in self._shares.items() if n not in survivors},
        }

    def _require(self, names: Mapping[str, Any] | Sequence[str] | set[str]) -> None:
        if not set(names) <= self._numbers.keys():
            raise SecurityError("A stranger is taking part in the secure sum")
        if len(set(names)) < self._min_survivors:
            raise ProtocolAborted(
                f"Only {len(set(names))} of {len(self._numbers)} agents are left, "
                f"and {self._min_survivors} are required"
            )


class Coordinator:
    """The server's side of one secure sum. It only ever handles masked vectors."""

    def __init__(self, card_of: Callable[[str], Card], group: Sequence[str]) -> None:
        self.session = os.urandom(16)
        self._card_of = card_of
        self._numbers = {name: number for number, name in enumerate(sorted(group), start=1)}
        self._threshold = threshold_for(len(group))

    def total(
        self,
        adverts: Mapping[str, Advert],
        sharers: Sequence[str],
        masked: Mapping[str, Masked],
        answers: Mapping[str, Mapping[str, Mapping[str, bytes]]],
    ) -> Vector:
        """Add up the masked vectors and remove what is left of the masks."""
        if len(answers) < self._threshold:
            raise ProtocolAborted("Too few agents stayed to unmask the sum")
        size = next(iter(masked.values())).size
        if any(vector.size != size for vector in masked.values()):
            raise ValueError("Agents sent vectors of different sizes")
        result = np.zeros(size, dtype=np.uint64)
        for vector in masked.values():
            result += vector

        for name in masked:
            seed = self._rebuild(name, "seeds", answers)
            if hashlib.sha256(seed).digest() != adverts[name]["commitment"]:
                raise SecurityError(f"Agents returned wrong shares for {name}")
            result -= expand(seed, size)

        for dropped in set(sharers) - masked.keys():
            key = X25519PrivateKey.from_private_bytes(self._rebuild(dropped, "keys", answers))
            if key.public_key().public_bytes_raw() != adverts[dropped]["key"]:
                raise SecurityError(f"Agents returned wrong shares for {dropped}")
            for name in masked:
                pair = _pair_mask(key, adverts[name]["key"], self.session, size)
                result = result - pair if name < dropped else result + pair
        return from_fixed_point(result)

    def _rebuild(
        self, owner: str, kind: str, answers: Mapping[str, Mapping[str, Mapping[str, bytes]]]
    ) -> bytes:
        shares = {self._numbers[name]: answer[kind][owner] for name, answer in answers.items()}
        return shamir.combine(dict(list(shares.items())[: self._threshold]))


def rounding_error(size: int) -> float:
    """Largest L2 distance between a vector and its fixed-point version."""
    return 0.5 * RESOLUTION * math.sqrt(size)
