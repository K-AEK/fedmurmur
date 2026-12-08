"""Who an agent is: long-term keys, sealed messages and signatures."""

from __future__ import annotations

import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .errors import SecurityError

_NONCE_SIZE = 12


def derive_key(secret: bytes, purpose: bytes) -> bytes:
    """HKDF-SHA256, with the purpose baked in so keys are never shared between uses."""
    return HKDF(hashes.SHA256(), 32, salt=None, info=b"fedmurmur/v1/" + purpose).derive(secret)


@dataclass(frozen=True)
class Card:
    """The public half of an identity. Safe to hand to anyone."""

    name: str
    exchange_key: bytes
    signing_key: bytes

    def verify(self, signature: bytes, message: bytes) -> None:
        try:
            Ed25519PublicKey.from_public_bytes(self.signing_key).verify(signature, message)
        except InvalidSignature:
            raise SecurityError(f"Bad signature from {self.name}") from None


class Identity:
    """The private half. Never leaves the agent."""

    def __init__(self, name: str) -> None:
        self._exchange = X25519PrivateKey.generate()
        self._signing = Ed25519PrivateKey.generate()
        self._keys: dict[tuple[bytes, bool], bytes] = {}
        self.card = Card(
            name,
            self._exchange.public_key().public_bytes_raw(),
            self._signing.public_key().public_bytes_raw(),
        )

    def sign(self, message: bytes) -> bytes:
        return self._signing.sign(message)

    def seal(self, recipient: Card, plaintext: bytes, context: bytes) -> bytes:
        """Encrypt so that only `recipient` can read it, and only in this `context`."""
        nonce = os.urandom(_NONCE_SIZE)
        cipher = ChaCha20Poly1305(self._key(recipient, sending=True))
        return nonce + cipher.encrypt(nonce, plaintext, context)

    def open(self, sender: Card, sealed: bytes, context: bytes) -> bytes:
        """Decrypt, and prove that `sender` wrote it for this `context`."""
        cipher = ChaCha20Poly1305(self._key(sender, sending=False))
        try:
            return cipher.decrypt(sealed[:_NONCE_SIZE], sealed[_NONCE_SIZE:], context)
        except (InvalidTag, ValueError):
            message = f"{self.card.name} rejected a message claiming to be from {sender.name}"
            raise SecurityError(message) from None

    def _key(self, peer: Card, *, sending: bool) -> bytes:
        """One key per pair and per direction, so a message cannot be reflected back."""
        cached = self._keys.get((peer.exchange_key, sending))
        if cached is None:
            secret = self._exchange.exchange(X25519PublicKey.from_public_bytes(peer.exchange_key))
            mine, theirs = self.card.exchange_key, peer.exchange_key
            direction = mine + theirs if sending else theirs + mine
            cached = derive_key(secret, b"seal/" + direction)
            self._keys[peer.exchange_key, sending] = cached
        return cached
