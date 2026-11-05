"""One key, two identities.

A twin signs two different kinds of thing and they are usually treated as two systems:

    nostr   the sealed guesses and their settlements — a record anyone can verify without
            trusting us, which is the only reason the seal is worth anything
    chain   whatever the twin is later owed or holds

Both run on secp256k1, so both come off one private key. Keeping it as one key is not a
convenience: two keys would mean a twin's published record and a twin's address are separate
claims that someone has to be asked to connect, and "trust us, the same twin owns both" is
exactly the sentence the nostr record exists to avoid.

Implemented here rather than taken from a library because the whole of it is a scalar multiply
and a hash, both with published test vectors (see tests/test_identity.py), and because a key
routine is easier to audit at thirty lines than to audit through a dependency tree.

Private keys never belong in this process in production. :func:`derive` is for the managed
custody mode of v1 and for tests; `twins.key_custody` records which mode a twin is under, so
moving to MPC later is a column value and not a migration.
"""

from __future__ import annotations

import hashlib
import hmac
import os

# ─────────────────────────────────────── secp256k1 ───────────────────────────────────────

P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

Point = tuple[int, int] | None


def _add(a: Point, b: Point) -> Point:
    """Affine point addition on secp256k1. ``None`` is the point at infinity."""
    if a is None:
        return b
    if b is None:
        return a
    ax, ay = a
    bx, by = b
    if ax == bx:
        if (ay + by) % P == 0:
            return None
        lam = (3 * ax * ax) * pow(2 * ay, P - 2, P) % P
    else:
        lam = (by - ay) * pow(bx - ax, P - 2, P) % P
    cx = (lam * lam - ax - bx) % P
    return (cx, (lam * (ax - cx) - ay) % P)


def _mul(k: int, point: Point) -> Point:
    """Double-and-add. Not constant time — key generation only, never a per-request path."""
    result: Point = None
    addend = point
    while k:
        if k & 1:
            result = _add(result, addend)
        addend = _add(addend, addend)
        k >>= 1
    return result


def public_point(privkey: int) -> tuple[int, int]:
    """The public key for a private key, as an affine (x, y)."""
    if not 1 <= privkey < N:
        raise ValueError("private key out of range for secp256k1")
    point = _mul(privkey, (GX, GY))
    assert point is not None  # k in [1, N) never lands on infinity
    return point


# ──────────────────────────────────────── keccak-256 ─────────────────────────────────────

_RC = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
_ROT = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)
_MASK = (1 << 64) - 1


def _rol(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (64 - shift))) & _MASK if shift else value


def _keccak_f(lanes: list[list[int]]) -> None:
    for rnd in range(24):
        c = [lanes[x][0] ^ lanes[x][1] ^ lanes[x][2] ^ lanes[x][3] ^ lanes[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ _rol(c[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            for y in range(5):
                lanes[x][y] ^= d[x]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = _rol(lanes[x][y], _ROT[x][y])
        for x in range(5):
            for y in range(5):
                lanes[x][y] = b[x][y] ^ ((~b[(x + 1) % 5][y] & _MASK) & b[(x + 2) % 5][y])
        lanes[0][0] ^= _RC[rnd]


def keccak256(data: bytes) -> bytes:
    """Keccak-256 as Ethereum uses it — original padding (0x01), not SHA3's 0x06."""
    rate = 136
    lanes = [[0] * 5 for _ in range(5)]
    padded = bytearray(data)
    padded.append(0x01)
    while len(padded) % rate != 0:
        padded.append(0x00)
    padded[-1] |= 0x80

    for offset in range(0, len(padded), rate):
        block = padded[offset : offset + rate]
        for i in range(rate // 8):
            lane = int.from_bytes(block[i * 8 : i * 8 + 8], "little")
            lanes[i % 5][i // 5] ^= lane
        _keccak_f(lanes)

    out = bytearray()
    for i in range(4):  # 32 bytes of squeeze fits inside one rate block
        out += lanes[i % 5][i // 5].to_bytes(8, "little")
    return bytes(out)


# ───────────────────────────────────────── bech32 ────────────────────────────────────────

_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _polymod(values: list[int]) -> int:
    generator = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    chk = 1
    for value in values:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ value
        for i in range(5):
            chk ^= generator[i] if (top >> i) & 1 else 0
    return chk


def _convertbits(data: bytes, frombits: int, tobits: int) -> list[int]:
    acc, bits, out = 0, 0, []
    maxv = (1 << tobits) - 1
    for value in data:
        acc = (acc << frombits) | value
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            out.append((acc >> bits) & maxv)
    if bits:
        out.append((acc << (tobits - bits)) & maxv)
    return out


def bech32_encode(hrp: str, data: bytes) -> str:
    """NIP-19 encoding: bech32 (not bech32m) over the 32-byte key."""
    values = _convertbits(data, 8, 5)
    expanded = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp] + values
    polymod = _polymod(expanded + [0, 0, 0, 0, 0, 0]) ^ 1
    checksum = [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    return hrp + "1" + "".join(_CHARSET[d] for d in values + checksum)


# ───────────────────────────────────────── identity ──────────────────────────────────────


def eip55(address_bytes: bytes) -> str:
    """An Ethereum address with EIP-55 checksum casing.

    Returned mixed-case rather than lowercase because a lowercase address loses the one cheap
    check a wallet can do on a pasted string.
    """
    lowered = address_bytes.hex()
    digest = keccak256(lowered.encode()).hex()
    out = "".join(c.upper() if int(digest[i], 16) >= 8 else c for i, c in enumerate(lowered))
    return "0x" + out


class Identity:
    """A twin's public identity: what it signs with, and what it is paid to."""

    __slots__ = ("nostr_pubkey", "npub", "eth_address")

    def __init__(self, nostr_pubkey: str, npub: str, eth_address: str) -> None:
        self.nostr_pubkey = nostr_pubkey
        self.npub = npub
        self.eth_address = eth_address

    def as_dict(self) -> dict[str, str]:
        return {
            "nostr_pubkey": self.nostr_pubkey,
            "npub": self.npub,
            "eth_address": self.eth_address,
        }


def derive(privkey: int) -> Identity:
    """Both identities from one private key.

    nostr takes the x coordinate alone (BIP-340 x-only); Ethereum takes the last twenty bytes
    of keccak over both coordinates. Nothing else is shared between them, which is why the same
    key can serve both without one leaking the other.
    """
    x, y = public_point(privkey)
    xb = x.to_bytes(32, "big")
    nostr_pubkey = xb.hex()
    npub = bech32_encode("npub", xb)
    eth = eip55(keccak256(xb + y.to_bytes(32, "big"))[-20:])
    return Identity(nostr_pubkey, npub, eth)


def new_private_key(seed: bytes | None = None) -> int:
    """A fresh private key, or a deterministic one from a seed (tests, fixtures, demos)."""
    while True:
        raw = (
            os.urandom(32)
            if seed is None
            else hmac.new(b"loka-twin-identity", seed, hashlib.sha256).digest()
        )
        candidate = int.from_bytes(raw, "big")
        if 1 <= candidate < N:
            return candidate
        if seed is not None:  # a seed must not loop forever on the same input
            seed = raw
