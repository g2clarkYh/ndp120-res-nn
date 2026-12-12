"""High-density compressed shard codec (Byte-Shuffled Temporal-Delta + Zstandard / zlib fallback).

Binary container format (``.shd.zst``):
  - 8-byte magic: ``b"RSNNSHD1"``
  - 4-byte little-endian uint32 header length
  - UTF-8 JSON header (version, codec, shapes, byte offsets)
  - Single zstd (or zlib fallback) compressed payload containing:
      1. ``erb_q8``   : (N, T, 32, 4) int16  -> temporal delta + 16-bit byte-shuffle
      2. ``lf_q8``    : (N, T, 48, 3) int16  -> temporal delta + 16-bit byte-shuffle
      3. ``e_c_q13``  : (N, T, 254)   uint16 -> |E_sp[:, 2:256]|^0.3 in Q13 -> temporal delta + byte-shuffle
      4. ``s_c_q13``  : (N, T, 254)   uint16 -> |S_early[:, 2:256]|^0.3 in Q13 -> temporal delta + byte-shuffle
      5. ``vad_bits`` : (N, ceil(T/8)) uint8 -> np.packbits(vad, axis=-1)
      6. ``scenario`` : (N,)           uint8
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import struct
from typing import Dict, Tuple
import zlib

import numpy as np

try:
    import zstandard as _zstd
except Exception:
    _zstd = None

SHARD_MAGIC = b"RSNNSHD1"
SHARD_SUFFIX = ".shd.zst"
MAG_COMPRESS_EXP = 0.3
MAG_Q13_SCALE = 8192.0
MAG_Q13_MAX = 65535
ACTIVE_BIN_START = 2
ACTIVE_BIN_END = 256  # 254 active bins: 2..255
ACTIVE_BIN_COUNT = ACTIVE_BIN_END - ACTIVE_BIN_START


def encode_mag_q13(mag: np.ndarray, compress_exp: float = MAG_COMPRESS_EXP) -> np.ndarray:
    """Convert raw magnitude ``(..., 257)`` -> active bins ``2..255`` compressed ``|X|^0.3`` in uint16 Q13."""
    arr = np.asarray(mag, dtype=np.float32)
    if arr.shape[-1] == 257:
        arr = arr[..., ACTIVE_BIN_START:ACTIVE_BIN_END]
    elif arr.shape[-1] != ACTIVE_BIN_COUNT:
        raise ValueError(f"Expected last dim 257 or {ACTIVE_BIN_COUNT}, got {arr.shape[-1]}")
    comp = np.power(np.maximum(arr, 0.0), float(compress_exp))
    return np.clip(np.round(comp * MAG_Q13_SCALE), 0.0, float(MAG_Q13_MAX)).astype(np.uint16)


def decode_mag_c_q13(q13: np.ndarray) -> np.ndarray:
    """Decode uint16 Q13 compressed magnitude ``(..., 254)`` -> float32 ``|X|^0.3``."""
    return (np.asarray(q13, dtype=np.float32) / float(MAG_Q13_SCALE)).astype(np.float32)


def _delta_byteshuffle_enc_16(arr: np.ndarray) -> bytes:
    """Lossless temporal delta along axis=1 + 16-bit byte-shuffle (separates high/low bytes)."""
    a = np.ascontiguousarray(arr)
    u = a.view(np.uint16)
    delta = np.empty_like(u)
    delta[:, 0] = u[:, 0]
    if u.shape[1] > 1:
        delta[:, 1:] = u[:, 1:] - u[:, :-1]  # exact mod-2^16 arithmetic
    b = delta.view(np.uint8).reshape(-1, 2)
    # Concatenate all high bytes then all low bytes (high bytes are mostly 0x00/0xFF after delta)
    return b[:, 1].tobytes() + b[:, 0].tobytes()


def _delta_byteshuffle_dec_16(raw: bytes, shape: Tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """Inverse of ``_delta_byteshuffle_enc_16`` (100% bit-exact lossless)."""
    n_elems = int(np.prod(shape))
    buf = np.frombuffer(raw, dtype=np.uint8)
    hi = buf[:n_elems]
    lo = buf[n_elems : 2 * n_elems]
    inter = np.empty((n_elems, 2), dtype=np.uint8)
    inter[:, 0] = lo
    inter[:, 1] = hi
    delta = inter.reshape(-1).view(np.uint16).reshape(shape)
    u = np.cumsum(delta, axis=1, dtype=np.uint16)
    return np.ascontiguousarray(u).view(dtype)


def _compress_bytes(payload: bytes, level: int = 6) -> Tuple[str, bytes]:
    if _zstd is not None:
        cctx = _zstd.ZstdCompressor(level=int(level))
        return "zstd", cctx.compress(payload)
    return "zlib", zlib.compress(payload, level=min(9, max(1, int(level))))


def _decompress_bytes(codec: str, blob: bytes) -> bytes:
    if codec == "zstd":
        if _zstd is None:
            raise RuntimeError("Shard requires 'zstandard' package to decompress; install via `pip install zstandard`")
        dctx = _zstd.ZstdDecompressor()
        return dctx.decompress(blob)
    if codec == "zlib":
        return zlib.decompress(blob)
    raise ValueError(f"Unsupported shard codec: {codec!r}")


def save_compressed_shard(
    path: Path | str,
    erb_q8: np.ndarray,
    lf_q8: np.ndarray,
    e_mag: np.ndarray,
    s_mag: np.ndarray,
    vad: np.ndarray,
    scenario: np.ndarray,
    *,
    level: int = 6,
    already_compressed_mag: bool = False,
) -> Path:
    """Encode and atomically write a high-density compressed ``.shd.zst`` shard."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    erb = np.ascontiguousarray(erb_q8, dtype=np.int16)
    lf = np.ascontiguousarray(lf_q8, dtype=np.int16)
    e_c = np.ascontiguousarray(e_mag, dtype=np.uint16) if already_compressed_mag else encode_mag_q13(e_mag)
    s_c = np.ascontiguousarray(s_mag, dtype=np.uint16) if already_compressed_mag else encode_mag_q13(s_mag)
    vad_u8 = np.ascontiguousarray(vad > 0, dtype=np.uint8)
    vad_bits = np.packbits(vad_u8, axis=-1)
    scen_u8 = np.ascontiguousarray(scenario, dtype=np.uint8)

    chunks = {
        "erb_q8": _delta_byteshuffle_enc_16(erb),
        "lf_q8": _delta_byteshuffle_enc_16(lf),
        "e_c_q13": _delta_byteshuffle_enc_16(e_c),
        "s_c_q13": _delta_byteshuffle_enc_16(s_c),
        "vad_bits": vad_bits.tobytes(),
        "scenario": scen_u8.tobytes(),
    }

    offsets: Dict[str, Tuple[int, int]] = {}
    cursor = 0
    raw_parts = []
    for key, blob in chunks.items():
        offsets[key] = (cursor, len(blob))
        cursor += len(blob)
        raw_parts.append(blob)

    raw_payload = b"".join(raw_parts)
    codec, comp_payload = _compress_bytes(raw_payload, level=level)

    header = {
        "version": 1,
        "codec": codec,
        "n_clips": int(erb.shape[0]),
        "n_frames": int(erb.shape[1]),
        "shapes": {
            "erb_q8": list(erb.shape),
            "lf_q8": list(lf.shape),
            "e_c_q13": list(e_c.shape),
            "s_c_q13": list(s_c.shape),
            "vad_bits": list(vad_bits.shape),
            "scenario": list(scen_u8.shape),
        },
        "offsets": offsets,
        "raw_bytes": len(raw_payload),
        "compressed_bytes": len(comp_payload),
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(SHARD_MAGIC)
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(comp_payload)
    os.replace(tmp, dst)
    return dst


def read_shard_header(path: Path | str) -> Dict[str, object]:
    """Read shard metadata without decompressing the payload (fast O(1) validation/indexing)."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p) as d:
            return {
                "version": 0,
                "codec": "npz",
                "n_clips": int(d["vad"].shape[0]),
                "n_frames": int(d["vad"].shape[1]),
            }
    with open(p, "rb") as f:
        magic = f.read(8)
        if magic != SHARD_MAGIC:
            raise ValueError(f"Invalid shard magic in {p}: {magic!r}")
        hdr_len = struct.unpack("<I", f.read(4))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr


def is_valid_shard_file(path: Path | str) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    file_size = int(p.stat().st_size)
    if file_size < 64:
        return False
    try:
        if p.suffix.lower() == ".npz":
            hdr = read_shard_header(p)
            return int(hdr.get("n_clips", 0)) > 0 and int(hdr.get("n_frames", 0)) > 0
        with open(p, "rb") as f:
            magic = f.read(8)
            if magic != SHARD_MAGIC:
                return False
            hdr_len = struct.unpack("<I", f.read(4))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        if int(hdr.get("n_clips", 0)) <= 0 or int(hdr.get("n_frames", 0)) <= 0:
            return False
        comp_bytes = hdr.get("compressed_bytes")
        if comp_bytes is not None and file_size != 12 + hdr_len + int(comp_bytes):
            return False
        return True
    except Exception:
        return False


def read_shard_header_bytes(blob: bytes, source_name: str = "<bytes>") -> Dict[str, object]:
    """Parse shard header directly from in-memory bytes (supports ``.shd.zst`` and ``.npz``)."""
    if len(blob) >= 12 and blob[:8] == SHARD_MAGIC:
        hdr_len = struct.unpack("<I", blob[8:12])[0]
        return json.loads(blob[12 : 12 + hdr_len].decode("utf-8"))
    with np.load(io.BytesIO(blob)) as d:
        return {
            "version": 0,
            "codec": "npz",
            "n_clips": int(d["vad"].shape[0]),
            "n_frames": int(d["vad"].shape[1]),
        }


def load_compressed_shard_bytes(blob: bytes, source_name: str = "<bytes>") -> Dict[str, np.ndarray]:
    """Decode ``.shd.zst`` or legacy ``.npz`` directly from in-memory bytes."""
    if len(blob) >= 12 and blob[:8] == SHARD_MAGIC:
        hdr_len = struct.unpack("<I", blob[8:12])[0]
        hdr_end = 12 + hdr_len
        hdr = json.loads(blob[12:hdr_end].decode("utf-8"))
        raw = _decompress_bytes(str(hdr["codec"]), blob[hdr_end:])
        offsets = hdr["offsets"]
        shapes = hdr["shapes"]
        n_frames = int(hdr["n_frames"])

        def _slice(key: str) -> bytes:
            off, ln = offsets[key]
            return raw[off : off + ln]

        erb_q8 = _delta_byteshuffle_dec_16(_slice("erb_q8"), tuple(shapes["erb_q8"]), np.dtype(np.int16))
        lf_q8 = _delta_byteshuffle_dec_16(_slice("lf_q8"), tuple(shapes["lf_q8"]), np.dtype(np.int16))
        e_c_q13 = _delta_byteshuffle_dec_16(_slice("e_c_q13"), tuple(shapes["e_c_q13"]), np.dtype(np.uint16))
        s_c_q13 = _delta_byteshuffle_dec_16(_slice("s_c_q13"), tuple(shapes["s_c_q13"]), np.dtype(np.uint16))
        vad_bits = np.frombuffer(_slice("vad_bits"), dtype=np.uint8).reshape(tuple(shapes["vad_bits"]))
        vad = np.unpackbits(vad_bits, axis=-1)[:, :n_frames].copy()
        scen = np.frombuffer(_slice("scenario"), dtype=np.uint8).reshape(tuple(shapes["scenario"])).copy()
        return {
            "erb_q8": erb_q8,
            "lf_q8": lf_q8,
            "e_c_q13": e_c_q13,
            "s_c_q13": s_c_q13,
            "vad": vad,
            "scenario": scen,
        }

    with np.load(io.BytesIO(blob)) as d:
        return {
            "erb_q8": np.asarray(d["erb_q8"], dtype=np.int16),
            "lf_q8": np.asarray(d["lf_q8"], dtype=np.int16),
            "e_c_q13": np.asarray(d["e_c_q13"], dtype=np.uint16) if "e_c_q13" in d.files else encode_mag_q13(d["e_mag"]),
            "s_c_q13": np.asarray(d["s_c_q13"], dtype=np.uint16) if "s_c_q13" in d.files else encode_mag_q13(d["s_mag"]),
            "vad": np.asarray(d["vad"], dtype=np.uint8),
            "scenario": np.asarray(d["scenario"], dtype=np.uint8),
        }


def load_compressed_shard(path: Path | str) -> Dict[str, np.ndarray]:
    """Load either ``.shd.zst`` or legacy ``.npz`` shard into compact integer arrays.

    Returns dict with keys:
      ``erb_q8 (int16)``, ``lf_q8 (int16)``, ``e_c_q13 (uint16)``, ``s_c_q13 (uint16)``,
      ``vad (uint8)``, ``scenario (uint8)``.
    """
    p = Path(path)
    return load_compressed_shard_bytes(p.read_bytes(), source_name=str(p))
