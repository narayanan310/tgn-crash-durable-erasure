"""Evictable block-level provenance records and safe reuse planner for neighborhood-dependent TGNs.

Induction argument (Stage 2):
  Base case:  Before processing the first block after cut c0 (the newest trusted clean checkpoint
              at or before min(earliest_new_delete - 1, head), or the clean anchor), the candidate
              (memories, timestamps, writer_ids, surviving_prefix) equals the exact counterfactual
              prefix through c0.
  Inductive:  Suppose the candidate state entering block b with fixed span [lo, hi] is exact.
              A stored complete record R for block b is reused ONLY when ALL of the following hold:
                1. R's canonical payload passes SHA-256 integrity verification and format_version == 1.
                2. R matches (kernel_id, feature_dim, top_k, query_edge_type) and R.epoch <= active_epoch
                   with a compatible incoming epoch (checked strictly: R.epoch == expected_epoch
                   unless re-validated against the candidate prefix and surviving events).
                   Note: here we validate BOTH exact surviving event identities AND exact external
                   node inputs AND exact ordered selector outputs against the candidate state, so
                   even an older-epoch record whose span/inputs/selectors match is proven sound;
                   wait — Stage 2 specifies rejecting obsolete/incompatible epochs by default so
                   stale records from prior epochs are never blindly trusted! We enforce
                   R.epoch == incoming_epoch by default (strict) and allow explicit re-validation
                   only for records promoted across deletions in the same commit.
                3. R.events_sig equals the exact ordered surviving events in [lo, hi] (including
                   position, event_id, timestamp, source, destination, edge_type, feature_sha256).
                4. Every external node input (writer_id, memory_bytes, timestamp) in R matches
                   the exact candidate state entering block b.
                5. Every recorded historical neighborhood selector query (event_pos, node_id, k,
                   edge_type) reissued against the exact candidate surviving event prefix strictly
                   before event_pos returns the identical ordered_nbr_event_ids (including ()).
              If (1)-(5) hold, deterministic local execution inside block b reads identical values
              and writes identical final states, so applying R.output_patch preserves exactness.
              Otherwise, block b is replayed chronologically from the exact candidate prefix,
              emitting a fresh complete replacement record when budget permits.
  Conclusion: Inducting over blocks reaches the exact counterfactual state at head W.

Attribution: Provenance version/read-tracking concepts adapted from PGCR
(divyansh-rawat241, commit 24e02dd) and combined with DP's crash-durable,
budget-bounded SQLite store.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from erasure.nbr_kernel import (
    EventTrace,
    NbrTransitionKernel,
    WriterId,
    event_writer_id,
    feature_digest,
    initial_writer_id,
    run_nbr_step_with_trace,
)
from erasure.types import Event, NeighborEntry, NodeState

PROV_BLOCK_FORMAT_VERSION = 1
PROV_BLOCK_BIN_VERSION = 2
PROV_BLOCK_BIN_MAGIC = b"PGB2"
PROV_BLOCK_CODECS = ("json_v1", "bin_v2")
PROV_BLOCK_ROW_FIXED_BYTES = 56
PROV_QUERY_INDEX_ENTRY_BYTES = 16
DEFAULT_BLOCK_SIZE_L = 64


def _pack_uvarint(buf: bytearray, v: int) -> None:
    if v < 0:
        raise ValueError(f"uvarint requires non-negative int, got {v}")
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            buf.append(b | 0x80)
        else:
            buf.append(b)
            return


def _unpack_uvarint(mv: memoryview, off: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        if off >= len(mv) or shift > 70:
            raise ValueError("truncated or overflowed varint")
        b = mv[off]
        off += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, off
        shift += 7


def _pack_svarint(buf: bytearray, v: int) -> None:
    _pack_uvarint(buf, (v << 1) ^ (v >> 63))


def _unpack_svarint(mv: memoryview, off: int) -> tuple[int, int]:
    u, off = _unpack_uvarint(mv, off)
    return (u >> 1) ^ -(u & 1), off


def _pack_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    _pack_uvarint(buf, len(b))
    buf.extend(b)


def _unpack_str(mv: memoryview, off: int) -> tuple[str, int]:
    n, off = _unpack_uvarint(mv, off)
    if off + n > len(mv):
        raise ValueError("truncated string bytes")
    return bytes(mv[off : off + n]).decode("utf-8"), off + n


def _pack_bytes(buf: bytearray, b: bytes) -> None:
    _pack_uvarint(buf, len(b))
    buf.extend(b)


def _unpack_bytes(mv: memoryview, off: int) -> tuple[bytes, int]:
    n, off = _unpack_uvarint(mv, off)
    if off + n > len(mv):
        raise ValueError("truncated blob bytes")
    return bytes(mv[off : off + n]), off + n

FaultHook = Callable[[str], None]


def block_id_for_position(position: int, block_size_l: int = DEFAULT_BLOCK_SIZE_L) -> int:
    if position <= 0:
        raise ValueError(f"Post-deployment position must be >= 1, got {position}")
    return (int(position) - 1) // int(block_size_l)


def block_span(block_id: int, block_size_l: int = DEFAULT_BLOCK_SIZE_L) -> tuple[int, int]:
    lo = int(block_id) * int(block_size_l) + 1
    hi = lo + int(block_size_l) - 1
    return lo, hi


def event_identity_tuple(ev: Event) -> tuple[int, str, float, int, int, str, str]:
    return (
        int(ev.position),
        str(ev.event_id),
        float(ev.timestamp),
        int(ev.source),
        int(ev.destination),
        str(ev.edge_type or "all"),
        feature_digest(ev.features),
    )


@dataclass(frozen=True)
class BlockRecord:
    """Immutable encoded provenance + output-patch record for one fixed position block."""

    block_id: int
    span_lo: int
    span_hi: int
    format_version: int
    kernel_id: str
    feature_dim: int
    top_k: int
    query_edge_type: str
    epoch: int
    complete: bool
    events_sig: tuple[tuple[int, str, float, int, int, str, str], ...]
    external_inputs: tuple[tuple[int, WriterId, bytes, float], ...]  # sorted by node_id
    queries: tuple[tuple[int, int, int, str, tuple[str, ...]], ...]  # (ev_pos, node_id, k, edge_type, nbr_eids)
    output_patch: tuple[tuple[int, WriterId, bytes, float], ...]  # sorted by node_id
    checksum: str = ""

    def canonical_payload_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "span_lo": self.span_lo,
            "span_hi": self.span_hi,
            "format_version": self.format_version,
            "kernel_id": self.kernel_id,
            "feature_dim": self.feature_dim,
            "top_k": self.top_k,
            "query_edge_type": self.query_edge_type,
            "epoch": self.epoch,
            "complete": self.complete,
            "events_sig": [list(x) for x in self.events_sig],
            "external_inputs": [
                [nid, list(wid), base64.b64encode(mb).decode("ascii"), ts]
                for nid, wid, mb, ts in self.external_inputs
            ],
            "queries": [
                [ep, nid, k, et, list(eids)]
                for ep, nid, k, et, eids in self.queries
            ],
            "output_patch": [
                [nid, list(wid), base64.b64encode(mb).decode("ascii"), ts]
                for nid, wid, mb, ts in self.output_patch
            ],
        }

    def encode(self, *, codec: str = "json_v1") -> tuple[bytes, str]:
        if codec == "bin_v2":
            return self.encode_binary()
        if codec != "json_v1":
            raise ValueError(f"Unknown block codec: {codec!r}")
        payload = json.dumps(self.canonical_payload_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        envelope = {"payload": json.loads(payload.decode("utf-8")), "sha256": digest}
        return json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8"), digest

    def encode_binary(self) -> tuple[bytes, str]:
        """Compact versioned binary codec (magic PGB2, varints + raw bytes + 32-byte SHA-256 trailer)."""
        buf = bytearray()
        buf.extend(PROV_BLOCK_BIN_MAGIC)
        _pack_uvarint(buf, PROV_BLOCK_BIN_VERSION)
        _pack_svarint(buf, int(self.block_id))
        _pack_svarint(buf, int(self.span_lo))
        _pack_svarint(buf, int(self.span_hi))
        _pack_uvarint(buf, int(self.feature_dim))
        _pack_uvarint(buf, int(self.top_k))
        _pack_uvarint(buf, int(self.epoch))
        buf.append(1 if self.complete else 0)
        _pack_str(buf, self.kernel_id)
        _pack_str(buf, self.query_edge_type)
        _pack_uvarint(buf, len(self.events_sig))
        for pos, eid, ts, src, dst, et, fsha in self.events_sig:
            _pack_svarint(buf, int(pos))
            buf.extend(struct.pack("<d", float(ts)))
            _pack_uvarint(buf, int(src))
            _pack_uvarint(buf, int(dst))
            _pack_str(buf, eid)
            _pack_str(buf, et)
            fraw = bytes.fromhex(fsha) if len(fsha) == 24 else fsha.encode("utf-8")
            _pack_bytes(buf, fraw)
        _pack_uvarint(buf, len(self.external_inputs))
        for nid, wid, mb, ts in self.external_inputs:
            _pack_uvarint(buf, int(nid))
            _pack_svarint(buf, int(wid[0]))
            _pack_svarint(buf, int(wid[1]))
            buf.extend(struct.pack("<d", float(ts)))
            _pack_bytes(buf, mb)
        _pack_uvarint(buf, len(self.queries))
        for ep, nid, k, et, eids in self.queries:
            _pack_svarint(buf, int(ep))
            _pack_uvarint(buf, int(nid))
            _pack_uvarint(buf, int(k))
            _pack_str(buf, et)
            _pack_uvarint(buf, len(eids))
            for eid in eids:
                _pack_str(buf, eid)
        _pack_uvarint(buf, len(self.output_patch))
        for nid, wid, mb, ts in self.output_patch:
            _pack_uvarint(buf, int(nid))
            _pack_svarint(buf, int(wid[0]))
            _pack_svarint(buf, int(wid[1]))
            buf.extend(struct.pack("<d", float(ts)))
            _pack_bytes(buf, mb)
        raw_digest = hashlib.sha256(buf).digest()
        buf.extend(raw_digest)
        return bytes(buf), raw_digest.hex()

    @classmethod
    def _decode_binary(cls, blob: bytes, *, expected_checksum: str | None = None) -> BlockRecord | None:
        try:
            if len(blob) < 4 + 8 + 32:
                return None
            if blob[:4] != PROV_BLOCK_BIN_MAGIC:
                return None
            body = blob[:-32]
            trailer = blob[-32:]
            calc_raw = hashlib.sha256(body).digest()
            if calc_raw != trailer:
                return None
            calc_hex = calc_raw.hex()
            if expected_checksum is not None and calc_hex != expected_checksum:
                return None
            mv = memoryview(body)
            off = 4
            ver, off = _unpack_uvarint(mv, off)
            if ver != PROV_BLOCK_BIN_VERSION:
                return None
            bid, off = _unpack_svarint(mv, off)
            lo, off = _unpack_svarint(mv, off)
            hi, off = _unpack_svarint(mv, off)
            fdim, off = _unpack_uvarint(mv, off)
            top_k, off = _unpack_uvarint(mv, off)
            epoch, off = _unpack_uvarint(mv, off)
            if off >= len(mv):
                return None
            comp = mv[off]
            off += 1
            if comp not in (0, 1):
                return None
            kernel_id, off = _unpack_str(mv, off)
            query_edge_type, off = _unpack_str(mv, off)
            n_ev, off = _unpack_uvarint(mv, off)
            events_sig_l = []
            for _ in range(n_ev):
                pos, off = _unpack_svarint(mv, off)
                if off + 8 > len(mv):
                    return None
                (ts,) = struct.unpack_from("<d", mv, off)
                off += 8
                src, off = _unpack_uvarint(mv, off)
                dst, off = _unpack_uvarint(mv, off)
                eid, off = _unpack_str(mv, off)
                et, off = _unpack_str(mv, off)
                fraw, off = _unpack_bytes(mv, off)
                fsha = fraw.hex() if len(fraw) == 12 else fraw.decode("utf-8")
                events_sig_l.append((int(pos), eid, float(ts), int(src), int(dst), et, fsha))
            n_ext, off = _unpack_uvarint(mv, off)
            ext_l = []
            for _ in range(n_ext):
                nid, off = _unpack_uvarint(mv, off)
                w0, off = _unpack_svarint(mv, off)
                w1, off = _unpack_svarint(mv, off)
                if off + 8 > len(mv):
                    return None
                (ts,) = struct.unpack_from("<d", mv, off)
                off += 8
                mb, off = _unpack_bytes(mv, off)
                ext_l.append((int(nid), (int(w0), int(w1)), mb, float(ts)))
            n_q, off = _unpack_uvarint(mv, off)
            qs_l = []
            for _ in range(n_q):
                ep, off = _unpack_svarint(mv, off)
                nid, off = _unpack_uvarint(mv, off)
                k, off = _unpack_uvarint(mv, off)
                et, off = _unpack_str(mv, off)
                n_eids, off = _unpack_uvarint(mv, off)
                eids = []
                for _ in range(n_eids):
                    eid, off = _unpack_str(mv, off)
                    eids.append(eid)
                qs_l.append((int(ep), int(nid), int(k), et, tuple(eids)))
            n_p, off = _unpack_uvarint(mv, off)
            patch_l = []
            for _ in range(n_p):
                nid, off = _unpack_uvarint(mv, off)
                w0, off = _unpack_svarint(mv, off)
                w1, off = _unpack_svarint(mv, off)
                if off + 8 > len(mv):
                    return None
                (ts,) = struct.unpack_from("<d", mv, off)
                off += 8
                mb, off = _unpack_bytes(mv, off)
                patch_l.append((int(nid), (int(w0), int(w1)), mb, float(ts)))
            if off != len(mv):
                return None
            return cls(
                block_id=int(bid),
                span_lo=int(lo),
                span_hi=int(hi),
                format_version=PROV_BLOCK_FORMAT_VERSION,
                kernel_id=kernel_id,
                feature_dim=int(fdim),
                top_k=int(top_k),
                query_edge_type=query_edge_type,
                epoch=int(epoch),
                complete=bool(comp),
                events_sig=tuple(events_sig_l),
                external_inputs=tuple(ext_l),
                queries=tuple(qs_l),
                output_patch=tuple(patch_l),
                checksum=calc_hex,
            )
        except Exception:
            return None

    def selected_event_ids(self) -> frozenset[str]:
        s: set[str] = set()
        for _ep, _nid, _k, _et, eids in self.queries:
            s.update(eids)
        return frozenset(s)

    @classmethod
    def decode(cls, blob: bytes, *, expected_checksum: str | None = None) -> BlockRecord | None:
        """Auto-detect and strictly verify binary v2 (PGB2) or legacy JSON v1; return None on corruption."""
        if blob.startswith(PROV_BLOCK_BIN_MAGIC):
            return cls._decode_binary(blob, expected_checksum=expected_checksum)
        try:
            env = json.loads(blob.decode("utf-8"))
            if not isinstance(env, dict) or "payload" not in env or "sha256" not in env:
                return None
            p_raw = json.dumps(env["payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            calc = hashlib.sha256(p_raw).hexdigest()
            if calc != env["sha256"]:
                return None
            if expected_checksum is not None and calc != expected_checksum:
                return None
            p = env["payload"]
            if int(p["format_version"]) != PROV_BLOCK_FORMAT_VERSION:
                return None
            events_sig = tuple(
                (int(x[0]), str(x[1]), float(x[2]), int(x[3]), int(x[4]), str(x[5]), str(x[6]))
                for x in p["events_sig"]
            )
            ext = tuple(
                (int(x[0]), (int(x[1][0]), int(x[1][1])), base64.b64decode(x[2].encode("ascii")), float(x[3]))
                for x in p["external_inputs"]
            )
            qs = tuple(
                (int(x[0]), int(x[1]), int(x[2]), str(x[3]), tuple(str(e) for e in x[4]))
                for x in p["queries"]
            )
            patch = tuple(
                (int(x[0]), (int(x[1][0]), int(x[1][1])), base64.b64decode(x[2].encode("ascii")), float(x[3]))
                for x in p["output_patch"]
            )
            return cls(
                block_id=int(p["block_id"]),
                span_lo=int(p["span_lo"]),
                span_hi=int(p["span_hi"]),
                format_version=int(p["format_version"]),
                kernel_id=str(p["kernel_id"]),
                feature_dim=int(p["feature_dim"]),
                top_k=int(p["top_k"]),
                query_edge_type=str(p["query_edge_type"]),
                epoch=int(p["epoch"]),
                complete=bool(p["complete"]),
                events_sig=events_sig,
                external_inputs=ext,
                queries=qs,
                output_patch=patch,
                checksum=calc,
            )
        except Exception:
            return None


@dataclass
class BlockRepairMetrics:
    policy: str
    blocks_total: int = 0
    blocks_reused: int = 0
    blocks_replayed: int = 0
    blocks_partial: int = 0
    blocks_invalid: int = 0
    events_in_reused_blocks: int = 0
    transitions_executed: int = 0
    transitions_skipped: int = 0
    queries_validated: int = 0
    selector_validation_ms: float = 0.0
    transition_ms: float = 0.0
    tracing_ms: float = 0.0
    patch_build_ms: float = 0.0
    replay_ms: float = 0.0
    bytes_loaded: int = 0
    fallback_reason: str | None = None
    work_limit_exceeded: bool = False
    start_cut: int = 0
    candidate_cuts: list[int] = field(default_factory=list)
    ckpts_retired: list[int] = field(default_factory=list)
    ckpts_renewed: list[int] = field(default_factory=list)
    ckpts_renewed_kept: list[int] = field(default_factory=list)
    ckpts_renewed_evicted: list[int] = field(default_factory=list)
    unaligned_cuts_omitted: list[int] = field(default_factory=list)
    renewal_io_ms: float = 0.0
    writer_id_bytes: int = 0
    block_decisions: list[dict[str, Any]] = field(default_factory=list)


class CandidateNeighborIndex:
    """In-memory incidence list over a canonical surviving event prefix for fast exact top-k queries."""

    def __init__(self, initial_events: list[Event]) -> None:
        self._by_node: dict[int, list[Event]] = defaultdict(list)
        for ev in initial_events:
            self.add(ev)

    def add(self, ev: Event) -> None:
        self._by_node[ev.source].append(ev)
        if ev.destination != ev.source:
            self._by_node[ev.destination].append(ev)

    def top_k(self, node_id: int, k: int, *, edge_type: str = "all", before_pos: int | None = None) -> list[NeighborEntry]:
        if k <= 0:
            return []
        hist = self._by_node.get(node_id)
        if not hist:
            return []
        out: list[NeighborEntry] = []
        for ev in reversed(hist):
            if before_pos is not None and ev.position >= before_pos:
                continue
            if edge_type != "all" and ev.edge_type != edge_type:
                continue
            nbr = ev.destination if ev.source == node_id else ev.source
            out.append(
                NeighborEntry(
                    position=ev.position,
                    event_id=ev.event_id,
                    timestamp=float(ev.timestamp),
                    neighbor_id=nbr,
                    features=np.array(ev.features, dtype=np.float32, copy=True),
                    edge_type=ev.edge_type,
                )
            )
            if len(out) >= k:
                break
        return out

    def top_k_ids(self, node_id: int, k: int, *, edge_type: str = "all", before_pos: int | None = None) -> tuple[str, ...]:
        if k <= 0:
            return ()
        hist = self._by_node.get(node_id)
        if not hist:
            return ()
        out: list[str] = []
        for ev in reversed(hist):
            if before_pos is not None and ev.position >= before_pos:
                continue
            if edge_type != "all" and ev.edge_type != edge_type:
                continue
            out.append(ev.event_id)
            if len(out) >= k:
                break
        return tuple(out)


def build_block_record(
    *,
    block_id: int,
    block_size_l: int,
    kernel_id: str,
    feature_dim: int,
    top_k: int,
    query_edge_type: str,
    epoch: int,
    complete: bool,
    block_events: list[Event],
    traces: list[EventTrace],
) -> BlockRecord:
    """Build an immutable BlockRecord strictly from the ordered traces emitted during block execution."""
    lo, hi = block_span(block_id, block_size_l)
    events_sig = tuple(event_identity_tuple(e) for e in block_events)
    local_written: set[int] = set()
    ext_map: dict[int, tuple[WriterId, bytes, float]] = {}
    patch_map: dict[int, tuple[WriterId, bytes, float]] = {}
    queries: list[tuple[int, int, int, str, tuple[str, ...]]] = []

    for tr in traces:
        for r in tr.reads:
            if r.node_id not in local_written and r.node_id not in ext_map:
                ext_map[r.node_id] = (r.writer_id, r.memory_bytes, r.timestamp)
        for q in tr.queries:
            queries.append((q.event_position, q.node_id, q.k, q.edge_type, q.ordered_nbr_event_ids))
        for w in tr.writes:
            local_written.add(w.node_id)
            patch_map[w.node_id] = (w.writer_id, w.memory_bytes, w.timestamp)

    rec = BlockRecord(
        block_id=int(block_id),
        span_lo=lo,
        span_hi=hi,
        format_version=PROV_BLOCK_FORMAT_VERSION,
        kernel_id=str(kernel_id),
        feature_dim=int(feature_dim),
        top_k=int(top_k),
        query_edge_type=str(query_edge_type),
        epoch=int(epoch),
        complete=bool(complete),
        events_sig=events_sig,
        external_inputs=tuple((nid, *ext_map[nid]) for nid in sorted(ext_map)),
        queries=tuple(queries),
        output_patch=tuple((nid, *patch_map[nid]) for nid in sorted(patch_map)),
    )
    _, digest = rec.encode()
    return BlockRecord(
        block_id=rec.block_id,
        span_lo=rec.span_lo,
        span_hi=rec.span_hi,
        format_version=rec.format_version,
        kernel_id=rec.kernel_id,
        feature_dim=rec.feature_dim,
        top_k=rec.top_k,
        query_edge_type=rec.query_edge_type,
        epoch=rec.epoch,
        complete=rec.complete,
        events_sig=rec.events_sig,
        external_inputs=rec.external_inputs,
        queries=rec.queries,
        output_patch=rec.output_patch,
        checksum=digest,
    )


def _validate_block_record(
    rec: BlockRecord | None,
    *,
    block_id: int,
    lo: int,
    hi: int,
    kernel_id: str,
    feature_dim: int,
    top_k: int,
    query_edge_type: str,
    expected_epoch: int,
    span_events: list[Event],
    memories: np.ndarray,
    timestamps: np.ndarray,
    writer_ids: list[WriterId],
    nbr_index: CandidateNeighborIndex,
    is_partial: bool,
) -> tuple[bool, str, int]:
    """Validate all reuse preconditions (1)-(5) strictly. Returns (ok, reason, queries_checked)."""
    if is_partial:
        return False, "partial_block", 0
    if rec is None:
        return False, "missing_or_corrupt", 0
    if not rec.complete or rec.format_version != PROV_BLOCK_FORMAT_VERSION:
        return False, "incomplete_or_bad_version", 0
    if rec.block_id != block_id or rec.span_lo != lo or rec.span_hi != hi:
        return False, "span_mismatch", 0
    if (
        rec.kernel_id != kernel_id
        or rec.feature_dim != feature_dim
        or rec.top_k != top_k
        or rec.query_edge_type != query_edge_type
    ):
        return False, "config_mismatch", 0
    if rec.epoch != expected_epoch:
        return False, "obsolete_epoch", 0
    expected_sig = tuple(event_identity_tuple(e) for e in span_events)
    if rec.events_sig != expected_sig:
        return False, "events_changed", 0
    # Check every external node input (writer_id + memory bytes + timestamp)
    for nid, wid, mem_b, ts in rec.external_inputs:
        if nid < 0 or nid >= memories.shape[0]:
            return False, "external_oob", 0
        if tuple(writer_ids[nid]) != tuple(wid):
            return False, "external_writer_changed", 0
        if float(timestamps[nid]) != float(ts):
            return False, "external_ts_changed", 0
        if np.ascontiguousarray(memories[nid], dtype=np.float32).tobytes() != mem_b:
            return False, "external_mem_changed", 0
    # Reissue every recorded historical neighborhood selector query against the exact candidate prefix.
    # For intra-block cuts, include surviving events inside span_events with position < ev_pos.
    q_checked = 0
    ev_by_pos = {e.position: e for e in span_events}
    sorted_span_pos = sorted(ev_by_pos.keys())
    tmp_added: list[Event] = []
    # Maintain a temporary per-node overlay for intra-block surviving events strictly < ev_pos
    intra_by_node: dict[int, list[Event]] = defaultdict(list)
    idx_ptr = 0
    for ev_pos, nid, k, et, expected_eids in rec.queries:
        while idx_ptr < len(sorted_span_pos) and sorted_span_pos[idx_ptr] < ev_pos:
            se = ev_by_pos[sorted_span_pos[idx_ptr]]
            intra_by_node[se.source].append(se)
            if se.destination != se.source:
                intra_by_node[se.destination].append(se)
            tmp_added.append(se)
            idx_ptr += 1
        # Merge newest-first: intra-block events strictly before ev_pos, then pre-block index
        got: list[str] = []
        ih = intra_by_node.get(nid)
        if ih:
            for se in reversed(ih):
                if et != "all" and se.edge_type != et:
                    continue
                got.append(se.event_id)
                if len(got) >= k:
                    break
        if len(got) < k:
            rem = k - len(got)
            pre = nbr_index.top_k_ids(nid, rem, edge_type=et)
            got.extend(pre)
        q_checked += 1
        if tuple(got) != expected_eids:
            return False, "selector_changed", q_checked
    return True, "hit", q_checked


def plan_nbr_block_repair(
    *,
    kernel: NbrTransitionKernel,
    num_nodes: int,
    prefix_events: list[Event],
    post_events: list[Event],
    start_cut: int,
    start_memories: np.ndarray,
    start_timestamps: np.ndarray,
    start_writer_ids: list[WriterId],
    head_position: int,
    incoming_epoch: int,
    new_epoch: int,
    stored_blocks: dict[int, BlockRecord | None],
    block_size_l: int = DEFAULT_BLOCK_SIZE_L,
    top_k: int | None = None,
    query_edge_type: str = "all",
    reuse_enabled: bool = True,
    record_new_blocks: bool = True,
    work_limit: int = 100000,
    policy_label: str = "provenance_blocks",
    fault_hook: FaultHook | None = None,
    checkpoint_interval: int = 0,
    renew_checkpoints: bool = False,
    out_renewed_checkpoints: list[tuple[int, np.ndarray, np.ndarray, list[WriterId]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[WriterId], dict[int, BlockRecord], list[int], BlockRepairMetrics]:
    """Chronologically advance from start_cut to head_position using safe block provenance reuse.

    Returns:
      (memories, timestamps, writer_ids, blocks_to_upsert, invalid_block_ids, metrics)
    """
    eff_k = int(top_k if top_k is not None else kernel.top_k)
    memories = np.array(start_memories, dtype=np.float32, copy=True)
    timestamps = np.array(start_timestamps, dtype=np.float64, copy=True)
    writer_ids = [tuple(w) for w in start_writer_ids]

    # Build canonical surviving neighbor index through start_cut
    pre_events = [e for e in prefix_events if e.position <= start_cut] + [
        e for e in post_events if e.position <= start_cut
    ]
    pre_events.sort(key=lambda e: int(e.position))
    nbr_index = CandidateNeighborIndex(pre_events)

    tail = [e for e in post_events if start_cut < e.position <= head_position]
    tail.sort(key=lambda e: int(e.position))

    by_block: dict[int, list[Event]] = defaultdict(list)
    for ev in tail:
        by_block[block_id_for_position(ev.position, block_size_l)].append(ev)

    metrics = BlockRepairMetrics(policy=policy_label, start_cut=int(start_cut))
    blocks_to_upsert: dict[int, BlockRecord] = {}
    invalid_block_ids: list[int] = []

    if head_position <= start_cut:
        return memories, timestamps, writer_ids, blocks_to_upsert, invalid_block_ids, metrics

    first_bid = block_id_for_position(start_cut + 1, block_size_l)
    last_bid = block_id_for_position(head_position, block_size_l)
    mid_bid = first_bid + (last_bid - first_bid) // 2
    stop_reuse = False

    for bid in range(first_bid, last_bid + 1):
        if fault_hook is not None and bid == mid_bid:
            fault_hook("during_prepare")
        lo, hi = block_span(bid, block_size_l)
        is_partial = (start_cut >= lo) or (head_position < hi)
        span_events = by_block.get(bid, [])
        metrics.blocks_total += 1
        if is_partial:
            metrics.blocks_partial += 1

        if reuse_enabled and not stop_reuse:
            t_val0 = time.perf_counter()
            rec = stored_blocks.get(bid)
            ok, reason, q_checked = _validate_block_record(
                rec,
                block_id=bid,
                lo=lo,
                hi=hi,
                kernel_id=kernel.model_id,
                feature_dim=kernel.feature_dim,
                top_k=eff_k,
                query_edge_type=query_edge_type,
                expected_epoch=incoming_epoch,
                span_events=span_events,
                memories=memories,
                timestamps=timestamps,
                writer_ids=writer_ids,
                nbr_index=nbr_index,
                is_partial=is_partial,
            )
            metrics.selector_validation_ms += (time.perf_counter() - t_val0) * 1000.0
            metrics.queries_validated += q_checked
        else:
            ok, reason, rec = False, ("work_limit" if stop_reuse else "reuse_disabled"), None

        if ok and rec is not None:
            # Apply validated patch ONLY for nodes written by this block
            for nid, wid, mem_b, ts in rec.output_patch:
                memories[nid] = np.frombuffer(mem_b, dtype=np.float32).copy()
                timestamps[nid] = float(ts)
                writer_ids[nid] = tuple(wid)
            for ev in span_events:
                nbr_index.add(ev)
            metrics.blocks_reused += 1
            metrics.events_in_reused_blocks += len(span_events)
            metrics.transitions_skipped += len(span_events)
            # Re-stamp epoch so valid surviving block stays valid in new_epoch;
            # authoritative checksum for the configured codec is computed once on upsert.
            blocks_to_upsert[bid] = BlockRecord(
                block_id=rec.block_id,
                span_lo=rec.span_lo,
                span_hi=rec.span_hi,
                format_version=rec.format_version,
                kernel_id=rec.kernel_id,
                feature_dim=rec.feature_dim,
                top_k=rec.top_k,
                query_edge_type=rec.query_edge_type,
                epoch=new_epoch,
                complete=rec.complete,
                events_sig=rec.events_sig,
                external_inputs=rec.external_inputs,
                queries=rec.queries,
                output_patch=rec.output_patch,
                checksum="",
            )
            metrics.block_decisions.append({"block_id": bid, "action": "reuse", "reason": reason, "events": len(span_events)})
        else:
            if bid in stored_blocks:
                invalid_block_ids.append(bid)
                if reason != "reuse_disabled":
                    metrics.blocks_invalid += 1
            traces: list[EventTrace] = []
            t_rep0 = time.perf_counter()
            for ev in span_events:
                s_nbrs = nbr_index.top_k(ev.source, eff_k, edge_type=query_edge_type)
                d_nbrs = nbr_index.top_k(ev.destination, eff_k, edge_type=query_edge_type)
                if record_new_blocks and not is_partial:
                    t_tr0 = time.perf_counter()
                    new_src, new_dst, tr = run_nbr_step_with_trace(
                        kernel, ev, memories, timestamps, writer_ids, s_nbrs, d_nbrs,
                        top_k=eff_k, edge_type=query_edge_type,
                    )
                    metrics.tracing_ms += (time.perf_counter() - t_tr0) * 1000.0
                    traces.append(tr)
                else:
                    pre_src = NodeState(memories[ev.source].copy(), float(timestamps[ev.source]))
                    pre_dst = NodeState(memories[ev.destination].copy(), float(timestamps[ev.destination]))
                    sn_st = [NodeState(memories[x.neighbor_id].copy(), float(timestamps[x.neighbor_id])) for x in s_nbrs]
                    dn_st = [NodeState(memories[x.neighbor_id].copy(), float(timestamps[x.neighbor_id])) for x in d_nbrs]
                    t_kr0 = time.perf_counter()
                    new_src, new_dst = kernel.transition_nbr(ev, pre_src, pre_dst, s_nbrs, d_nbrs, sn_st, dn_st)
                    metrics.transition_ms += (time.perf_counter() - t_kr0) * 1000.0
                memories[ev.source] = new_src.memory
                timestamps[ev.source] = new_src.last_timestamp
                writer_ids[ev.source] = event_writer_id(ev.position, 0)
                memories[ev.destination] = new_dst.memory
                timestamps[ev.destination] = new_dst.last_timestamp
                writer_ids[ev.destination] = event_writer_id(ev.position, 1)
                nbr_index.add(ev)
                metrics.transitions_executed += 1
            metrics.replay_ms += (time.perf_counter() - t_rep0) * 1000.0
            metrics.blocks_replayed += 1
            if record_new_blocks and not is_partial:
                t_pb0 = time.perf_counter()
                blocks_to_upsert[bid] = build_block_record(
                    block_id=bid,
                    block_size_l=block_size_l,
                    kernel_id=kernel.model_id,
                    feature_dim=kernel.feature_dim,
                    top_k=eff_k,
                    query_edge_type=query_edge_type,
                    epoch=new_epoch,
                    complete=True,
                    block_events=span_events,
                    traces=traces,
                )
                metrics.patch_build_ms += (time.perf_counter() - t_pb0) * 1000.0
            metrics.block_decisions.append({"block_id": bid, "action": "replay", "reason": reason, "events": len(span_events)})

        # Opt-in block-boundary checkpoint renewal (Pass 2 Section 2 invariant):
        #   - Identical cut eligibility across S1 and P1: not partial, hi > start_cut,
        #     hi < head_position, hi % checkpoint_interval == 0.
        #   - Never synthesize an interior cut (lo <= c < hi) inside a block; record any
        #     unaligned scheduled interior cut as omitted under the shared rule.
        if renew_checkpoints and checkpoint_interval > 0 and out_renewed_checkpoints is not None:
            first_c = ((lo + checkpoint_interval - 1) // checkpoint_interval) * checkpoint_interval
            for c_int in range(first_c, hi, checkpoint_interval):
                if start_cut < c_int < head_position:
                    metrics.unaligned_cuts_omitted.append(int(c_int))
            if (
                (not is_partial)
                and hi > start_cut
                and hi < head_position
                and (hi % checkpoint_interval == 0)
            ):
                out_renewed_checkpoints.append(
                    (int(hi), memories.copy(), timestamps.copy(), [tuple(w) for w in writer_ids])
                )
                metrics.ckpts_renewed.append(int(hi))

        if metrics.queries_validated + metrics.transitions_executed > work_limit and not stop_reuse:
            stop_reuse = True
            metrics.work_limit_exceeded = True
            metrics.fallback_reason = "work_limit"

    return memories, timestamps, writer_ids, blocks_to_upsert, invalid_block_ids, metrics


def replay_nbr_prefix_state(
    kernel: NbrTransitionKernel,
    *,
    num_nodes: int,
    events: list[Event],
    cutoff: int,
    top_k: int | None = None,
    query_edge_type: str = "all",
    initial_memories: np.ndarray | None = None,
    initial_timestamps: np.ndarray | None = None,
    initial_writer_ids: list[WriterId] | None = None,
    start_after: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[WriterId]]:
    """Chronologically advance neighborhood-dependent state to cutoff."""
    eff_k = int(top_k if top_k is not None else kernel.top_k)
    memories = (
        np.array(initial_memories, dtype=np.float32, copy=True)
        if initial_memories is not None
        else np.zeros((num_nodes, kernel.memory_dim), dtype=np.float32)
    )
    timestamps = (
        np.array(initial_timestamps, dtype=np.float64, copy=True)
        if initial_timestamps is not None
        else np.zeros((num_nodes,), dtype=np.float64)
    )
    writer_ids = (
        [tuple(w) for w in initial_writer_ids]
        if initial_writer_ids is not None
        else [initial_writer_id(n) for n in range(num_nodes)]
    )
    ordered = sorted((e for e in events if e.position <= cutoff), key=lambda e: int(e.position))
    nbr_index = CandidateNeighborIndex([])
    for ev in ordered:
        if start_after is not None and ev.position <= start_after:
            nbr_index.add(ev)
            continue
        s_nbrs = nbr_index.top_k(ev.source, eff_k, edge_type=query_edge_type)
        d_nbrs = nbr_index.top_k(ev.destination, eff_k, edge_type=query_edge_type)
        pre_src = NodeState(memories[ev.source].copy(), float(timestamps[ev.source]))
        pre_dst = NodeState(memories[ev.destination].copy(), float(timestamps[ev.destination]))
        sn_st = [NodeState(memories[x.neighbor_id].copy(), float(timestamps[x.neighbor_id])) for x in s_nbrs]
        dn_st = [NodeState(memories[x.neighbor_id].copy(), float(timestamps[x.neighbor_id])) for x in d_nbrs]
        new_src, new_dst = kernel.transition_nbr(ev, pre_src, pre_dst, s_nbrs, d_nbrs, sn_st, dn_st)
        memories[ev.source] = new_src.memory
        timestamps[ev.source] = new_src.last_timestamp
        writer_ids[ev.source] = event_writer_id(ev.position, 0)
        memories[ev.destination] = new_dst.memory
        timestamps[ev.destination] = new_dst.last_timestamp
        writer_ids[ev.destination] = event_writer_id(ev.position, 1)
        nbr_index.add(ev)
    return memories, timestamps, writer_ids
