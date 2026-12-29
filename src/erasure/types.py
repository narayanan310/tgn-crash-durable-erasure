"""Shared types, protocols, constants, and exceptions for exact event erasure."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

CODEC_VERSION = 1
SERVICE_STATE_FIXED_BYTES = 160
MANIFEST_ROW_FIXED_BYTES = 48
MANIFEST_ENTRY_FIXED_BYTES = 16
JOURNAL_ROW_FIXED_BYTES = 48
JOURNAL_INDEX_ENTRY_BYTES = 16
RECEIPT_FIXED_BYTES = 64
WRITER_ID_ROW_BYTES = 16
MANIFEST_WRITER_ID_ROW_BYTES = 24

VALID_POLICIES = (
    "periodic_replay",
    "sparse_selective",
    "sparse_selective_value",
    "sparse_replay",
    "dense_journal",
    "suffix_replay",
    "provenance_blocks",
    "provenance_blocks_noreuse",
    "unsafe_live",
)

DURABLE_POLICIES = (
    "periodic_replay",
    "sparse_selective",
    "sparse_selective_value",
    "sparse_replay",
    "dense_journal",
)

NBR_POLICIES = (
    "suffix_replay",
    "provenance_blocks",
    "provenance_blocks_noreuse",
)

ALL_DURABLE_POLICIES = DURABLE_POLICIES + NBR_POLICIES


class ErasureError(Exception):
    """Base error for event erasure service failures."""


class BudgetInfeasibleError(ErasureError):
    """Raised when the required recovery set exceeds the storage budget B."""


class RequestConflictError(ErasureError):
    """Raised when a request_id is reused with different target events."""


class RecoveryError(ErasureError):
    """Raised when durable data cannot validly reconstruct the active state."""


class OutOfOrderEventError(ErasureError):
    """Raised when an appended event violates monotonic stream order."""


class SelfLoopEventError(ErasureError):
    """Raised when an event connects a node to itself."""


class IncompatibleModelError(ErasureError):
    """Raised when recovery detects a mismatched model or configuration."""


@dataclass(frozen=True)
class Event:
    """One interaction in the strictly ordered temporal stream."""

    position: int
    event_id: str
    timestamp: float
    source: int
    destination: int
    features: np.ndarray  # float32 1D array
    is_post_deploy: bool = True
    edge_type: str = "all"

    def feature_bytes(self) -> bytes:
        return np.ascontiguousarray(self.features, dtype=np.float32).tobytes()


@dataclass
class NodeState:
    """Mutable serving state of a single node."""

    memory: np.ndarray  # float32 1D array of shape (memory_dim,)
    last_timestamp: float = 0.0

    def copy(self) -> NodeState:
        return NodeState(
            memory=np.array(self.memory, dtype=np.float32, copy=True),
            last_timestamp=float(self.last_timestamp),
        )


@dataclass(frozen=True)
class NeighborEntry:
    """One retained temporal neighbor entry ordered newest-first."""

    position: int
    event_id: str
    timestamp: float
    neighbor_id: int
    features: np.ndarray  # float32 1D array
    edge_type: str = "all"

    def to_comparable_tuple(self) -> tuple[int, str, float, int, bytes, str]:
        return (
            int(self.position),
            str(self.event_id),
            float(self.timestamp),
            int(self.neighbor_id),
            np.ascontiguousarray(self.features, dtype=np.float32).tobytes(),
            self.edge_type,
        )


@dataclass(frozen=True)
class Probe:
    """Fixed link-scoring query evaluated for exactness and utility checks."""

    source: int
    destination: int
    timestamp: float
    label: int | None = None


@dataclass
class StateSnapshot:
    """Full serving state for exact comparison against the replay oracle."""

    memories: np.ndarray  # float32 shape (num_nodes, memory_dim)
    timestamps: np.ndarray  # float64 shape (num_nodes,)
    neighbors: dict[int, list[NeighborEntry]] = field(default_factory=dict)
    probe_scores: dict[tuple[int, int, float], float] = field(default_factory=dict)
    head_position: int = 0
    epoch: int = 0

    def memory_bytes(self) -> bytes:
        return np.ascontiguousarray(self.memories, dtype=np.float32).tobytes()

    def timestamp_bytes(self) -> bytes:
        return np.ascontiguousarray(self.timestamps, dtype=np.float64).tobytes()

    def node_state(self, node_id: int) -> NodeState:
        return NodeState(
            memory=np.array(self.memories[node_id], dtype=np.float32, copy=True),
            last_timestamp=float(self.timestamps[node_id]),
        )


@dataclass(frozen=True)
class Receipt:
    """Durable, idempotent receipt for a deletion request."""

    request_id: str
    status: str  # "deleted", "out_of_window", "not_found", "already_deleted", "expired", "conflict"
    event_ids: list[str]
    positions: list[int]
    epoch: int
    head: int
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "request_id": self.request_id,
            "status": self.status,
            "event_ids": list(self.event_ids),
            "epoch": int(self.epoch),
            "head": int(self.head),
        }
        if self.fallback_reason is not None:
            d["fallback_reason"] = self.fallback_reason
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class RepairMetrics:
    """Per-operation work, latency, and storage counters."""

    policy: str
    neural_updates: int = 0
    events_scanned: int = 0
    affected_nodes: int = 0
    states_reused: int = 0
    states_recomputed: int = 0
    fragments_reused: int = 0
    fragments_written: int = 0
    bytes_loaded: int = 0
    bytes_written: int = 0
    peak_transient_bytes: int = 0
    fallback_reason: str | None = None
    work_limit_exceeded: bool = False
    repaired_head_persisted: bool = True
    forward_scan_ms: float = 0.0
    reconstruct_ms: float = 0.0
    checkpoint_io_ms: float = 0.0
    commit_ms: float = 0.0


@dataclass(frozen=True)
class ServiceConfig:
    """Frozen configuration persisted in service_state and checked on restart."""

    model_id: str
    policy: str
    num_nodes: int
    memory_dim: int
    feature_dim: int
    horizon_h: int
    budget_b: int
    shard_size: int = 4
    checkpoint_interval: int = 20
    anchor_rollover_chunk: int = 10
    top_k: int = 5
    work_limit: int = 10000
    retry_ttl_epochs: int = 10000
    codec_version: int = CODEC_VERSION
    journal_index_enabled: bool = True
    block_size_l: int = 64
    provenance_budget_frac: float = 0.5
    query_edge_type: str = "all"
    block_codec: str = "json_v1"
    checkpoint_refresh: bool = False

    def __post_init__(self) -> None:
        if self.policy not in VALID_POLICIES:
            raise ValueError(f"Unknown policy: {self.policy}")
        if self.block_codec not in ("json_v1", "bin_v2"):
            raise ValueError(f"Unknown block_codec: {self.block_codec!r}")
        if self.num_nodes <= 0:
            raise ValueError("num_nodes must be positive")
        if self.memory_dim <= 0:
            raise ValueError("memory_dim must be positive")
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self.horizon_h <= 0:
            raise ValueError("horizon_h must be positive")
        if self.budget_b < 0:
            raise ValueError("budget_b must be non-negative")
        if self.shard_size <= 0:
            raise ValueError("shard_size must be positive")
        if self.block_size_l <= 0:
            raise ValueError("block_size_l must be positive")
        if not (0.0 <= float(self.provenance_budget_frac) <= 1.0):
            raise ValueError("provenance_budget_frac must be in [0.0, 1.0]")

    def num_shards(self) -> int:
        return (self.num_nodes + self.shard_size - 1) // self.shard_size

    def shard_of(self, node_id: int) -> int:
        return node_id // self.shard_size

    def shard_bounds(self, shard_id: int) -> tuple[int, int]:
        start = shard_id * self.shard_size
        end = min(self.num_nodes, start + self.shard_size)
        return start, end

    def config_hash(self) -> str:
        payload = {
            "model_id": self.model_id,
            "policy": self.policy,
            "num_nodes": self.num_nodes,
            "memory_dim": self.memory_dim,
            "feature_dim": self.feature_dim,
            "horizon_h": self.horizon_h,
            "budget_b": self.budget_b,
            "shard_size": self.shard_size,
            "checkpoint_interval": self.checkpoint_interval,
            "anchor_rollover_chunk": self.anchor_rollover_chunk,
            "top_k": self.top_k,
            "work_limit": self.work_limit,
            "journal_index_enabled": self.journal_index_enabled,
            "codec_version": self.codec_version,
        }
        if self.checkpoint_refresh:
            payload["checkpoint_refresh"] = True
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


class TransitionKernel(Protocol):
    """Pure serving transition and link-scoring interface."""

    model_id: str
    memory_dim: int
    feature_dim: int

    def transition(
        self,
        event: Event,
        pre_src: NodeState,
        pre_dst: NodeState,
    ) -> tuple[NodeState, NodeState]:
        """Compute updated (src_state, dst_state) strictly from pre-event states."""
        ...

    def score(
        self,
        src_state: NodeState,
        dst_state: NodeState,
        src_neighbors: list[NeighborEntry],
        dst_neighbors: list[NeighborEntry],
        query_timestamp: float,
    ) -> float:
        """Compute deterministic link score without mutating serving state."""
        ...


def fingerprint_targets(event_ids: list[str]) -> str:
    """Canonical SHA-256 fingerprint for idempotent request matching."""
    canonical = sorted(str(eid) for eid in event_ids)
    raw = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def receipt_logical_bytes(
    request_id: str,
    target_fingerprint: str,
    positions_json: str,
    event_ids_json: str,
    status: str,
    fallback_reason: str | None,
) -> int:
    return (
        RECEIPT_FIXED_BYTES
        + len(request_id.encode("utf-8"))
        + len(target_fingerprint.encode("utf-8"))
        + len(positions_json.encode("utf-8"))
        + len(event_ids_json.encode("utf-8"))
        + len(status.encode("utf-8"))
        + (len(fallback_reason.encode("utf-8")) if fallback_reason else 0)
    )


def event_logical_bytes(event: Event) -> int:
    return 40 + len(event.event_id.encode("utf-8")) + event.features.nbytes
