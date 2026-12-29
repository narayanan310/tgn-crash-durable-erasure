"""CLI entry point for demo, training, ingestion, prediction, deletion, recovery, and status."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from erasure.demo import format_demo_output, run_demo
from erasure.service import ErasureService
from erasure.tgn import (
    DatasetUnavailableError,
    FrozenTGNKernel,
    generate_synthetic_dataset,
    load_real_dataset,
    train_and_freeze_tgn,
)
from erasure.toy import ToyKernel
from erasure.types import RequestConflictError, ServiceConfig


def _load_kernel(model_path: str | None) -> ToyKernel | FrozenTGNKernel:
    if model_path is None:
        return ToyKernel()
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")
    return FrozenTGNKernel.load(p)


def cmd_demo(args: argparse.Namespace) -> int:
    summary = run_demo(db_path=args.db, policy=args.policy)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_demo_output(summary))
    ok = (
        summary["unsafe_control"]["resurrected"]
        and summary["transactional_recovery"]["killed_after_commit_before_reply"]
        and summary["transactional_recovery"]["after_restart_exact_match_oracle"]
    )
    return 0 if ok else 1


def cmd_train(args: argparse.Namespace) -> int:
    try:
        if args.dataset in ("wikipedia", "mooc"):
            ds = load_real_dataset(
                args.dataset,
                data_dir=args.data_dir,
                max_events=args.max_events,
                feature_dim=args.feature_dim,
                seed=args.seed,
            )
        else:
            ds = generate_synthetic_dataset(
                kind=args.dataset,
                num_nodes=args.num_nodes,
                num_events=args.max_events,
                feature_dim=args.feature_dim,
                seed=args.seed,
            )
    except DatasetUnavailableError as exc:
        print(json.dumps({"status": "dataset_unavailable", "error": str(exc)}, indent=2))
        return 2

    kernel, summary = train_and_freeze_tgn(
        dataset_name=ds.name,
        train_events=ds.train_events,
        val_events=ds.val_events,
        num_nodes=ds.num_nodes,
        feature_dim=ds.feature_dim,
        memory_dim=args.memory_dim,
        epochs=args.epochs,
        seed=args.seed,
    )
    out_path = Path(args.output) if args.output else Path(f"run/models/{ds.name}_s{args.seed}.pt")
    kernel.save(out_path)
    payload = {
        "model_path": str(out_path),
        "model_id": summary.model_id,
        "dataset": summary.dataset,
        "is_synthetic": ds.is_synthetic,
        "source_description": ds.source_description,
        "excluded_self_loops": ds.excluded_self_loops,
        "seed": summary.seed,
        "epochs": summary.epochs,
        "train_events": summary.train_events,
        "val_events": summary.val_events,
        "final_train_loss": round(summary.final_train_loss, 6),
        "val_ap": round(summary.val_ap, 6),
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    kernel = _load_kernel(args.model)
    cfg = ServiceConfig(
        model_id=kernel.model_id,
        policy=args.policy,
        num_nodes=args.num_nodes,
        memory_dim=kernel.memory_dim,
        feature_dim=kernel.feature_dim,
        horizon_h=args.horizon,
        budget_b=args.budget,
        shard_size=args.shard_size,
        checkpoint_interval=args.checkpoint_interval,
        anchor_rollover_chunk=args.anchor_chunk,
        top_k=args.top_k,
        work_limit=args.work_limit,
    )
    svc, rec = ErasureService.create_or_open(args.db, kernel, cfg)
    out = {
        "db": str(args.db),
        "model_id": cfg.model_id,
        "policy": cfg.policy,
        "head": rec.head_position,
        "epoch": rec.active_epoch,
        "anchor_cut": rec.anchor_cut,
        "budget": svc.budget_breakdown().to_dict(),
    }
    svc.close()
    print(json.dumps(out, indent=2))
    return 0


def _open_existing(db_path: str, model_path: str | None) -> ErasureService:
    from erasure.store import SQLiteStore

    store = SQLiteStore(db_path)
    st = store.get_service_state()
    store.close()
    kernel = _load_kernel(model_path)
    cfg = ServiceConfig(
        model_id=st.model_id,
        policy=st.policy,
        num_nodes=st.num_nodes,
        memory_dim=st.memory_dim,
        feature_dim=kernel.feature_dim,
        horizon_h=st.horizon_h,
        budget_b=st.budget_b,
        shard_size=st.shard_size,
        checkpoint_interval=st.checkpoint_interval,
        anchor_rollover_chunk=st.anchor_rollover_chunk,
        top_k=st.top_k,
        work_limit=st.work_limit,
        retry_ttl_epochs=st.retry_ttl_epochs,
        codec_version=st.codec_version,
        journal_index_enabled=st.journal_index_enabled,
    )
    svc, _ = ErasureService.create_or_open(db_path, kernel, cfg)
    return svc


def cmd_ingest(args: argparse.Namespace) -> int:
    svc = _open_existing(args.db, args.model)
    feat = np.array([float(x) for x in args.features.split(",")], dtype=np.float32)
    ev = svc.append(
        event_id=args.event_id,
        timestamp=args.timestamp,
        source=args.source,
        destination=args.destination,
        features=feat,
    )
    out = {
        "position": ev.position,
        "event_id": ev.event_id,
        "head": svc.head_position,
        "epoch": svc.active_epoch,
        "anchor_cut": svc.anchor_cut,
    }
    svc.close()
    print(json.dumps(out))
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    svc = _open_existing(args.db, args.model)
    try:
        res = svc.delete(args.request_id, args.event_ids)
        print(res.receipt.to_json())
        return 0
    except RequestConflictError as exc:
        print(
            json.dumps(
                {
                    "request_id": args.request_id,
                    "status": "conflict",
                    "error": str(exc),
                }
            )
        )
        return 3
    finally:
        svc.close()


def cmd_predict(args: argparse.Namespace) -> int:
    svc = _open_existing(args.db, args.model)
    score = svc.predict(args.source, args.destination, args.timestamp)
    out = {
        "source": args.source,
        "destination": args.destination,
        "timestamp": args.timestamp,
        "score": score,
        "head": svc.head_position,
        "epoch": svc.active_epoch,
    }
    svc.close()
    print(json.dumps(out))
    return 0


def cmd_recover(args: argparse.Namespace) -> int:
    svc = _open_existing(args.db, args.model)
    rec = svc.last_recovery
    out = {
        "head": rec.head_position,
        "epoch": rec.active_epoch,
        "anchor_cut": rec.anchor_cut,
        "loaded_cut": rec.loaded_cut,
        "replayed_events": rec.replayed_events,
        "used_replay_fallback": rec.used_replay_fallback,
        "recovery_latency_ms": round(rec.recovery_latency_ms, 4),
        "budget": svc.budget_breakdown().to_dict(),
    }
    svc.close()
    print(json.dumps(out, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    svc = _open_existing(args.db, args.model)
    st = svc.store.get_service_state()
    out = {
        "model_id": st.model_id,
        "policy": st.policy,
        "head": st.head_position,
        "epoch": st.active_epoch,
        "anchor_cut": st.anchor_cut,
        "horizon_h": st.horizon_h,
        "replay_on_restart": st.replay_on_restart,
        "wal_mode": svc.store.journal_mode,
        "synchronous": svc.store.synchronous_level,
        "budget": svc.budget_breakdown().to_dict(),
    }
    svc.close()
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="erasure.cli",
        description="Exact Event Erasure in Temporal Graph Networks Under a Fixed Storage Budget",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run resurrection + crash-safe recovery vertical slice")
    p_demo.add_argument("--db", default="run/demo.sqlite", help="SQLite DB path for safe recovery arm")
    p_demo.add_argument(
        "--policy",
        default="sparse_selective",
        choices=[
            "periodic_replay",
            "sparse_selective",
            "sparse_selective_value",
            "sparse_replay",
            "dense_journal",
            "suffix_replay",
            "provenance_blocks",
            "provenance_blocks_noreuse",
        ],
    )
    p_demo.add_argument("--json", action="store_true")
    p_demo.set_defaults(func=cmd_demo)

    p_train = sub.add_parser("train", help="Train and freeze a deterministic CPU TGN model")
    p_train.add_argument(
        "--dataset",
        default="wiki_like",
        help="Dataset name: wikipedia, mooc, wiki_like, mooc_like, sparse_components, hub_heavy",
    )
    p_train.add_argument("--data-dir", default="data")
    p_train.add_argument("--seed", type=int, default=17)
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--num-nodes", type=int, default=48)
    p_train.add_argument("--max-events", type=int, default=420)
    p_train.add_argument("--feature-dim", type=int, default=8)
    p_train.add_argument("--memory-dim", type=int, default=16)
    p_train.add_argument("--output", default=None)
    p_train.set_defaults(func=cmd_train)

    p_init = sub.add_parser("init", help="Initialize a persistent service SQLite store")
    p_init.add_argument("--db", required=True)
    p_init.add_argument("--model", default=None)
    p_init.add_argument(
        "--policy",
        default="sparse_selective",
        choices=[
            "periodic_replay",
            "sparse_selective",
            "sparse_selective_value",
            "sparse_replay",
            "dense_journal",
            "suffix_replay",
            "provenance_blocks",
            "provenance_blocks_noreuse",
        ],
    )
    p_init.add_argument("--num-nodes", type=int, default=6)
    p_init.add_argument("--horizon", type=int, default=100)
    p_init.add_argument("--budget", type=int, default=131072)
    p_init.add_argument("--shard-size", type=int, default=4)
    p_init.add_argument("--checkpoint-interval", type=int, default=20)
    p_init.add_argument("--anchor-chunk", type=int, default=10)
    p_init.add_argument("--top-k", type=int, default=5)
    p_init.add_argument("--work-limit", type=int, default=10000)
    p_init.set_defaults(func=cmd_init)

    p_ing = sub.add_parser("ingest", help="Append one interaction to the stream")
    p_ing.add_argument("--db", required=True)
    p_ing.add_argument("--model", default=None)
    p_ing.add_argument("--event-id", default=None)
    p_ing.add_argument("--timestamp", type=float, required=True)
    p_ing.add_argument("--source", type=int, required=True)
    p_ing.add_argument("--destination", type=int, required=True)
    p_ing.add_argument("--features", required=True, help="Comma-separated float32 values")
    p_ing.set_defaults(func=cmd_ingest)

    p_del = sub.add_parser("delete", help="Delete one or more post-deployment events atomically")
    p_del.add_argument("--db", required=True)
    p_del.add_argument("--model", default=None)
    p_del.add_argument("--request-id", required=True)
    p_del.add_argument("--event-ids", nargs="+", required=True)
    p_del.set_defaults(func=cmd_delete)

    p_pred = sub.add_parser("predict", help="Score a candidate interaction pair")
    p_pred.add_argument("--db", required=True)
    p_pred.add_argument("--model", default=None)
    p_pred.add_argument("--source", type=int, required=True)
    p_pred.add_argument("--destination", type=int, required=True)
    p_pred.add_argument("--timestamp", type=float, required=True)
    p_pred.set_defaults(func=cmd_predict)

    p_rec = sub.add_parser("recover", help="Open DB and run startup recovery")
    p_rec.add_argument("--db", required=True)
    p_rec.add_argument("--model", default=None)
    p_rec.set_defaults(func=cmd_recover)

    p_st = sub.add_parser("status", help="Inspect durable service state and byte breakdown")
    p_st.add_argument("--db", required=True)
    p_st.add_argument("--model", default=None)
    p_st.set_defaults(func=cmd_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
