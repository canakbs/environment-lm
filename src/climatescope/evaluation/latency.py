"""Phase 10 CPU & GPU inference latency and throughput benchmarking.

Measures real batched inference performance on the ClimateScope test corpus
(or a provided text sample) with proper warmup, CUDA synchronization, and
multi-repeat averaging. Results are upserted into commit-safe JSON under
`reports/diagnostics/latency_<device>.json`.

Usage:
    python -m climatescope.evaluation.latency \
        --model-type hf_checkpoint \
        --experiment-key E3 \
        --run-tag lr_3e-5_maxlen_256 \
        --model-path artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model \
        --max-length 256 \
        --batch-size 16 \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from climatescope.data.splits import load_split_dataframes
from climatescope.evaluation.benchmark import resolve_experiment_identity
from climatescope.training._transformer_utils import ensure_fp32_model, get_git_commit_hash
from climatescope.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger(__name__)


def _dir_or_file_size_mb(path: Path) -> float | None:
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    if path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total / (1024 * 1024), 2)
    return None


def _hardware_metadata(device: str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        meta["gpu_name"] = torch.cuda.get_device_name(0)
        meta["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
        )
    return meta


def measure_sklearn_latency(
    texts: list[str],
    model_path: Path,
    n_repeats: int = 5,
) -> dict[str, Any]:
    """Measure CPU inference latency and throughput for a scikit-learn pipeline."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Sklearn model artifact not found: {model_path}")
    loaded = joblib.load(model_path)
    pipeline = loaded["pipeline"] if isinstance(loaded, dict) and "pipeline" in loaded else loaded

    # Warmup pass
    _ = pipeline.predict_proba(texts[: min(32, len(texts))])

    run_times: list[float] = []
    for _ in range(max(1, n_repeats)):
        t0 = time.perf_counter()
        _ = pipeline.predict_proba(texts)
        run_times.append(max(1e-6, time.perf_counter() - t0))

    mean_s = float(np.mean(run_times))
    std_s = float(np.std(run_times, ddof=1)) if len(run_times) > 1 else 0.0
    n_texts = len(texts)
    throughput = n_texts / mean_s
    ms_per_para = (mean_s * 1000.0) / max(1, n_texts)

    return {
        "n_paragraphs": n_texts,
        "batch_size": n_texts,
        "max_length": None,
        "n_repeats": n_repeats,
        "num_parameters": None,
        "model_size_mb": _dir_or_file_size_mb(model_path),
        "mean_total_seconds": round(mean_s, 4),
        "std_total_seconds": round(std_s, 4),
        "ms_per_paragraph": round(ms_per_para, 4),
        "batch_p50_ms": round(float(np.percentile(run_times, 50)) * 1000.0, 3),
        "batch_p95_ms": round(float(np.percentile(run_times, 95)) * 1000.0, 3),
        "throughput_para_per_sec": round(throughput, 2),
        "est_500_para_report_seconds": round(500.0 / max(1e-6, throughput), 2),
    }


def measure_hf_latency(
    texts: list[str],
    model_name_or_path: str | Path,
    max_length: int = 512,
    batch_size: int = 16,
    device: str = "cpu",
    warmup_batches: int = 2,
    n_repeats: int = 3,
) -> dict[str, Any]:
    """Measure FP32 dynamic-padding latency and throughput for a Transformer classifier."""
    model_ref = str(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    model = AutoModelForSequenceClassification.from_pretrained(model_ref)
    ensure_fp32_model(model)
    model.to(device)
    model.eval()

    num_params = int(sum(p.numel() for p in model.parameters()))
    size_mb = _dir_or_file_size_mb(Path(model_ref)) if Path(model_ref).exists() else None
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()

    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

    # Warmup
    with torch.no_grad():
        for batch in batches[: max(1, min(warmup_batches, len(batches)))]:
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            _ = model(**enc).logits
    if is_cuda:
        torch.cuda.synchronize()

    run_times: list[float] = []
    batch_times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(max(1, n_repeats)):
            if is_cuda:
                torch.cuda.synchronize()
            run_t0 = time.perf_counter()
            for batch in batches:
                if is_cuda:
                    torch.cuda.synchronize()
                b_t0 = time.perf_counter()
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                _ = model(**enc).logits
                if is_cuda:
                    torch.cuda.synchronize()
                batch_times_ms.append((time.perf_counter() - b_t0) * 1000.0)
            if is_cuda:
                torch.cuda.synchronize()
            run_times.append(max(1e-6, time.perf_counter() - run_t0))

    mean_s = float(np.mean(run_times))
    std_s = float(np.std(run_times, ddof=1)) if len(run_times) > 1 else 0.0
    n_texts = len(texts)
    throughput = n_texts / mean_s
    ms_per_para = (mean_s * 1000.0) / max(1, n_texts)

    return {
        "n_paragraphs": n_texts,
        "batch_size": batch_size,
        "max_length": max_length,
        "n_repeats": n_repeats,
        "num_parameters": num_params,
        "model_size_mb": size_mb,
        "mean_total_seconds": round(mean_s, 4),
        "std_total_seconds": round(std_s, 4),
        "ms_per_paragraph": round(ms_per_para, 3),
        "batch_p50_ms": round(float(np.percentile(batch_times_ms, 50)), 2),
        "batch_p95_ms": round(float(np.percentile(batch_times_ms, 95)), 2),
        "throughput_para_per_sec": round(throughput, 2),
        "est_500_para_report_seconds": round(500.0 / max(1e-6, throughput), 2),
    }


def upsert_latency_record(output_json: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Upsert a latency benchmark record into `latency_<device>.json`."""
    existing_records: list[dict[str, Any]] = []
    if output_json.is_file():
        try:
            loaded = json.loads(output_json.read_text(encoding="utf-8"))
            existing_records = list(loaded.get("benchmarks", []))
        except Exception:
            existing_records = []

    key = (
        str(record["benchmark_experiment_id"]),
        str(record["device"]),
        str(record.get("max_length")),
        str(record.get("batch_size")),
    )
    updated: list[dict[str, Any]] = []
    replaced = False
    for item in existing_records:
        item_key = (
            str(item.get("benchmark_experiment_id")),
            str(item.get("device")),
            str(item.get("max_length")),
            str(item.get("batch_size")),
        )
        if item_key == key:
            updated.append(record)
            replaced = True
        else:
            updated.append(item)
    if not replaced:
        updated.append(record)

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": record["device"],
        "hardware": record["hardware"],
        "benchmarks": updated,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_latency_benchmark(
    *,
    model_type: str,
    model_path: str | Path | None = None,
    experiment_key: str | None = None,
    run_tag: str | None = None,
    max_length: int = 512,
    batch_size: int = 16,
    device: str | None = None,
    split: str = "test",
    n_repeats: int = 3,
    warmup_batches: int = 2,
    seed: int = 42,
    labels_csv: str | Path | None = None,
    splits_json: str | Path | None = None,
    output_json: str | Path | None = None,
    data_config_path: str | Path = "configs/data.yaml",
    dapt_config_path: str | Path = "configs/dapt_distilroberta.yaml",
) -> dict[str, Any]:
    """Run latency benchmark for one model and persist into diagnostics JSON."""
    set_seed(seed)
    d_cfg = load_config(data_config_path)
    dapt_cfg = load_config(dapt_config_path)

    resolved_device = (
        "cpu"
        if model_type == "sklearn"
        else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
    )
    if resolved_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")

    exp_id, bench_exp_id, model_name = resolve_experiment_identity(
        model_type=model_type,
        experiment_key=experiment_key,
        run_tag=run_tag,
        model_path=str(model_path) if model_path is not None else None,
        dapt_config=dapt_cfg,
    )

    frames = load_split_dataframes(
        labels_csv=resolve_path(labels_csv or d_cfg["paths"]["annotations_csv"]),
        splits_json=resolve_path(splits_json or d_cfg["paths"]["splits_json"]),
    )
    if split not in frames:
        raise ValueError(f"Unknown split '{split}'. Expected one of {sorted(frames)}.")
    texts = frames[split]["text"].astype(str).tolist()

    if model_type == "sklearn":
        artifact_path = resolve_path(
            model_path or (Path(d_cfg["paths"]["artifacts_dir"]) / "E1_tfidf_logreg" / f"seed_{seed}" / "model.joblib")
        )
        metrics = measure_sklearn_latency(texts, artifact_path, n_repeats=max(3, n_repeats))
    elif model_type == "hf_zeroshot":
        model_ref = str(model_path or "climatebert/distilroberta-base-climate-detector")
        metrics = measure_hf_latency(
            texts=texts,
            model_name_or_path=model_ref,
            max_length=max_length,
            batch_size=batch_size,
            device=resolved_device,
            warmup_batches=warmup_batches,
            n_repeats=n_repeats,
        )
    elif model_type == "hf_checkpoint":
        if model_path is None:
            raise ValueError("--model-path is required when model_type='hf_checkpoint'.")
        ckpt_path = resolve_path(model_path)
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")
        metrics = measure_hf_latency(
            texts=texts,
            model_name_or_path=ckpt_path,
            max_length=max_length,
            batch_size=batch_size,
            device=resolved_device,
            warmup_batches=warmup_batches,
            n_repeats=n_repeats,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    record: dict[str, Any] = {
        "experiment_id": exp_id,
        "benchmark_experiment_id": bench_exp_id,
        "model_name": model_name,
        "model_type": model_type,
        "split": split,
        "device": resolved_device,
        "git_commit": get_git_commit_hash(),
        "measured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": _hardware_metadata(resolved_device),
        **metrics,
    }

    diag_dir = resolve_path(d_cfg["paths"]["diagnostics_dir"])
    out_path = resolve_path(output_json) if output_json else (diag_dir / f"latency_{resolved_device}.json")
    upsert_latency_record(out_path, record)

    logger.info(
        "Latency [%s | %s | max_len=%s | bs=%d]: %.2f para/s (%.2f ms/para, 500-para est=%.1fs) -> %s",
        bench_exp_id,
        resolved_device,
        record.get("max_length"),
        record["batch_size"],
        record["throughput_para_per_sec"],
        record["ms_per_paragraph"],
        record["est_500_para_report_seconds"],
        out_path,
    )
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure CPU/GPU latency and throughput for ClimateScope models.")
    parser.add_argument("--model-type", type=str, required=True, choices=["sklearn", "hf_zeroshot", "hf_checkpoint"])
    parser.add_argument("--experiment-key", type=str, default=None)
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--n-repeats", type=int, default=3)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument("--dapt-config", type=str, default="configs/dapt_distilroberta.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_latency_benchmark(
        model_type=args.model_type,
        model_path=args.model_path,
        experiment_key=args.experiment_key,
        run_tag=args.run_tag,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=args.device,
        split=args.split,
        n_repeats=args.n_repeats,
        warmup_batches=args.warmup_batches,
        seed=args.seed,
        output_json=args.output_json,
        data_config_path=args.data_config,
        dapt_config_path=args.dapt_config,
    )


if __name__ == "__main__":
    main()
