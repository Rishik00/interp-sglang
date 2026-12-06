"""Shared experiment timing, memory, summaries, and activation comparisons."""

import statistics
from typing import Any


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.mean(float(row[key]) for row in rows)


def summarize(rows: list[dict[str, Any]], capture: bool) -> dict[str, float]:
    selected = [row for row in rows if row["capture"] is capture]
    keys = (
        "ttft_seconds",
        "prefill_tokens_per_second",
        "decode_tokens_per_second",
        "generation_seconds",
        "drain_seconds",
        "end_to_end_tokens_per_second",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "peak_driver_used_bytes",
    )
    return {key: mean(selected, key) for key in keys}


def memory_snapshot() -> dict[str, int]:
    import torch

    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "driver_free_bytes": free,
        "driver_used_bytes": total - free,
        "driver_total_bytes": total,
    }


def median(rows: list[dict[str, Any]], key: str) -> float | None:
    if not rows:
        raise ValueError(f"Cannot summarize {key}: no benchmark rows")
    values = [float(row[key]) for row in rows if row[key] is not None]
    return statistics.median(values) if values else None


def summarize_medians(rows: list[dict[str, Any]], capture: bool) -> dict[str, float | None]:
    selected = [row for row in rows if row["capture"] is capture]
    keys = (
        "ttft_seconds",
        "prefill_tokens_per_second",
        "decode_tokens_per_second",
        "generation_seconds",
        "drain_seconds",
        "end_to_end_tokens_per_second",
        "peak_driver_used_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    )
    return {key: median(selected, key) for key in keys}


def compare_activations(actual, expected, thresholds: dict[str, float]) -> dict[str, Any]:
    """Use FP64 reductions on drained CPU tensors for stable error metrics."""
    import torch
    import torch.nn.functional as F

    actual, expected = actual.double(), expected.double()
    if actual.shape != expected.shape:
        raise ValueError(f"Activation shapes differ: {actual.shape} != {expected.shape}")
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    nonzero = bool(actual.norm() > 0 and actual.std() > 0)
    difference = actual - expected
    relative_l2 = float(difference.norm() / expected.norm().clamp_min(1e-12))
    cosine = float(F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0))
    token_cosine = float(F.cosine_similarity(actual, expected, dim=-1).min())
    return {
        "finite": finite,
        "nonzero": nonzero,
        "relative_l2": relative_l2,
        "cosine": cosine,
        "minimum_token_cosine": token_cosine,
        "max_absolute_error": float(difference.abs().max()),
        "passed": (
            finite
            and nonzero
            and relative_l2 <= thresholds["relative_l2_max"]
            and cosine >= thresholds["cosine_min"]
            and token_cosine >= thresholds["minimum_token_cosine_min"]
        ),
    }


def decode_request_timing(request_id, input_tokens, token_receipt_seconds):
    """Host-observed latency from job submission, and first-to-last token speed."""
    count = len(token_receipt_seconds)
    if not count:
        raise ValueError("Request has no sampled tokens to time")
    first, last = token_receipt_seconds[0], token_receipt_seconds[-1]
    decode_seconds = last - first
    if first < 0 or any(b < a for a, b in zip(token_receipt_seconds, token_receipt_seconds[1:])):
        raise ValueError("Token receipt times must be nonnegative and ordered")
    # The first token comes from prefill; only subsequent tokens count as decode.
    return {
        "request_id": request_id,
        "input_tokens": input_tokens,
        "sampled_tokens": count,
        "time_to_first_token_seconds": first,
        "completion_seconds": last,
        "end_to_end_tokens_per_second": count / last if last > 0 else None,
        "decode_seconds": decode_seconds,
        "decode_tokens_per_second": (count - 1) / decode_seconds if decode_seconds > 0 else None,
        "mean_inter_token_ms": 1000 * decode_seconds / (count - 1) if count > 1 else None,
        "token_receipt_seconds": token_receipt_seconds,
    }


def generation_request_timing(input_tokens, token_receipt_seconds, generation_seconds, drain_seconds=0):
    """Shared batch-one metrics from host token receipts; no tokenization or model loading.

    Input/TTFT is an effective input rate, not GPU-only prefill throughput.
    Decode excludes the first sampled token; total time includes capture draining.
    """
    import math

    times = [generation_seconds, drain_seconds, *token_receipt_seconds]
    if input_tokens < 1 or not all(math.isfinite(value) for value in times):
        raise ValueError("Token counts must be positive and timings finite")
    if drain_seconds < 0 or generation_seconds <= 0:
        raise ValueError("Generation must take positive time and drain time cannot be negative")
    timing = decode_request_timing(0, input_tokens, token_receipt_seconds)
    if generation_seconds < timing["completion_seconds"]:
        raise ValueError("Generation cannot finish before the last token")
    first = timing["time_to_first_token_seconds"]
    total = generation_seconds + drain_seconds
    return {
        **timing,
        "ttft_seconds": first,
        "effective_prefill_tokens_per_second": input_tokens / first if first > 0 else None,
        "generation_seconds": generation_seconds,
        "drain_seconds": drain_seconds,
        "total_seconds": total,
        "output_tokens_per_second": timing["sampled_tokens"] / total,
        "input_output_tokens_per_second": (input_tokens + timing["sampled_tokens"]) / total,
    }


def measure_decode_generation(llm, prompt_ids, sampling):
    """Measure the whole job, including terminal capture and synchronous CPU flushes."""
    import time

    import torch

    sampled = [[] for _ in prompt_ids]
    receipts = [[] for _ in prompt_ids]
    finishes = {}
    original_callback = llm.send_result

    def record_result(messages):
        # The scheduler has synchronized sampled IDs before calling this callback.
        # One timestamp per batch avoids attributing Python iteration to requests.
        received = time.perf_counter() - started
        for message in messages:
            sampled[message.uid].append(int(message.next_token))
            receipts[message.uid].append(received)
            if message.finished:
                finishes[message.uid] = (
                    "eos"
                    if message.next_token == llm.eos_token_id and not sampling.ignore_eos
                    else "length"
                )
        original_callback(messages)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    llm.send_result = record_result
    started = time.perf_counter()
    try:
        outputs = llm.generate(prompt_ids, sampling)
        torch.cuda.synchronize()
    finally:
        llm.send_result = original_callback
    elapsed = time.perf_counter() - started
    return {
        "seconds": elapsed,
        "sampled_token_ids": sampled,
        "outputs": outputs,
        "finish_reasons": finishes,
        "sampled_tokens": sum(map(len, sampled)),
        "tokens_per_second": sum(map(len, sampled)) / elapsed,
        "request_timings": [
            decode_request_timing(uid, len(ids), receipts[uid])
            for uid, ids in enumerate(prompt_ids)
        ],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
