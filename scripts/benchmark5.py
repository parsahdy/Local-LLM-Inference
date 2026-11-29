# Benchmark 5: same prompt, temperature 0, seed 42, max output 128 tokens,
# prompt cache disabled, 5 runs

import csv
import json
import time
import statistics

from pathlib import Path
from datetime import datetime

import requests


URL = "http://127.0.0.1:8080/v1/chat/completions"

RUNS = 5

PROMPT = (
    "Explain how an HTTP server works in simple terms."
)

PAYLOAD = {
    "messages": [
        {
            "role": "user",
            "content": PROMPT
        }
    ],
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 128,
    "stream": True,
    "stream_options": {
        "include_usage": True
    }
}

RESULTS_DIR = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "results"
)


def run_benchmark(run_number):

    start_time = time.perf_counter()

    first_token_time = None
    finish_reason = None

    usage = None
    server_timings = None

    with requests.post(
        URL,
        json=PAYLOAD,
        stream=True,
        timeout=(10, 180)
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):

            if not line or not line.startswith("data: "):
                continue

            data = line[6:]

            if data == "[DONE]":
                break

            chunk = json.loads(data)

            if chunk.get("usage") is not None:
                usage = chunk["usage"]

            if chunk.get("timings") is not None:
                server_timings = chunk["timings"]

            choices = chunk.get("choices", [])

            if not choices:
                continue

            choice = choices[0]

            content = choice.get("delta", {}).get("content") or ""

            if content and first_token_time is None:
                first_token_time = time.perf_counter()

            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

    end_time = time.perf_counter()

    total_time = end_time - start_time

    ttft = None
    generation_time = None

    if first_token_time is not None:

        ttft = first_token_time - start_time

        generation_time = end_time - first_token_time

    prompt_tokens = None
    completion_tokens = None

    if usage:

        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")

    # Server timing information

    prompt_n = None
    cache_n = None
    predicted_n = None

    prompt_eval_ms = None
    prompt_eval_tps = None

    generation_ms = None
    server_tps = None

    if server_timings:

        prompt_n = server_timings.get("prompt_n")
        cache_n = server_timings.get("cache_n")
        predicted_n = server_timings.get("predicted_n")

        prompt_eval_ms = server_timings.get("prompt_ms")
        prompt_eval_tps = server_timings.get("prompt_per_second")

        generation_ms = server_timings.get("predicted_ms")
        server_tps = server_timings.get("predicted_per_second")

    # Calculate total prompt tokens from server timings

    prompt_total_from_timings = None

    if prompt_n is not None and cache_n is not None:

        prompt_total_from_timings = prompt_n + cache_n

    # Calculate cache reuse percentage

    cache_hit_ratio = None

    if (
        prompt_total_from_timings is not None
        and prompt_total_from_timings > 0
    ):

        cache_hit_ratio = (
            cache_n / prompt_total_from_timings
        ) * 100

    # Client-side generation speed

    client_tps = None

    if (
        completion_tokens is not None
        and generation_time is not None
        and generation_time > 0
    ):

        client_tps = completion_tokens / generation_time

    return {
        "run": run_number,

        "ttft": ttft,
        "total_time": total_time,
        "generation_time": generation_time,

        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,

        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prompt_total_from_timings": prompt_total_from_timings,
        "cache_hit_ratio": cache_hit_ratio,

        "prompt_eval_ms": prompt_eval_ms,
        "prompt_eval_tps": prompt_eval_tps,

        "predicted_n": predicted_n,
        "generation_ms": generation_ms,

        "client_tps": client_tps,
        "server_tps": server_tps,

        "raw_timings": json.dumps(
            server_timings,
            ensure_ascii=False
        ) if server_timings else None,

        "finish_reason": finish_reason
    }


def save_results(results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file_path = RESULTS_DIR / f"benchmark5_{timestamp}.csv"

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    return file_path


def print_report(results):

    print("\n" + "=" * 55)
    print("BENCHMARK 5 - CACHE DISABLED")
    print("=" * 55)

    metrics = [
        ("TTFT", "ttft"),
        ("Total Time", "total_time"),
        ("Generation Time", "generation_time"),
        ("Prompt Evaluation Time", "prompt_eval_ms"),
        ("Prompt Evaluation TPS", "prompt_eval_tps"),
        ("Client TPS", "client_tps"),
        ("Server TPS", "server_tps"),
        ("Cache Hit Ratio (%)", "cache_hit_ratio")
    ]

    for label, key in metrics:

        values = [
            row[key]
            for row in results
            if row[key] is not None
        ]

        if not values:
            print(f"\n{label}: No data")
            continue

        print(f"\n{label}")
        print(f"  Average: {statistics.mean(values):.3f}")
        print(f"  Median:  {statistics.median(values):.3f}")

    print("\nIndividual Runs")

    for row in results:

        print(
            f"Run {row['run']}: "
            f"TTFT={row['ttft']:.3f}s | "
            f"Prompt={row['prompt_tokens']} | "
            f"Evaluated={row['prompt_n']} | "
            f"Cached={row['cache_n']} | "
            f"Cache Hit={row['cache_hit_ratio']:.1f}% | "
            f"Generated={row['predicted_n']} | "
            f"Server TPS={row['server_tps']}"
        )

    print("=" * 55)


def main():

    print("=" * 55)
    print("LLAMA.CPP BENCHMARK 5")
    print("Same Prompt - Cache Disabled")
    print("=" * 55)

    results = []

    for run_number in range(1, RUNS + 1):

        print(f"\nRunning benchmark {run_number}/{RUNS}...")

        result = run_benchmark(run_number)

        results.append(result)

        print(
            f"Completed | "
            f"TTFT: {result['ttft']:.3f}s | "
            f"Evaluated: {result['prompt_n']} | "
            f"Cached: {result['cache_n']} | "
            f"Server TPS: {result['server_tps']}"
        )

    print_report(results)

    file_path = save_results(results)

    print(f"\nResults saved to:\n{file_path}")


if __name__ == "__main__":
    main()