# Send five different prompts - Prompt Cache On

import csv
import json
import time
import statistics

from pathlib import Path
from datetime import datetime

import requests


URL = "http://127.0.0.1:8080/v1/chat/completions"

PROMPTS = [
    "Explain how database indexing improves query performance in simple terms.",
    "Explain how HTTP requests and responses work in a web application.",
    "Explain how CPU cache improves the performance of computer programs.",
    "Explain how a message queue helps distributed applications communicate.",
    "Explain how memory management works in an operating system."
]

RESULTS_DIR = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "results"
)


def run_benchmark(run_number, prompt):

    start_time = time.perf_counter()

    first_token_time = None
    finish_reason = None

    usage = None
    server_timings = None

    with requests.post(
        URL,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 512,
            "stream": True,
            "stream_options": {
                "include_usage": True
            }
        },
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

    prompt_ms = None
    prompt_tps = None

    predicted_ms = None
    server_tps = None

    if server_timings:

        prompt_ms = server_timings.get("prompt_ms")
        prompt_tps = server_timings.get("prompt_per_second")

        predicted_ms = server_timings.get("predicted_ms")
        server_tps = server_timings.get("predicted_per_second")

    client_tps = None

    if (
        completion_tokens is not None
        and generation_time is not None
        and generation_time > 0
    ):

        client_tps = completion_tokens / generation_time

    return {
        "run": run_number,
        "prompt": prompt,
        "ttft": ttft,
        "total_time": total_time,
        "generation_time": generation_time,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_eval_ms": prompt_ms,
        "prompt_eval_tps": prompt_tps,
        "generation_ms": predicted_ms,
        "client_tps": client_tps,
        "server_tps": server_tps,
        "finish_reason": finish_reason
    }


def save_results(results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file_path = RESULTS_DIR / f"benchmark2_{timestamp}.csv"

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

    print("\n" + "=" * 50)
    print("BENCHMARK 2 REPORT - DIFFERENT PROMPTS")
    print("=" * 50)

    metrics = [
        ("TTFT", "ttft"),
        ("Total Time", "total_time"),
        ("Generation Time", "generation_time"),
        ("Prompt Evaluation Time (ms)", "prompt_eval_ms"),
        ("Prompt Evaluation TPS", "prompt_eval_tps"),
        ("Client TPS", "client_tps"),
        ("Server TPS", "server_tps")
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
            f"TTFT={row['ttft']:.3f}s, "
            f"Server TPS={row['server_tps']}"
        )

    print("=" * 50)


def main():

    print("=" * 50)
    print("LLAMA.CPP BENCHMARK 2")
    print("Different Prompts - Cache Enabled")
    print("=" * 50)

    results = []

    for index, prompt in enumerate(PROMPTS, start=1):

        print(f"\nRunning benchmark {index}/{len(PROMPTS)}...")

        result = run_benchmark(index, prompt)

        results.append(result)

        print(
            f"Completed | "
            f"TTFT: {result['ttft']:.3f}s | "
            f"Server TPS: {result['server_tps']}"
        )

    print_report(results)

    file_path = save_results(results)

    print(f"\nResults saved to:\n{file_path}")


if __name__ == "__main__":
    main()