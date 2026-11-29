# Sending the same prompt five times - Prompt Cache On

import csv
import json
import time
import statistics

from pathlib import Path
from datetime import datetime

import requests

# -----------------------------------
# Configuration
# -----------------------------------

URL = "http://127.0.0.1:8080/v1/chat/completions"

RUNS = 5

PAYLOAD = {
    "messages": [
        {
            "role": "user",
            "content": "Explain how an HTTP server works in simple terms."
        }
    ],
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 512,
    "stream": True,
    "stream_options": {
        "include_usage": True
    }
}


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


# -----------------------------------
# Single Benchmark Run
# ----------------------------------- 

def run_benchmark(run_number):

    start_time = time.perf_counter()

    first_token_time = None
    finish_reason = None

    usage = None
    server_timings = None

    content_parts = []

    print(f"\nRunning benchmark {run_number}/{RUNS}...")

    with requests.post(
        URL,
        json=PAYLOAD,
        stream=True,
        timeout=(10, 180)
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(decode_unicode=True):

            if not line:
                continue

            if not line.startswith("data: "):
                continue

            data = line[6:]

            if data == "[DONE]":
                break

            chunk = json.loads(data)

            # Extract token usage
            if chunk.get("usage") is not None:
                usage = chunk["usage"]

            # Extract server-side timings
            if chunk.get("timings") is not None:
                server_timings = chunk["timings"]

            choices = chunk.get("choices", [])

            if not choices:
                continue

            choice = choices[0]

            content = choice.get("delta", {}).get("content") or ""

            if content:

                if first_token_time is None:
                    first_token_time = time.perf_counter()

                content_parts.append(content)

            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

    end_time = time.perf_counter()

    # -----------------------------------
    # Calculate Metrics
    # -----------------------------------

    total_time = end_time - start_time

    if first_token_time is not None:

        ttft = first_token_time - start_time

        generation_time = end_time - first_token_time

    else:
        ttft = None
        generation_time = None

    prompt_tokens = None
    completion_tokens = None

    client_tps = None
    server_tps = None

    if usage:

        prompt_tokens = usage.get("prompt_tokens")

        completion_tokens = usage.get("completion_tokens")

        if (
            completion_tokens is not None
            and generation_time is not None
            and generation_time > 0
        ):

            client_tps = completion_tokens / generation_time

    if server_timings:

        server_tps = server_timings.get("predicted_per_second")

    result = {
        "run": run_number,
        "ttft": ttft,
        "total_time": total_time,
        "generation_time": generation_time,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "client_tps": client_tps,
        "server_tps": server_tps,
        "finish_reason": finish_reason
    }

    return result

# -----------------------------------
# Save Results to CSV
# -----------------------------------

def save_results(results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file_path = RESULTS_DIR / f"benchmark_{timestamp}.csv"

    fieldnames = results[0].keys()

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return file_path

# -----------------------------------
# Print Benchmark Report
# -----------------------------------

def print_report(results):

    print("\n" + "=" * 50)
    print("BENCHMARK REPORT")
    print("=" * 50)

    metrics = [
        ("TTFT", "ttft"),
        ("Total Time", "total_time"),
        ("Generation Time", "generation_time"),
        ("Client TPS", "client_tps"),
        ("Server TPS", "server_tps")
    ]

    for label, key in metrics:
        values = [
            result[key]
            for result in results
            if result[key] is not None
        ]

        if not values:
            print(f"{label}: No data")
            continue

        average = statistics.mean(values)

        median = statistics.median(values)

        print(f"\n{label}")
        print(f"  Average: {average:.3f}")
        print(f"  Median:  {median:.3f}")

    print("\n" + "-" * 50)

    print("Individual Runs")

    for result in results:

        print(
            f"Run {result['run']}: "
            f"TTFT={result['ttft']:.3f}s, "
            f"Server TPS={result['server_tps']}"
            if result["ttft"] is not None
            else f"Run {result['run']}: No content received"
        )

    print("=" * 50)


# -----------------------------------
# Main
# -----------------------------------

def main():

    print("=" * 50)
    print("LLAMA.CPP REPEATED BENCHMARK")
    print("=" * 50)

    results = []

    for run_number in range(1, RUNS + 1):

        result = run_benchmark(run_number)

        results.append(result)

        if result["ttft"] is not None:

            print(
                f"Completed | "
                f"TTFT: {result['ttft']:.3f}s | "
                f"Server TPS: {result['server_tps']}"
            )

        else:

            print("Completed | No content received")

    print_report(results)

    file_path = save_results(results)

    print(f"\nResults saved to:\n{file_path}")


if __name__ == "__main__":
    main()