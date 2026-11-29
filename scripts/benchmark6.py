import argparse
import csv
import json
import time
import statistics

from pathlib import Path
from datetime import datetime

import requests


URL = "http://127.0.0.1:8080/v1/chat/completions"

RUNS = 5

SCENARIOS = {
    "A": {
        "name": "25% Shared Prefix",
        "shared_blocks": 1
    },
    "B": {
        "name": "50% Shared Prefix",
        "shared_blocks": 2
    },
    "C": {
        "name": "75% Shared Prefix",
        "shared_blocks": 3
    }
}
 
SHARED_BLOCKS = [
    """
    An HTTP server receives requests from clients and processes them.
    It listens for incoming network connections and waits for requests.
    When a client sends a request, the server reads the requested method,
    path, headers, and optional body. It then determines which resource
    or operation the client is asking for.
    """,

    """
    The server processes the request using its application logic.
    This may involve reading data from a database, checking permissions,
    validating input, or executing business rules. The application
    determines what information should be returned to the client.
    """,

    """
    After processing the request, the server prepares an HTTP response.
    The response usually contains a status code, response headers,
    and sometimes a response body. The server sends this response
    back through the network connection to the client.
    """
]


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="LLama.cpp Prompt Cache Benchmark 6"
    )

    parser.add_argument(
        "command",
        choices=["SCENARIO"],
        help="Benchmark configuration command"
    )

    parser.add_argument(
        "scenario",
        choices=["A", "B", "C"],
        help="Scenario to execute: A, B, or C"
    )

    return parser.parse_args()


def create_variable_block(run_number, block_number):

    return f"""
    This is variable section number {block_number}
    for request number {run_number}.

    The client may request different resources,
    submit different information, or ask the server
    to perform different operations.

    Each request contains its own unique identifier:
    request_{run_number}_section_{block_number}.

    The server must process the current request
    without assuming that its contents are identical
    to previous requests.
    """


def build_prompt(run_number, scenario):

    scenario_config = SCENARIOS[scenario]

    shared_count = scenario_config["shared_blocks"]

    prompt_parts = [
        "Explain how an HTTP server works in simple terms."
    ]

    # Shared prefix

    for block in SHARED_BLOCKS[:shared_count]:

        prompt_parts.append(block)

    # Variable suffix

    variable_count = 3 - shared_count

    for block_number in range(1, variable_count + 1):

        prompt_parts.append(
            create_variable_block(
                run_number,
                block_number
            )
        )

    return "\n".join(prompt_parts)


def run_benchmark(run_number, scenario):

    prompt = build_prompt(run_number, scenario)

    payload = {
        "messages": [
            {
                "role": "user",
                "content": prompt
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

    start_time = time.perf_counter()

    first_token_time = None

    usage = None
    server_timings = None
    finish_reason = None

    with requests.post(
        URL,
        json=payload,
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
        "scenario": scenario,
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


def save_results(results, scenario):

    results_dir = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "results"
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file_path = (
        results_dir
        / f"benchmark6_{scenario}_{timestamp}.csv"
    )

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


def print_report(results, scenario):

    print("\n" + "=" * 55)
    print(f"BENCHMARK 6 - SCENARIO {scenario}")
    print(SCENARIOS[scenario]["name"])
    print("=" * 55)

    metrics = [
        ("TTFT", "ttft"),
        ("Total Time", "total_time"),
        ("Generation Time", "generation_time"),
        ("Prompt Evaluation Time", "prompt_eval_ms"),
        ("Cache Hit Ratio (%)", "cache_hit_ratio"),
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
            f"TTFT={row['ttft']:.3f}s | "
            f"Prompt={row['prompt_tokens']} | "
            f"Evaluated={row['prompt_n']} | "
            f"Cached={row['cache_n']} | "
            f"Cache Hit={row['cache_hit_ratio']:.1f}%"
        )

    print("=" * 55)


def main():

    args = parse_arguments()

    scenario = args.scenario

    print("=" * 55)
    print("LLAMA.CPP BENCHMARK 6")
    print(f"Scenario: {scenario}")
    print(SCENARIOS[scenario]["name"])
    print("Prompt Cache Enabled")
    print("=" * 55)

    results = []

    for run_number in range(1, RUNS + 1):

        print(f"\nRunning benchmark {run_number}/{RUNS}...")

        result = run_benchmark(run_number, scenario)

        results.append(result)

        print(
            f"Completed | "
            f"TTFT: {result['ttft']:.3f}s | "
            f"Evaluated: {result['prompt_n']} | "
            f"Cached: {result['cache_n']} | "
            f"Cache Hit: {result['cache_hit_ratio']:.1f}%"
        )

    print_report(results, scenario)

    file_path = save_results(results, scenario)

    print(f"\nResults saved to:\n{file_path}")


if __name__ == "__main__":
    main()