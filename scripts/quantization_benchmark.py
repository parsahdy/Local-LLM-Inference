import argparse
import csv
import json
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import requests

try:
    import psutil
except ImportError:
    psutil = None


# --------------------------------------------------
# Project paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

SERVER_PATH = ROOT_DIR / "llama.cpp" / "llama-server.exe"

MODELS = {
    "Q4": ROOT_DIR / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "Q5": ROOT_DIR / "models" / "qwen2.5-1.5b-instruct-q5_k_m.gguf",
    "Q8": ROOT_DIR / "models" / "qwen2.5-1.5b-instruct-q8_0.gguf",
}

RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"

HOST = "127.0.0.1"
PORT = 8080

BASE_URL = f"http://{HOST}:{PORT}"

# --------------------------------------------------
# Benchmark configuration
# --------------------------------------------------

N_THREADS = 2
CONTEXT_SIZE = 4096
GPU_LAYERS = 0
PARALLEL_SLOTS = 1

MAX_TOKENS = 128
TEMPERATURE = 0
SEED = 42

REPETITIONS = 3

# --------------------------------------------------
# Fixed benchmark prompts
# --------------------------------------------------

PROMPTS = {
    "knowledge": """
    Explain the difference between RAM and storage in a computer.
    Give a clear and technically accurate explanation.
    """,

    "summarization": """
    Summarize the following text in a concise paragraph:

    Machine learning is a field of artificial intelligence that
    enables systems to learn patterns from data. Deep learning
    uses neural networks with multiple layers to learn complex
    representations. Large language models are trained on large
    text datasets and can perform tasks such as summarization,
    translation, question answering, and code generation.
    """,

    "extraction": """
    Extract the following information from this text:

    Company: Example Technology
    CEO: John Smith
    Founded: 2018
    Employees: 250
    Headquarters: Berlin

    Return the information as JSON.
    """,

    "reasoning": """
    A company has 120 employees.
    25 percent work in engineering.
    40 percent work in sales.
    The remaining employees work in other departments.

    How many employees work in each department?
    Explain your calculation.
    """,
}


# --------------------------------------------------
# Argument parsing
# --------------------------------------------------

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Benchmark llama.cpp quantization models"
    )

    parser.add_argument(
        "model",
        choices=["Q4", "Q5", "Q8"],
        help="Quantization model to benchmark"
    )

    return parser.parse_args()

# --------------------------------------------------
# Server management
# --------------------------------------------------

def start_server(model_path):
    command = [
        str(SERVER_PATH),

        "-m", str(model_path),

        "-c", str(CONTEXT_SIZE),
        "-t", str(N_THREADS),
        "-ngl", str(GPU_LAYERS),
        "-np", str(PARALLEL_SLOTS),

        "--no-cache-prompt",

        "--host", HOST,
        "--port", str(PORT),
    ]

    print("\nStarting llama.cpp server...")

    log_path = RESULTS_DIR / "quantization_server.log"
    log_file = open(log_path, "w", encoding="utf-8")

    process = subprocess.Popen(
        command,
        cwd=SERVER_PATH.parent,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    start_time = time.perf_counter()

    while time.perf_counter() - start_time < 120:
        if process.poll() is not None:
            log_file.close()
            raise RuntimeError(
                "llama-server stopped unexpectedly."
                f"Check server log: {log_path}"
            )
        try:
            response = requests.get(f"{BASE_URL}/health", timeout=2)

            if response.status_code == 200:
                print("Server is ready.")
                return process, log_file
        except requests.RequestException:
            pass

        time.sleep(1)

    process.terminate()
    process.wait(timeout=10)
    log_file.close()

    raise TimeoutError("Server did not become ready within 120 seconds.")


def stop_server(process, log_file):
    print("\nStopping llama.cpp server...")

    if process.poll() is None:
        process.terminate()

        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    log_file.close()
    print("Server stopped...")


# --------------------------------------------------
# Memory measurement
# --------------------------------------------------

def get_ram_usage(process):
    if psutil is None:
        return None

    try:
        memory = psutil.Process(process.pid).memory_info().rss
        return round(memory / (1024 ** 2), 2)
    except (psutil.Error, OSError):
        return None

# --------------------------------------------------
# Streaming request
# --------------------------------------------------

def run_request(prompt, process):
    payload = {
        "messages": [
            {
                "role": "user",
                "content": prompt.strip()
            }
        ],

        "temperature": TEMPERATURE,
        "seed": SEED,
        "max_tokens": MAX_TOKENS,

        "stream": True,
        "stream_options": {
            "include_usage": True
        },
    }

    start_time = time.perf_counter()

    first_token_time = None
    response_text = ""

    timings = {}
    usage = {}

    with requests.post(
        f"{BASE_URL}/v1/chat/completions",
        json=payload,
        stream=True,
        timeout=(10, 300)
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines():
            if not line:
                continue

            line = line.decode("utf-8")

            if not line.startswith("data:"):
                continue

            data = line[5:].strip()

            if data == "[DONE]":
                break

            chunk = json.loads(data)

            if chunk.get("timings"):
                timings.update(chunk["timings"])

            if chunk.get("usage"):
                usage.update(chunk["usage"])

            choices = chunk.get("choices", [])

            if not choices:
                continue

            delta = choices[0].get("delta", {})
            content = delta.get("content", "")

            if content:

                if first_token_time is None:
                    first_token_time = time.perf_counter()

                response_text += content

    end_time = time.perf_counter()

    # ----------------------------------------------
    # Time metrics
    # ----------------------------------------------

    total_time = end_time - start_time

    ttft = (
        first_token_time - start_time
        if first_token_time is not None
        else None
    )

    generation_time = (
        end_time - first_token_time
        if first_token_time is not None
        else None
    )

    # ----------------------------------------------
    # Token metrics
    # ----------------------------------------------

    prompt_n = timings.get("prompt_n", 0)
    cache_n = timings.get("cache_n", 0)

    predicted_n = timings.get(
        "predicted_n",
        usage.get("completion_tokens", 0)
    )

    prompt_ms = timings.get(
        "prompt_ms",
        timings.get("prompt_eval_ms")
    )

    predicted_ms = timings.get("predicted_ms")

    prompt_tps = timings.get("prompt_per_second")

    generation_tps = timings.get("predicted_per_second")

    if generation_tps is None and predicted_ms and predicted_n:
        generation_tps = predicted_n / (predicted_ms / 1000)

    if prompt_tps is None and prompt_ms and prompt_n:
        prompt_tps = prompt_n / (prompt_ms / 1000)

    total_input_tokens = prompt_n + cache_n

    cache_hit_ratio = (
        cache_n / total_input_tokens * 100
        if total_input_tokens
        else 0
    )

    return {
        "ttft_seconds": round(ttft, 4) if ttft is not None else None,
        "generation_time": round(generation_time, 4) if generation_time is not None else None,
        "total_time_seconds": round(total_time, 4),

        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "cache_hit_ratio": round(cache_hit_ratio, 2),

        "prompt_ms": prompt_ms,
        "prompt_tps": round(prompt_tps, 2) if prompt_tps is not None else None,

        "completion_tokens": predicted_n,
        "generation_tps": (
            round(generation_tps, 2)
            if generation_tps is not None
            else None
        ),

        "ram_usage_mb": get_ram_usage(process),

        "response": response_text,
    }


# --------------------------------------------------
# Benchmark execution
# --------------------------------------------------

def run_benchmark(model_name, model_path, process):

    results = []

    model_size_mb = round(model_path.stat().st_size / (1024 ** 2), 2)

    print(f"\nModel: {model_name}")
    print(f"Model size: {model_size_mb} MB")

    for prompt_name, prompt in PROMPTS.items():

        for repetition in range(1, REPETITIONS + 1):
            print(
                f"\nRunning {prompt_name} "
                f"({repetition}/{REPETITIONS})..."
            )

            metrics = run_request(prompt, process)

            row = {
                "model": model_name,
                "model_size_mb": model_size_mb,

                "prompt_name": prompt_name,
                "repetition": repetition,

                **metrics,
            }

            results.append(row)

            print(
                f"TTFT: {metrics['ttft_seconds']}s | "
                f"Prompt TPS: {metrics['prompt_tps']} | "
                f"Generation TPS: {metrics['generation_tps']} | "
                f"Total: {metrics['total_time_seconds']}s"
            )

    return results


# --------------------------------------------------
# CSV export
# --------------------------------------------------

def save_results(model_name, results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = (RESULTS_DIR / f"quantization_{model_name}_{timestamp}.csv")

    fieldsname = list(results[0].keys())

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldsname)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to:\n{output_path}")
    
    return output_path


# --------------------------------------------------
# Summary
# --------------------------------------------------

def print_summary(results):

    print("\n========== BENCHMARK SUMMARY ==========")

    metrics = [
        "ttft_seconds",
        "prompt_tps",
        "generation_tps",
        "total_time_seconds",
        "ram_usage_mb",
    ]

    for metric in metrics:
        values = [
            row[metric]
            for row in results
            if row[metric] is not None
        ]

        if values:
            print(
                f"{metric}: "
                f"median = {statistics.median(values):.2f}"
            )

    print("=======================================")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    args = parse_arguments()

    model_name = args.model
    model_path = MODELS[model_name]

    print(f"\nSelected model: {model_name}")

    if not SERVER_PATH.exists():
        raise FileNotFoundError(
            f"llama-server not found: {SERVER_PATH}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    RESULTS_DIR.mkdir(parents=True,exist_ok=True)

    process = None
    log_file = None

    try:
        load_start = time.perf_counter()
        process, log_file = start_server(model_path)
        load_time = time.perf_counter() - load_start

        print(f"Model load time: {load_time:.2f} seconds")

        results = run_benchmark(model_name, model_path, process)

        for row in results:
            row["load_time_seconds"] = round(load_time, 2)

        save_results(model_name, results)

        print_summary(results)

    finally:
        if process is not None:
            stop_server(process, log_file)


if __name__ == "__main__":
    main()
    