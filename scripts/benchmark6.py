"""Benchmark 6 - shared-prefix prompt cache benchmark for a llama.cpp server.

Every scenario sends NUM_RUNS requests whose prompts have exactly TOTAL_TOKENS
tokens, of which exactly `shared_tokens` are identical across all requests.
Run 1 is the "cold" request (nothing useful in the KV cache); runs 2..N are
"warm" requests that should reuse the shared prefix.

Examples:
    python benchmark_prefix_cache.py A
    python benchmark_prefix_cache.py all --runs 5 --warmup 1
    python benchmark_prefix_cache.py B --server-url http://127.0.0.1:8080 --slot 0
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import secrets
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import requests


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
DEFAULT_TOTAL_TOKENS = 400
DEFAULT_NUM_RUNS = 5
DEFAULT_MAX_TOKENS = 128
DEFAULT_WARMUP = 1
TEMPERATURE = 0
SEED = 42

# letter -> (display name, shared fraction of the total prompt)
SCENARIOS = {
    "A": ("25% Shared Prefix", 0.25),
    "B": ("50% Shared Prefix", 0.50),
    "C": ("75% Shared Prefix", 0.75),
}

SYSTEM_PROMPT = "You are a helpful assistant.\nAnswer clearly and accurately."

VARIABLE_TEXT = (
    "This request contains unique information. "
    "The server must process the current request "
    "independently from previous requests."
)

# Run-specific markers (supports up to 26 runs).
MARKERS = [
    "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF",
    "HOTEL", "INDIA", "JULIET", "KILO", "LIMA", "MIKE", "NOVEMBER",
    "OSCAR", "PAPA", "QUEBEC", "ROMEO", "SIERRA", "TANGO", "UNIFORM",
    "VICTOR", "WHISKEY", "XRAY", "YANKEE", "ZULU",
]

# Plain words used as filler. Only words that are exactly ONE token with a
# leading space (" word") are kept, so every added word adds exactly one token.
CANDIDATE_WORDS = [
    "time", "year", "people", "way", "day", "man", "thing", "woman", "life",
    "child", "world", "school", "state", "family", "student", "group",
    "country", "problem", "hand", "part", "place", "case", "week", "company",
    "system", "program", "question", "work", "government", "number", "night",
    "point", "home", "water", "room", "mother", "area", "money", "story",
    "fact", "month", "lot", "right", "study", "book", "eye", "job", "word",
    "business", "issue", "side", "kind", "head", "house", "service", "friend",
    "father", "power", "hour", "game", "line", "end", "member", "law", "car",
    "city", "community", "name", "president", "team", "minute", "idea", "kid",
    "body", "information", "back", "parent", "face", "level", "office",
    "door", "health", "person", "art", "war", "history", "party", "result",
    "change", "morning", "reason", "research", "girl", "guy", "moment", "air",
    "teacher", "force", "education",
]

REPORT_METRICS = (
    "ttft",
    "total_time",
    "prompt_ms",
    "prompt_tps",
    "client_tps",
    "server_tps",
    "cache_hit_ratio",
)


# ============================================================
# TOKENIZER
# ============================================================

class HFTokenizer:
    """Thin wrapper so the prompt builder does not depend on transformers."""

    def __init__(self, model_id):
        from transformers import AutoTokenizer

        print("\nLoading Hugging Face tokenizer...")
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        print("Tokenizer loaded.")

    def encode_chat(self, messages):
        result = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        return list(result["input_ids"])

    def count_text_tokens(self, text):
        return len(self._tokenizer.encode(text, add_special_tokens=False))


def select_filler_words(tokenizer):
    words = [
        word for word in CANDIDATE_WORDS
        if tokenizer.count_text_tokens(" " + word) == 1
    ]

    if len(words) < 20:
        raise RuntimeError(
            "Too few single-token filler words for this tokenizer "
            f"({len(words)} found)."
        )

    return words


# ============================================================
# PROMPT GENERATION
# ============================================================

def common_prefix_length(sequences):
    length = 0

    for column in zip(*sequences):  # zip stops at the shortest sequence
        if len(set(column)) != 1:
            break
        length += 1
 
    return length


def _filler(words, count, label):
    """Deterministic filler: the first N words are identical for every call
    with the same label, so a longer filler always extends a shorter one."""
    rng = random.Random(f"{SEED}:{label}")

    return "".join(" " + rng.choice(words) for _ in range(count))


def _build_messages(salt, shared_text, run_number, tail_text):
    marker = MARKERS[run_number - 1]

    # The salt sits at the very start of the system prompt, so a prompt from
    # an earlier invocation cannot match this one in the server's KV cache.
    system_content = f"[session {salt}]\n{SYSTEM_PROMPT}"
    user_content = f"{shared_text}\n{marker}\n{VARIABLE_TEXT}{tail_text}"

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def _solve_count(measure, target, what, max_iter=12):
    """Find n such that measure(n) == target.

    Each filler word adds exactly one token, so measure(n) is (almost) linear
    in n. Boundary merges can shift it by a token or two, which the loop
    corrects in a few iterations instead of the original one-token-at-a-time
    search over many candidates.
    """
    count = 0

    for _ in range(max_iter):
        value = measure(count)

        if value == target:
            return count

        count += target - value

        if count < 0:
            raise RuntimeError(
                f"Cannot reach {what}={target}: the fixed part of the "
                "prompt is already longer than the target."
            )

    raise RuntimeError(f"Could not converge on {what}={target}.")


def build_scenario_prompts(tokenizer, words, letter, args, salt):
    name, ratio = SCENARIOS[letter]
    target_shared = round(args.total_tokens * ratio)

    print(f"\nBuilding prompts for scenario {letter} ({name})")
    print(f"Session salt: {salt}")

    def measure_shared(count):
        shared = _filler(words, count, "shared")
        sequences = [
            tokenizer.encode_chat(_build_messages(salt, shared, run, ""))
            for run in range(1, args.runs + 1)
        ]
        return common_prefix_length(sequences)

    shared_count = _solve_count(
        measure_shared, target_shared, "shared prefix"
    )
    shared_text = _filler(words, shared_count, "shared")

    all_messages = []
    sequences = []

    for run in range(1, args.runs + 1):
        def measure_length(count, run=run):
            tail = _filler(words, count, f"tail-{run}")
            messages = _build_messages(salt, shared_text, run, tail)
            return len(tokenizer.encode_chat(messages))

        tail_count = _solve_count(
            measure_length, args.total_tokens, f"length of run {run}"
        )
        messages = _build_messages(
            salt,
            shared_text,
            run,
            _filler(words, tail_count, f"tail-{run}"),
        )

        all_messages.append(messages)
        sequences.append(tokenizer.encode_chat(messages))

    actual_shared = common_prefix_length(sequences)

    print(f"Expected total tokens:  {args.total_tokens}")
    print(f"Expected shared prefix: {target_shared}")
    print(f"Actual shared prefix:   {actual_shared}")

    if actual_shared != target_shared:
        raise RuntimeError("Shared prefix validation failed.")

    for index, sequence in enumerate(sequences, start=1):
        if len(sequence) != args.total_tokens:
            raise RuntimeError(
                f"Run {index}: expected {args.total_tokens} tokens, "
                f"got {len(sequence)}."
            )

    print("Scenario validation successful.")

    return ScenarioPrompts(
        letter=letter,
        name=name,
        salt=salt,
        messages=all_messages,
        token_sequences=sequences,
        shared_tokens=actual_shared,
        total_tokens=args.total_tokens,
    )


@dataclass
class ScenarioPrompts:
    letter: str
    name: str
    salt: str
    messages: list
    token_sequences: list
    shared_tokens: int
    total_tokens: int


# ============================================================
# SERVER HELPERS
# ============================================================

def check_server(session, server_url):
    try:
        response = session.get(f"{server_url}/health", timeout=10)
    except requests.RequestException as error:
        raise SystemExit(
            f"Cannot reach the server at {server_url}: {error}"
        ) from error

    if response.status_code != 200:
        raise SystemExit(
            f"Server is not ready: HTTP {response.status_code} "
            f"{response.text[:200]}"
        )


def _first_difference(first, second):
    for index, (left, right) in enumerate(zip(first, second)):
        if left != right:
            return index

    return min(len(first), len(second))


def validate_server_tokenization(session, server_url, prompts):
    print("\nValidating llama.cpp tokenization...")

    for index, messages in enumerate(prompts.messages):
        template_response = session.post(
            f"{server_url}/apply-template",
            json={"messages": messages},
            timeout=30,
        )
        template_response.raise_for_status()
        server_prompt = template_response.json()["prompt"]

        tokens_response = session.post(
            f"{server_url}/tokenize",
            json={
                "content": server_prompt,
                "add_special": False,
                "parse_special": True,
                "with_pieces": False,
            },
            timeout=30,
        )
        tokens_response.raise_for_status()
        server_tokens = tokens_response.json()["tokens"]
        hf_tokens = prompts.token_sequences[index]

        if hf_tokens != server_tokens:
            position = _first_difference(hf_tokens, server_tokens)
            raise RuntimeError(
                f"Tokenizer mismatch in run {index + 1}: "
                f"HF={len(hf_tokens)} tokens, server={len(server_tokens)} "
                f"tokens, first difference at position {position}."
            )

        print(f"Run {index + 1}: {len(server_tokens)} tokens - MATCH")

    print("All tokenizer checks passed.")


# ============================================================
# STREAMING REQUEST
# ============================================================

def run_request(session, args, messages, run_number, max_tokens=None):
    payload = {
        "model": "local-model",
        "messages": messages,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "max_tokens": max_tokens or args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
    }

    if args.slot is not None:
        payload["id_slot"] = args.slot

    if args.ignore_eos:
        payload["ignore_eos"] = True

    usage = {}
    timings = {}
    finish_reason = None
    first_token_time = None

    start_time = time.perf_counter()

    try:
        with session.post(
            f"{args.server_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=(30, 300),
        ) as response:
            if response.status_code >= 400:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text[:300]}"
                )

            # Read raw bytes with a tiny chunk size: the default (512 bytes)
            # can delay the first event and inflate TTFT, and decode_unicode
            # may decode the stream with the wrong charset.
            for raw_line in response.iter_lines(chunk_size=1):
                if not raw_line or not raw_line.startswith(b"data:"):
                    continue

                data = raw_line[len(b"data:"):].strip()

                if data == b"[DONE]":
                    break

                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices") or []

                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    content = (
                        delta.get("content")
                        or delta.get("reasoning_content")
                    )

                    if content and first_token_time is None:
                        first_token_time = time.perf_counter()

                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

                if chunk.get("usage"):
                    usage = chunk["usage"]

                if chunk.get("timings"):
                    timings = chunk["timings"]

            end_time = time.perf_counter()

    except requests.RequestException as error:
        raise RuntimeError(f"Request {run_number} failed: {error}") from error

    if first_token_time is None:
        raise RuntimeError(
            f"Run {run_number}: no generated content received."
        )

    total_time = end_time - start_time
    ttft = first_token_time - start_time
    generation_time = end_time - first_token_time

    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get(
        "completion_tokens", timings.get("predicted_n", 0)
    )
    prompt_n = timings.get("prompt_n", 0)
    cache_n = timings.get("cache_n", 0)

    # The first token arrives BEFORE generation_time starts, so only
    # (completion_tokens - 1) tokens are generated inside that window.
    client_tps = (
        (completion_tokens - 1) / generation_time
        if generation_time > 0 and completion_tokens > 1
        else 0
    )

    total_input = prompt_n + cache_n
    cache_hit_ratio = cache_n / total_input * 100 if total_input > 0 else 0

    return {
        "run": run_number,
        "ttft": ttft,
        "total_time": total_time,
        "generation_time": generation_time,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "predicted_n": timings.get("predicted_n", 0),
        "cache_hit_ratio": cache_hit_ratio,
        "prompt_ms": timings.get("prompt_ms", 0),
        "predicted_ms": timings.get("predicted_ms", 0),
        "prompt_tps": timings.get("prompt_per_second", 0),
        "client_tps": client_tps,
        "server_tps": timings.get("predicted_per_second", 0),
        "finish_reason": finish_reason,
        "raw_timings": json.dumps(timings, ensure_ascii=False),
    }


def run_warmup(session, args):
    for index in range(1, args.warmup + 1):
        print(f"Warm-up request {index}/{args.warmup}...")
        messages = [
            {"role": "system", "content": f"[warmup {secrets.token_hex(4)}]"},
            {"role": "user", "content": "Say hello in one short sentence."},
        ]
        run_request(session, args, messages, 0, max_tokens=16)


# ============================================================
# REPORTING
# ============================================================

def _stats(values):
    mean = statistics.fmean(values)
    median = statistics.median(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0

    return mean, median, stdev


def print_report(results):
    print("\n========== PER-RUN RESULTS ==========")

    for result in results:
        label = "cold" if result["run"] == 1 else "warm"

        print(
            f"Run {result['run']} ({label}) | "
            f"TTFT={result['ttft']:.3f}s | "
            f"Prompt={result['prompt_tokens']} | "
            f"Evaluated={result['prompt_n']} | "
            f"Cached={result['cache_n']} | "
            f"Cache Hit={result['cache_hit_ratio']:.1f}% | "
            f"Server TPS={result['server_tps']:.2f} | "
            f"Finish={result['finish_reason']}"
        )

    cold = results[0]
    warm = results[1:]

    print("\n========== COLD (run 1) vs WARM (runs 2..N) ==========")

    for metric in REPORT_METRICS:
        line = f"{metric:<16} cold = {cold[metric]:>10.3f}"

        if warm:
            mean, median, stdev = _stats([r[metric] for r in warm])
            line += (
                f" | warm mean = {mean:>10.3f}"
                f" median = {median:>10.3f} stdev = {stdev:>8.3f}"
            )

        print(line)

    if warm:
        warm_ttft = statistics.median([r["ttft"] for r in warm])

        if warm_ttft > 0:
            print(
                f"\nTTFT speedup (cold / warm median): "
                f"{cold['ttft'] / warm_ttft:.2f}x"
            )


def check_sanity(results, prompts):
    """Warn when the measurements do not match what the scenario promises."""
    if not any(r["prompt_n"] or r["cache_n"] for r in results):
        print(
            "\nWARNING: the server returned no 'timings' data; cache "
            "metrics are unavailable (is the llama.cpp server too old?)."
        )
        return

    for result in results:
        run = result["run"]

        if (
            result["prompt_tokens"]
            and result["prompt_tokens"] != prompts.total_tokens
        ):
            print(
                f"WARNING: run {run}: server counted "
                f"{result['prompt_tokens']} prompt tokens, expected "
                f"{prompts.total_tokens} (chat template mismatch?)."
            )

        if run > 1 and result["cache_n"] < 0.9 * prompts.shared_tokens:
            print(
                f"WARNING: run {run}: only {result['cache_n']} cached tokens, "
                f"expected about {prompts.shared_tokens}. Check that prompt "
                "caching is enabled and requests use the same slot "
                "(try -np 1 or --slot 0)."
            )


def save_results(prompts, results, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"benchmark6_{prompts.letter}_{timestamp}.csv"

    rows = [
        {
            "scenario": prompts.letter,
            "scenario_name": prompts.name,
            "total_tokens": prompts.total_tokens,
            "shared_tokens": prompts.shared_tokens,
            "salt": prompts.salt,
            **result,
        }
        for result in results
    ]

    with open(output_file, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {output_file}")


# ============================================================
# MAIN
# ============================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Benchmark 6 - Shared Prefix Cache (llama.cpp server)"
    )
    parser.add_argument("scenario", choices=["A", "B", "C", "all"])
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--total-tokens", type=int, default=DEFAULT_TOTAL_TOKENS
    )
    parser.add_argument("--runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument(
        "--slot",
        type=int,
        default=None,
        help="Pin all requests to one server slot (id_slot).",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Force every request to generate exactly max_tokens tokens.",
    )
    parser.add_argument(
        "--salt",
        default=None,
        help="Fixed session salt for reproducible prompts "
        "(default: random per scenario).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--skip-validation", action="store_true")

    args = parser.parse_args(argv)

    if not 2 <= args.runs <= len(MARKERS):
        parser.error(f"--runs must be between 2 and {len(MARKERS)}")

    if args.total_tokens < 50:
        parser.error("--total-tokens must be at least 50")

    return args


def run_scenario(session, tokenizer, words, letter, args):
    salt = f"{args.salt}-{letter}" if args.salt else secrets.token_hex(4)

    prompts = build_scenario_prompts(tokenizer, words, letter, args, salt)

    if not args.skip_validation:
        validate_server_tokenization(session, args.server_url, prompts)

    print("\nStarting benchmark (prompt cache must be enabled on the server)")

    results = []

    for run_number, messages in enumerate(prompts.messages, start=1):
        print(f"Running request {run_number}/{args.runs}...")

        result = run_request(session, args, messages, run_number)
        results.append(result)

        print(
            f"  TTFT: {result['ttft']:.3f}s | "
            f"Cached: {result['cache_n']} | "
            f"Cache Hit: {result['cache_hit_ratio']:.1f}%"
        )

    print_report(results)
    check_sanity(results, prompts)
    save_results(prompts, results, args.output_dir)


def main(argv=None):
    args = parse_args(argv)

    print("\n======================================")
    print("BENCHMARK 6 - SHARED PREFIX CACHE")
    print("======================================")

    tokenizer = HFTokenizer(args.model_id)
    words = select_filler_words(tokenizer)

    with requests.Session() as session:
        check_server(session, args.server_url)

        if args.warmup > 0:
            run_warmup(session, args)

        letters = ["A", "B", "C"] if args.scenario == "all" else [args.scenario]

        for letter in letters:
            run_scenario(session, tokenizer, words, letter, args)

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()