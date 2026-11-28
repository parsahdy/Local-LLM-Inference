import requests
import json
import time


URL = "http://127.0.0.1:8080/v1/chat/completions"

PAYLOAD = {
    "messages": [
        {
            "role": "user",
            "content": "Explain how an HTTP server works in simple terms."
        }
    ],
    "temperature": 0.7,
    "max_tokens": 512,
    "stream": True,
    "stream_options": {
        "include_usage": True
    }
}


def main():

    start_time = time.perf_counter()

    first_token_time = None
    finish_reason = None

    usage = None
    server_timings = None

    print("Sending request to llama-server...\n")

    with requests.post(
        URL,
        json=PAYLOAD,
        stream=True,
        timeout=(10, 180)
    ) as response:

        response.raise_for_status()

        print("Model response:\n")

        for line in response.iter_lines(decode_unicode=True):

            if not line:
                continue

            if not line.startswith("data: "):
                continue

            data = line[6:]

            if data == "[DONE]":
                break

            chunk = json.loads(data)

            # Extract token usage if provided
            if chunk.get("usage") is not None:
                usage = chunk["usage"]

            # Extract server-side performance statistics
            if chunk.get("timings") is not None:
                server_timings = chunk["timings"]

            choices = chunk.get("choices", [])

            # Some final chunks contain usage but no choices
            if not choices:
                continue

            choice = choices[0]

            content = choice.get("delta", {}).get("content") or ""

            if content:

                if first_token_time is None:
                    first_token_time = time.perf_counter()

                print(content, end="", flush=True)

            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

    end_time = time.perf_counter()

    # Calculate performance metrics
    total_time = end_time - start_time

    print("\n\n" + "=" * 40)
    print("PERFORMANCE REPORT")
    print("=" * 40)

    # TTFT
    if first_token_time is not None:

        ttft = first_token_time - start_time

        print(f"TTFT: {ttft:.3f} seconds")

        generation_time = end_time - first_token_time

        print(
            f"Time After First Token: "
            f"{generation_time:.3f} seconds"
        )

    else:
        ttft = None
        generation_time = None

        print("TTFT: No content received")

    # Total time
    print(f"Total Time: {total_time:.3f} seconds")

    # Token usage
    if usage:

        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")

        print(f"Prompt Tokens: {prompt_tokens}")
        print(f"Completion Tokens: {completion_tokens}")

        if (
            completion_tokens is not None
            and generation_time is not None
            and generation_time > 0
        ):
            client_tps = completion_tokens / generation_time

            print(f"Client-observed TPS: {client_tps:.2f}")

    else:
        print("Token Usage: Not provided by server")

    # Server-side timing
    if server_timings:

        server_tps = server_timings.get("predicted_per_second")
        predicted_tokens = server_timings.get("predicted_n")

        if predicted_tokens is not None:
            print(f"Server Generated Tokens: {predicted_tokens}")

        if server_tps is not None:
            print(f"Server TPS: {server_tps:.2f}")

    else:
        print("Server Timings: Not provided by server")

    print(f"Finish Reason: {finish_reason}")

    print("=" * 40)


if __name__ == "__main__":
    main()