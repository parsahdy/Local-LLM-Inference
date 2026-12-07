import requests

from transformers import AutoTokenizer


# Configuration
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SERVER_URL = "http://127.0.0.1:8080"


# Test messages
messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant. Answer clearly and accurately."
    },
    {
        "role": "user",
        "content": "Explain how an HTTP server works in simple terms."
    }
]


def load_huggingface_tokenizer():
    print("\nLoading Hugging Face tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print("Hugging Face tokenizer loaded.")

    return tokenizer


def tokenize_with_huggingface(tokenizer):
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )

    return input_ids["input_ids"]


def apply_server_chat_template():
    response = requests.post(
        f"{SERVER_URL}/apply-template",
        json={
            "messages": messages
        },
        timeout=30
    )

    response.raise_for_status()
    result = response.json()
    return result["prompt"]


def tokenize_with_llama_server(prompt):
    response = requests.post(
        f"{SERVER_URL}/tokenize",
        json={
            "content": prompt,
            "add_special": False,
            "parse_special": True,
            "with_pieces": False
        },
        timeout=30
    )

    response.raise_for_status()
    result = response.json()
    return result["tokens"]


def compare_tokens(hf_tokens, server_tokens):

    print("\n========== TOKENIZATION RESULTS ==========")

    print(f"Hugging Face token count: {len(hf_tokens)}")
    print(f"llama.cpp token count:    {len(server_tokens)}")

    if hf_tokens == server_tokens:
        print("\nSUCCESS: Token IDs are identical.")

    else:
        print("\nWARNING: Token IDs are different.")

        min_length = min(len(hf_tokens), len(server_tokens))

        for index in range(min_length):
            if hf_tokens[index] != server_tokens[index]:
                print(f"\nFirst mismatch at index: {index}")

                print(f"Hugging Face ID: {hf_tokens[index]}")
                print(f"llama.cpp ID:    {server_tokens[index]}")

                break

        if len(hf_tokens) != len(server_tokens):
            print("\nToken sequence lengths are different.")

    print("\n===========================================")


def main():

    tokenizer = load_huggingface_tokenizer()
    hf_tokens = tokenize_with_huggingface(tokenizer)
    server_prompt = apply_server_chat_template()
    server_tokens = tokenize_with_llama_server(server_prompt)

    compare_tokens(hf_tokens, server_tokens)


if __name__ == "__main__":
    main()