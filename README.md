# Llama.cpp Lab

A practical AI Engineering project focused on local LLM inference, model optimization, performance benchmarking, and API development using **llama.cpp**, **Python**, and **FastAPI**.

The main objective is to understand the engineering decisions behind deploying and optimizing Large Language Models on resource-constrained hardware.

## Project Overview

This project explores the complete workflow of running a local Large Language Model, measuring its inference performance, comparing quantization formats, and building an API service to expose the model to external clients.

### Main Technologies

- Python
- llama.cpp
- GGUF
- FastAPI
- Pydantic
- HTTPX
- Requests
- PSUtil
- Uvicorn

## Hardware Environment

The experiments are conducted on a resource-constrained laptop:

| Component | Specification |
|---|---|
| CPU | Intel Core i5-7200U |
| RAM | 8 GB |
| GPU | NVIDIA GeForce 920MX |
| Operating System | Windows 11 Pro |
| Inference Mode | CPU-only |

## Model

The primary model used in the experiments:

**Qwen2.5-1.5B-Instruct**

Model format:
- GGUF
- Q4_K_M quantization

Additional quantization formats, including Q5_K_M and Q8_0, are considered for comparative evaluation.

## Project Development

### Sprint 1 — Runtime Setup
- Set up the llama.cpp runtime.
- Prepared the GGUF model.
- Configured the local inference environment.
- Verified model execution.

### Sprint 2 — Model Serving
- Configured llama-server.
- Exposed the model through an HTTP API.
- Explored server configuration and execution parameters.

### Sprint 3 — API Integration
- Integrated Python with the llama.cpp server.
- Sent inference requests through the OpenAI-compatible API.
- Retrieved and processed model responses.

### Sprint 4 — Performance Benchmarking
Designed and executed six benchmarking experiments to investigate inference performance.

Key evaluation metrics:

| Metric | Description |
|---|---|
| TTFT | Time To First Token |
| Prompt TPS | Prompt processing speed |
| Generation TPS | Output token generation speed |
| Total Time | Total request execution time |
| RAM Usage | Memory consumed by the inference process |
| Cache Hit Ratio | Proportion of prompt tokens reused from cache |

Additional experiments investigated prompt caching and shared-prefix reuse.

### Sprint 5 — Model Optimization

#### 5.1 Quantization Fundamentals
Studied quantization formats and their impact on model size, memory consumption, and inference performance.

#### 5.2 Quantization Benchmarking
Implemented a benchmarking script to evaluate different GGUF quantization formats.

Features:
- Configurable model selection.
- Multiple inference runs.
- Streaming response collection.
- Performance metric extraction.
- RAM usage monitoring.
- CSV result generation.
- Response text storage for qualitative comparison.

#### 5.3 Inference Optimization
Investigated inference configuration parameters and their relationship with performance and memory consumption.

#### 5.4 Quality vs. Performance
Planned evaluation of generated responses across different quantization formats to compare output quality against performance.

#### 5.5 Final Evaluation
Final comparative evaluation of model configurations and experimental results.

## FastAPI Service

A separate FastAPI application is being developed to expose the local model through an OpenAI-compatible interface.

### Architecture

```text
Client
  |
  v
FastAPI Application
  |
  v
llama-server
  |
  v
Qwen2.5-1.5B-Instruct
```

FastAPI handles incoming requests and communicates with llama-server. Model loading and inference remain the responsibility of llama.cpp.

### Current API Structure

```text
app/
│
├── main.py
│
├── api/
│   └── routes.py
│
├── core/
│   ├── config.py
│   └── logging.py
│
├── schemas/
│   └── request.py
│
└── services/
    └── inference.py
```

### Implemented Components

- Centralized application configuration.
- Pydantic request validation.
- Asynchronous HTTP communication using HTTPX.
- Inference request forwarding to llama-server.
- Health check endpoint.
- Chat completion endpoint.
- Basic exception handling.
- Application logging.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/health` | API health check |
| POST | `/v1/chat/completions` | Chat completion |

The API currently implements non-streaming chat completions. Streaming and additional OpenAI-compatible endpoints remain future improvements.

### Running the API

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the llama.cpp server separately using the configured GGUF model.

Then start FastAPI from the project root:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Benchmark Results

Benchmark outputs are stored in CSV format under:

```text
benchmarks/results/
```

Each quantization experiment generates a separate CSV file containing performance measurements and generated responses.

These results can be used for:
- Quantization performance comparisons.
- TTFT and generation speed analysis.
- Memory consumption analysis.
- Qualitative response evaluation.

## Project Goals

The project aims to develop practical understanding of:

- Local LLM deployment.
- GGUF model formats.
- Quantization trade-offs.
- CPU-based inference.
- Prompt caching.
- Performance benchmarking.
- Asynchronous API development.
- Model serving architecture.
- Resource optimization on limited hardware.

---

**Project Status:** Under Development

**Repository:** Llama_cpp_Lab