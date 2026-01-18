# ---
# cmd: ["modal", "deploy", "06_gpu_and_ml/reinforcement-learning/vlm_inference.py"]
# ---

# # Serve a trained GRPO model for inference with vLLM

# This example demonstrates how to serve a trained model from GRPO training checkpoints using vLLM.
# The model checkpoints are stored in a Modal Volume and served via an OpenAI-compatible API.

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import aiohttp
import modal

# Define the Modal app
app = modal.App("example-grpo-trl-inference")

# Define constants
MODELS_DIR = Path("/models")
VLLM_PORT = 8000
MINUTES = 60  # seconds
MODEL_NAME = "checkpoint-5"  # The checkpoint directory to serve

# Define the volume where model checkpoints are stored
checkpoints_volume = modal.Volume.from_name(
    "example-grpo-trl-checkpoints", create_if_missing=True
)

# Define the vLLM image following Modal's recommended setup
# https://modal.com/docs/examples/vllm_inference
vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .pip_install(
        "vllm==0.13.0",
        "huggingface-hub==0.36.0",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

# Cache vLLM compilation artifacts
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)


@app.function(
    image=vllm_image,
    gpu="H100",
    scaledown_window=15 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/vllm": vllm_cache_vol,
        str(MODELS_DIR): checkpoints_volume,
    },
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    """Serve the trained model using vLLM with OpenAI-compatible API."""
    model_path = str(MODELS_DIR / MODEL_NAME)

    cmd = [
        "vllm",
        "serve",
        model_path,
        "--served-model-name", MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--uvicorn-log-level=info",
        "--enforce-eager",  # Faster cold starts, remove for better throughput when warm
    ]

    print("Starting vLLM server with command:", " ".join(cmd))
    subprocess.Popen(" ".join(cmd), shell=True)


# ## Testing the server
#
# To test the server setup, run `modal run vlm_inference.py`.


@app.local_entrypoint()
async def test(test_timeout: int = 10 * MINUTES, content: str = None):
    """Test the inference server with a sample request."""
    url = serve.get_web_url()

    async with aiohttp.ClientSession(base_url=url) as session:
        print(f"Running health check for server at {url}")
        async with session.get("/health", timeout=test_timeout - 1 * MINUTES) as resp:
            assert resp.status == 200, f"Failed health check for server at {url}"
        print(f"Successful health check for server at {url}")

        if content is None:
            content = "Write a Python function to calculate the factorial of a number."

        messages = [
            {"role": "system", "content": "You are a helpful assistant for solving coding problems."},
            {"role": "user", "content": content},
        ]

        print(f"Sending request to {url} with model '{MODEL_NAME}':")
        for msg in messages:
            print(f"  {msg['role']}: {msg['content']}")

        await _send_request(session, MODEL_NAME, messages)


async def _send_request(
    session: aiohttp.ClientSession, model: str, messages: list
) -> None:
    """Send a streaming request to the vLLM server."""
    payload: dict[str, Any] = {"messages": messages, "model": model, "stream": True}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}

    async with session.post(
        "/v1/chat/completions", json=payload, headers=headers
    ) as resp:
        async for raw in resp.content:
            resp.raise_for_status()
            line = raw.decode().strip()
            if not line or line == "data: [DONE]":
                continue
            if line.startswith("data: "):
                line = line[len("data: "):]

            chunk = json.loads(line)
            assert chunk["object"] == "chat.completion.chunk"
            if "content" in chunk["choices"][0]["delta"]:
                print(chunk["choices"][0]["delta"]["content"], end="", flush=True)
    print()


# ## Deploy the server
#
# Deploy with `modal deploy vlm_inference.py`, then query:
#
# ```bash
# curl -X POST <url>/v1/chat/completions \
#   -H 'Content-Type: application/json' \
#   -d '{
#     "model": "checkpoint-5",
#     "messages": [
#       {"role": "system", "content": "You are a helpful assistant."},
#       {"role": "user", "content": "Write a factorial function in Python."}
#     ]
#   }'
# ```
