# ---
# cmd: ["modal", "deploy", "06_gpu_and_ml/reinforcement-learning/chatbot_app.py"]
# ---

# # GRPO Chatbot with vLLM Backend
#
# This Modal app serves a trained GRPO model with a chat frontend.
# It consists of two services:
# 1. vLLM backend serving the model checkpoint
# 2. Next.js frontend for the chat interface

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

app = modal.App("example-grpo-chatbot")

# Constants
MODELS_DIR = Path("/models")
VLLM_PORT = 8000
FRONTEND_PORT = 3000
MINUTES = 60
MODEL_NAME = "checkpoint-5"

# Volumes
checkpoints_volume = modal.Volume.from_name(
    "example-grpo-trl-checkpoints", create_if_missing=True
)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

# ----------------------------
# vLLM Backend Image & Service
# ----------------------------

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .pip_install(
        "vllm==0.13.0",
        "huggingface-hub==0.36.0",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)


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
def serve_vllm():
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
        "--enforce-eager",
    ]

    print("Starting vLLM server with command:", " ".join(cmd))
    subprocess.Popen(" ".join(cmd), shell=True)


# ----------------------------
# Frontend Image & Service
# ----------------------------

# Get the vLLM URL - this will be set after first deployment
# Format: https://<workspace>--example-grpo-chatbot-serve-vllm.modal.run
def get_vllm_url():
    """Get the vLLM service URL."""
    return serve_vllm.get_web_url()


frontend_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("nodejs", "npm", "curl")
    .run_commands("npm install -g n && n 20")  # Install Node.js 20
    .add_local_dir(
        Path(__file__).parent / "chatbot-ui-lite",
        remote_path="/app",
        copy=True,  # Copy into image since we need to run npm install/build after
    )
    .workdir("/app")
    .run_commands("npm install")
    .run_commands("npm run build")
)


@app.function(
    image=frontend_image,
    scaledown_window=5 * MINUTES,
    timeout=5 * MINUTES,
    allow_concurrent_inputs=100,
)
@modal.web_server(port=FRONTEND_PORT, startup_timeout=2 * MINUTES)
def serve_frontend():
    """Serve the Next.js chat frontend."""
    import os

    # Get the vLLM backend URL
    vllm_url = serve_vllm.get_web_url()
    print(f"vLLM backend URL: {vllm_url}")
    print(f"Model name: {MODEL_NAME}")

    # Set environment variables for the frontend
    os.environ["VLLM_API_URL"] = vllm_url
    os.environ["VLLM_MODEL_NAME"] = MODEL_NAME

    # Start Next.js server with both environment variables
    subprocess.Popen(
        f"VLLM_API_URL={vllm_url} VLLM_MODEL_NAME={MODEL_NAME} npm start -- -p {FRONTEND_PORT}",
        shell=True,
        cwd="/app",
    )


# ----------------------------
# Local Entrypoint for Testing
# ----------------------------


@app.local_entrypoint()
def main():
    """Print the URLs for both services."""
    print("\n" + "=" * 60)
    print("GRPO Chatbot Deployment")
    print("=" * 60)
    print(f"\nFrontend URL: {serve_frontend.get_web_url()}")
    print(f"vLLM API URL: {serve_vllm.get_web_url()}")
    print("\nOpen the Frontend URL in your browser to chat with the model!")
    print("=" * 60 + "\n")
