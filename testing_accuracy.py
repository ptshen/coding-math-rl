# ---
# cmd: ["modal", "run", "06_gpu_and_ml/reinforcement-learning/testing_accuracy.py"]
# ---

# # Code Generation Accuracy Testing
#
# This script evaluates the code generation accuracy of a deployed vLLM model
# using the OpenCoder-LLM/opc-sft-stage2 dataset with executable test cases.

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import modal

app = modal.App("example-grpo-testing")

# Configuration - V2 model with granular rewards
# After training completes, deploy the model with: modal deploy grpo_trl_v2.py
# Then the endpoint will be available at the URL below
VLLM_ENDPOINT_V1 = "https://tbellbox1--example-grpo-chatbot-serve-vllm.modal.run"
VLLM_ENDPOINT_V2 = "https://tbellbox1--example-grpo-trl-v2-serve.modal.run"
VLLM_ENDPOINT = VLLM_ENDPOINT_V2  # Default to V2

# Model name matches the checkpoint directory (e.g., checkpoint-10, checkpoint-100)
# Use the latest checkpoint after training completes
MODEL_NAME = "checkpoint-100"  # Will be checkpoint-100 after 100 steps with save_steps=10
NUM_SAMPLES = 200
TIMEOUT_PER_TEST = 5  # seconds per test case execution


@dataclass
class TestResult:
    """Result of a single test case evaluation."""
    sample_id: int
    instruction: str
    entry_point: str
    generated_code: str
    reference_code: str
    test_cases: list[str]
    passed_tests: int
    total_tests: int
    error: str | None = None

    @property
    def pass_rate(self) -> float:
        return self.passed_tests / self.total_tests if self.total_tests > 0 else 0.0


@dataclass
class EvaluationResults:
    """Aggregated evaluation results."""
    results: list[TestResult] = field(default_factory=list)
    total_samples: int = 0
    successful_generations: int = 0
    total_tests: int = 0
    passed_tests: int = 0

    @property
    def generation_rate(self) -> float:
        return self.successful_generations / self.total_samples if self.total_samples > 0 else 0.0

    @property
    def pass_at_1(self) -> float:
        """Percentage of samples where all tests passed."""
        if not self.results:
            return 0.0
        perfect = sum(1 for r in self.results if r.passed_tests == r.total_tests and r.total_tests > 0)
        return perfect / len(self.results)

    @property
    def test_pass_rate(self) -> float:
        return self.passed_tests / self.total_tests if self.total_tests > 0 else 0.0


# Image for running tests
test_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets", "requests", "tqdm")
)


def extract_code(response: str) -> str:
    """Extract Python code from model response."""
    # Try to find code in markdown code blocks
    code_block_pattern = r"```(?:python)?\s*\n(.*?)```"
    matches = re.findall(code_block_pattern, response, re.DOTALL)
    if matches:
        return matches[0].strip()

    # Try to find code starting with def or class
    lines = response.split('\n')
    code_lines = []
    in_code = False

    for line in lines:
        if line.strip().startswith(('def ', 'class ')):
            in_code = True
        if in_code:
            code_lines.append(line)

    if code_lines:
        return '\n'.join(code_lines).strip()

    # Return the whole response as a fallback
    return response.strip()


def execute_test_case(code: str, test_case: str, timeout: int = TIMEOUT_PER_TEST) -> tuple[bool, str]:
    """Execute a single test case against the generated code."""
    import signal

    def timeout_handler(signum, frame):
        raise TimeoutError("Test execution timed out")

    # Create isolated namespace for execution
    namespace = {}

    try:
        # Set timeout
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)

        # Execute the generated code to define functions/classes
        exec(code, namespace)

        # Execute the test case
        exec(test_case, namespace)

        signal.alarm(0)  # Cancel the alarm
        return True, ""

    except AssertionError as e:
        signal.alarm(0)
        return False, f"Assertion failed: {e}"

    except TimeoutError:
        return False, "Timeout"

    except Exception as e:
        signal.alarm(0)
        return False, f"{type(e).__name__}: {e}"


def call_vllm_endpoint(instruction: str, entry_point: str, endpoint: str, model_name: str) -> str:
    """Call the vLLM endpoint to generate code."""
    import requests

    prompt = f"""You are an expert Python programmer. Write a Python function to solve the following problem.

Problem: {instruction}

Requirements:
- The function should be named `{entry_point}`
- Write only the function definition, no examples or explanations
- Make sure the code is correct and handles edge cases

```python
def {entry_point}"""

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a helpful coding assistant. Write clean, correct Python code."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 1024,
        "temperature": 0.2,  # Lower temperature for more deterministic code
        "stream": False
    }

    response = requests.post(
        f"{endpoint}/v1/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=120
    )

    if response.status_code != 200:
        raise Exception(f"API error: {response.status_code} - {response.text}")

    result = response.json()
    content = result["choices"][0]["message"]["content"]

    # Prepend the function signature if model continued from prompt
    if not content.strip().startswith("def "):
        content = f"def {entry_point}" + content

    return content


def evaluate_sample(sample: dict, sample_id: int, endpoint: str, model_name: str) -> TestResult:
    """Evaluate a single sample from the dataset."""
    instruction = sample["instruction"]
    entry_point = sample["entry_point"]
    reference_code = sample["code"]
    test_cases = sample["testcase"]

    # Generate code
    try:
        response = call_vllm_endpoint(instruction, entry_point, endpoint, model_name)
        generated_code = extract_code(response)
    except Exception as e:
        return TestResult(
            sample_id=sample_id,
            instruction=instruction[:200],
            entry_point=entry_point,
            generated_code="",
            reference_code=reference_code,
            test_cases=test_cases,
            passed_tests=0,
            total_tests=len(test_cases),
            error=f"Generation error: {e}"
        )

    # Run test cases
    passed = 0
    errors = []

    for test_case in test_cases:
        success, error = execute_test_case(generated_code, test_case)
        if success:
            passed += 1
        else:
            errors.append(error)

    return TestResult(
        sample_id=sample_id,
        instruction=instruction[:200],
        entry_point=entry_point,
        generated_code=generated_code,
        reference_code=reference_code,
        test_cases=test_cases,
        passed_tests=passed,
        total_tests=len(test_cases),
        error="; ".join(errors[:3]) if errors else None  # Keep first 3 errors
    )


@app.function(image=test_image, timeout=600)
def evaluate_single_sample(sample_data: tuple) -> dict:
    """Evaluate a single sample - runs in parallel on Modal."""
    sample, sample_id, endpoint, model_name = sample_data
    result = evaluate_sample(sample, sample_id, endpoint, model_name)
    return {
        "sample_id": result.sample_id,
        "entry_point": result.entry_point,
        "passed": result.passed_tests,
        "total": result.total_tests,
        "pass_rate": result.pass_rate,
        "error": result.error,
        "generated_code": result.generated_code[:500] if result.generated_code else "",
    }


@app.function(image=test_image, timeout=7200)
def run_evaluation(num_samples: int = NUM_SAMPLES, endpoint: str = VLLM_ENDPOINT, model_name: str = MODEL_NAME) -> dict:
    """Run the full evaluation on the dataset with parallel processing."""
    from datasets import load_dataset

    print(f"Loading dataset: OpenCoder-LLM/opc-sft-stage2 (educational_instruct)")
    dataset = load_dataset(
        "OpenCoder-LLM/opc-sft-stage2",
        "educational_instruct",
        split="train"
    )

    # Sample subset
    if num_samples < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(num_samples))

    print(f"Evaluating {len(dataset)} samples in PARALLEL...")
    print(f"Using endpoint: {endpoint}")
    print(f"Model: {model_name}")
    print("-" * 60)

    # Prepare data for parallel processing
    sample_data = [(dict(sample), i, endpoint, model_name) for i, sample in enumerate(dataset)]

    # Process in parallel using Modal's starmap
    sample_results = list(evaluate_single_sample.map(sample_data))

    # Aggregate results
    total_samples = len(sample_results)
    successful_generations = sum(1 for r in sample_results if r["error"] is None or "Generation error" not in (r["error"] or ""))
    total_tests = sum(r["total"] for r in sample_results)
    passed_tests = sum(r["passed"] for r in sample_results)
    pass_at_1 = sum(1 for r in sample_results if r["passed"] == r["total"] and r["total"] > 0) / total_samples if total_samples > 0 else 0

    print(f"\nCompleted {total_samples} samples")
    print(f"Pass@1: {pass_at_1:.1%}")
    print(f"Test pass rate: {passed_tests}/{total_tests} ({passed_tests/total_tests:.1%})" if total_tests > 0 else "No tests")

    return {
        "total_samples": total_samples,
        "successful_generations": successful_generations,
        "generation_rate": successful_generations / total_samples if total_samples > 0 else 0,
        "pass_at_1": pass_at_1,
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "test_pass_rate": passed_tests / total_tests if total_tests > 0 else 0,
        "sample_results": sample_results,
    }


@app.local_entrypoint()
def main(
    num_samples: int = NUM_SAMPLES,
    endpoint: str = "",
    model_name: str = "",
    output_file: str = "evaluation_results.json",
    use_v1: bool = False,
):
    """Run code generation accuracy evaluation.

    Args:
        num_samples: Number of samples to evaluate (default: 200)
        endpoint: vLLM endpoint URL (overrides use_v1 flag)
        model_name: Model/checkpoint name to use
        output_file: Path to save results JSON
        use_v1: If True, use V1 endpoint instead of V2
    """
    # Set defaults based on v1/v2 flag
    if use_v1:
        if not endpoint:
            endpoint = VLLM_ENDPOINT_V1
        if not model_name:
            model_name = "checkpoint-5"
    else:
        if not endpoint:
            endpoint = VLLM_ENDPOINT_V2
        if not model_name:
            model_name = MODEL_NAME

    print("=" * 60)
    print("Code Generation Accuracy Evaluation")
    print("=" * 60)
    print(f"Dataset: OpenCoder-LLM/opc-sft-stage2 (educational_instruct)")
    print(f"Samples: {num_samples}")
    print(f"Endpoint: {endpoint}")
    print(f"Model: {model_name}")
    print("=" * 60)

    start_time = time.time()

    # Run evaluation
    results = run_evaluation.remote(num_samples=num_samples, endpoint=endpoint, model_name=model_name)

    elapsed = time.time() - start_time

    # Print results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total samples:          {results['total_samples']}")
    print(f"Successful generations: {results['successful_generations']} ({results['generation_rate']:.1%})")
    print(f"Pass@1:                 {results['pass_at_1']:.1%}")
    print(f"Total test cases:       {results['total_tests']}")
    print(f"Passed test cases:      {results['passed_tests']} ({results['test_pass_rate']:.1%})")
    print(f"Evaluation time:        {elapsed:.1f}s")
    print("=" * 60)

    # Save results
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_file}")

    # Print some example failures
    failures = [r for r in results["sample_results"] if r["pass_rate"] < 1.0 and r["error"]]
    if failures:
        print("\nExample failures:")
        for r in failures[:5]:
            print(f"  - {r['entry_point']}: {r['passed']}/{r['total']} ({r['error'][:50]}...)")
