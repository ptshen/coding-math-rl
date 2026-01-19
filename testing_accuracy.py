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

# Configuration
VLLM_ENDPOINT = "https://tbellbox1--example-grpo-chatbot-serve-vllm.modal.run"
MODEL_NAME = "checkpoint-5"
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


def call_vllm_endpoint(instruction: str, entry_point: str, endpoint: str) -> str:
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
        "model": MODEL_NAME,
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


def evaluate_sample(sample: dict, sample_id: int, endpoint: str) -> TestResult:
    """Evaluate a single sample from the dataset."""
    instruction = sample["instruction"]
    entry_point = sample["entry_point"]
    reference_code = sample["code"]
    test_cases = sample["testcase"]

    # Generate code
    try:
        response = call_vllm_endpoint(instruction, entry_point, endpoint)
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


@app.function(image=test_image, timeout=7200)
def run_evaluation(num_samples: int = NUM_SAMPLES, endpoint: str = VLLM_ENDPOINT) -> dict:
    """Run the full evaluation on the dataset."""
    from datasets import load_dataset
    from tqdm import tqdm

    print(f"Loading dataset: OpenCoder-LLM/opc-sft-stage2 (educational_instruct)")
    dataset = load_dataset(
        "OpenCoder-LLM/opc-sft-stage2",
        "educational_instruct",
        split="train"
    )

    # Sample subset
    if num_samples < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(num_samples))

    print(f"Evaluating {len(dataset)} samples...")
    print(f"Using endpoint: {endpoint}")
    print(f"Model: {MODEL_NAME}")
    print("-" * 60)

    results = EvaluationResults()
    results.total_samples = len(dataset)

    # Process samples
    for i, sample in enumerate(tqdm(dataset, desc="Evaluating")):
        result = evaluate_sample(sample, i, endpoint)
        results.results.append(result)

        if result.error is None or "Generation error" not in (result.error or ""):
            results.successful_generations += 1

        results.total_tests += result.total_tests
        results.passed_tests += result.passed_tests

        # Print progress every 20 samples
        if (i + 1) % 20 == 0:
            print(f"\nProgress: {i+1}/{len(dataset)}")
            print(f"  Pass@1: {results.pass_at_1:.1%}")
            print(f"  Test pass rate: {results.test_pass_rate:.1%}")

    return {
        "total_samples": results.total_samples,
        "successful_generations": results.successful_generations,
        "generation_rate": results.generation_rate,
        "pass_at_1": results.pass_at_1,
        "total_tests": results.total_tests,
        "passed_tests": results.passed_tests,
        "test_pass_rate": results.test_pass_rate,
        "sample_results": [
            {
                "sample_id": r.sample_id,
                "entry_point": r.entry_point,
                "passed": r.passed_tests,
                "total": r.total_tests,
                "pass_rate": r.pass_rate,
                "error": r.error
            }
            for r in results.results
        ]
    }


@app.local_entrypoint()
def main(
    num_samples: int = NUM_SAMPLES,
    endpoint: str = VLLM_ENDPOINT,
    output_file: str = "evaluation_results.json"
):
    """Run code generation accuracy evaluation.

    Args:
        num_samples: Number of samples to evaluate (default: 200)
        endpoint: vLLM endpoint URL
        output_file: Path to save results JSON
    """
    print("=" * 60)
    print("Code Generation Accuracy Evaluation")
    print("=" * 60)
    print(f"Dataset: OpenCoder-LLM/opc-sft-stage2 (educational_instruct)")
    print(f"Samples: {num_samples}")
    print(f"Endpoint: {endpoint}")
    print("=" * 60)

    start_time = time.time()

    # Run evaluation
    results = run_evaluation.remote(num_samples=num_samples, endpoint=endpoint)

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
