import asyncio
import json
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam
from dotenv import load_dotenv

from task import PROMPT, TOOL_HANDLERS, TOOLS, grading_func, reset_python_namespace

# Load environment variables from .env file
load_dotenv()

# ============================================================
# CONFIGURATION - Adjust these parameters as needed
# ============================================================

# Test execution settings
NUM_RUNS = 3  # Number of test runs (use 30 for full evaluation)
MAX_STEPS = 25  # Maximum steps per agent loop (increased to avoid resource constraints)
MAX_TOKENS = 4000  # Maximum tokens per API call
CONCURRENT = False  # Run tests concurrently (True) or sequentially (False)
VERBOSE = True  # Show detailed output for each run

# Model settings
MODEL_NAME = "claude-haiku-4-5"

# Pricing for Claude Haiku (per 1M tokens)
HAIKU_INPUT_PRICE = 0.25  # $0.25 per 1M input tokens
HAIKU_OUTPUT_PRICE = 1.25  # $1.25 per 1M output tokens

# ============================================================


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = MAX_STEPS,
    model: str = MODEL_NAME,
    verbose: bool = VERBOSE,
    log_file: Path | None = None,
) -> tuple[Any | None, dict[str, Any]]:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)
        log_file: Optional path to log file

    Returns:
        Tuple of (submitted answer, usage stats)
    """
    # Reset Python namespace for this run (ensures clean state)
    reset_python_namespace()
    
    # Create client with or without proxy
    if USE_PROXY:
        http_client = httpx.AsyncClient(proxy=PROXY_URL)
        client = AsyncAnthropic(http_client=http_client)
    else:
        client = AsyncAnthropic()
    
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]
    
    # Track token usage
    total_input_tokens = 0
    total_output_tokens = 0
    
    def log(msg: str):
        """Log to both console and file."""
        if verbose:
            print(msg)
        if log_file:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    for step in range(max_steps):
        log(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=MAX_TOKENS, tools=tools, messages=messages
        )
        
        # Track token usage
        if hasattr(response, 'usage'):
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens

        assert response.stop_reason in ["max_tokens", "tool_use", "end_turn"], (
            f"unsupported stop_reason {response.stop_reason}"
        )
        if response.stop_reason == "max_tokens":
            print(
                f"Model reached max_tokens limit {MAX_TOKENS}. Increase "
                "MAX_TOKENS, simplify your task, or update the code to provide "
                "a message back to the model when it exceeds MAX_TOKENS."
            )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                log(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    log(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python":
                        if isinstance(tool_input, dict) and "code" in tool_input:
                            log("\nCode:")
                            log("```python")
                            for line in tool_input["code"].split("\n"):
                                log(f"{line}")
                            log("```")
                            result = handler(tool_input["code"])
                        else:
                            result = {"output": None, "error": "Invalid input format"}
                        log("\nOutput:")
                        log("```")
                        log(str(result))
                        log("```")
                    elif tool_name == "submit_answer":
                        if isinstance(tool_input, dict) and "answer" in tool_input:
                            result = handler(tool_input["answer"])
                            submitted_answer = result["answer"]
                        else:
                            result = {"answer": None, "submitted": False}
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                log(f"\nAgent submitted answer: {submitted_answer}")
                
                # Calculate costs
                input_cost = (total_input_tokens / 1_000_000) * HAIKU_INPUT_PRICE
                output_cost = (total_output_tokens / 1_000_000) * HAIKU_OUTPUT_PRICE
                total_cost = input_cost + output_cost
                
                usage_stats = {
                    "input_tokens": total_input_tokens,
                    "output_tokens": total_output_tokens,
                    "total_tokens": total_input_tokens + total_output_tokens,
                    "input_cost": input_cost,
                    "output_cost": output_cost,
                    "total_cost": total_cost,
                    "steps_used": step + 1,
                }
                
                log(f"\n💰 Token Usage: {total_input_tokens:,} input + {total_output_tokens:,} output = {total_input_tokens + total_output_tokens:,} total")
                log(f"💵 Cost: ${total_cost:.4f} (input: ${input_cost:.4f}, output: ${output_cost:.4f})")
                
                return submitted_answer, usage_stats
        else:
            # No tool use, conversation might be complete
            log("\nNo tool use in response, ending loop.")
            break

    log(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    
    # Calculate costs even if no answer
    input_cost = (total_input_tokens / 1_000_000) * HAIKU_INPUT_PRICE
    output_cost = (total_output_tokens / 1_000_000) * HAIKU_OUTPUT_PRICE
    total_cost = input_cost + output_cost
    
    usage_stats = {
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
        "steps_used": max_steps,
    }
    
    log(f"\n💰 Token Usage: {total_input_tokens:,} input + {total_output_tokens:,} output = {total_input_tokens + total_output_tokens:,} total")
    log(f"💵 Cost: ${total_cost:.4f} (input: ${input_cost:.4f}, output: ${output_cost:.4f})")
    
    return None, usage_stats


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    grading_func: Callable[[Any], bool],
    verbose: bool = VERBOSE,
    log_dir: Path | None = None,
) -> tuple[int, bool, Any, dict[str, Any]]:
    # Create log file for this run
    log_file = None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"run_{run_id:03d}_{timestamp}.log"
        
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"{'=' * 60}\n")
            f.write(f"RUN {run_id}/{num_runs}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"{'=' * 60}\n\n")
    
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    result, usage_stats = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=MAX_STEPS,
        verbose=verbose,
        log_file=log_file,
    )

    success = grading_func(result)
    
    # Log result to file
    if log_file:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 60}\n")
            f.write(f"RESULT: {'SUCCESS ✓' if success else 'FAILURE ✗'}\n")
            f.write(f"Answer: {result}\n")
            f.write(f"{'=' * 60}\n")

    status_icon = "✓" if success else "✗"
    cost_str = f"${usage_stats['total_cost']:.4f}" if usage_stats else "N/A"
    tokens_str = f"{usage_stats['total_tokens']:,}" if usage_stats else "N/A"
    
    print(f"{status_icon} Run {run_id}: {'SUCCESS' if success else 'FAILURE'} - {tokens_str} tokens, {cost_str}")

    return run_id, success, result, usage_stats


async def main(concurrent: bool = CONCURRENT):
    # Create logs directory
    log_dir = Path("logs") / datetime.now().strftime("%Y%m%d_%H%M%S")

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"Running {NUM_RUNS} test iterations {execution_mode}...")
    print(f"Model: {MODEL_NAME}")
    print(f"Max steps: {MAX_STEPS}, Max tokens: {MAX_TOKENS}")
    print(f"Logs will be saved to: {log_dir}")
    print("=" * 60)

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=NUM_RUNS,
            prompt=PROMPT,
            tools=TOOLS,
            tool_handlers=TOOL_HANDLERS,
            grading_func=grading_func,
            verbose=VERBOSE,
            log_dir=log_dir,
        )
        for i in range(NUM_RUNS)
    ]

    # Run concurrently or sequentially based on the flag
    if concurrent:
        # Process results as they complete
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        # Run sequentially by awaiting each task in order
        results = []
        for task in tasks:
            result = await task
            results.append(result)

    # Count successes and aggregate stats
    successes = sum(success for _, success, _, _ in results)
    
    # Calculate totals
    total_tokens = sum(stats['total_tokens'] for _, _, _, stats in results if stats)
    total_cost = sum(stats['total_cost'] for _, _, _, stats in results if stats)
    avg_tokens = total_tokens / NUM_RUNS if NUM_RUNS > 0 else 0
    avg_cost = total_cost / NUM_RUNS if NUM_RUNS > 0 else 0

    # Calculate and display pass rate
    pass_rate = (successes / NUM_RUNS) * 100
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed: {successes}/{NUM_RUNS}")
    print(f"  Failed: {NUM_RUNS - successes}/{NUM_RUNS}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"\n💰 Token Usage:")
    print(f"  Total: {total_tokens:,} tokens")
    print(f"  Average per run: {avg_tokens:,.0f} tokens")
    print(f"\n💵 Cost:")
    print(f"  Total: ${total_cost:.4f}")
    print(f"  Average per run: ${avg_cost:.4f}")
    print(f"\n📁 Logs saved to: {log_dir}")
    print(f"{'=' * 60}")
    
    # Save summary to logs
    summary_file = log_dir / "summary.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(f"Test Run Summary\n")
        f.write(f"{'=' * 60}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Model: {MODEL_NAME}\n")
        f.write(f"Max Steps: {MAX_STEPS}\n")
        f.write(f"Max Tokens: {MAX_TOKENS}\n")
        f.write(f"Runs: {NUM_RUNS}\n")
        f.write(f"\nResults:\n")
        f.write(f"  Passed: {successes}/{NUM_RUNS} ({pass_rate:.1f}%)\n")
        f.write(f"  Failed: {NUM_RUNS - successes}/{NUM_RUNS}\n")
        f.write(f"\nToken Usage:\n")
        f.write(f"  Total: {total_tokens:,} tokens\n")
        f.write(f"  Average per run: {avg_tokens:,.0f} tokens\n")
        f.write(f"\nCost:\n")
        f.write(f"  Total: ${total_cost:.4f}\n")
        f.write(f"  Average per run: ${avg_cost:.4f}\n")
        f.write(f"{'=' * 60}\n")


if __name__ == "__main__":
    # Use CONCURRENT setting from configuration section above
    asyncio.run(main())
