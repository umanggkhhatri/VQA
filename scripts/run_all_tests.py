#!/usr/bin/env python3
"""
AMGoT-VQA Personal Test Runner.
Executes all unit, smoke, and cross-phase integration tests with formatted reporting.

Usage:
    python scripts/run_all_tests.py
    python scripts/run_all_tests.py --phase 4
    python scripts/run_all_tests.py --phase integration
    python scripts/run_all_tests.py -v
"""

import argparse
import os
import sys
import time
import subprocess
from dataclasses import dataclass
from typing import List, Optional

# Ensure repository root and src are on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Set environment variable for child processes
os.environ["PYTHONPATH"] = f"{REPO_ROOT}:{SRC_DIR}:" + os.environ.get("PYTHONPATH", "")


@dataclass
class SuiteResult:
    phase: str
    name: str
    files: List[str]
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    duration: float = 0.0
    status: str = "PENDING"
    error_msg: str = ""


TEST_SUITES = [
    {
        "phase": "Phase 1",
        "name": "Foundation (Types, Configs, Loaders, Scorers, Logger)",
        "files": ["tests/test_phase1.py"],
    },
    {
        "phase": "Phase 2",
        "name": "Backbone Wrappers & Baseline Runner (VLM, LLM, Embedder)",
        "files": ["tests/test_phase2.py"],
    },
    {
        "phase": "Phase 3",
        "name": "Specialist Reasoning Agents, Grounding & MVKB Storage",
        "files": ["tests/test_phase3_unit.py"],
    },
    {
        "phase": "Phase 4",
        "name": "Graph-of-Thought, Novelty Admission Gate & Propagation",
        "files": ["tests/test_got.py", "tests/test_novelty.py"],
    },
    {
        "phase": "Phase 5",
        "name": "Cross-Modal Verifier & Persistent Failure Memory",
        "files": ["tests/test_verifier.py"],
    },
    {
        "phase": "Phase 6",
        "name": "RL Environment, State Encoder, Action Masking & Terminal Reasoning",
        "files": [
            "tests/test_action_mask.py",
            "tests/test_state_encoder.py",
            "tests/test_env_smoke.py",
        ],
    },
    {
        "phase": "Phase 7",
        "name": "PPO Controller, Hierarchical Policy & Mathematical Reward Engine",
        "files": [
            "tests/test_reward.py",
            "tests/test_policy.py",
            "tests/test_ppo_training.py",
        ],
    },
    {
        "phase": "Integration",
        "name": "Cross-Phase End-to-End Reasoning Integration",
        "files": [
            "tests/test_integration_phase1_phase2.py",
            "tests/test_phase3_integration.py",
            "tests/test_integration_phase4.py",
            "tests/test_integration_phase5.py",
            "tests/test_integration_phase6.py",
            "tests/test_integration_phase7.py",
        ],
    },
]


def run_suite(suite_info: dict, verbose: bool = False, exit_first: bool = False) -> SuiteResult:
    phase = suite_info["phase"]
    name = suite_info["name"]
    files = suite_info["files"]

    cmd = [sys.executable, "-m", "pytest"] + files
    if verbose:
        cmd.append("-v")
    else:
        cmd.append("-q")
    if exit_first:
        cmd.append("-x")

    start_time = time.time()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    duration = time.time() - start_time

    output = proc.stdout + "\n" + proc.stderr

    # Parse counts from pytest summary output (e.g. "31 passed in 0.37s")
    passed = 0
    failed = 0
    for line in output.splitlines():
        if "passed" in line:
            import re
            m_pass = re.search(r"(\d+)\s+passed", line)
            if m_pass:
                passed = int(m_pass.group(1))
            m_fail = re.search(r"(\d+)\s+failed", line)
            if m_fail:
                failed = int(m_fail.group(1))

    total = passed + failed
    status = "PASSED" if proc.returncode == 0 else "FAILED"

    return SuiteResult(
        phase=phase,
        name=name,
        files=files,
        total_tests=total,
        passed_tests=passed,
        failed_tests=failed,
        duration=duration,
        status=status,
        error_msg=output if status == "FAILED" else "",
    )


def print_banner():
    print("=" * 80)
    print("               AMGoT-VQA Personal Test Execution Matrix               ")
    print("=" * 80)
    print(f"Repository Root    : {REPO_ROOT}")
    print(f"Python Executable  : {sys.executable}")
    print(f"Active Environment : {os.path.basename(sys.prefix)}")
    print("=" * 80)
    print()


def print_summary_table(results: List[SuiteResult]):
    print("\n" + "=" * 80)
    print(f"{'Phase / Suite':<18} | {'Tests':<8} | {'Time (s)':<9} | {'Status':<10} | {'Test Files'}")
    print("-" * 80)

    total_passed = 0
    total_failed = 0
    total_time = 0.0

    for r in results:
        total_passed += r.passed_tests
        total_failed += r.failed_tests
        total_time += r.duration
        status_str = f"\033[92m{r.status}\033[0m" if r.status == "PASSED" else f"\033[91m{r.status}\033[0m"
        file_summary = ", ".join([os.path.basename(f) for f in r.files])
        test_count_str = f"{r.passed_tests}/{r.total_tests}"
        print(f"{r.phase:<18} | {test_count_str:<8} | {r.duration:>7.2f}s  | {status_str:<19} | {file_summary}")

    print("=" * 80)
    all_ok = total_failed == 0 and all(r.status == "PASSED" for r in results)
    verdict = "\033[1;92mALL TESTS PASSED\033[0m" if all_ok else "\033[1;91mSOME TESTS FAILED\033[0m"
    print(f"Total Tests Run : {total_passed + total_failed} ({total_passed} Passed, {total_failed} Failed)")
    print(f"Total Duration  : {total_time:.2f}s")
    print(f"Final Verdict   : {verdict}")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="AMGoT-VQA Personal Test Runner")
    parser.add_argument(
        "--phase",
        choices=["1", "2", "3", "4", "5", "integration", "all"],
        default="all",
        help="Specify which phase or integration suite to run (default: all)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose pytest logging")
    parser.add_argument("-x", "--exitfirst", action="store_true", help="Stop on first test failure")
    args = parser.parse_args()

    print_banner()

    suites_to_run = []
    if args.phase == "all":
        suites_to_run = TEST_SUITES
    elif args.phase in ["1", "2", "3", "4", "5"]:
        target_name = f"Phase {args.phase}"
        suites_to_run = [s for s in TEST_SUITES if s["phase"] == target_name]
    elif args.phase == "integration":
        suites_to_run = [s for s in TEST_SUITES if s["phase"] == "Integration"]

    results = []
    for suite in suites_to_run:
        print(f"==> Running [{suite['phase']}] {suite['name']}...")
        res = run_suite(suite, verbose=args.verbose, exit_first=args.exitfirst)
        results.append(res)
        if res.status == "PASSED":
            print(f"    ✓ {res.passed_tests} tests passed in {res.duration:.2f}s\n")
        else:
            print(f"    ✗ FAILED ({res.failed_tests} tests failed)")
            if res.error_msg:
                print("\n" + res.error_msg + "\n")
            if args.exitfirst:
                break

    print_summary_table(results)

    # Return exit code
    if any(r.status != "PASSED" for r in results):
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()

