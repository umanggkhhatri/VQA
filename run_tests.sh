#!/usr/bin/env bash
# ==============================================================================
# AMGoT-VQA Test Runner Script
# Runs all unit and cross-phase integration test suites personally.
# ==============================================================================

set -eo pipefail

# ANSI Color Codes
BOLD="\033[1m"
GREEN="\033[0;32m"
CYAN="\033[0;36m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
BLUE="\033[0;34m"
RESET="\033[0m"

# Ensure repository root is working directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Automatically set PYTHONPATH to include src and root
export PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/src:${PYTHONPATH}"

# Detect Python interpreter
if command -v python3 &>/dev/null; then
    PYTHON_BIN="python3"
elif command -v python &>/dev/null; then
    PYTHON_BIN="python"
else
    echo -e "${RED}[ERROR] Python interpreter not found in PATH.${RESET}"
    exit 1
fi

print_header() {
    echo -e "${BOLD}${CYAN}==============================================================================${RESET}"
    echo -e "${BOLD}${CYAN}            AMGoT-VQA Research Framework — Personal Test Runner              ${RESET}"
    echo -e "${BOLD}${CYAN}==============================================================================${RESET}"
    echo -e "${BLUE}Working Directory :${RESET} ${SCRIPT_DIR}"
    echo -e "${BLUE}Python Interpreter:${RESET} $("${PYTHON_BIN}" --version 2>&1)"
    echo -e "${BLUE}PYTHONPATH        :${RESET} ${PYTHONPATH}"
    echo ""
}

show_help() {
    print_header
    echo -e "${BOLD}USAGE:${RESET}"
    echo -e "  ./run_tests.sh [COMMAND / OPTION]"
    echo ""
    echo -e "${BOLD}COMMANDS:${RESET}"
    echo -e "  ${GREEN}all${RESET}               Run all 171 tests across Phases 1 through 7 (Default)"
    echo -e "  ${GREEN}1, phase1${RESET}         Run Phase 1: Foundation (31 unit tests)"
    echo -e "  ${GREEN}2, phase2${RESET}         Run Phase 2: Backbones & Baselines (15 unit tests)"
    echo -e "  ${GREEN}3, phase3${RESET}         Run Phase 3: Specialist Agents & MVKB (18 unit tests)"
    echo -e "  ${GREEN}4, phase4${RESET}         Run Phase 4: Graph-of-Thought & Novelty Gate (18 unit tests)"
    echo -e "  ${GREEN}5, phase5${RESET}         Run Phase 5: Cross-Modal Verifier & Failure Memory (15 unit tests)"
    echo -e "  ${GREEN}6, phase6${RESET}         Run Phase 6: RL Env, State Encoder, Action Masking (23 unit tests)"
    echo -e "  ${GREEN}7, phase7${RESET}         Run Phase 7: PPO Controller, Hierarchical Policy & Reward Engine (26 unit tests)"
    echo -e "  ${GREEN}real${RESET}              Run Real Neural Model tests on GPU (tests/test_real_models.py)"
    echo -e "  ${GREEN}integration${RESET}       Run all cross-phase integration tests (25 tests)"
    echo -e "  ${GREEN}python${RESET}            Run the interactive Python test runner (scripts/run_all_tests.py)"
    echo ""
    echo -e "${BOLD}OPTIONS:${RESET}"
    echo -e "  ${YELLOW}-v, --verbose${RESET}     Run pytest in verbose mode with detailed test names"
    echo -e "  ${YELLOW}-x, --exitfirst${RESET}   Exit immediately on first test failure"
    echo -e "  ${YELLOW}-h, --help${RESET}        Display this help message"
    echo ""
    echo -e "${BOLD}EXAMPLES:${RESET}"
    echo -e "  ./run_tests.sh                    # Run complete test suite"
    echo -e "  ./run_tests.sh 4                  # Test Phase 4 only"
    echo -e "  ./run_tests.sh integration -v     # Run integration tests verbosely"
    echo ""
}

TARGET="${1:-all}"
EXTRA_ARGS=()

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        -v|--verbose)
            EXTRA_ARGS+=("-v")
            shift
            ;;
        -x|--exitfirst)
            EXTRA_ARGS+=("-x")
            shift
            ;;
        *)
            TARGET="$1"
            shift
            ;;
    esac
done

# If no extra args provided, default to concise progress
if [ ${#EXTRA_ARGS[@]} -eq 0 ]; then
    EXTRA_ARGS+=("-v")
fi

run_pytest_suite() {
    local suite_name="$1"
    shift
    local test_files=("$@")

    echo -e "${BOLD}${YELLOW}>>> Running ${suite_name}...${RESET}"
    "${PYTHON_BIN}" -m pytest "${test_files[@]}" "${EXTRA_ARGS[@]}"
    local status=$?
    if [ $status -eq 0 ]; then
        echo -e "${GREEN}✓ ${suite_name} PASSED${RESET}\n"
    else
        echo -e "${RED}✗ ${suite_name} FAILED (exit code: $status)${RESET}\n"
        exit $status
    fi
}

print_header

case "${TARGET}" in
    1|phase1)
        run_pytest_suite "Phase 1: Foundation Suite" "tests/test_phase1.py"
        ;;
    2|phase2)
        run_pytest_suite "Phase 2: Backbones & Baselines Suite" "tests/test_phase2.py"
        ;;
    3|phase3)
        run_pytest_suite "Phase 3: Specialist Agents & MVKB Unit Suite" "tests/test_phase3_unit.py"
        ;;
    4|phase4)
        run_pytest_suite "Phase 4: Graph-of-Thought & Novelty Gate Suite" "tests/test_got.py" "tests/test_novelty.py"
        ;;
    5|phase5)
        run_pytest_suite "Phase 5: Cross-Modal Verifier & Failure Memory Suite" "tests/test_verifier.py"
        ;;
    6|phase6)
        run_pytest_suite "Phase 6: RL Environment & State Observer Suite" \
            "tests/test_action_mask.py" \
            "tests/test_state_encoder.py" \
            "tests/test_env_smoke.py"
        ;;
    7|phase7)
        run_pytest_suite "Phase 7: PPO Controller, Policy & Reward Engine Suite" \
            "tests/test_reward.py" \
            "tests/test_policy.py" \
            "tests/test_ppo_training.py"
        ;;
    real)
        run_pytest_suite "Real Neural Model Verification Suite (GPU/Local)" \
            "tests/test_real_models.py"
        ;;
    integration)
        run_pytest_suite "Cross-Phase End-to-End Integration Suite" \
            "tests/test_integration_phase1_phase2.py" \
            "tests/test_phase3_integration.py" \
            "tests/test_integration_phase4.py" \
            "tests/test_integration_phase5.py" \
            "tests/test_integration_phase6.py" \
            "tests/test_integration_phase7.py"
        ;;
    python)
        "${PYTHON_BIN}" scripts/run_all_tests.py "${EXTRA_ARGS[@]}"
        ;;
    all)
        echo -e "${BOLD}Running All Project Test Suites...${RESET}\n"
        run_pytest_suite "1. Phase 1: Foundation (Data Types & Ingestion)" "tests/test_phase1.py"
        run_pytest_suite "2. Phase 2: Backbones & Baselines" "tests/test_phase2.py"
        run_pytest_suite "3. Phase 3: Specialist Agents & MVKB" "tests/test_phase3_unit.py"
        run_pytest_suite "4. Phase 4: Graph-of-Thought & Novelty Gate" "tests/test_got.py" "tests/test_novelty.py"
        run_pytest_suite "5. Phase 5: Cross-Modal Verifier & Failure Memory" "tests/test_verifier.py"
        run_pytest_suite "6. Phase 6: RL Env, State Encoder & Action Space" \
            "tests/test_action_mask.py" \
            "tests/test_state_encoder.py" \
            "tests/test_env_smoke.py"
        run_pytest_suite "7. Phase 7: PPO Controller, Policy & Mathematical Reward Engine" \
            "tests/test_reward.py" \
            "tests/test_policy.py" \
            "tests/test_ppo_training.py"
        run_pytest_suite "8. Cross-Phase End-to-End Integration Suites" \
            "tests/test_integration_phase1_phase2.py" \
            "tests/test_phase3_integration.py" \
            "tests/test_integration_phase4.py" \
            "tests/test_integration_phase5.py" \
            "tests/test_integration_phase6.py" \
            "tests/test_integration_phase7.py"

        echo -e "${BOLD}${GREEN}==============================================================================${RESET}"
        echo -e "${BOLD}${GREEN}     🎉 ALL 171 TESTS ACROSS ALL PHASES PASSED WITH ZERO REGRESSIONS!        ${RESET}"
        echo -e "${BOLD}${GREEN}==============================================================================${RESET}"
        ;;
    *)
        echo -e "${RED}Unknown command or target: '${TARGET}'${RESET}"
        show_help
        exit 1
        ;;
esac

