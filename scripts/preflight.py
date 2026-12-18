"""Check the full SCOPE runtime before starting the fixed-port benchmark."""

from mlm3 import gui_agent as ga

from mic3.scope.llm import ClaudeClient
from mic3.scope.parser import DEFAULT_DETECTOR_WEIGHTS, _get_learned_detector
from mic3.scope.perception import get_ocr


def main() -> None:
    agent = ga.load_solution("my_agent.py")
    missing = [task for task in ga.TASKS if not callable(getattr(agent, task, None))]
    if missing:
        raise SystemExit(f"Missing official functions: {missing}")
    if not DEFAULT_DETECTOR_WEIGHTS.is_file():
        raise SystemExit("Missing checkpoints/gui_detector/best.pt. Extract the submission bundle or train the detector.")
    _get_learned_detector()
    get_ocr()
    client = ClaudeClient()
    if not client.available():
        raise SystemExit("Set CLAUDE_API_KEY or ANTHROPIC_API_KEY in the environment or .env for hybrid evaluation.")
    client.ledger.check_budget(0.01)
    print(f"Ready: {len(ga.TASKS)} tasks, detector, OCR, local credentials and ledger. No API request made.")


if __name__ == "__main__":
    main()
