"""Run from the project root. Save each result immediately for local review."""
import argparse
import json
from pathlib import Path
from time import perf_counter, time
from src.chatbot import CDERChatbot, MODES

QUESTIONS = [
    "What is parallel computing?",
    "Compare shared memory and message passing.",
    "Explain MapReduce.",
    "What limits speedup according to Amdahl's Law?",
    "Why is synchronization important in shared memory systems?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["hybrid"])
    parser.add_argument("--limit", type=int, choices=range(1, len(QUESTIONS)+1), default=5)
    args = parser.parse_args()
    path = Path("artifacts") / f"evaluation-{time():.6f}.jsonl"
    path.parent.mkdir(exist_ok=True)
    print("Results:", path)
    bot = CDERChatbot()
    try:
        with path.open("x", encoding="utf8") as log:
            for query in QUESTIONS[:args.limit]:
                for mode in args.modes:
                    start = perf_counter()
                    try:
                        result = bot.process_query(query, mode)
                    except Exception as exc:
                        result = {"query": query, "retrieval_mode": mode, "error": type(exc).__name__}
                    result["seconds"] = round(perf_counter()-start, 3)
                    print(json.dumps(result, ensure_ascii=False), file=log, flush=True)
                    print(mode, query, result["seconds"], result.get("error", "OK"), flush=True)
    finally:
        bot.close()


if __name__ == "__main__":
    main()
