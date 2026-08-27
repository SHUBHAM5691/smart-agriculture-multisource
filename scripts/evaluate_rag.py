#!/usr/bin/env python3
"""Run the checked-in RAG benchmark and save auditable question-level results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.rag.config import PROJECT_ROOT, RAGSettings  # noqa: E402
from src.rag.evaluation import evaluate, load_cases, write_report  # noqa: E402
from src.rag.service import build_retriever  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "data/evaluation/rag_questions.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/rag_evaluation.json",
    )
    parser.add_argument("--split", choices=("development", "holdout", "all"), default="all")
    parser.add_argument("--generate", action="store_true", help="Call Groq and score answers")
    parser.add_argument(
        "--request-interval",
        type=float,
        default=0.0,
        help="Minimum seconds between answer-generation requests",
    )
    parser.add_argument(
        "--generation-limit",
        type=int,
        help="Generate only this many answerable cases; retrieve all remaining cases",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the output-specific partial JSONL checkpoint",
    )
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--min-relevance", type=float)
    parser.add_argument("--lexical-weight", type=float)
    parser.add_argument("--page-weight", type=float)
    parser.add_argument("--no-rerank", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        key: value
        for key, value in {
            "top_k": args.top_k,
            "min_relevance": args.min_relevance,
            "rerank_lexical_weight": args.lexical_weight,
            "rerank_page_weight": args.page_weight,
        }.items()
        if value is not None
    }
    if args.no_rerank:
        overrides["rerank_enabled"] = False
    settings = RAGSettings.from_env(**overrides)
    cases = load_cases(args.questions.resolve())
    if args.split != "all":
        cases = [case for case in cases if case.split == args.split]
    retriever = build_retriever(settings)
    output_path = args.output.resolve()
    checkpoint_path = output_path.with_suffix(output_path.suffix + ".partial.jsonl")
    completed = {}
    if args.resume and checkpoint_path.is_file():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            completed[result["id"]] = result

    def checkpoint(result: dict) -> None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    report = evaluate(
        cases=cases,
        settings=settings,
        retriever=retriever,
        generate=args.generate,
        generation_limit=args.generation_limit,
        completed_results=completed,
        request_interval_seconds=args.request_interval,
        progress_callback=checkpoint if args.generate else None,
    )
    write_report(report, output_path)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
