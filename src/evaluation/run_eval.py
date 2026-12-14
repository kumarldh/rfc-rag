"""Run evaluation metrics against the golden QA dataset.

Metrics:
  - Hit Rate @ 5: fraction of queries where expected (rfc, section) appears in top-5
  - MRR (Mean Reciprocal Rank): average 1/rank of expected (rfc, section)
  - Citation Precision: fraction of LLM citations that match retrieved context
  - Faithfulness (optional): LLM-as-judge score via the configured LLM
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from src.config import Settings, get_settings
from src.evaluation.generate_eval import EvalItem
from src.retrieval.citations import (
    Citation,
    QueryResult,
    extract_citations,
    query_with_citations,
    verify_citations,
)
from src.retrieval.engine import RetrievedNode, retrieve

logger = logging.getLogger(__name__)

FAITHFULNESS_PROMPT = """You are evaluating the faithfulness of an answer to a question.

Question: {question}

Sources provided to the answerer:
{sources}

Answer given:
{answer}

Rate the faithfulness of the answer on a scale of 0.0 to 1.0:
- 1.0 = Every claim in the answer is supported by the provided sources
- 0.5 = Some claims are supported, some are not
- 0.0 = The answer contradicts or fabricates beyond the sources

Respond with ONLY a JSON object: {{"score": <float>, "reason": "<brief explanation>"}}"""


@dataclass
class EvalResult:
    question: str
    query_type: str
    expected_rfc: int
    expected_section: str
    hit_at_5: bool
    reciprocal_rank: float
    citation_precision: float
    faithfulness: float | None
    answer: str
    retrieved_rfcs: list[int]


def _hit_and_rr(
    nodes: list[RetrievedNode], expected_rfc: int, expected_section: str, k: int = 5,
) -> tuple[bool, float]:
    for i, node in enumerate(nodes[:k]):
        if node.rfc_number == expected_rfc and node.section_number.startswith(expected_section.rstrip(".")):
            return True, 1.0 / (i + 1)
    return False, 0.0


def _citation_precision(citations: list[Citation]) -> float:
    if not citations:
        return 1.0
    verified = sum(1 for c in citations if c.verified)
    return verified / len(citations)


def _faithfulness_score(
    question: str, answer: str, sources: list[RetrievedNode], llm,
) -> float | None:
    try:
        source_text = "\n\n".join(
            f"[RFC {n.rfc_number}, Sec {n.section_number}]: {n.text[:500]}"
            for n in sources
        )
        prompt = FAITHFULNESS_PROMPT.format(
            question=question, sources=source_text, answer=answer,
        )
        resp = llm.complete(prompt)
        resp = resp.strip()
        if resp.startswith("```"):
            lines = resp.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            resp = "\n".join(lines)
        parsed = json.loads(resp)
        return float(parsed["score"])
    except Exception as e:
        logger.warning("Faithfulness scoring failed: %s", e)
        return None


def run_evaluation(
    settings: Settings | None = None,
    dataset_path: Path | None = None,
    include_faithfulness: bool = True,
) -> list[EvalResult]:
    s = settings or get_settings()

    if dataset_path is None:
        dataset_path = Path(s.eval_dir) / "golden_qa.json"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Golden QA dataset not found at {dataset_path}. Run generate_eval.py first.")

    raw = json.loads(dataset_path.read_text())
    items = [EvalItem(**item) for item in raw]

    llm = None
    if include_faithfulness:
        from src.providers.factory import create_llm
        try:
            llm = create_llm(s)
        except Exception as e:
            logger.warning("LLM unavailable for faithfulness scoring: %s", e)

    results: list[EvalResult] = []

    for i, item in enumerate(items):
        logger.info("Evaluating %d/%d: %s", i + 1, len(items), item.question[:60])

        nodes = retrieve(item.question, include_obsolete=False, settings=s)

        hit, rr = _hit_and_rr(nodes, item.expected_rfc, item.expected_section)

        qr = query_with_citations(item.question, nodes, settings=s)

        cp = _citation_precision(qr.citations)

        faith = None
        if llm and include_faithfulness:
            faith = _faithfulness_score(item.question, qr.answer, nodes, llm)

        results.append(EvalResult(
            question=item.question,
            query_type=item.query_type,
            expected_rfc=item.expected_rfc,
            expected_section=item.expected_section,
            hit_at_5=hit,
            reciprocal_rank=rr,
            citation_precision=cp,
            faithfulness=faith,
            answer=qr.answer,
            retrieved_rfcs=[n.rfc_number for n in nodes],
        ))

    return results


def print_summary(results: list[EvalResult]) -> dict:
    n = len(results)
    if n == 0:
        print("No results to summarize.")
        return {}

    hit_rate = sum(1 for r in results if r.hit_at_5) / n
    mrr = sum(r.reciprocal_rank for r in results) / n
    avg_cp = sum(r.citation_precision for r in results) / n

    faith_scores = [r.faithfulness for r in results if r.faithfulness is not None]
    avg_faith = sum(faith_scores) / len(faith_scores) if faith_scores else None

    by_type: dict[str, list[EvalResult]] = {}
    for r in results:
        by_type.setdefault(r.query_type, []).append(r)

    print("\n" + "=" * 60)
    print("RFC RAG Evaluation Summary")
    print("=" * 60)
    print(f"\n{'Metric':<25} {'Score':>10}")
    print("-" * 35)
    print(f"{'Hit Rate @ 5':<25} {hit_rate:>10.1%}")
    print(f"{'MRR':<25} {mrr:>10.3f}")
    print(f"{'Citation Precision':<25} {avg_cp:>10.1%}")
    if avg_faith is not None:
        print(f"{'Faithfulness':<25} {avg_faith:>10.3f}")

    print(f"\n{'Query Type':<20} {'Count':>6} {'Hit@5':>8} {'MRR':>8}")
    print("-" * 45)
    for qtype, qresults in sorted(by_type.items()):
        qn = len(qresults)
        qhit = sum(1 for r in qresults if r.hit_at_5) / qn
        qmrr = sum(r.reciprocal_rank for r in qresults) / qn
        print(f"{qtype:<20} {qn:>6} {qhit:>8.1%} {qmrr:>8.3f}")
    print()

    metrics = {
        "hit_rate_at_5": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "citation_precision": round(avg_cp, 4),
        "faithfulness": round(avg_faith, 4) if avg_faith is not None else None,
        "total_questions": n,
        "by_type": {
            qtype: {
                "count": len(qr),
                "hit_rate": round(sum(1 for r in qr if r.hit_at_5) / len(qr), 4),
                "mrr": round(sum(r.reciprocal_rank for r in qr) / len(qr), 4),
            }
            for qtype, qr in by_type.items()
        },
    }
    return metrics


def save_results(metrics: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2))
    logger.info("Saved metrics to %s", output_path)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--no-faithfulness", action="store_true")
    args = parser.parse_args()

    s = get_settings()
    ds = Path(args.dataset) if args.dataset else None
    out = Path(args.output) if args.output else Path(s.eval_dir) / "results.json"

    results = run_evaluation(s, dataset_path=ds, include_faithfulness=not args.no_faithfulness)
    metrics = print_summary(results)
    save_results(metrics, out)
