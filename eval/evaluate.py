"""Evaluate DocMind on a labelled question set.

Retrieval metrics (hit rate@k, MRR) need no LLM and run in seconds.
With --ragas, answers are also generated and judged by RAGAS (faithfulness, context recall),
using Claude as the judge model.

    python eval/evaluate.py                     # retrieval metrics only
    python eval/evaluate.py --ragas             # + RAGAS answer quality (needs ANTHROPIC_API_KEY)
    python eval/evaluate.py --offline           # hashing embedder, in-memory Qdrant (CI smoke test)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from docmind.config import Settings
from docmind.container import build_service
from docmind.rag import RAGService

ROOT = Path(__file__).resolve().parent.parent


def load_dataset(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def retrieval_metrics(svc: RAGService, rows: list[dict[str, str]], k: int) -> dict[str, float]:
    hits_at_k, rr = 0, 0.0
    for row in rows:
        hits = await svc.search(row["question"], top_k=k)
        ranks = [i for i, h in enumerate(hits, 1) if Path(h.chunk.source).name == row["source"]]
        if ranks:
            hits_at_k += 1
            rr += 1 / ranks[0]
    return {f"hit_rate@{k}": hits_at_k / len(rows), "mrr": rr / len(rows)}


async def ragas_metrics(svc: RAGService, rows: list[dict[str, str]], judge_model: str) -> dict[str, float]:
    from langchain_anthropic import ChatAnthropic
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall

    samples = []
    for row in rows:
        hits = await svc.search(row["question"])
        answer = "".join([d async for d in svc.stream_answer(row["question"], hits)])
        samples.append(
            {
                "user_input": row["question"],
                "retrieved_contexts": [h.chunk.text for h in hits],
                "response": answer,
                "reference": row["reference"],
            }
        )
    judge = LangchainLLMWrapper(ChatAnthropic(model=judge_model, max_tokens=4096))
    result = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), LLMContextRecall()],
        llm=judge,
        show_progress=True,
    )
    df = result.to_pandas()
    return {m: float(df[m].mean()) for m in ("faithfulness", "context_recall") if m in df}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "eval" / "dataset.jsonl")
    p.add_argument("--docs", type=Path, default=ROOT / "sample_docs")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--ragas", action="store_true")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()

    settings = Settings(qdrant_url=":memory:", collection="eval")
    embedder = None
    if args.offline:
        from docmind.embeddings import HashingEmbedder

        embedder = HashingEmbedder()
        settings = settings.model_copy(update={"llm_provider": "fake"})
    svc = build_service(settings, embedder=embedder)
    for f in sorted(args.docs.iterdir()):
        svc.ingest_file(f)

    rows = load_dataset(args.dataset)
    report = asyncio.run(retrieval_metrics(svc, rows, args.k))
    if args.ragas:
        report |= asyncio.run(ragas_metrics(svc, rows, settings.anthropic_model))

    print(json.dumps({"questions": len(rows), **{k: round(v, 3) for k, v in report.items()}}, indent=2))


if __name__ == "__main__":
    main()
