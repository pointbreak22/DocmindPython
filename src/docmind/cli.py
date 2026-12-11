"""Command line: `docmind ingest ./docs` and `docmind ask "question"`."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from docmind.config import get_settings
from docmind.ingestion import SUPPORTED_EXTENSIONS


def _iter_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS)
        elif p.suffix.lower() in SUPPORTED_EXTENSIONS:
            out.append(p)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docmind")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="Index files or folders")
    ing.add_argument("paths", nargs="+")
    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("-k", "--top-k", type=int, default=None)
    args = parser.parse_args(argv)

    from docmind.container import build_service

    svc = build_service(get_settings())
    if args.cmd == "ingest":
        files = _iter_files(args.paths)
        for f in files:
            r = svc.ingest_file(f)
            print(f"  {r.chunks:4d} chunks  {f}")
        print(f"Indexed {len(files)} file(s); collection has {svc.store.count()} chunks.")
    else:
        answer = asyncio.run(svc.ask(args.question, args.top_k))
        print(answer.answer, "\n")
        for c in answer.citations:
            page = f", p.{c.page}" if c.page else ""
            print(f"[{c.index}] {c.title}{page}  (score {c.score:.3f})")


if __name__ == "__main__":
    main()
