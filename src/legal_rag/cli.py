from __future__ import annotations

import argparse
import json
from typing import Optional

from .api import create_app
from .service import LegalRAGService


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Path to YAML config")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Legal RAG pipeline CLI")
    _add_config_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest files or folders")
    _add_config_argument(ingest)
    ingest.add_argument("--path", action="append", required=True, help="File or directory path")
    ingest.add_argument("--recursive", action="store_true", help="Walk directories recursively")

    query = subparsers.add_parser("query", help="Ask a question")
    _add_config_argument(query)
    query.add_argument("--question", required=True, help="User question")

    serve = subparsers.add_parser("serve", help="Run the API server")
    _add_config_argument(serve)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", default=8000, type=int)

    stats = subparsers.add_parser("stats", help="Show index counts")
    _add_config_argument(stats)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        try:
            import uvicorn  # type: ignore
        except ImportError as exc:
            raise RuntimeError("uvicorn is required to run the API server") from exc
        app = create_app(args.config)
        uvicorn.run(app, host=args.host, port=args.port)
        return

    service = LegalRAGService.from_config(args.config)

    if args.command == "ingest":
        report = service.ingest_paths(args.path, recursive=args.recursive)
        print(json.dumps(report.__dict__, indent=2))
        return

    if args.command == "query":
        result = service.query(args.question)
        payload = {
            "answer": result.answer,
            "citations": [citation.__dict__ for citation in result.citations],
        }
        print(json.dumps(payload, indent=2))
        return

    if args.command == "stats":
        print(json.dumps(service.stats(), indent=2))
        return
