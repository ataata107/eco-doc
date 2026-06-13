#!/usr/bin/env python3
"""
EcoDoc CLI demo.

Usage:
  # Index a PDF
  uv run demo.py index report.pdf --name my_doc

  # Query it
  uv run demo.py query "What is the total revenue?" --name my_doc
  uv run demo.py query "What does the bar chart show?" --name my_doc
"""
import argparse

from ecodoc.config import Config
from ecodoc.pipeline import EcoDoc


def cmd_index(args):
    cfg = Config()
    ecodoc = EcoDoc(cfg)
    ecodoc.index(args.pdf, args.name, overwrite=args.overwrite)


def cmd_query(args):
    cfg = Config(top_k=args.top_k)
    ecodoc = EcoDoc(cfg)
    ecodoc.load_index(args.name)

    result = ecodoc.query(args.question)

    print(f"\nQ: {result['question']}")
    print(f"A: {result['answer']}")
    print(
        f"\n[intent={result['intent']}  |  "
        f"pages={result['pages']}  |  "
        f"modalities={result['modalities_used']}]"
    )


def main():
    parser = argparse.ArgumentParser(
        description="EcoDoc – cost-efficient multimodal document Q&A"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index", help="Index a PDF with ColPali")
    p_index.add_argument("pdf", help="Path to PDF file")
    p_index.add_argument("--name", default="default", help="Index name (default: 'default')")
    p_index.add_argument("--overwrite", action="store_true", help="Overwrite existing index")
    p_index.set_defaults(func=cmd_index)

    p_query = sub.add_parser("query", help="Query an indexed document")
    p_query.add_argument("question", help="Natural language question")
    p_query.add_argument("--name", default="default", help="Index name (default: 'default')")
    p_query.add_argument("--top-k", type=int, default=4, help="Pages to retrieve (default: 4)")
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
