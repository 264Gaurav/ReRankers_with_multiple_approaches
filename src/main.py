import argparse
import sys
from pathlib import Path
from pprint import pprint

# Add project root to Python path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.pipelines.ingestion import ingest
from src.pipelines.retrieval import run_query


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG with modular rerankers.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config file.")

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into Qdrant.")
    ingest_parser.add_argument(
        "--source",
        help="Override source directory; otherwise uses config.",
    )

    query_parser = subparsers.add_parser("query", help="Run retrieval with reranking.")
    query_parser.add_argument("text", help="User query to answer.")
    query_parser.add_argument(
        "--strategy",
        choices=["bi_encoder", "cross_encoder", "llm"],
        help="Override reranker strategy.",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        if args.source:
            from src.config import get_settings
            settings = get_settings(args.config)
            settings.data.source_dir = args.source  # type: ignore
        result = ingest(config_path=args.config)
        pprint({"ingested": result})
    elif args.command == "query":
        output = run_query(query=args.text, config_path=args.config, strategy_override=args.strategy)
        pprint(output)


if __name__ == "__main__":
    main()

