from src.cli import RagCLI
from fire import Fire


def main() -> None:
    """Run the RAG command-line interface."""
    Fire(RagCLI)


if __name__ == "__main__":
    main()
