import os
import sys
from typing import List

from tqdm import tqdm

from src.indexer import (build_bm25, chunk_markdown, chunk_python,
                         chunk_text, extract_files)
from src.io_utils import DataLoadError, read_text, save_model, load_index
from src.models import (Chunk, ChunkIndex, MinimalSearchResults,
                        UnansweredQuestion)
from src.retriever import retrieve

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MAX_CHUNK_SIZE = 2000
MIN_CHUNK_SIZE = 100


def _check_k(k: object) -> bool:
    """Return True if k is a valid number of results, else print why.

    Args:
        k: The value received for --k (Fire may give any type).

    Returns:
        True if k is an integer of at least 1, False otherwise.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        print(f"Error: --k must be an integer of at least 1, got {k!r}",
              file=sys.stderr)
        return False
    return True


class RagCLI():
    """Command-line interface of the RAG, exposed with Python Fire.

    Each public method is a command: uv run python -m src <command>.
    """

    def __init__(self) -> None:
        """Create the CLI (no state to set up)."""
        pass

    def index(self, max_chunk_size: int = MAX_CHUNK_SIZE) -> None:
        """Chunk every file of data/raw and save the index in data/processed.

        Args:
            max_chunk_size: Maximum number of characters per chunk.
        """
        if (not isinstance(max_chunk_size, int)
                or isinstance(max_chunk_size, bool)
                or not MIN_CHUNK_SIZE <= max_chunk_size <= MAX_CHUNK_SIZE):
            print(f"Error: --max_chunk_size must be an integer between "
                  f"{MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE}, "
                  f"got {max_chunk_size!r}", file=sys.stderr)
            return
        all_chunks: List[Chunk] = []
        for path in tqdm(extract_files(RAW_DIR), desc="Indexing"):
            try:
                text = read_text(path)
            except DataLoadError as e:
                tqdm.write(f"Skipped: {e}", file=sys.stderr)
                continue
            if path.endswith(".py"):
                chunker = chunk_python
            elif path.endswith(".md"):
                chunker = chunk_markdown
            else:
                chunker = chunk_text
            all_chunks += chunker(path, text, max_size=max_chunk_size)
        if not all_chunks:
            print(f"Error: no file to index in '{RAW_DIR}' "
                  f"(.py, .md or .txt expected)", file=sys.stderr)
            return
        try:
            save_model(ChunkIndex(max_chunk_size=max_chunk_size,
                                  chunks=all_chunks),
                       PROCESSED_DIR, "chunks.json")
            build_bm25(all_chunks).save(os.path.join(PROCESSED_DIR, "bm25"),
                                        show_progress=False)
        except (DataLoadError, OSError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return
        print(f"Ingestion complete! {len(all_chunks)} chunks saved under "
              f"{PROCESSED_DIR}/")

    def search(self, query: str = "", k: int = 10) -> None:
        """Print the top-k sources for a single query.

        Args:
            query: The question to search for.
            k: Number of sources to return (at least 1).
        """
        c_query = str(query).strip()

        if not c_query:
            print("Error: query is an empty string.", file=sys.stderr)
            return
        if not _check_k(k):
            return
        try:
            chunk_index, retriever = load_index(PROCESSED_DIR)
        except DataLoadError as e:
            print(f"Error: {e}", file=sys.stderr)
            return
        results = retrieve(chunk_index.chunks, retriever, c_query, k)
        if not results:
            print(f"No relevant source found for {c_query!r}")
            return
        unanswered_q = UnansweredQuestion(question=c_query)
        res = MinimalSearchResults(question_id=unanswered_q.question_id,
                                   question=c_query, retrieved_sources=results)
        print(res.model_dump_json(indent=2))

    def search_dataset(self) -> None:
        """Search every question of a dataset and save the results.

        Writes a StudentSearchResults JSON file into the save directory.
        """
        pass

    def answer(self) -> None:
        """Answer a single query from the retrieved context."""
        pass

    def answer_dataset(self) -> None:
        """Answer every question of a search results file and save them.

        Writes a StudentSearchResultsAndAnswer JSON file into the save
        directory.
        """
        pass

    def evaluate(self) -> None:
        """Print the recall@k of search results against a ground truth."""
        pass
