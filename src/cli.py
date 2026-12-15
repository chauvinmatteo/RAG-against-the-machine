import os
from typing import List

from tqdm import tqdm

from src.indexer import (build_bm25, chunk_markdown, chunk_python,
                         chunk_text, extract_files)
from src.io_utils import DataLoadError, read_text, save_model
from src.models import Chunk, ChunkIndex

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MAX_CHUNK_SIZE = 2000
MIN_CHUNK_SIZE = 100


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
                  f"got {max_chunk_size!r}")
            return
        all_chunks: List[Chunk] = []
        for path in tqdm(extract_files(RAW_DIR), desc="Indexing"):
            try:
                text = read_text(path)
            except DataLoadError as e:
                tqdm.write(f"Skipped: {e}")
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
                  f"(.py, .md or .txt expected)")
            return
        try:
            save_model(ChunkIndex(max_chunk_size=max_chunk_size,
                                  chunks=all_chunks),
                       PROCESSED_DIR, "chunks.json")
            build_bm25(all_chunks).save(os.path.join(PROCESSED_DIR, "bm25"),
                                        show_progress=False)
        except (DataLoadError, OSError) as e:
            print(f"Error: {e}")
            return
        print(f"Ingestion complete! {len(all_chunks)} chunks saved under "
              f"{PROCESSED_DIR}/")

    def search(self) -> None:
        """Print the top-k sources for a single query."""
        pass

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
