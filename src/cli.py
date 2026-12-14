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


class RagCLI():
    def __init__(self) -> None:
        pass

    def index(self, max_chunk_size: int = MAX_CHUNK_SIZE) -> None:
        """Chunk every file of data/raw and save the index in data/processed.

        Args:
            max_chunk_size: Maximum number of characters per chunk.
        """
        if not 0 < max_chunk_size <= MAX_CHUNK_SIZE:
            print(f"Error: --max_chunk_size must be between 1 and "
                  f"{MAX_CHUNK_SIZE}, got {max_chunk_size}")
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
        pass

    def search_dataset(self) -> None:
        pass

    def answer(self) -> None:
        pass

    def answer_dataset(self) -> None:
        pass

    def evaluate(self) -> None:
        pass
