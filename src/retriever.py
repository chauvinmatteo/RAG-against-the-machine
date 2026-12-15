
import bm25s

from src.indexer import search_bm25
from src.models import Chunk, MinimalSource


def retrieve(chunks: list[Chunk], retriever: bm25s.BM25,
             query: str, k: int = 10) -> list[MinimalSource]:
    """Return the k most relevant sources for query, best first.

    Args:
        chunks: The indexed chunks, chunk n = document n of retriever.
        retriever: The BM25 index built from these chunks.
        query: The question to search for.
        k: Maximum number of sources to return.

    Returns:
        The sources (file path and character range), best first.
    """
    results = search_bm25(retriever, query, k)
    source = []
    for chunk_id, _ in results:
        chunk = chunks[chunk_id]
        source.append(MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first_character_index,
            last_character_index=chunk.last_character_index))
    return source
