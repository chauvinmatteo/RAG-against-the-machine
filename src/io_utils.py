import json
import os
import bm25s
from pydantic import ValidationError, BaseModel
from src.models import ChunkIndex, RagDataset, StudentSearchResults


class DataLoadError(Exception):
    """Raised when a data file cannot be read or does not match its schema."""


class JSONLoadError(DataLoadError):
    """Raised when a data file does not contain valid JSON."""


def read_text(path: str) -> str:
    """Read a UTF-8 text file and return its content.

    Args:
        path: Path to the file.

    Returns:
        The file content as a string.

    Raises:
        DataLoadError: If the file cannot be opened or decoded.
    """
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError) as e:
        raise DataLoadError(f"Cannot read '{path}': {e}") from e


def load_dataset(path: str) -> RagDataset:
    """Load and validate a RAG dataset from a JSON file.

    Args:
        path: Path to the dataset JSON file.

    Returns:
        The validated dataset.

    Raises:
        JSONLoadError: If the file does not contain valid JSON.
        DataLoadError: If the file cannot be read or is not a valid dataset.
    """
    text = read_text(path)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise JSONLoadError(f"Invalid json '{path}': {e}") from e
    try:
        return RagDataset.model_validate(data)
    except ValidationError as e:
        raise DataLoadError(f"Invalid dataset '{path}': "
                            f"{e.errors()[0]['loc']} "
                            f"{e.errors()[0]['msg']}") from e


def load_search_results(path: str) -> StudentSearchResults:
    """Load and validate search results from a JSON file.

    Args:
        path: Path to the search results JSON file.

    Returns:
        The validated search results.

    Raises:
        JSONLoadError: If the file does not contain valid JSON.
        DataLoadError: If the file cannot be read or does not contain
            valid search results.
    """
    text = read_text(path)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise JSONLoadError(f"Invalid json '{path}': {e}") from e
    try:
        return StudentSearchResults.model_validate(data)
    except ValidationError as e:
        raise DataLoadError(f"Invalid search results '{path}': "
                            f"{e.errors()[0]['loc']} "
                            f"{e.errors()[0]['msg']}") from e


def save_model(model: BaseModel, directory: str, filename: str) -> None:
    """Write a Pydantic model as JSON into directory/filename.

    Raises:
        DataLoadError: If the directory or the file cannot be written.
    """
    path = os.path.join(directory, filename)
    try:
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(model.model_dump_json(indent=2))
    except OSError as e:
        raise DataLoadError(f"Cannot write '{path}': {e}") from e


def load_chunk(path: str) -> ChunkIndex:
    """Load and validate the chunks saved by the index command.

    Args:
        path: Path to the chunks JSON file (e.g. data/processed/chunks.json).

    Returns:
        The validated chunk index.

    Raises:
        JSONLoadError: If the file does not contain valid JSON.
        DataLoadError: If the file cannot be read or is not a valid
            chunk index.
    """
    text = read_text(path)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise JSONLoadError(f"Invalid json '{path}': {e}") from e
    try:
        return ChunkIndex.model_validate(data)
    except ValidationError as e:
        raise DataLoadError(f"Invalid chunk index '{path}': "
                            f"{e.errors()[0]['loc']} "
                            f"{e.errors()[0]['msg']}") from e


def load_bm25(directory: str) -> bm25s.BM25:
    """Load the bm25s index saved by the index command.

    Args:
        directory: Directory of the index (e.g. data/processed/bm25).

    Returns:
        The bm25s retriever, ready to be queried.

    Raises:
        DataLoadError: If the directory is missing, or if a file of the
            index is missing or corrupted.
    """
    if not os.path.isdir(directory):
        raise DataLoadError(f"BM25 index not found in '{directory}', "
                            "run the index command first")
    try:
        retriever = bm25s.BM25.load(directory, show_progress=False)
    except (OSError, ValueError) as e:
        raise DataLoadError(f"Cannot load BM25 index '{directory}': "
                            f"{e}, run the index command again") from e
    return retriever


def load_index(directory: str) -> tuple[ChunkIndex, bm25s.BM25]:
    """Load chunks.json and bm25/ from directory and check they match.

    Document n of the BM25 index is chunk n of chunks.json, so both must
    come from the same run of the index command.

    Args:
        directory: Directory of the index (e.g. data/processed).

    Returns:
        The chunks and the bm25s retriever.

    Raises:
        DataLoadError: If a file is missing, corrupted, or the two indexes
            do not have the same number of chunks.
    """
    chunks_path = os.path.join(directory, "chunks.json")
    bm25_path = os.path.join(directory, "bm25")
    retriever = load_bm25(bm25_path)
    chunks = load_chunk(chunks_path)
    n_docs = retriever.scores["num_docs"]
    if n_docs != len(chunks.chunks):
        raise DataLoadError(f"Index mismatch in '{directory}': "
                            f"{len(chunks.chunks)} chunks but {n_docs} "
                            "BM25 documents, run the index command again")
    return chunks, retriever
