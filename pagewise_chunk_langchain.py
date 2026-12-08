"""LangChain-based raw page-wise Markdown chunker.

Uses LangChain's ``BaseLoader``, ``BaseDocumentTransformer``, and ``Document``
abstractions to split every ``.md`` file in ``md file/`` into 1-to-1 page-wise
chunks and saves each document as an individual ``.jsonl`` file inside
``Pagewise_chunk/`` with the exact metadata schema used in ``chunk.py``:
- doc_id: Deterministic SHA-256 hash-based ID (e.g. DOC-A1B2C3D4E5F6)
- document_name: Document name derived from the file stem
- type_code: Document type tag (default: "DOC")
- chunk_index: Sequential chunk number (1, 2, 3, ...)
- chunk_type: "page"
- page_number: Page number (1, 2, 3, ...)
- has_table: Boolean indicating whether the page contains any table
- tables: List of extracted tables formatted as HTML <table>...</table> strings
- tags: Extracted structural/heading tags
- text: Page text content
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import BaseDocumentTransformer, Document

from chunk import (
    EXPLICIT_HEADER_PAGE_PATTERNS,
    UNNUMBERED_PAGE_BREAK_PATTERN,
    extract_act_tags,
    extract_tables_and_clean_text,
    generate_doc_id,
    split_markdown_pages,
    strip_yaml_frontmatter,
)

DEFAULT_INPUT_DIR = Path(__file__).resolve().parent / "md file"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "Pagewise_chunk"
DEFAULT_DOC_TYPE_TAG = "DOC"

_SINGLE_H1_PREAMBLE_RE = re.compile(r"^\s*#\s+[^\n]+\s*$")


def split_markdown_pages_clean(md_text: str, split_on_hr: bool = False) -> list[tuple[int, str]]:
    """Split Markdown into (page_number, page_content) pairs without creating a duplicate page 1.

    When a Markdown file starts with a single ``# <Document Title>`` line before
    ``<!-- page 1 -->``, that file-level header is skipped so page 1 starts cleanly
    at the first explicit page marker. Falls back to ``chunk.split_markdown_pages``
    when no explicit page markers are present.
    """
    normalized = strip_yaml_frontmatter(md_text.replace("\r\n", "\n").replace("\r", "\n"))
    lines = normalized.split("\n")

    pages: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_page_num: int | None = None
    found_explicit = False
    in_code_block = False

    for line in lines:
        if line.strip().startswith("```"):
            in_code_block = not in_code_block

        if not in_code_block:
            matched_page_num: int | None = None
            is_break = False

            for pattern in EXPLICIT_HEADER_PAGE_PATTERNS:
                match = pattern.match(line)
                if match:
                    is_break = True
                    if match.lastindex and match.group(1):
                        matched_page_num = int(match.group(1))
                    break

            if not is_break and UNNUMBERED_PAGE_BREAK_PATTERN.match(line):
                is_break = True

            if is_break:
                if found_explicit:
                    content = "\n".join(current_lines).strip()
                    page_num = current_page_num if current_page_num is not None else len(pages) + 1
                    pages.append((page_num, content))
                else:
                    preamble = "\n".join(current_lines).strip()
                    # Only keep pre-marker content if it is not just a file-level `# Title`.
                    if preamble and not _SINGLE_H1_PREAMBLE_RE.match(preamble):
                        pages.append((1, preamble))
                found_explicit = True
                current_lines = []
                current_page_num = matched_page_num
                continue

        current_lines.append(line)

    if found_explicit:
        trailing = "\n".join(current_lines).strip()
        if trailing or current_page_num is not None:
            page_num = current_page_num if current_page_num is not None else len(pages) + 1
            pages.append((page_num, trailing))
        return pages

    return split_markdown_pages(md_text, split_on_hr=split_on_hr)


class MarkdownFileLoader(BaseLoader):
    """LangChain BaseLoader that reads a Markdown file into a Document with hash doc_id."""

    def __init__(self, file_path: Path, doc_type_tag: str = DEFAULT_DOC_TYPE_TAG) -> None:
        self.file_path = Path(file_path)
        self.doc_type_tag = doc_type_tag

    def lazy_load(self) -> Iterator[Document]:
        raw_text = self.file_path.read_text(encoding="utf-8")
        doc_id = generate_doc_id(self.file_path, prefix=self.doc_type_tag)
        yield Document(
            page_content=raw_text,
            metadata={
                "doc_id": doc_id,
                "document_name": self.file_path.stem,
                "type_code": self.doc_type_tag.upper(),
                "source": str(self.file_path),
            },
        )


class PagewiseMarkdownTransformer(BaseDocumentTransformer):
    """LangChain BaseDocumentTransformer performing 1-to-1 page-wise chunking."""

    def __init__(
        self,
        remove_table_from_text: bool = True,
        split_on_hr: bool = False,
    ) -> None:
        self.remove_table_from_text = remove_table_from_text
        self.split_on_hr = split_on_hr

    def transform_documents(
        self,
        documents: Sequence[Document],
        **kwargs: Any,
    ) -> list[Document]:
        chunked_docs: list[Document] = []

        for doc in documents:
            doc_id = str(doc.metadata["doc_id"])
            document_name = str(doc.metadata["document_name"])
            type_code = str(doc.metadata.get("type_code", DEFAULT_DOC_TYPE_TAG)).upper()

            pages = split_markdown_pages_clean(doc.page_content, split_on_hr=self.split_on_hr)

            for chunk_index, (page_number, page_content) in enumerate(pages, start=1):
                extracted_tables, clean_text = extract_tables_and_clean_text(
                    page_content,
                    remove_table_from_text=self.remove_table_from_text,
                )
                has_table = len(extracted_tables) > 0
                tags = extract_act_tags(
                    page_content,
                    has_table=has_table,
                    doc_type_tag=type_code,
                )

                chunked_docs.append(
                    Document(
                        page_content=clean_text,
                        metadata={
                            "doc_id": doc_id,
                            "document_name": document_name,
                            "type_code": type_code,
                            "chunk_index": chunk_index,
                            "chunk_type": "page",
                            "page_number": page_number,
                            "has_table": has_table,
                            "tables": extracted_tables,
                            "tags": tags,
                        },
                    )
                )

        return chunked_docs


def document_to_record(doc: Document) -> dict[str, Any]:
    """Serialize a LangChain page Document to the target JSONL record layout."""
    meta = doc.metadata
    return {
        "doc_id": meta["doc_id"],
        "document_name": meta["document_name"],
        "type_code": meta["type_code"],
        "chunk_index": meta["chunk_index"],
        "chunk_type": meta["chunk_type"],
        "page_number": meta["page_number"],
        "has_table": meta["has_table"],
        "tables": meta["tables"],
        "tags": meta["tags"],
        "text": doc.page_content,
    }


def process_directory(
    input_dir: Path,
    output_dir: Path,
    doc_type_tag: str = DEFAULT_DOC_TYPE_TAG,
    remove_table_from_text: bool = True,
) -> list[tuple[Path, Path, int]]:
    """Chunk every ``.md`` file in ``input_dir`` and save individual ``.jsonl`` files in ``output_dir``."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    md_files = sorted(input_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    transformer = PagewiseMarkdownTransformer(remove_table_from_text=remove_table_from_text)
    results: list[tuple[Path, Path, int]] = []

    for md_path in md_files:
        loader = MarkdownFileLoader(md_path, doc_type_tag=doc_type_tag)
        raw_docs = loader.load()
        page_docs = transformer.transform_documents(raw_docs)

        out_path = output_dir / f"{md_path.stem}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for page_doc in page_docs:
                record = document_to_record(page_doc)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        results.append((md_path, out_path, len(page_docs)))

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LangChain page-wise Markdown chunker for all files in a folder."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--type-code", default=DEFAULT_DOC_TYPE_TAG)
    parser.add_argument(
        "--keep-table-in-text",
        action="store_true",
        help="Keep table markdown inside text in addition to extracting HTML tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        doc_type_tag=args.type_code,
        remove_table_from_text=not args.keep_table_in_text,
    )
    for md_path, out_path, count in results:
        print(f"{md_path.name} -> {out_path} ({count} page chunks)")


if __name__ == "__main__":
    main()
