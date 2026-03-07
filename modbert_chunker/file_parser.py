from enum import Enum


class FileType(Enum):
    TXT = "txt"
    PDF = "pdf"


class FileParser:
    """Parses raw file bytes into plain text."""

    def parse(self, data: bytes, file_type: FileType) -> str:
        if file_type == FileType.TXT:
            return self._parse_txt(data)
        if file_type == FileType.PDF:
            return self._parse_pdf(data)
        raise ValueError(f"Unsupported file type: {file_type}")

    def _parse_txt(self, data: bytes) -> str:
        return data.decode("utf-8")

    def _parse_pdf(self, data: bytes) -> str:
        try:
            import pymupdf
        except ImportError:
            raise ImportError(
                "pymupdf is required for PDF parsing. Install it with: uv add pymupdf"
            )

        doc = pymupdf.open(stream=data, filetype="pdf")
        pages: list[str] = [page.get_text() for page in doc]
        doc.close()

        return "\n\n".join(pages)
