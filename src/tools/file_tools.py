"""
Utilities for reading and writing files used by AI agents.
"""

from pathlib import Path
from markitdown import MarkItDown


class FileTools:
    """Basic file operations available to AI agents."""

    @staticmethod
    def read_text(path: str) -> str:
        """
        Read a UTF-8 text file.
        """
        file_path = Path(path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        return file_path.read_text(encoding="utf-8")

    @staticmethod
    def write_text(path: str, content: str) -> None:
        """
        Write text to a file, creating directories if necessary.
        """
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        file_path.write_text(content, encoding="utf-8")

    @staticmethod
    def append_text(path: str, content: str) -> None:
        """
        Append text to an existing file.
        """
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, "a", encoding="utf-8") as file:
            file.write(content)

    @staticmethod
    def read_markdown(path: str) -> str:
        """
        Convert supported documents (PDF, DOCX, PPTX, etc.)
        into Markdown/plain text using MarkItDown.
        """
        md = MarkItDown()
        result = md.convert(path)

        return result.text_content