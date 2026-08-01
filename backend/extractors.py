import io

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = (".txt", ".pdf")


def extract_text(filename: str, content: bytes) -> str:
    """Extract raw text from an uploaded file's bytes based on its extension.

    Add a new branch here to support another format later (.docx, etc.) --
    this is intentionally a plain dispatch, not a plugin framework.
    """
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)

    if lower_name.endswith(".txt"):
        return content.decode("utf-8")

    raise ValueError(
        f"Unsupported file type for '{filename}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
    )
