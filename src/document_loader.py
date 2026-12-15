from pathlib import Path
from pypdf import PdfReader

def load_pdf(file_path):
    reader = PdfReader(file_path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def load_txt(file_path):
    path = Path(file_path)
    text = path.read_text(encoding="utf-8")

    return [{"page": 1, "text": text}]


def load_document(file_path):
    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)
    elif extension == ".txt":
        return load_txt(file_path)
    else:
        raise ValueError("Only PDF and TXT files are supported.")


if __name__ == "__main__":
    print("DocuMind Document Loader Ready!")