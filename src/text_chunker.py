
def split_text(text, chunk_size=500, overlap=100):
    """
    Split document text into smaller chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def chunk_documents(pages, chunk_size=500, overlap=100):
    """
    Split extracted document pages into chunks.
    """

    all_chunks = []

    for page in pages:
        page_chunks = split_text(
            page["text"],
            chunk_size,
            overlap
        )

        for chunk in page_chunks:
            all_chunks.append({
                "page": page["page"],
                "text": chunk
            })

    return all_chunks


if __name__ == "__main__":
    sample_text = "DocuMind is an AI document intelligence assistant. " * 50

    chunks = split_text(sample_text)

    print("DocuMind Text Chunker Ready!")
    print("Total chunks:", len(chunks))
