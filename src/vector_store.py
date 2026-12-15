
import faiss
import numpy as np


class VectorStore:

    def __init__(self, dimension=384):
        self.dimension = dimension

        self.index = faiss.IndexFlatL2(dimension)

        self.documents = []

    def add_documents(self, embeddings, documents):

        if len(embeddings) != len(documents):
            raise ValueError("Embeddings and documents must match.")

        if len(embeddings) == 0:
            return

        vectors = np.asarray(
            embeddings,
            dtype="float32"
        )

        self.index.add(vectors)

        self.documents.extend(documents)

    def search(self, query_embedding, top_k=3):

        if self.index.ntotal == 0:
            return []

        query_vector = np.asarray(
            [query_embedding],
            dtype="float32"
        )

        distances, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal)
        )

        results = []

        for distance, index in zip(
            distances[0],
            indices[0]
        ):

            if index != -1:
                results.append({
                    "document": self.documents[index],
                    "distance": float(distance)
                })

        return results


if __name__ == "__main__":

    store = VectorStore(dimension=384)

    sample_embeddings = np.random.rand(
        3, 384
    ).astype("float32")

    sample_documents = [
        {"text": "Artificial intelligence"},
        {"text": "Machine learning"},
        {"text": "Document intelligence"}
    ]

    store.add_documents(
        sample_embeddings,
        sample_documents
    )

    results = store.search(
        sample_embeddings[0],
        top_k=2
    )

    print("DocuMind FAISS Vector Store Ready!")
    print("Stored documents:", store.index.ntotal)
    print("Search results:", len(results))
