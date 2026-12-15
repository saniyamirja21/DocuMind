
from embeddings import EmbeddingGenerator
from vector_store import VectorStore


class DocumentRetriever:

    def __init__(self):
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore(dimension=384)

    def add_documents(self, documents):

        texts = [
            document["text"]
            for document in documents
        ]

        embeddings = self.embedding_generator.generate_embeddings(texts)

        self.vector_store.add_documents(
            embeddings,
            documents
        )

    def retrieve(self, question, top_k=3):

        query_embedding = self.embedding_generator.generate_embeddings(
            [question]
        )[0]

        results = self.vector_store.search(
            query_embedding,
            top_k
        )

        return results


if __name__ == "__main__":

    retriever = DocumentRetriever()

    sample_documents = [
        {"page": 1, "text": "Artificial intelligence allows computers to perform tasks that normally require human intelligence."},
        {"page": 2, "text": "Machine learning is a branch of artificial intelligence that learns from data."},
        {"page": 3, "text": "Photosynthesis is the process by which plants make food using sunlight."}
    ]

    retriever.add_documents(sample_documents)

    results = retriever.retrieve(
        "What is machine learning?",
        top_k=2
    )

    print("\nDocuMind Semantic Retrieval Ready!")

    for result in results:
        print("\nRelevant text:")
        print(result["document"]["text"])
        print("Page:", result["document"]["page"])
