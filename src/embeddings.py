
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:

    def __init__(self):
        print("Loading AI embedding model...")

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts):
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings


if __name__ == "__main__":

    generator = EmbeddingGenerator()

    sample_texts = [
        "Artificial intelligence helps computers learn.",
        "Machine learning is a branch of AI.",
        "The weather is sunny today."
    ]

    vectors = generator.generate_embeddings(sample_texts)

    print("DocuMind Embedding Generator Ready!")
    print("Number of vectors:", len(vectors))
    print("Vector dimensions:", vectors.shape)
