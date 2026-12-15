
from retriever import DocumentRetriever
import json
import urllib.request
import urllib.error


class RAGEngine:

    def __init__(self):
        self.retriever = DocumentRetriever()

    def add_documents(self, documents):
        self.retriever.add_documents(documents)

    def ask(self, question):

        results = self.retriever.retrieve(
            question,
            top_k=3
        )

        if not results:
            return {
                "answer": "I could not find relevant information in the document.",
                "sources": []
            }

        context_parts = []
        sources = []
        seen_pages = set()

        for result in results:

            document = result["document"]
            text = document["text"].strip()
            page = document["page"]

            if text:
                context_parts.append(
                    f"Page {page}: {text}"
                )

            if page not in seen_pages:
                sources.append({
                    "page": page,
                    "text": text
                })
                seen_pages.add(page)

        context = "\n\n".join(context_parts)

        prompt = f"""
You are DocuMind AI, a document question-answering assistant.

Answer the user's question using ONLY the information
provided in the document context below.

Rules:
1. Give a clear and direct answer.
2. Use simple, understandable language.
3. Do not invent facts.
4. If the answer is not available in the context,
   clearly say that the document does not provide
   enough information.
5. Keep the answer relevant to the question.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

        payload = {
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        }

        try:

            request = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json"
                },
                method="POST"
            )

            with urllib.request.urlopen(
                request,
                timeout=180
            ) as response:

                data = json.loads(
                    response.read().decode("utf-8")
                )

            answer = data.get(
                "response",
                "The AI model returned an empty answer."
            ).strip()

        except urllib.error.URLError as error:

            answer = (
                "Could not connect to Ollama. "
                "Please make sure Ollama is running. "
                f"Details: {error}"
            )

        except Exception as error:

            answer = (
                "An error occurred while generating "
                f"the answer: {error}"
            )

        return {
            "answer": answer,
            "sources": sources
        }


if __name__ == "__main__":

    engine = RAGEngine()

    sample_documents = [
        {
            "page": 1,
            "text": (
                "The internship portfolio contains "
                "five AI projects."
            )
        },
        {
            "page": 2,
            "text": (
                "The projects cover FinTech, Healthcare "
                "and Supply Chain."
            )
        }
    ]

    engine.add_documents(sample_documents)

    response = engine.ask(
        "How many projects are in the portfolio?"
    )

    print("\nDocuMind AI Answer:")
    print(response["answer"])

    print("\nSource Pages:")

    for source in response["sources"]:
        print("Page:", source["page"])
