import os
from dotenv import load_dotenv

from src.rag_graph import build_vector_store, build_graph

def main():
    load_dotenv()


    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Create a .env file (see .env.example) and set OPENAI_API_KEY."
        )

    store = build_vector_store()
    app = build_graph(store)

    # Try a couple questions
    questions = [
        "How many leave days do employees get?",
        "How many days of annual leave are employees entitled to?",
        "Can I work remotely every day?",
        "What is the maternity leave policy?",  # should say "I don't know."
    ]

    for q in questions:
        result = app.invoke(
            {
                "question": q,
                "rewritten_question": None,
                "retrieved_docs": [],
                "best_score": None,
                "retries": 0,
                "answer": "",
                "faithfulness": None,
                "faithfulness_rationale": None
            }
        )
        print("\nQ:", q)
        print("A:", result["answer"])
        print("Faithful:", result["faithfulness"])
        print("Rationale:", result["faithfulness_rationale"])

if __name__ == "__main__":
    main()