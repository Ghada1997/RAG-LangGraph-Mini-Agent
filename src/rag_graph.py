from typing import TypedDict, List, Optional, Tuple, Literal

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END

from . import config


class AgentState(TypedDict):
    question: str
    rewritten_question: Optional[str]

    # Retrieved context (strings)
    retrieved_docs: List[str]

    # Best (lowest) distance returned by FAISS
    best_score: Optional[float]

    # Retry bookkeeping
    retries: int

    # Final answer
    answer: str

    # Faithfulness Evaluation
    faithfulness: Optional[bool]
    faithfulness_rationale: Optional[str]


def build_vector_store() -> FAISS:
    """
    Creates embeddings + FAISS store from provided documents.
    We build it at startup for simplicity (since it's a demo).
    """
    from .data import build_documents, split_documents

    docs = build_documents()
    split_docs = split_documents(docs)

    embeddings = OpenAIEmbeddings()
    store = FAISS.from_documents(split_docs, embeddings)
    return store


def build_graph(vector_store: FAISS):
    llm = ChatOpenAI(model=config.MODEL_NAME, temperature=config.TEMPERATURE)

    def retrieve(state: AgentState):
        q = state["rewritten_question"] or state["question"]

        # returns List[Tuple[Document, float]] where float is distance/score
        results: List[Tuple[object, float]] = vector_store.similarity_search_with_score(
            q, k=config.TOP_K
        )

        retrieved = [doc.page_content for doc, _ in results]
        best_score = results[0][1] if results else None

        return {"retrieved_docs": retrieved, "best_score": best_score}

    def decide_after_retrieve(state: AgentState) -> Literal["generate", "rewrite", "no_context"]:
        score = state.get("best_score")
        if score is None:
            return "no_context"

        # Good enough retrieval => generate
        if score <= config.RETRIEVAL_DISTANCE_THRESHOLD:
            return "generate"

        # Not confident => retry once with rewrite
        if state.get("retries", 0) < config.MAX_RETRIES:
            return "rewrite"

        return "no_context"

    def rewrite(state: AgentState):
        prompt = f"""
            Rewrite the user's question into a short, keyword-rich search query
            for a small HR policy knowledge base.

            Return ONLY the rewritten query text.

            User question: {state["question"]}
            """
        rewritten = llm.invoke(prompt).content.strip()
        return {"rewritten_question": rewritten, "retries": state.get("retries", 0) + 1}

    def generate(state: AgentState):
        context = "\n".join(state["retrieved_docs"]) if state["retrieved_docs"] else ""
        prompt = f"""
            Use ONLY the context below to answer.
            If the answer is not in the context, say exactly: "I don't know."

            Context:
            {context}

            Question: {state["question"]}
            """
        response = llm.invoke(prompt)
        return {"answer": response.content}

    def evaluate_faithfulness(state: AgentState):
        context = "\n".join(state["retrieved_docs"]) if state["retrieved_docs"] else ""
        answer = (state["answer"] or "").strip()

        # treat safe abstention as faithful (no hallucinated claims)
        if answer.lower() in {"i don't know", "i don't know."}:
            return {
                "faithfulness": True,
                "faithfulness_rationale": "Abstained safely because the answer is not supported by retrieved context.",
                "answer": "I don't know."
            }

        prompt = f"""
            You are a strict evaluator for a RAG system.
            Decide if the ANSWER is fully supported by the CONTEXT.

            Rules:
            - Mark faithful if the answer is fully supported by the context.
            - Mark faithful if the model correctly abstains ("I don't know") when the answer is not supported by context.
            - Mark NOT faithful if the answer includes any claim not present in the context.

            Return exactly two lines:
            faithful: yes/no
            rationale: <one short sentence>

            CONTEXT:
            {context}

            ANSWER:
            {answer}
            """
        verdict = llm.invoke(prompt).content.strip().lower()

        faithful = None
        rationale = ""

        # Simple parse:
        for line in verdict.splitlines():
            if line.startswith("faithful:"):
                faithful = "yes" in line
            if line.startswith("rationale:"):
                rationale = line.replace("rationale:", "").strip()

        if faithful is False:
            # Override unsafe answer
            return {
                "faithfulness": False,
                "faithfulness_rationale": rationale,
                "answer": "I don't know."
            }

        return {
            "faithfulness": True,
            "faithfulness_rationale": rationale
        }

    def no_context(state: AgentState):
        return {"answer": "I don't know."}

    graph = StateGraph(AgentState)

    graph.add_node("retrieve", retrieve)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_node("evaluate", evaluate_faithfulness)
    graph.add_node("no_context", no_context)

    graph.set_entry_point("retrieve")

    graph.add_conditional_edges(
    "retrieve",
    decide_after_retrieve,
    {
        "generate": "generate",
        "rewrite": "rewrite",
        "no_context": "no_context",
    },
    )

    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "evaluate")
    graph.add_edge("evaluate", END)
    graph.add_edge("no_context", END)

    

    return graph.compile()
