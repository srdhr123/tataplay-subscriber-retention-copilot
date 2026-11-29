
"""
Part D - Task 4: Policy chunking and ChromaDB retrieval.
"""
from src.llm_client import call_llm
import re
import pandas as pd
import mock_llm
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

SIMILARITY_THRESHOLD = 0.32

FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks


def build_vector_database(size=400, overlap=60, collection_name="tataplay_policies"):
    """Create an in-memory ChromaDB collection from policy files."""
    client = chromadb.Client()

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    documents = []
    metadatas = []
    ids = []

    policy_dir = Path("data/policies")

    for file_path in sorted(policy_dir.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text, size=size, overlap=overlap)

        for chunk_number, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "source": file_path.name,
                "chunk": chunk_number
            })
            ids.append(f"{file_path.stem}_{chunk_number}")

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print("Vector database created successfully.")
    print("Total documents:", collection.count())

    return client, collection


def retrieve(collection, query, k=3):
    """Retrieve the top-k policy chunks with cosine similarity."""
    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for i, document in enumerate(results["documents"][0]):
        distance = results["distances"][0][i]

        retrieved.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": 1 - distance,
            "text": document
        })

    return retrieved

def evaluate_retrieval(collection):
    """Evaluate semantic retrieval and compare it with keyword matching."""
    evaluation = pd.read_csv("data/raw/policy_eval.csv")

    policy_dir = Path("data/policies")
    policy_texts = {
        path.name: path.read_text(encoding="utf-8").lower()
        for path in policy_dir.glob("*.txt")
    }

    top1_hits = 0
    top3_hits = 0
    answerable_similarities = []
    unanswerable_similarities = []
    keyword_hits = 0

    stop_words = set(mock_llm.STOP)

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        results = retrieve(collection, question, k=3)

        top1_source = results[0]["source"]
        top1_similarity = results[0]["similarity"]

        answerable = pd.notna(expected_file)

        if answerable:
            if top1_source == expected_file:
                top1_hits += 1

            if expected_file in [item["source"] for item in results]:
                top3_hits += 1

            answerable_similarities.append(top1_similarity)
        else:
            unanswerable_similarities.append(top1_similarity)

        # Keyword baseline
        question_words = set(re.findall(r"[a-z]+", question.lower()))
        question_words -= stop_words

        keyword_scores = {}

        for filename, text in policy_texts.items():
            policy_words = set(re.findall(r"[a-z]+", text))
            shared_words = question_words & policy_words
            keyword_scores[filename] = len(shared_words)

        keyword_best = sorted(
            keyword_scores,
            key=lambda name: (-keyword_scores[name], name)
        )[0]

        if answerable and keyword_best == expected_file:
            keyword_hits += 1

    print("\nRETRIEVAL EVALUATION")
    print("--------------------")
    print("Answerable questions:", len(answerable_similarities))
    print("Unanswerable questions:", len(unanswerable_similarities))
    print(f"Top-1 accuracy: {top1_hits}/12")
    print(f"Top-3 accuracy: {top3_hits}/12")
    print(f"Keyword baseline accuracy: {keyword_hits}/12")

    print(
        "Answerable top-1 similarity range:",
        round(min(answerable_similarities), 4),
        "to",
        round(max(answerable_similarities), 4)
    )

    print("\nUnanswerable top-1 similarities:")
    for similarity in unanswerable_similarities:
        print(round(similarity, 4))


def answer(collection, question):
    """
    Answer a question using retrieved policy context.
    Return a fallback when retrieval confidence is below threshold.
    """
    results = retrieve(collection, question, k=3)

    best_similarity = results[0]["similarity"]
    sources = list(dict.fromkeys(
        item["source"] for item in results
    ))

    # Do not call the LLM if similarity is below threshold.
    if best_similarity < SIMILARITY_THRESHOLD:
        return FALLBACK_ANSWER, sources, best_similarity

    # Build policy context in the required format.
    context_parts = []

    for item in results:
        context_parts.append(
            f'[{item["source"]}]\n{item["text"]}'
        )

    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer only using the policy "
                "context provided. If the answer is not in the "
                "context, say you do not have enough information. "
                "Do not invent policy details."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n"
                f"QUESTION:\n{question}"
            )
        }
    ]

    response = call_llm(messages)

    return response, sources, best_similarity


def evaluate_answers(collection):
    """Compare grounded RAG answers with ungrounded LLM answers."""
    evaluation = pd.read_csv("data/raw/policy_eval.csv")
    output_rows = []

    mock_llm.reset()
    import src.llm_client as llm_client
    llm_client.reset_client_stats()

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        results = retrieve(collection, question, k=3)
        top1_source = results[0]["source"]
        top1_similarity = results[0]["similarity"]

        hit_at_3 = (
            pd.notna(expected_file)
            and expected_file in [item["source"] for item in results]
        )

        # Grounded answer uses the similarity threshold and policy context.
        grounded_answer, sources, similarity = answer(
            collection, question
        )

        # Ungrounded answer receives no policy context.
        ungrounded_messages = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question."
            },
            {
                "role": "user",
                "content": question
            }
        ]

        ungrounded_answer = call_llm(ungrounded_messages)

        output_rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 4),
            "hit_at_3": bool(hit_at_3),
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

        print(f"Evaluated {len(output_rows)} of {len(evaluation)} questions")

    output = pd.DataFrame(output_rows)
    output.to_csv("outputs/rag_eval.csv", index=False)

    answerable = evaluation["expected_fact"].notna()
    unanswerable = ~answerable

    grounded_correct = 0
    fallback_correct = 0

    for index, row in output.iterrows():
        expected_fact = evaluation.loc[index, "expected_fact"]

        if pd.notna(expected_fact):
            if str(expected_fact).lower() in row["grounded_answer"].lower():
                grounded_correct += 1
        elif row["grounded_answer"] == FALLBACK_ANSWER:
            fallback_correct += 1

    print("\nRAG ANSWER EVALUATION")
    print("---------------------")
    print("Total questions:", len(output))
    print("Grounded answerable facts correct:", grounded_correct, "/ 12")
    print("Unanswerable fallback correct:", fallback_correct, "/ 4")

    print("\nUngrounded answers:")
    print(output.loc[unanswerable, "ungrounded_answer"].to_string(index=False))

    print("\nRecovered rate limits:", llm_client.RATE_LIMIT_RECOVERIES)
    print("Saved outputs/rag_eval.csv")


def compare_chunk_sizes():
    """Compare retrieval and grounded answers for two chunk sizes."""
    evaluation = pd.read_csv("data/raw/policy_eval.csv")
    answerable = evaluation[evaluation["expected_file"].notna()]

    configurations = [
        (400, 60, "rag_400_60"),
        (200, 30, "rag_200_30")
    ]

    for size, overlap, collection_name in configurations:
        client, collection = build_vector_database(
            size=size,
            overlap=overlap,
            collection_name=collection_name
        )

        retrieval_hits = 0
        grounded_hits = 0

        mock_llm.reset()

        for _, row in answerable.iterrows():
            question = row["question"]
            expected_fact = str(row["expected_fact"]).lower()

            results = retrieve(collection, question, k=3)

            retrieved_text = " ".join(
                item["text"].lower() for item in results
            )

            if expected_fact in retrieved_text:
                retrieval_hits += 1

            grounded_response, sources, similarity = answer(
                collection, question
            )

            if expected_fact in grounded_response.lower():
                grounded_hits += 1

        print(f"\nChunk size: {size}, overlap: {overlap}")
        print("Total chunks:", collection.count())
        print(f"Expected fact in top 3: {retrieval_hits}/12")
        print(f"Grounded answers correct: {grounded_hits}/12")



def main():
    """Build the vector database and evaluate RAG answers."""
    client, collection = build_vector_database()
    evaluate_answers(collection)


if __name__ == "__main__":
    main()