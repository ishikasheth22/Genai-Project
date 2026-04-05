# ragpipeline.py

import os
import glob
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
import numpy as np
from litellm import completion

# -------- CONFIG --------
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "handbook"
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gemini/gemma-3-27b-it"
TOP_K = 5
SIM_THRESHOLD = 0.6

# -------- CHROMA --------
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBED_MODEL
)

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_func
)

# -------- CHUNKING --------
def chunk_text(text, max_chars=800):
    paragraphs = text.split("\n\n")
    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) < max_chars:
            current += " " + para
        else:
            chunks.append(current.strip())
            current = para

    if current:
        chunks.append(current.strip())

    return chunks


# -------- INGEST --------
def ingest_data(data_path="./gitlab-handbook"):
    docs, metas, ids = [], [], []
    files = glob.glob(os.path.join(data_path, "*.md"))

    i = 0
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_text(text)

        for chunk in chunks:
            docs.append(chunk)
            metas.append({"source": os.path.basename(file)})
            ids.append(f"id_{i}")
            i += 1

    collection.add(documents=docs, metadatas=metas, ids=ids)
    print("Ingestion complete")


# -------- BM25 --------
def build_bm25():
    docs = collection.get()["documents"]
    tokenized = [d.split() for d in docs]
    return BM25Okapi(tokenized), docs


# -------- RETRIEVE --------
def retrieve(query):
    results = collection.query(query_texts=[query], n_results=TOP_K)

    docs = results["documents"][0]
    dists = results["distances"][0]
    metas = results["metadatas"][0]

    filtered = []
    for d, dist, m in zip(docs, dists, metas):
        if dist < SIM_THRESHOLD:
            filtered.append((d, m["source"]))

    # BM25 fallback
    bm25, all_docs = build_bm25()
    scores = bm25.get_scores(query.split())
    top_idx = np.argsort(scores)[-TOP_K:]

    for idx in top_idx:
        filtered.append((all_docs[idx], "bm25"))

    return filtered[:TOP_K]


# -------- GENERATE --------
def generate_answer(query, contexts):
    if not contexts:
        return "NOT IN CONTEXT", []

    context_text = "\n\n".join([c[0] for c in contexts])

    prompt = f"""
You are a strict assistant.

Answer ONLY using the provided context.
If the answer is not present, reply exactly: NOT IN CONTEXT

Context:
{context_text}

Question:
{query}
"""

    response = completion(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    answer = response["choices"][0]["message"]["content"]
    sources = list(set([c[1] for c in contexts]))

    return answer, sources


# -------- PIPELINE --------
def rag_pipeline(query):
    contexts = retrieve(query)
    return generate_answer(query, contexts)