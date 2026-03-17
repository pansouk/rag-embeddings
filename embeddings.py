import os
from dotenv import load_dotenv
import voyageai
import numpy as np


# Utility: simple paragraph chunking
def load_chunks(path):
    text = open(path, encoding="utf-8").read()
    raw = text.split("\n\n")
    return [c.strip() for c in raw if c.strip()]


# Utility: cosine similarity
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0
    return float(np.dot(a, b) / denom)


# Main demo
def main():
    print("\n---- Minimal Embeddins Demo ----\n")

    load_dotenv()
    api_key = os.getenv("VOYAGE_API_KEY")
    if not api_key:
        raise RuntimeError("VOYAGE api key missing.")

    client = voyageai.Client(api_key=api_key)  # type: ignore

    # Load user text
    chunks = load_chunks("data/user_input.txt")
    print(f"Loaded {len(chunks)} chunks.\n")

    # Embed chunks
    print("Embedding chunks...")
    chunk_embeddings = client.embed(
        texts=chunks, model="voyage-3.5", input_type="document"
    ).embeddings
    print("Done.\n")

    while True:
        query = input("Enter your query ('exit' to stop): ").strip()
        if query.lower() in ("exit", "quit"):
            break

    # Embed query
    query_emd = client.embed(
        texts=[query], model="voyage-3.5", input_type="query"
    ).embeddings[0]

    # Compare with chunks
    scores = [
        (i, cosine_similarity(query_emd, vec)) for i, vec in enumerate(chunk_embeddings)
    ]
    scores.sort(key=lambda x: x[1], reverse=True)
    best_idx, best_score = scores[0]

    print("\n=== MATCHED CHUNK ========================")
    print(f"Chunk #{best_idx} (Score: {best_score:.4f})")
    print(chunks[best_idx])

    print("\n=== RAW EMBEDDINGS VECTOR ================")
    print(chunk_embeddings[best_idx])
    print("==========================================\n")


if __name__ == "__main__":
    main()
