# RAG Embeddings Demo

A minimal Retrieval-Augmented Generation (RAG) demo using [Voyage AI](https://www.voyageai.com) embeddings.

---

## How it works

```
Load text file → Split into chunks → Embed chunks → Take user query → Embed query → Compare → Show best match
```

---

## App Logic

### 1. Load and chunk the document (`load_chunks`)

The app reads a plain text file (`data/user_input.txt`) and splits it into paragraphs by splitting on double newlines (`\n\n`). Each paragraph becomes a **chunk** — a small piece of text that can be individually searched.

```python
def load_chunks(path):
    text = open(path, encoding="utf-8").read()
    raw = text.split("\n\n")
    return [c.strip() for c in raw if c.strip()]
```

### 2. Embed the chunks (document embeddings)

All chunks are sent to the Voyage AI API using the `voyage-3.5` model with `input_type="document"`. The API returns a **vector** (list of floating-point numbers) for each chunk. These vectors capture the semantic meaning of each paragraph.

```python
chunk_embeddings = client.embed(
    texts=chunks, model="voyage-3.5", input_type="document"
).embeddings
```

### 3. Accept a user query

The app prompts the user to type a question. The loop exits when the user types `exit` or `quit`.

### 4. Embed the query (query embedding)

The user's question is also converted into a vector using the same model, but with `input_type="query"`. Using different input types allows the model to optimise the vectors for search (query vs document).

```python
query_emd = client.embed(
    texts=[query], model="voyage-3.5", input_type="query"
).embeddings[0]
```

### 5. Compare query against chunks (`cosine_similarity`)

The query vector is compared against every chunk vector using **cosine similarity** — a measure of how closely two vectors point in the same direction, regardless of their magnitude.

```
cosine_similarity = (a · b) / (|a| × |b|)
```

- **1.0** → identical direction (very similar meaning)
- **0.0** → perpendicular (unrelated)
- **-1.0** → opposite direction

```python
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0
    return float(np.dot(a, b) / denom)
```

### 6. Return the best matching chunk

All (chunk_index, score) pairs are sorted by score descending. The top result — the chunk most semantically similar to the query — is printed along with its score and raw embedding vector.

---

## Setup

### Requirements

- Python 3.9+
- [uv](https://github.com/astral-sh/uv) (package manager)
- A Voyage AI API key

### Install dependencies

```bash
uv sync
```

### Configure API key

Create a `.env` file in the project root:

```
VOYAGE_API_KEY=your_api_key_here
```

### Add your document

Place the text you want to search in:

```
data/user_input.txt
```

Separate paragraphs with a blank line — each paragraph becomes one searchable chunk.

### Run

```bash
uv run python embeddings.py
```

---

## Project structure

```
rag-embeddings/
├── embeddings.py       # Main app
├── data/
│   └── user_input.txt  # Your text document
├── .env                # API key (not committed)
└── README.md
```
