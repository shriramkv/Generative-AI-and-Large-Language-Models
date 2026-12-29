"""Sections 9.2 and 9.6: the Nilgiri chunks in Chroma, with metadata filters. pip install chromadb. Seconds."""
import chromadb
from rag_pipeline import kb, chunk, wl

def group(doc_id): return "commercial" if doc_id.startswith("QA-9") else "engineer"
rows = [{**c, "n": n} for d in kb["docs"] for n, c in enumerate(chunk(d))]
client = chromadb.EphemeralClient()                       # PersistentClient(path="...") keeps it on disk
store = client.create_collection("nilgiri", metadata={"hnsw:space": "cosine"})
store.add(ids=[f"{r['doc']}-{r['n']}" for r in rows],
          documents=[r["text"] for r in rows],
          embeddings=[v.tolist() for v in wl.embed([r["text"] for r in rows])],
          metadatas=[{"doc": r["doc"], "kind": r["doc"].split("-")[0], "group": group(r["doc"]), "version": 1} for r in rows])

def search(question, k=3, where=None):
    found = store.query(query_embeddings=[wl.embed([question])[0].tolist()], n_results=k, where=where)
    return [(m["doc"], round(1 - d, 2)) for m, d in zip(found["metadatas"][0], found["distances"][0])]

q = "The motor on our water pump is getting too hot and switching itself off."
print(store.count(), "chunks"); print("all documents    ", search(q))
print("fault guides only", search(q, where={"kind": "TRB"}))
q = "How long do we have to claim for a broken part?"
print("commercial user  ", search(q, where={"group": {"$in": ["engineer", "commercial"]}}))
print("engineer         ", search(q, where={"group": "engineer"}))
store.delete(where={"doc": "SOP-403"})                    # withdraw a document: every chunk must go
print(store.count(), "chunks after SOP-403 is withdrawn")
