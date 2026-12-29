"""Section 11.2: what do a framework's defaults decide for you? Runs offline: a recorder stands in for the model.
    pip install llama-index-core langchain langchain-core wordllama        # run from this folder; uses chapter-09's knowledge base"""
import json, pathlib, inspect
from llama_index.core import Document, Settings, VectorStoreIndex, PromptTemplate
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CustomLLM, CompletionResponse, LLMMetadata
from wordllama import WordLlama
KB = json.load(open(pathlib.Path(__file__).parent.parent / "chapter-09" / "nilgiri_kb.json", encoding="utf-8"))
wl, sent = WordLlama.load(), []

class Recorder(CustomLLM):                                   # answers nothing, but keeps every prompt it receives
    @property
    def metadata(self): return LLMMetadata(model_name="recorder")
    def complete(self, prompt, **kw): sent.append(prompt); return CompletionResponse(text="(recorded)")
    def stream_complete(self, prompt, **kw): yield self.complete(prompt)
class Small(BaseEmbedding):
    def _get_query_embedding(self, q): return wl.embed([q])[0].tolist()
    def _get_text_embedding(self, t): return wl.embed([t])[0].tolist()
    async def _aget_query_embedding(self, q): return self._get_query_embedding(q)
Settings.llm, Settings.embed_model = Recorder(), Small()

if __name__ == "__main__":
    docs = [Document(text=d["title"] + ". " + d["text"], metadata={"doc": d["id"]}) for d in KB["docs"]]
    index = VectorStoreIndex.from_documents(docs); engine = index.as_query_engine()
    print("LlamaIndex defaults"); s = Settings.node_parser
    print(f"  splitter: {type(s).__name__}, {s.chunk_size} tokens with {s.chunk_overlap} overlap;  chunks returned: {engine.retriever.similarity_top_k};  search: {type(engine.retriever).__name__} (vectors only)")
    q = "What does alarm E-214 mean on the compressor?"; engine.query(q); p = sent[-1]
    print(f"  prompt sent for our question: {len(p.split())} words. Mentions citations: {'cite' in p.lower() or 'citation' in p.lower()}. Says what to do if the answer is missing: {any(w in p.lower() for w in ('not find', 'cannot', 'do not know', 'if the context'))}")
    print("  documents retrieved:", [n.metadata["doc"] for n in engine.retrieve(q)])
    def found(k): r = index.as_retriever(similarity_top_k=k); return sum(bool({n.metadata["doc"] for n in r.retrieve(x["q"])} & set(x["gold"])) for x in KB["questions"])
    print("  questions with a correct document among the results:", {k: f"{found(k)} of {len(KB['questions'])}" for k in (2, 4)})
    ours = PromptTemplate("You are a service assistant. Answer ONLY from the numbered sources and cite them like [2].\nIf they do not contain the answer, say: I could not find this in the service documents.\n\n{context_str}\n\nQuestion: {query_str}")
    engine = index.as_query_engine(similarity_top_k=4, text_qa_template=ours); engine.query(q); print("  after setting our own prompt, the first words sent are:", " ".join(sent[-1].split()[:9]))

    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    prompt = ChatPromptTemplate([("system", "Explain tax notices in plain English for {reader}."), ("user", "{question}")])
    chain = prompt | GenericFakeChatModel(messages=iter([AIMessage("A demand notice asks for payment.")])) | StrOutputParser()
    print("\nLangChain\n  the exact messages:", [(m.type, m.content) for m in prompt.invoke({"reader": "accountants", "question": "What is a demand notice?"}).to_messages()])
    print("  the chain's answer:", chain.invoke({"reader": "accountants", "question": "What is a demand notice?"}))
