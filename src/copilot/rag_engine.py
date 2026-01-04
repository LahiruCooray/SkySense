# src/copilot/rag_engine.py
"""
RAG Engine for SkySense Copilot using LangChain

Implements retrieval-augmented generation with:
- Local embeddings (sentence-transformers)
- FAISS vector store
- LangChain retrieval chains
- Proper source attribution
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain


class SkySenseRAG:
    """
    RAG engine for flight log analysis knowledge retrieval.
    Uses local embeddings and FAISS for efficient retrieval.
    """

    def __init__(self, knowledge_base_path: str | None = None, api_key: str | None = None):
        self.knowledge_base_path = knowledge_base_path or (
            Path(__file__).parent / "embeddings" / "knowledge_base.json"
        )
        self.vector_store_path = Path(__file__).parent / "embeddings" / "vector_store"
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Groq API key not found. Set GROQ_API_KEY environment variable.")

        self.embeddings = None
        self.vector_store = None
        self.llm = None
        self.qa_chain = None

        print("Initializing SkySense RAG engine...")

    # ---------- Knowledge preparation ----------

    def _load_knowledge_base(self) -> Dict[str, Any]:
        if not os.path.exists(self.knowledge_base_path):
            raise FileNotFoundError(
                f"Knowledge base not found: {self.knowledge_base_path}\n"
                "Run knowledge_builder.py first to create it."
            )
        with open(self.knowledge_base_path, "r", encoding="utf-8") as f:
            knowledge = json.load(f)
        print(f"✓ Loaded knowledge base from {self.knowledge_base_path}")
        return knowledge

    def _create_documents(self, knowledge: Dict[str, Any]) -> List[Document]:
        docs: List[Document] = []

        # 1) Detector specifications
        for detector_name, spec in knowledge.get("detector_specs", {}).items():
            content = f"""
Detector: {detector_name}

Definition: {spec.get('definition', '')}

Detection Method: {spec.get('detection_method', '')}

Normal Behavior: {spec.get('normal_behavior', '')}

Thresholds:
{json.dumps(spec.get('thresholds', {}), indent=2)}

Common Causes:
{chr(10).join('- ' + cause for cause in spec.get('common_causes', []))}

Remediation Steps:
{chr(10).join(f"{i+1}. {step}" for i, step in enumerate(spec.get('remediation_steps', [])))}

Related Detectors: {', '.join(spec.get('related_detectors', []))}

Frequency: {spec.get('frequency', '')}
Severity Impact: {spec.get('severity_impact', '')}
"""
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": "detector_specs", "detector": detector_name, "type": "specification"},
                )
            )

        # 2) Terminology
        for term, definition in knowledge.get("terminology", {}).items():
            docs.append(
                Document(
                    page_content=f"Term: {term}\n\nDefinition: {definition}",
                    metadata={"source": "terminology", "term": term, "type": "glossary"},
                )
            )

        # 3) Normal ranges
        for metric, range_desc in knowledge.get("normal_ranges", {}).items():
            docs.append(
                Document(
                    page_content=f"Metric: {metric}\n\nNormal Range: {range_desc}",
                    metadata={"source": "normal_ranges", "metric": metric, "type": "reference"},
                )
            )

        # 4) Failure patterns
        for pattern in knowledge.get("failure_patterns", []):
            content = f"""
Failure Pattern: {pattern.get('pattern_name', '')}

Sequence:
{chr(10).join(f"{i+1}. {step}" for i, step in enumerate(pattern.get('sequence', [])))}

Indicators: {', '.join(pattern.get('indicators', []))}

Prevention: {pattern.get('prevention', '')}

Criticality: {pattern.get('criticality', '')}
"""
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "failure_patterns",
                        "pattern": pattern.get("pattern_name", ""),
                        "type": "pattern",
                        "criticality": pattern.get("criticality", ""),
                    },
                )
            )

        # 5) PX4 docs content
        for section, content in knowledge.get("px4_docs_content", {}).items():
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": "px4_docs", "section": section, "type": "documentation", "license": "CC BY 4.0"},
                )
            )

        print(f"✓ Created {len(docs)} documents from knowledge base")
        return docs

    def _split_documents(self, documents: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, length_function=len, separators=["\n\n", "\n", ". ", " ", ""]
        )
        split_docs = splitter.split_documents(documents)
        print(f"✓ Split into {len(split_docs)} chunks")
        return split_docs

    # ---------- Vector store & LLM ----------

    def _initialize_embeddings(self):
        print("Loading embedding model (this may take a moment)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("✓ Embedding model loaded (all-MiniLM-L6-v2)")

    def build_vector_store(self, force_rebuild: bool = False):
        if self.vector_store_path.exists() and not force_rebuild:
            print(f"Loading existing vector store from {self.vector_store_path}...")
            self._initialize_embeddings()
            self.vector_store = FAISS.load_local(
                str(self.vector_store_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            print("✓ Vector store loaded")
            return

        print("Building new vector store...")
        knowledge = self._load_knowledge_base()
        docs = self._create_documents(knowledge)
        chunks = self._split_documents(docs)
        self._initialize_embeddings()

        print("Creating FAISS index...")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)

        self.vector_store_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(str(self.vector_store_path))
        print(f"✓ Vector store saved to {self.vector_store_path}")

    def _initialize_llm(self):
        # Most recent langchain_groq uses 'model='; keep temperature low for factuality.
        self.llm = ChatGroq(
            groq_api_key=self.api_key,
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            max_tokens=1000,
        )
        print("✓ Groq LLM initialized (llama-3.3-70b-versatile)")

    # ---------- Chains ----------

    def _create_qa_chain(self):
        """Build the retrieval chain (v0.2+ pattern, no RetrievalQA)."""
        prompt_template = """You are SkySense Copilot, an expert drone flight log analyst for PX4 autopilot systems.

Answer concisely using the knowledge base context below. Keep responses under 150 words.

- For detectors/failures: List main causes and 2-3 fixes
- For terminology: Give clear definition with example
- For troubleshooting: Provide actionable steps
- If unsure, say "I need more specific flight data to answer that"

Context:
{context}

Question: {input}

Answer (concise):"""
        prompt = PromptTemplate(template=prompt_template, input_variables=["context", "input"])

        # Combine-docs chain using our prompt + LLM
        doc_chain = create_stuff_documents_chain(self.llm, prompt)

        # Retriever from FAISS
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})

        # Full RAG chain
        self.qa_chain = create_retrieval_chain(retriever, doc_chain)
        print("✓ Retrieval chain created")

    # ---------- Public API ----------

    def initialize(self, force_rebuild: bool = False):
        self.build_vector_store(force_rebuild=force_rebuild)
        self._initialize_llm()
        self._create_qa_chain()
        print("\n" + "=" * 60)
        print("SkySense RAG engine ready!")
        print("=" * 60)

    def build_knowledge_base(self, force_rebuild: bool = False):
        return self.initialize(force_rebuild=force_rebuild)

    def query(self, question: str, include_sources: bool = True) -> Dict[str, Any]:
        if self.qa_chain is None:
            raise RuntimeError("RAG engine not initialized. Call initialize() first.")

        # create_retrieval_chain expects {"input": "..."}
        result = self.qa_chain.invoke({"input": question})

        # result keys differ by LC version; prefer 'answer' then 'output_text'
        answer = (
            result.get("answer")
            or result.get("output_text")
            or result.get("result")
            or "No answer produced."
        )

        response: Dict[str, Any] = {"answer": answer, "question": question}

        if include_sources:
            # Sources may be under 'context' (list[Document]) in the new API
            src_docs = result.get("context") or result.get("source_documents") or []
            sources = []
            for doc in src_docs:
                try:
                    preview = (doc.page_content or "")[:200] + "..."
                    sources.append({"content": preview, "metadata": getattr(doc, "metadata", {})})
                except Exception:
                    continue
            if sources:
                response["sources"] = sources

        return response

    def get_relevant_context(self, question: str, k: int = 4) -> List[Document]:
        if self.vector_store is None:
            raise RuntimeError("Vector store not initialized")
        return self.vector_store.similarity_search(question, k=k)
