import os
import pytest
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

DB_PATH = "vectordb"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

@pytest.fixture
def vector_store():
    """Fixture to load the Chroma vector store."""
    assert os.path.exists(DB_PATH), "Vector database not found. Run the ingestion pipeline first."
    embedding_func = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(persist_directory=DB_PATH, embedding_function=embedding_func)

def test_retriever_returns_documents(vector_store):
    """Test that the retriever returns a list of documents."""
    retriever = vector_store.as_retriever()
    result = retriever.invoke("test query")
    assert isinstance(result, list)
    assert len(result) > 0, "Retriever returned no documents."

def test_document_content(vector_store):
    """Test that retrieved documents have page_content."""
    retriever = vector_store.as_retriever()
    result = retriever.invoke("الطقس في جدة")
    for doc in result:
        assert hasattr(doc, 'page_content')
        assert isinstance(doc.page_content, str)

