import pandas as pd
from datasets import load_dataset
from prefect import task, flow
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.document_loaders import JSONLoader
import dvc.api
import json
import os

# --- CONFIGURATION ---
HF_DATASET_NAME = "Omartificial-Intelligence-Space/saudi-dialect-test-samples"
LOCAL_DATA_DIR = "data"
LOCAL_JSON_PATH = os.path.join(LOCAL_DATA_DIR, "saudi-dialect-test-samples.json")
DB_PATH = "vectordb"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

@task
def fetch_data_from_hf():
    """Downloads dataset from Hugging Face and saves as a structured JSON file."""
    print(f"Fetching dataset: {HF_DATASET_NAME}")
    dataset = load_dataset(HF_DATASET_NAME, split='train')
    
    output_data = [{"content": item["text"], "category": item["category"]} for item in dataset]
    
    os.makedirs(LOCAL_DATA_DIR, exist_ok=True)
    with open(LOCAL_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        
    print(f"Dataset saved to {LOCAL_JSON_PATH}")
    return LOCAL_JSON_PATH

@task
def version_data_with_dvc(file_path):
    """Tracks the data file with DVC."""
    print("Versioning data with DVC...")
    os.system(f"dvc add {file_path}")
    print("Data versioned. Remember to 'git add' the .dvc file and 'dvc push' to save.")

@task
def create_vector_store(file_path):
    """Loads, chunks, and indexes documents into ChromaDB."""
    print("Loading documents...")
    
    # FINAL CORRECTION: The jq schema to iterate over a list of objects is '.[]'
    loader = JSONLoader(
        file_path=file_path,
        jq_schema='.[]',
        content_key='content',
    )
    documents = loader.load()

    print(f"Successfully loaded {len(documents)} documents.")
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(documents)
    
    print(f"Creating embeddings with '{EMBEDDING_MODEL}' and indexing in ChromaDB...")
    embedding_func = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
    
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embedding_func, 
        persist_directory=DB_PATH
    )
    
    print(f"Vector store created successfully at '{DB_PATH}' with {len(chunks)} chunks.")
    return True

@flow(name="RAG Data Ingestion Flow")
def data_ingestion_pipeline():
    """The main Prefect flow to orchestrate data ingestion."""
    json_path = fetch_data_from_hf()
    version_data_with_dvc(json_path)
    create_vector_store(json_path)

if __name__ == "__main__":
    data_ingestion_pipeline()
