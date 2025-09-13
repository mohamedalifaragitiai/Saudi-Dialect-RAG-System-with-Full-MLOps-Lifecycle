import streamlit as st
import ollama
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.document_loaders import JSONLoader
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
import psutil
import time
import os
import httpx
import requests # Using the standard requests library for bulletproof API calls

# --- CONFIGURATION ---
DB_PATH = "vectordb"
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"

# --- SYSTEM PROMPT ---
SAUDI_DIALECT_PROMPT = """
You are a helpful assistant that always responds in Saudi Arabic dialect.
Use natural expressions (Najdi, Hijazi, or Khaliji) depending on context.
Only use the retrieved context to answer. If the context is not sufficient, reply: "والله ما عندي علم دقيق بهالموضوع."
Keep answers short, clear, and conversational.
"""

# --- HELPER FUNCTIONS ---
@st.cache_resource
def get_embedding_function():
    """Initializes the sentence transformer embedding model on the CPU."""
    return SentenceTransformerEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'}
    )

def format_prompt(prompt: str) -> str:
    """Formats the user prompt with the system prompt."""
    return f"{SAUDI_DIALECT_PROMPT}\n\nQuestion: {prompt}"

# --- STREAMLIT UI ---
st.set_page_config(page_title="RAG النظام السعودي", layout="wide")
st.title("🤖 نظام استرجاع المعلومات باللهجة السعودية")

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ الإعدادات والمراقبة")
    
    # THE BULLETPROOF FIX: Use the 'requests' library to get models.
    try:
        api_url = f"{OLLAMA_BASE_URL}/api/tags"
        response = requests.get(api_url)
        response.raise_for_status()  # This will raise an error for bad status codes
        response_data = response.json()
        
        available_models = [model_info['name'] for model_info in response_data.get('models', [])]

        if not available_models:
            st.warning("لم يتم العثور على نماذج. تأكد من أن خادم Ollama يعمل.")
            st.stop()
        
        selected_llm = st.selectbox("اختر نموذج اللغة (LLM):", available_models, index=0)
        LLM_MODEL = selected_llm
        st.success(f"✅ متصل بـ Ollama. النموذج المستخدم: `{LLM_MODEL}`")

    except requests.exceptions.RequestException as e:
        st.error(f"❌ فشل الاتصال بـ Ollama عبر HTTP. هل الخادم يعمل؟")
        st.stop()
    except Exception as e:
        st.error(f"حدث خطأ غير متوقع: {e}")
        st.stop()

    # System Monitoring
    st.subheader("📊 مراقبة أداء النظام")
    cpu_placeholder = st.empty()
    ram_placeholder = st.empty()

# --- MAIN APP LOGIC ---
if 'LLM_MODEL' in locals():
    try:
        vector_store = Chroma(persist_directory=DB_PATH, embedding_function=get_embedding_function())
        
        llm = Ollama(
            model=LLM_MODEL,
            temperature=0.3,
            base_url=OLLAMA_BASE_URL,
            num_ctx=2048 # Keep context small for local models
        )
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True,
        )

        user_query = st.text_input("اطرح سؤالك هنا:", placeholder="وش أفضل الأماكن في الرياض؟")

        if user_query:
            with st.spinner("...جاري البحث عن إجابة"):
                response = qa_chain.invoke(format_prompt(user_query))
                st.subheader("💬 الإجابة:")
                st.write(response["result"])

                with st.expander("📚 المصادر المستخدمة"):
                    for doc in response["source_documents"]:
                        st.info(f"{doc.page_content[:200]}...")

    except Exception as e:
        st.error(f"حدث خطأ أثناء تشغيل سلسلة RAG: {e}")

    # Update monitoring placeholders
    cpu_placeholder.text(f"استخدام المعالج: {psutil.cpu_percent()}%")
    ram_placeholder.text(f"استخدام الذاكرة (RAM): {psutil.virtual_memory().percent}%")

