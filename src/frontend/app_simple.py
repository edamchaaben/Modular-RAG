"""SIMPLIFIED Streamlit Frontend - Vector Search ONLY"""

import streamlit as st
import requests
import os

# API configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Page configuration
st.set_page_config(
    page_title="RAG System",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Document Q&A System")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    top_k = st.slider("Number of sources", 1, 10, 5)
    similarity_threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.3, 0.05)
    
    st.markdown("---")
    
    # System Status
    st.subheader("📊 System Status")
    if st.button("Check Health"):
        try:
            res = requests.get(f"{API_URL}/health")
            if res.status_code == 200:
                data = res.json()
                if data.get('vector_store_stats'):
                    st.success(f"✓ Online")
                    st.metric("Chunks", data['vector_store_stats'].get('num_chunks', 0))
                else:
                    st.warning("No data loaded")
            else:
                st.error("API Offline")
        except:
            st.error("Cannot connect to API")

# Main tabs
tab1, tab2 = st.tabs(["🔍 Ask Questions", "📤 Upload Documents"])

# Tab 1: Query
with tab1:
    st.subheader("Ask a Question")
    
    query = st.text_area(
        "Enter your question:",
        height=100,
        placeholder="e.g., What are the types of reliability monitoring?"
    )
    
    if st.button("🚀 Get Answer", type="primary"):
        if not query:
            st.warning("Please enter a question")
        else:
            with st.spinner("Searching..."):
                try:
                    payload = {
                        "query": query,
                        "top_k": top_k,
                        "similarity_threshold": similarity_threshold
                    }
                    
                    response = requests.post(f"{API_URL}/query", json=payload)
                    
                    if response.status_code == 200:
                        data = response.json()
                        
                        # Answer
                        st.markdown("### 💡 Answer")
                        st.markdown(data["answer"])
                        
                        st.markdown("---")
                        
                        # Sources
                        if data["num_sources"] > 0:
                            st.subheader(f"📚 Sources ({data['num_sources']})")
                            for idx, source in enumerate(data["sources"]):
                                with st.expander(f"Source {idx+1} - Score: {source.get('score', 0):.3f}"):
                                    st.markdown(f"**Text:** {source['chunk']}")
                                    st.json(source.get('metadata', {}))
                    else:
                        st.error(f"Error: {response.text}")
                        
                except Exception as e:
                    st.error(f"Connection error: {str(e)}")

# Tab 2: Upload
with tab2:
    st.subheader("Upload Documents")
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=['pdf', 'txt', 'docx']
    )
    
    if uploaded_file and st.button("Upload & Process"):
        with st.spinner("Processing..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                res = requests.post(f"{API_URL}/upload", files=files)
                
                if res.status_code == 200:
                    st.success("✓ Document processed successfully!")
                    data = res.json()
                    st.info(f"Created {data['num_chunks']} chunks")
                else:
                    st.error(f"Upload failed: {res.text}")
            except Exception as e:
                st.error(f"Error: {e}")
    
    # List documents
    st.markdown("---")
    st.subheader("Existing Documents")
    
    if st.button("Refresh List"):
        try:
            res = requests.get(f"{API_URL}/documents")
            if res.status_code == 200:
                docs = res.json().get("documents", [])
                if docs:
                    for doc in docs:
                        col1, col2 = st.columns([4, 1])
                        col1.write(f"**{doc['filename']}**")
                        col1.caption(f"ID: {doc['doc_id']}")
                        if col2.button("Delete", key=doc['doc_id']):
                            del_res = requests.delete(f"{API_URL}/documents/{doc['doc_id']}")
                            if del_res.status_code == 200:
                                st.success("Deleted!")
                                st.rerun()
                            else:
                                st.error("Delete failed")
                else:
                    st.info("No documents uploaded yet")
        except:
            st.error("Could not fetch documents")
