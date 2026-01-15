"""Streamlit frontend for the Modular Advanced RAG system"""

import streamlit as st
import requests
import os
import json

# API configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Page configuration
st.set_page_config(
    page_title="Advanced RAG System",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .thinking-box {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #b0d4ff;
        margin-bottom: 1rem;
    }
    .review-box {
        background-color: #fff0f0;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffb0b0;
        margin-top: 1rem;
    }
    .source-box {
        background-color: #f8f9fa;
        padding: 0.8rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">🧠 Advanced Modular RAG</div>', unsafe_allow_html=True)

# Sidebar Settings
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Mode Selection
    st.subheader("Retrieval Strategy")
    retrieval_mode = st.selectbox(
        "Mode",
        ["hybrid", "vector", "graph"],
        help="Hybrid combines Vector (semantic) and Graph (relational) search"
    )
    
    # Advanced Toggles
    st.subheader("Intelligence Modules")
    enable_thinking = st.checkbox("Enable Thinking (Reasoning)", value=True)
    enable_review = st.checkbox("Enable Review (Quality Check)", value=True)
    
    st.markdown("---")
    
    # Parameters
    st.subheader("Parameters")
    top_k = st.slider("Sources to retrieve", 1, 10, 5)
    similarity_threshold = st.slider("Similarity Threshold", 0.0, 1.0, 0.5, 0.05)
    
    st.markdown("---")
    
    # System Status
    st.subheader("📊 System Status")
    if st.button("Check Health"):
        try:
            res = requests.get(f"{API_URL}/health")
            st.json(res.json())
        except:
            st.error("API Offline")

# Main Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Chat & Query", "📤 Document Upload", "📈 Knowledge Graph"])

# --- TAB 1: QUERY ---
with tab1:
    st.subheader("Ask the Knowledge Base")
    
    query = st.text_area("Enter your question:", height=100, placeholder="e.g., What are the main tools for reliability monitoring?")
    
    if st.button("🚀 Generate Answer", type="primary"):
        if not query:
            st.warning("Please enter a question.")
        else:
            with st.spinner("🧠 Thinking and Retrieving..."):
                try:
                    payload = {
                        "query": query,
                        "top_k": top_k,
                        "similarity_threshold": similarity_threshold,
                        "mode": retrieval_mode,
                        "enable_thinking": enable_thinking,
                        "enable_review": enable_review
                    }
                    
                    response = requests.post(f"{API_URL}/query", json=payload)
                    
                    if response.status_code == 200:
                        data = response.json()
                        
                        # 1. Thinking Process (if enabled)
                        if data.get("thinking_process"):
                            with st.expander("🤔 Thinking Process (Click to expand)", expanded=False):
                                st.markdown(f"```markdown\n{data['thinking_process']}\n```")
                        
                        # 2. Answer
                        st.markdown("### 💡 Answer")
                        st.markdown(data["answer"])
                        
                        # 3. Review Feedback (if enabled)
                        if data.get("review_feedback"):
                            review = data["review_feedback"]
                            if review["approved"]:
                                st.success(f"✅ Answer Verified (Confidence: {review['confidence']:.1%})")
                            else:
                                st.warning(f"⚠️ Answer flagged for review (Confidence: {review['confidence']:.1%})")
                                st.write("Feedback:", review["feedback"])
                        
                        st.markdown("---")
                        
                        # 4. Sources
                        st.subheader(f"📚 Sources Used ({data['num_sources']})")
                        for idx, source in enumerate(data["sources"]):
                            with st.expander(f"Source {idx+1} (Score: {source.get('score', 0):.2f})"):
                                st.markdown(f"**Content:** {source['chunk']}")
                                st.markdown(f"**Metadata:** `{source.get('metadata', {})}`")
                                
                    else:
                        st.error(f"Error: {response.text}")
                        
                except Exception as e:
                    st.error(f"Connection Error: {str(e)}")

# --- TAB 2: UPLOAD ---
with tab2:
    st.subheader("Add Documents to Knowledge Graph")
    
    uploaded_file = st.file_uploader("Choose PDF, TXT, or DOCX", type=['pdf', 'txt', 'docx'])
    
    if uploaded_file and st.button("Upload & Process"):
        with st.spinner("Processing (Chunking + Embedding + Graph Construction)..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                res = requests.post(f"{API_URL}/upload", files=files)
                
                if res.status_code == 200:
                    st.success("Document successfully processed!")
                    st.json(res.json())
                else:
                    st.error(f"Upload failed: {res.text}")
            except Exception as e:
                st.error(f"Error: {e}")

    # List Documents
    st.markdown("---")
    st.subheader("Existing Documents")
    if st.button("Refresh List"):
        try:
            res = requests.get(f"{API_URL}/documents")
            if res.status_code == 200:
                docs = res.json().get("documents", [])
                for doc in docs:
                    col1, col2 = st.columns([4, 1])
                    col1.text(f"{doc['filename']} (ID: {doc['doc_id']})")
                    if col2.button("Delete", key=doc['doc_id']):
                        requests.delete(f"{API_URL}/documents/{doc['doc_id']}")
                        st.rerun()
        except:
            st.error("Could not fetch documents")

# --- TAB 3: GRAPH ---
with tab3:
    st.subheader("Knowledge Graph Visualization")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        st.info("Visualizing relationships between Documents, Chunks, and Entities.")
    with col2:
        if st.button("🔄 Refresh Graph"):
            st.rerun()
    
    try:
        with st.spinner("Generating Graph Visualization..."):
            response = requests.get(f"{API_URL}/graph/visualize")
            
            if response.status_code == 200:
                html_content = response.text
                import streamlit.components.v1 as components
                components.html(html_content, height=750, scrolling=True)
            else:
                st.warning("Graph visualization not available yet. Upload documents first!")
                st.error(f"Status: {response.status_code}")
                
    except Exception as e:
        st.error(f"Error loading graph: {str(e)}")