"""SIMPLIFIED Streamlit Frontend - Vector Search ONLY"""

import streamlit as st
import requests
import os
import time  # Added for sleep function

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
    
    # Retrieval Mode
    mode_display = st.selectbox(
        "Retrieval Mode",
        ["Hybrid (Vector + Graph)", "Vector Only", "Graph Only"]
    )
    
    mode_map = {
        "Hybrid (Vector + Graph)": "hybrid",
        "Vector Only": "vector",
        "Graph Only": "graph"
    }
    selected_mode = mode_map[mode_display]
    
    top_k = st.slider("Number of sources", 1, 10, 5)
    
    with st.expander("🧠 Advanced Options"):
        enable_thinking = st.checkbox("Enable Thinking (Reasoning)", value=True)
        enable_history = st.checkbox("Enable History (Context)", value=True)
        enable_elimination = st.checkbox("Enable Elimination (Filtering)", value=True)
        enable_review = st.checkbox("Enable Review (Validation)", value=True)
    
    st.markdown("---")
    
    # Enhanced System Status
    st.subheader("📊 System Status")
    
    # Initialize session state for status
    if 'system_status' not in st.session_state:
        st.session_state.system_status = None
    if 'auto_refresh' not in st.session_state:
        st.session_state.auto_refresh = False
        
    def check_status():
        try:
            # Increased timeout to 180s for first-time model loading (can take 90-120s)
            res = requests.get(f"{API_URL}/debug/state", timeout=180)
            if res.status_code == 200:
                st.session_state.system_status = res.json()
            else:
                st.session_state.system_status = {"error": "API Error"}
        except Exception as e:
            st.session_state.system_status = {"error": str(e)}

    # Auto-check on load if empty
    if st.session_state.system_status is None:
        check_status()
    
    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        if st.button("🔄 Refresh Now", use_container_width=True):
            check_status()
    with col_btn2:
        st.session_state.auto_refresh = st.checkbox("Auto-refresh", value=st.session_state.auto_refresh)
    
    # Auto refresh if enabled
    if st.session_state.auto_refresh:
        import time
        time.sleep(5)
        check_status()
        st.rerun()
        
    status_data = st.session_state.system_status
    
    if status_data:
        status_type = status_data.get("status", "unknown")
        
        # === STATUS BAR ===
        if "error" in status_data:
            st.error(f"❌ **OFFLINE**")
            st.caption(f"Error: {status_data['error']}")
            st.info("💡 Try restarting the API with DEMARRER.bat")
            
        elif status_type == "initializing":
            st.warning("🔄 **INITIALIZING**")
            st.caption(status_data.get("message", "Loading models..."))
            # Progress simulation
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
                time.sleep(0.01)
            st.info("⏳ First startup takes 30-60 seconds. Subsequent starts are faster.")
            
        elif status_type == "online":
            # === ONLINE STATUS ===
            st.success("✅ **SYSTEM ONLINE**")
            
            # === KEY METRICS (CARDS) ===
            stats = status_data.get('stats', {})
            vector_stats = stats.get('vector_store', {})
            graph_stats = stats.get('graph_rag', {})
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                chunks = vector_stats.get('num_chunks', 0)
                st.metric(
                    label="📚 Vector Chunks",
                    value=f"{chunks:,}",
                    help="Total number of text chunks indexed"
                )
            
            with col2:
                entities = graph_stats.get('num_entities', 0)
                st.metric(
                    label="🕸️ Graph Entities",
                    value=f"{entities:,}",
                    help="Named entities in knowledge graph"
                )
            
            with col3:
                edges = graph_stats.get('num_edges', 0)
                st.metric(
                    label="🔗 Graph Relations",
                    value=f"{edges:,}",
                    help="Connections between entities"
                )
            
            # === COMPONENTS HEALTH (VISUAL) ===
            with st.expander("🔧 Component Health (12 Modules)", expanded=False):
                components = status_data.get('components', {})
                active_count = sum(1 for status in components.values() if "Active" in status)
                total_count = len(components)
                
                # Health percentage
                health_pct = (active_count / total_count * 100) if total_count > 0 else 0
                st.progress(health_pct / 100)
                st.caption(f"**{active_count}/{total_count}** components active ({health_pct:.0f}%)")
                
                st.markdown("---")
                
                # Group components by category
                core = ["document_loader", "text_chunker", "embedding_model", "vector_store"]
                advanced = ["graph_rag", "hybrid_retriever"]
                intel = ["thinking_module", "history_module", "review_module", "elimination_module"]
                other = ["answer_generator", "evaluator"]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**🔹 Core Components**")
                    for name in core:
                        if name in components:
                            status = components[name]
                            icon = "✅" if "Active" in status else "❌"
                            st.caption(f"{icon} {name.replace('_', ' ').title()}")
                    
                    st.markdown("**🔹 Advanced RAG**")
                    for name in advanced:
                        if name in components:
                            status = components[name]
                            icon = "✅" if "Active" in status else "❌"
                            st.caption(f"{icon} {name.replace('_', ' ').title()}")
                
                with col2:
                    st.markdown("**🔹 Intelligence Modules**")
                    for name in intel:
                        if name in components:
                            status = components[name]
                            icon = "✅" if "Active" in status else "❌"
                            st.caption(f"{icon} {name.replace('_', ' ').title()}")
                    
                    st.markdown("**🔹 Generation & Eval**")
                    for name in other:
                        if name in components:
                            status = components[name]
                            icon = "✅" if "Active" in status else "❌"
                            st.caption(f"{icon} {name.replace('_', ' ').title()}")
                    
            # === CONFIGURATION ===
            with st.expander("⚙️ System Configuration", expanded=False):
                config_info = stats.get('config', {})
                
                st.markdown("**Models:**")
                st.code(f"""
Embedding: {config_info.get('embedding_model', 'N/A')}
Generation: {config_info.get('generation_model', 'N/A')}
                """.strip())
                
                st.markdown("**Processing:**")
                st.code(f"""
Chunk Size: {config_info.get('chunk_size', 'N/A')} characters
Storage: {config_info.get('storage_dir', 'N/A')}
                """.strip())
        else:
            st.warning(f"⚠️ Unknown status: {status_type}")

# Main tabs
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Ask Questions", "📤 Upload Documents", "🕸️ Knowledge Graph", "⚖️ Evaluation"])

# Tab 1: Query
with tab1:
    st.subheader("Ask a Question")
    
    query = st.text_area(
        "Enter your question:",
        height=100,
        placeholder="e.g., What are the types of reliability monitoring?"
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        search_btn = st.button("🚀 Get Answer", type="primary")
    with col2:
        st.caption(f"Mode: {mode_display}")
    
    if search_btn:
        if not query:
            st.warning("Please enter a question")
        else:
            with st.spinner(f"Searching ({selected_mode} mode)..."):
                try:
                    payload = {
                        "query": query,
                        "top_k": top_k,
                        "mode": selected_mode,
                        "enable_thinking": enable_thinking,
                        "enable_history": enable_history,
                        "enable_elimination": enable_elimination,
                        "enable_review": enable_review
                    }
                    
                    response = requests.post(f"{API_URL}/query", json=payload)
                    
                    if response.status_code == 200:
                        data = response.json()
                        
                        # Thinking Process
                        if data.get("thinking"):
                            with st.expander("🧠 Thinking Process (Reasoning)", expanded=True):
                                st.info(data["thinking"])
                        
                        # Answer
                        st.markdown("### 💡 Answer")
                        st.markdown(data["answer"])
                        
                        # Review Status
                        if data.get("reviewed"):
                             st.success("✅ Reviewed & Validated")
                        
                        st.markdown("---")
                        
                        # Sources
                        if data["num_sources"] > 0:
                            st.subheader(f"📚 Sources ({data['num_sources']})")
                            for idx, source in enumerate(data["sources"]):
                                score = source.get('score', 0)
                                vector_score = source.get('vector_score', 0)
                                graph_score = source.get('graph_score', 0)
                                
                                score_details = f"Score: {score:.3f}"
                                if selected_mode == "hybrid":
                                    score_details += f" (Vector: {vector_score:.3f}, Graph: {graph_score:.3f})"
                                
                                with st.expander(f"Source {idx+1} - {score_details}"):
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
        with st.spinner("Processing (Vector + Graph)..."):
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

# Tab 3: Graph Visualization
with tab3:
    st.subheader("🕸️ Knowledge Graph Visualization")
    
    if st.button("Generate Graph Visualization"):
        with st.spinner("Generating graph visualization..."):
            try:
                res = requests.get(f"{API_URL}/graph/visualize")
                if res.status_code == 200:
                    data = res.json()
                    nodes = data.get("nodes", [])
                    edges = data.get("edges", [])
                    stats = data.get("stats", {})
                    
                    if len(nodes) == 0:
                        st.warning("Empty graph - no entities extracted yet. Upload documents first!")
                    else:
                        # Display stats
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total Nodes", stats.get("total_nodes", 0))
                        col2.metric("Total Edges", stats.get("total_edges", 0))
                        col3.metric("Entities Extracted", stats.get("total_nodes", 0) - stats.get("total_chunks", 0))
                        
                        st.success(f"✅ Graph generated with {len(nodes)} nodes and {len(edges)} edges")
                        
                        # Display sample entities
                        st.write("**Sample Entities:**")
                        entity_nodes = [n for n in nodes if n.get("type") == "entity"][:10]
                        if entity_nodes:
                            for node in entity_nodes:
                                st.write(f"- **{node['label']}** ({node.get('entity_type', 'UNKNOWN')})")
                        
                        # Show graph data in expandable section
                        with st.expander("📊 Full Graph Data"):
                            st.json({"nodes": nodes[:20], "edges": edges[:20], "stats": stats})
                        
                        st.info("💡 For full graph visualization, use external tools like Gephi or Cytoscape with the exported data.")
                else:
                    st.error(f"Failed to generate graph: {res.text}")
            except Exception as e:
                st.error(f"Error: {e}")

# Tab 4: Evaluation
with tab4:
    st.subheader("⚖️ System Evaluation")
    st.markdown("Run an evaluation on a specific query using LLM-as-a-Judge.")
    
    eval_query = st.text_input("Evaluation Query", placeholder="Enter a test question...")
    reference_answer = st.text_area("Reference Answer (Optional)", placeholder="Enter the ideal answer (ground truth)...")
    
    if st.button("Run Evaluation"):
        if not eval_query:
            st.warning("Please enter a query")
        else:
            with st.spinner("Running evaluation pipeline (this may take a moment)..."):
                try:
                    payload = {
                        "query": eval_query,
                        "reference_answer": reference_answer if reference_answer else None
                    }
                    
                    res = requests.post(f"{API_URL}/evaluation/run", json=payload)
                    
                    if res.status_code == 200:
                        data = res.json()
                        metrics = data.get("metrics", {})
                        
                        # Display Results
                        st.success("Evaluation Complete!")
                        
                        # Generated Answer
                        st.markdown("### 🤖 Generated Answer")
                        st.info(data.get("answer"))
                        
                        # Overall Score
                        overall = metrics.get('overall_score', 0)
                        st.metric("Overall Score", f"{overall:.1%}")
                        
                        # Detailed Metrics
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("#### 📏 Quantitative Metrics")
                            st.write(f"**Answer Length:** {metrics.get('answer_length')} words")
                            st.write(f"**Sources Used:** {metrics.get('num_sources_used')}")
                            if 'rouge' in metrics:
                                st.write(f"**ROUGE-L:** {metrics['rouge'].get('rougeL', 0):.3f}")
                        
                        with col2:
                            st.markdown("#### 👨‍⚖️ LLM Judge")
                            judge = metrics.get('judge', {})
                            
                            # Check if judge has valid scores (not just errors)
                            has_valid_scores = 'relevance' in judge or 'accuracy' in judge
                            has_error = 'error' in judge
                            
                            if has_valid_scores:
                                # Display judge scores
                                st.write(f"**Relevance:** {judge.get('relevance', 0):.1%}")
                                st.write(f"**Accuracy:** {judge.get('accuracy', 0):.1%}")
                                st.write(f"**Completeness:** {judge.get('completeness', 0):.1%}")
                                st.write(f"**Clarity:** {judge.get('clarity', 0):.1%}")
                                if 'justification' in judge:
                                    st.caption(f"*{judge['justification']}*")
                            elif has_error:
                                st.warning(f"⚠️ Judge Error: {judge['error']}")
                                st.info("System switched to heuristic scoring")
                            else:
                                st.info("📊 Computing judge evaluation...")
                                st.write(f"**Judge Status:** Initializing")
                                
                    else:
                        st.error(f"Evaluation failed: {res.text}")
                except Exception as e:
                    st.error(f"Error: {e}")
