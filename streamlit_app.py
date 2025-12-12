"""
Streamlit Chat Interface for RAG System.
This module provides an interactive chat interface with document display and memory.
"""

import streamlit as st
import json
from datetime import datetime
from typing import List, Dict, Any
import logging
import os

from rag_agent import RAGAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(
    page_title="RAG Chat System",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 1rem;
        margin: 0.5rem 0;
        max-width: 80%;
        border: none;
    }
    .user-message {
        background-color: #007bff;
        color: white;
        margin-left: auto;
        margin-right: 0;
        border: none;
    }
    .assistant-message {
        background-color: #f1f3f4;
        color: #333;
        margin-left: 0;
        margin-right: auto;
        border: none;
    }
    .document-card {
        border: none;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #fafafa;
    }
    .score-badge {
        background-color: #1f77b4;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 12px;
        font-size: 0.8rem;
    }
    .sidebar-content {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitChatInterface:
    """Streamlit-based chat interface for RAG system."""
    
    def __init__(self):
        """Initialize the chat interface."""
        self.setup_session_state()
        
    def setup_session_state(self):
        """Initialize Streamlit session state variables."""
        if "rag_agent" not in st.session_state:
            st.session_state.rag_agent = None
        
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        if "vector_store_ready" not in st.session_state:
            st.session_state.vector_store_ready = False
        
        if "initialization_error" not in st.session_state:
            st.session_state.initialization_error = None
        
        if "last_retrieved_docs" not in st.session_state:
            st.session_state.last_retrieved_docs = []
    
    def initialize_rag_agent(self) -> bool:
        """
        Initialize RAG agent with error handling.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if st.session_state.rag_agent is None:
                with st.spinner("🤖 Initializing RAG Agent..."):
                    # Get configuration from environment or use defaults
                    model_name = os.getenv("GROQ_MODEL", "llama3-8b-8192")
                    max_history = int(os.getenv("MAX_CHAT_HISTORY", 10))
                    top_k = int(os.getenv("TOP_K_RESULTS", 5))
                    
                    st.session_state.rag_agent = RAGAgent(
                        model_name=model_name,
                        max_chat_history=max_history,
                        top_k_results=top_k
                    )
                    
                    # Setup vector store
                    if not st.session_state.rag_agent.setup_vector_store():
                        st.session_state.initialization_error = "Failed to setup vector store. Please check MongoDB connection and data."
                        return False
                    
                    st.session_state.vector_store_ready = True
                    st.success("✅ RAG Agent initialized successfully!")
                    return True
            
            return st.session_state.vector_store_ready
            
        except Exception as e:
            error_msg = f"Failed to initialize RAG Agent: {str(e)}"
            st.session_state.initialization_error = error_msg
            logger.error(error_msg)
            return False
    
    def display_header(self):
        """Display the main header."""
        st.markdown('<h1 class="main-header">RAG Chat System</h1>', unsafe_allow_html=True)
    
    def display_sidebar(self):
        """Display sidebar with controls and information."""
        with st.sidebar:
            st.markdown('<div class="sidebar-content">', unsafe_allow_html=True)
            
            st.markdown("### Controls")
            
            # Clear conversation button
            if st.button("Clear Conversation", type="secondary", use_container_width=True):
                if st.session_state.rag_agent:
                    st.session_state.rag_agent.clear_memory()
                st.session_state.messages = []
                st.session_state.last_retrieved_docs = []
                st.rerun()
            
            # Rebuild vector store button
            if st.button("Rebuild Vector Store", type="secondary", use_container_width=True):
                if st.session_state.rag_agent:
                    with st.spinner("Rebuilding vector store..."):
                        if st.session_state.rag_agent.setup_vector_store(force_rebuild=True):
                            st.success("Vector store rebuilt!")
                        else:
                            st.error("Failed to rebuild vector store")
                st.rerun()
            
            st.markdown("---")
            
            # Display statistics if agent is ready
            if st.session_state.vector_store_ready and st.session_state.rag_agent:
                st.markdown("### System Stats")
                
                try:
                    stats = st.session_state.rag_agent.get_stats()
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Documents", stats["vector_store_stats"]["total_documents"])
                        st.metric("Model", stats["llm_model"].split("/")[-1])
                    
                    with col2:
                        st.metric("Chat History", stats["conversation_length"])
                        st.metric("Top K Results", stats["top_k_results"])
                    
                except Exception as e:
                    st.error(f"Error loading stats: {str(e)}")
            
            st.markdown("---")
            
            # Configuration info
            st.markdown("### Configuration")
            st.info(f"""
            **Model**: {os.getenv('GROQ_MODEL', 'llama3-8b-8192')}
            
            **Max History**: {os.getenv('MAX_CHAT_HISTORY', '10')}
            
            **Top K Results**: {os.getenv('TOP_K_RESULTS', '5')}
            
            **Database**: {os.getenv('MONGODB_DB_NAME', 'appmixo')}
            """)
            
            st.markdown('</div>', unsafe_allow_html=True)
    

    
    def display_chat_history(self):
        """Display chat history with streamlit chat elements."""
        for message in st.session_state.messages:
            role = message["role"]
            content = message["content"]
            
            if role == "user":
                with st.chat_message("user"):
                    st.write(content)
            
            elif role == "assistant":
                with st.chat_message("assistant"):
                    st.write(content)
                    
                    # Show expandable documents if this was the last message
                    if message == st.session_state.messages[-1] and st.session_state.last_retrieved_docs:
                        with st.expander(f"📚 Referenced {len(st.session_state.last_retrieved_docs)} documents", expanded=False):
                            for i, doc_result in enumerate(st.session_state.last_retrieved_docs, 1):
                                doc = doc_result["document"]
                                score = doc_result["score"]
                                original_doc = doc.get("original_doc", {})
                                
                                st.markdown(f"**Document {i}** (Relevance: {score:.3f})")
                                
                                # Show the full MongoDB document in a clean format
                                if original_doc:
                                    # Create a clean display of the MongoDB document
                                    doc_display = {}
                                    for key, value in original_doc.items():
                                        if key != "_id":  # Skip MongoDB ObjectId
                                            doc_display[key] = value
                                    
                                    # Display each field in a nice format
                                    for key, value in doc_display.items():
                                        if key.lower() in ['title', 'name', 'product_name']:
                                            st.markdown(f"**{key.title()}:** {value}")
                                        elif key.lower() in ['price', 'cost']:
                                            st.markdown(f"**{key.title()}:** {value}")
                                        elif key.lower() in ['rating', 'stars', 'score']:
                                            st.markdown(f"**{key.title()}:** {value}")
                                        elif key.lower() in ['asin', 'id', 'sku']:
                                            st.markdown(f"**{key.upper()}:** `{value}`")
                                        elif key.lower() in ['url', 'link', 'producturl', 'product_url']:
                                            if str(value).startswith('http'):
                                                st.markdown(f"**{key.title()}:** [View Product]({value})")
                                            else:
                                                st.markdown(f"**{key.title()}:** {value}")
                                        elif key.lower() in ['category', 'categoryid', 'category_id']:
                                            st.markdown(f"**{key.title()}:** {value}")
                                        else:
                                            st.markdown(f"**{key.title()}:** {value}")
                                else:
                                    # Fallback to text content
                                    st.markdown(f"**Content:** {doc['text_content']}")
                                
                                if i < len(st.session_state.last_retrieved_docs):
                                    st.divider()
    
    def process_user_input(self, user_input: str):
        """
        Process user input and generate response.
        
        Args:
            user_input: User's input message
        """
        if not user_input.strip():
            return
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Add user message to chat history
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "timestamp": timestamp
        })
        
        # Generate response
        with st.spinner("🤔 Thinking..."):
            try:
                result = st.session_state.rag_agent.generate_response(user_input)
                
                # Add assistant message to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["response"],
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                })
                
                # Store retrieved documents for display
                st.session_state.last_retrieved_docs = result.get("retrieved_documents", [])
                
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                })
                st.session_state.last_retrieved_docs = []
    
    def run(self):
        """Main application loop."""
        self.display_header()
        
        # Initialize RAG agent
        if not self.initialize_rag_agent():
            st.error("❌ Failed to initialize RAG system")
            if st.session_state.initialization_error:
                st.error(st.session_state.initialization_error)
            
            st.markdown("""
            ### 🔧 Troubleshooting Steps:
            1. Check your `.env` file has correct MongoDB and Groq API credentials
            2. Ensure MongoDB cluster is accessible
            3. Verify your database contains documents
            4. Check if all required packages are installed
            """)
            return
        
        # Setup sidebar (collapsible)
        self.display_sidebar()
        
        # Full screen chat interface
        # Chat container with fixed height for scrolling
        chat_container = st.container(height=600, border=False)
        
        with chat_container:
            # Display chat history
            self.display_chat_history()
        
        # Chat input at the bottom - always visible
        user_input = st.chat_input("Type your message here...")
        
        # Process input when message is sent
        if user_input:
            self.process_user_input(user_input)
            st.rerun()
            
            # Welcome message for new users
            if not st.session_state.messages:
                with st.chat_message("assistant"):
                    st.write("Hi! I'm your RAG assistant. Ask me anything about your documents and I'll help you find relevant information!")
                    st.caption("I can remember our conversation and will show you which documents I used to answer your questions.")


def main():
    """Main function to run the Streamlit app."""
    try:
        app = StreamlitChatInterface()
        app.run()
    
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        logger.error(f"Application error: {str(e)}")


if __name__ == "__main__":
    main()