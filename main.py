"""
Main application file for RAG System.
This module provides CLI interface and orchestrates the RAG system components.
"""

import os
import sys
import argparse
from typing import Optional
import logging
from dotenv import load_dotenv

from mongodb_extractor import MongoDBExtractor
from vector_store import FAISSVectorStore
from rag_agent import RAGAgent

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RAGSystemManager:
    """
    Main manager for the RAG system operations.
    Handles building vector store, testing connections, and running different interfaces.
    """
    
    def __init__(self):
        """Initialize the RAG system manager."""
        self.mongodb_extractor = None
        self.vector_store = None
        self.rag_agent = None
    
    def check_environment(self) -> bool:
        """
        Check if all required environment variables are set.
        
        Returns:
            True if all required variables are set, False otherwise
        """
        required_vars = ["MONGODB_URI", "GROQ_API_KEY"]
        missing_vars = []
        
        for var in required_vars:
            if not os.getenv(var):
                missing_vars.append(var)
        
        if missing_vars:
            logger.error(f"Missing required environment variables: {', '.join(missing_vars)}")
            logger.error("Please check your .env file or set these variables")
            return False
        
        logger.info("All required environment variables are set")
        return True
    
    def test_mongodb_connection(self) -> bool:
        """
        Test MongoDB connection.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            logger.info("Testing MongoDB connection...")
            self.mongodb_extractor = MongoDBExtractor()
            
            if self.mongodb_extractor.connect():
                collections = self.mongodb_extractor.get_collections()
                logger.info(f"MongoDB connection successful. Collections: {collections}")
                
                # Test data extraction
                sample_docs = self.mongodb_extractor.extract_data(limit=1)
                if sample_docs:
                    logger.info(f"Sample document retrieved: {list(sample_docs[0].keys())}")
                else:
                    logger.warning("No documents found in collections")
                
                self.mongodb_extractor.close()
                return True
            else:
                logger.error("Failed to connect to MongoDB")
                return False
                
        except Exception as e:
            logger.error(f"MongoDB connection test failed: {str(e)}")
            return False
    
    def build_vector_store(self, force_rebuild: bool = False, doc_limit: Optional[int] = None) -> bool:
        """
        Build or rebuild the vector store from MongoDB data.
        
        Args:
            force_rebuild: Force rebuild even if vector store exists
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("Building vector store...")
            
            # Initialize components
            self.mongodb_extractor = MongoDBExtractor()
            self.vector_store = FAISSVectorStore()
            
            # Try to load existing vector store first
            if not force_rebuild and self.vector_store.load_vector_store():
                logger.info("Vector store loaded from disk")
                return True
            
            logger.info("Building new vector store from MongoDB...")
            
            # Connect to MongoDB
            if not self.mongodb_extractor.connect():
                logger.error("Failed to connect to MongoDB")
                return False
            
            # Extract documents with optional limit
            documents = self.mongodb_extractor.extract_data(limit=doc_limit)
            if not documents:
                logger.error("No documents extracted from MongoDB")
                return False
            
            logger.info(f"Extracted {len(documents)} documents")
            
            if doc_limit:
                logger.info(f"Limited to {doc_limit} documents as requested")
            
            # Process documents for vectorization
            processed_docs = self.mongodb_extractor.create_text_content(documents)
            logger.info(f"Processed {len(processed_docs)} documents for vectorization")
            
            # Build vector store with adaptive batch size
            if self.vector_store.build_vector_store(processed_docs):
                # Save vector store
                if self.vector_store.save_vector_store():
                    logger.info("Vector store built and saved successfully")
                    
                    # Display statistics
                    stats = self.vector_store.get_stats()
                    logger.info(f"Vector store stats: {stats['total_documents']} documents, "
                              f"{stats['embedding_dimension']} dimensions")
                    return True
            
            logger.error("Failed to build vector store")
            return False
            
        except Exception as e:
            logger.error(f"Error building vector store: {str(e)}")
            return False
        
        finally:
            if self.mongodb_extractor:
                self.mongodb_extractor.close()
    
    def run_cli_chat(self):
        """Run interactive CLI chat interface."""
        try:
            logger.info("Starting CLI chat interface...")
            
            # Initialize RAG agent
            self.rag_agent = RAGAgent()
            
            # Setup vector store
            if not self.rag_agent.setup_vector_store():
                logger.error("Failed to setup vector store")
                return
            
            print("\n" + "="*60)
            print("RAG System CLI Chat Interface")
            print("="*60)
            print("Commands:")
            print("  - Type your questions normally")
            print("  - 'quit' or 'exit' to quit")
            print("  - 'clear' to clear memory")
            print("  - 'stats' to show statistics")
            print("  - 'help' to show this help")
            print("="*60)
            
            while True:
                try:
                    user_input = input("\nYou: ").strip()
                    
                    if user_input.lower() in ['quit', 'exit']:
                        print("Goodbye!")
                        break
                    
                    elif user_input.lower() == 'clear':
                        self.rag_agent.clear_memory()
                        print("Memory cleared!")
                        continue
                    
                    elif user_input.lower() == 'stats':
                        stats = self.rag_agent.get_stats()
                        print("\nSystem Statistics:")
                        print(f"  - Model: {stats['llm_model']}")
                        print(f"  - Documents: {stats['vector_store_stats']['total_documents']}")
                        print(f"  - Conversation length: {stats['conversation_length']}")
                        print(f"  - Top K results: {stats['top_k_results']}")
                        continue
                    
                    elif user_input.lower() == 'help':
                        print("\nAvailable Commands:")
                        print("  - Ask any question about your documents")
                        print("  - 'quit' or 'exit' to quit")
                        print("  - 'clear' to clear conversation memory")
                        print("  - 'stats' to show system statistics")
                        continue
                    
                    if user_input:
                        print("\nThinking...")
                        result = self.rag_agent.generate_response(user_input)
                        
                        print(f"\nAssistant: {result['response']}")
                        
                        # Show retrieved documents
                        if result['retrieved_documents']:
                            print(f"\nTop {len(result['retrieved_documents'])} relevant documents:")
                            for i, doc in enumerate(result['retrieved_documents'], 1):
                                score = doc['score']
                                content = doc['document']['text_content'][:100]
                                print(f"  {i}. Score: {score:.4f} - {content}...")
                
                except KeyboardInterrupt:
                    print("\nGoodbye!")
                    break
                except Exception as e:
                    print(f"\nError: {str(e)}")
        
        except Exception as e:
            logger.error(f"Error in CLI chat: {str(e)}")
    
    def run_streamlit_app(self):
        """Launch Streamlit web interface."""
        try:
            logger.info("Launching Streamlit web interface...")
            
            import subprocess
            import sys
            
            # Get the path to streamlit_app.py
            app_path = os.path.join(os.path.dirname(__file__), "streamlit_app.py")
            
            # Run streamlit
            cmd = [sys.executable, "-m", "streamlit", "run", app_path]
            subprocess.run(cmd)
            
        except ImportError:
            logger.error("Streamlit not installed. Please install it with: pip install streamlit")
        except Exception as e:
            logger.error(f"Error launching Streamlit: {str(e)}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description="RAG System - MongoDB + FAISS + Groq")
    
    parser.add_argument(
        "command",
        choices=["check", "build", "rebuild", "chat", "web"],
        help="Command to execute"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--limit", "-l",
        type=int,
        help="Limit number of documents to process (default: 10000 for build, unlimited for rebuild)"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Initialize manager
    manager = RAGSystemManager()
    
    # Check environment first
    if not manager.check_environment():
        sys.exit(1)
    
    # Execute commands
    if args.command == "check":
        print("Checking system components...")
        
        # Test MongoDB connection
        mongodb_ok = manager.test_mongodb_connection()
        
        # Check if vector store exists
        vector_store = FAISSVectorStore()
        vector_store_exists = vector_store.load_vector_store()
        
        print("\nSystem Status:")
        print(f"  - MongoDB Connection: {'OK' if mongodb_ok else 'Failed'}")
        print(f"  - Vector Store: {'Exists' if vector_store_exists else 'Not found'}")
        print(f"  - Groq API Key: {'Set' if os.getenv('GROQ_API_KEY') else 'Missing'}")
        
        if mongodb_ok and vector_store_exists:
            print("\nSystem is ready! You can run 'chat' or 'web' commands.")
        elif mongodb_ok and not vector_store_exists:
            print("\nRun 'build' command to create the vector store.")
        else:
            print("\nPlease fix the issues above before proceeding.")
    
    elif args.command == "build":
        print("Building vector store...")
        doc_limit = args.limit  # Only use limit if explicitly specified
        if doc_limit:
            print(f"Processing first {doc_limit} documents (limited by --limit flag)")
        else:
            print("Processing ALL documents from database")
        if manager.build_vector_store(force_rebuild=False, doc_limit=doc_limit):
            print("\nVector store ready! You can now run 'chat' or 'web' commands.")
        else:
            print("\nFailed to build vector store.")
            sys.exit(1)
    
    elif args.command == "rebuild":
        print("Rebuilding vector store from scratch...")
        doc_limit = args.limit
        if doc_limit:
            print(f"Processing first {doc_limit} documents")
        else:
            print("Processing ALL documents (this may take a while)")
        if manager.build_vector_store(force_rebuild=True, doc_limit=doc_limit):
            print("\nVector store rebuilt successfully!")
        else:
            print("\nFailed to rebuild vector store.")
            sys.exit(1)
    
    elif args.command == "chat":
        manager.run_cli_chat()
    
    elif args.command == "web":
        manager.run_streamlit_app()


if __name__ == "__main__":
    main()