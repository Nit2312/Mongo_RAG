"""
FAISS vector store module for RAG system.
This module handles creating, storing, and querying vector embeddings using FAISS.
"""

import os
import pickle
import numpy as np
import faiss
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List, Dict, Any, Tuple, Optional
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FAISSVectorStore:
    """Handle FAISS vector store operations for document retrieval."""
    
    def __init__(self, embedding_model_name: Optional[str] = None, 
                 vector_store_path: Optional[str] = None):
        """
        Initialize FAISS vector store.
        
        Args:
            embedding_model_name: Name of the sentence transformer model
            vector_store_path: Path to store/load the vector store
        """
        load_dotenv()
        
        self.embedding_model_name = (
            embedding_model_name or 
            os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        )
        self.vector_store_path = (
            vector_store_path or 
            os.getenv("VECTOR_STORE_PATH", "./vector_store")
        )
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        # Get embedding dimension by creating a test embedding
        test_embedding = self.embedding_model.embed_query("test")
        self.embedding_dim = len(test_embedding)
        
        # Initialize FAISS index
        self.index = None
        self.documents = []
        self.metadata = []
        
        # Create directory if it doesn't exist
        os.makedirs(self.vector_store_path, exist_ok=True)
    
    def create_embeddings(self, texts: List[str], batch_size: int = 200) -> np.ndarray:
        """
        Create embeddings for a list of texts in batches.
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to process in each batch
            
        Returns:
            Numpy array of embeddings
        """
        logger.info(f"Creating embeddings for {len(texts)} texts in batches of {batch_size}")
        
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch_texts)} texts)")
            
            batch_embeddings = self.embedding_model.embed_documents(batch_texts)
            all_embeddings.extend(batch_embeddings)
        
        return np.array(all_embeddings, dtype=np.float32)
    
    def build_vector_store(self, documents: List[Dict[str, Any]]) -> bool:
        """
        Build FAISS vector store from documents.
        
        Args:
            documents: List of processed documents with text_content
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not documents:
                logger.error("No documents provided to build vector store")
                return False
            
            # Extract texts for embedding
            texts = [doc["text_content"] for doc in documents]
            
            # Create embeddings in optimized batches for large datasets
            batch_size = min(100, len(texts) // 10 + 1)  # Adaptive batch size
            embeddings = self.create_embeddings(texts, batch_size=batch_size)
            
            # Initialize FAISS index
            self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
            
            # Normalize embeddings for cosine similarity (handle large arrays safely)
            logger.info("Normalizing embeddings...")
            embeddings_f32 = embeddings.astype(np.float32)
            
            # Normalize in chunks to avoid memory issues with large arrays
            normalize_chunk_size = 10000
            for i in range(0, len(embeddings_f32), normalize_chunk_size):
                end_idx = min(i + normalize_chunk_size, len(embeddings_f32))
                faiss.normalize_L2(embeddings_f32[i:end_idx])
            
            # Add embeddings to index in larger chunks for better performance
            chunk_size = min(5000, len(embeddings_f32))  # Adaptive chunk size
            total_chunks = (len(embeddings_f32) + chunk_size - 1) // chunk_size
            
            logger.info(f"Adding embeddings to FAISS index in {total_chunks} chunks")
            for i in range(0, len(embeddings_f32), chunk_size):
                chunk = embeddings_f32[i:i + chunk_size]
                chunk_num = (i // chunk_size) + 1
                logger.info(f"Adding chunk {chunk_num}/{total_chunks} ({len(chunk)} embeddings)")
                self.index.add(chunk)
            
            # Store documents and metadata
            self.documents = documents
            self.metadata = [doc.get("metadata", {}) for doc in documents]
            
            logger.info(f"Built vector store with {self.index.ntotal} documents")
            return True
            
        except Exception as e:
            logger.error(f"Error building vector store: {str(e)}")
            return False
    
    def save_vector_store(self) -> bool:
        """
        Save the vector store to disk.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.index is None:
                logger.error("No vector store to save")
                return False
            
            # Save FAISS index
            index_path = os.path.join(self.vector_store_path, "faiss_index.bin")
            faiss.write_index(self.index, index_path)
            
            # Save documents and metadata
            docs_path = os.path.join(self.vector_store_path, "documents.pkl")
            with open(docs_path, "wb") as f:
                pickle.dump({"documents": self.documents, "metadata": self.metadata}, f)
            
            # Save configuration
            config_path = os.path.join(self.vector_store_path, "config.pkl")
            config = {
                "embedding_model_name": self.embedding_model_name,
                "embedding_dim": self.embedding_dim,
                "num_documents": len(self.documents)
            }
            with open(config_path, "wb") as f:
                pickle.dump(config, f)
            
            logger.info(f"Vector store saved to {self.vector_store_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving vector store: {str(e)}")
            return False
    
    def load_vector_store(self) -> bool:
        """
        Load the vector store from disk.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Try loading from default vector_store path first
            index_path = os.path.join(self.vector_store_path, "faiss_index.bin")
            docs_path = os.path.join(self.vector_store_path, "documents.pkl")
            config_path = os.path.join(self.vector_store_path, "config.pkl")
            
            # If not found, try loading from faiss_index folder
            if not all(os.path.exists(path) for path in [index_path, docs_path, config_path]):
                logger.info("Checking for existing FAISS index in faiss_index folder...")
                alt_index_path = os.path.join(os.path.dirname(self.vector_store_path), "faiss_index", "index.faiss")
                alt_meta_path = os.path.join(os.path.dirname(self.vector_store_path), "faiss_index", "meta.pkl")
                
                if os.path.exists(alt_index_path) and os.path.exists(alt_meta_path):
                    return self._load_from_faiss_index_folder(alt_index_path, alt_meta_path)
                
                logger.warning("Vector store files not found in either location")
                return False
            
            # Load FAISS index
            self.index = faiss.read_index(index_path)
            
            # Load documents and metadata
            with open(docs_path, "rb") as f:
                data = pickle.load(f)
                self.documents = data["documents"]
                self.metadata = data["metadata"]
            
            # Load configuration
            with open(config_path, "rb") as f:
                config = pickle.load(f)
            
            logger.info(f"Vector store loaded with {len(self.documents)} documents")
            logger.info(f"Using embedding model: {config['embedding_model_name']}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            return False
    
    def _load_from_faiss_index_folder(self, index_path: str, meta_path: str) -> bool:
        """
        Load vector store from existing faiss_index folder.
        
        Args:
            index_path: Path to the FAISS index file
            meta_path: Path to the metadata pickle file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Loading existing FAISS index from: {index_path}")
            
            # Load FAISS index
            self.index = faiss.read_index(index_path)
            
            # Load metadata
            with open(meta_path, "rb") as f:
                meta_data = pickle.load(f)
            
            # Extract documents and metadata from the loaded data
            if isinstance(meta_data, dict):
                if "documents" in meta_data:
                    self.documents = meta_data["documents"]
                    self.metadata = meta_data.get("metadata", [])
                elif "texts" in meta_data:
                    # Convert old format to new format
                    texts = meta_data["texts"]
                    metadatas = meta_data.get("metadatas", [{}] * len(texts))
                    
                    self.documents = []
                    self.metadata = []
                    
                    for i, (text, metadata) in enumerate(zip(texts, metadatas)):
                        doc = {
                            "id": str(i),
                            "text_content": text,
                            "metadata": metadata,
                            "original_doc": metadata
                        }
                        self.documents.append(doc)
                        self.metadata.append(metadata)
            
            logger.info(f"Successfully loaded existing vector store with {len(self.documents)} documents")
            return True
            
        except Exception as e:
            logger.error(f"Error loading from faiss_index folder: {str(e)}")
            return False
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents using the query.
        
        Args:
            query: Search query text
            top_k: Number of top results to return
            
        Returns:
            List of similar documents with scores
        """
        if self.index is None:
            logger.error("Vector store not initialized")
            return []
        
        try:
            # Create query embedding
            query_embedding = np.array([self.embedding_model.embed_query(query)], dtype=np.float32)
            
            # Normalize for cosine similarity
            faiss.normalize_L2(query_embedding)
            
            # Search in FAISS index
            scores, indices = self.index.search(query_embedding.astype(np.float32), top_k)
            
            # Prepare results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx != -1:  # Valid index
                    result = {
                        "rank": i + 1,
                        "score": float(score),
                        "document": self.documents[idx],
                        "metadata": self.metadata[idx]
                    }
                    results.append(result)
            
            logger.info(f"Found {len(results)} similar documents for query: '{query[:50]}...'")
            return results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {str(e)}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with vector store statistics
        """
        stats = {
            "embedding_model": self.embedding_model_name,
            "embedding_dimension": self.embedding_dim,
            "total_documents": len(self.documents) if self.documents else 0,
            "index_initialized": self.index is not None,
            "vector_store_path": self.vector_store_path
        }
        
        if self.index:
            stats["faiss_index_size"] = self.index.ntotal
        
        return stats


def main():
    """Test the FAISS vector store."""
    try:
        # Sample documents for testing
        sample_docs = [
            {
                "id": "1",
                "text_content": "Python is a high-level programming language known for its simplicity and readability.",
                "metadata": {"category": "programming", "language": "python"}
            },
            {
                "id": "2", 
                "text_content": "Machine learning is a subset of artificial intelligence that enables computers to learn.",
                "metadata": {"category": "ai", "topic": "machine_learning"}
            },
            {
                "id": "3",
                "text_content": "FAISS is a library for efficient similarity search and clustering of dense vectors.",
                "metadata": {"category": "search", "library": "faiss"}
            }
        ]
        
        # Initialize vector store
        vector_store = FAISSVectorStore()
        
        # Build vector store
        if vector_store.build_vector_store(sample_docs):
            print("Vector store built successfully")
            
            # Save vector store
            if vector_store.save_vector_store():
                print("Vector store saved successfully")
            
            # Test search
            query = "What is Python programming?"
            results = vector_store.search(query, top_k=2)
            
            print(f"\nSearch results for: '{query}'")
            for result in results:
                print(f"Rank {result['rank']}: Score {result['score']:.4f}")
                print(f"Content: {result['document']['text_content'][:100]}...")
                print("---")
            
            # Display stats
            stats = vector_store.get_stats()
            print(f"\nVector store stats: {stats}")
        
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")


if __name__ == "__main__":
    main()