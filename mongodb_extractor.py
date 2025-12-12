"""
MongoDB data extraction module for RAG system.
This module handles connecting to MongoDB and extracting data for vector storage.
"""

import os
import pandas as pd
from pymongo import MongoClient
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MongoDBExtractor:
    """Handle MongoDB connections and data extraction."""
    
    def __init__(self):
        """Initialize MongoDB connection."""
        load_dotenv()
        self.connection_string = os.getenv("MONGODB_URI")
        self.db_name = os.getenv("MONGODB_DB_NAME", "appmixo")
        self.collection_name = os.getenv("MONGODB_COLLECTION_NAME")
        
        if not self.connection_string:
            raise ValueError("MONGODB_URI not found in environment variables")
        
        self.client = None
        self.db = None
        self.collection = None
        
    def connect(self) -> bool:
        """Establish connection to MongoDB."""
        try:
            self.client = MongoClient(self.connection_string)
            self.db = self.client[self.db_name]
            
            # Test connection
            self.client.admin.command('ping')
            logger.info(f"Successfully connected to MongoDB database: {self.db_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {str(e)}")
            return False
    
    def get_collections(self) -> List[str]:
        """Get list of available collections in the database."""
        if self.db is None:
            raise ConnectionError("Not connected to MongoDB")
        
        collections = self.db.list_collection_names()
        logger.info(f"Available collections: {collections}")
        return collections
    
    def extract_data(self, collection_name: Optional[str] = None, 
                    limit: Optional[int] = None,
                    query: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Extract data from MongoDB collection.
        
        Args:
            collection_name: Name of the collection to extract from
            limit: Maximum number of documents to extract
            query: MongoDB query filter
            
        Returns:
            List of documents from the collection
        """
        if self.db is None:
            raise ConnectionError("Not connected to MongoDB")
        
        # Use provided collection name or default from env
        col_name = collection_name or self.collection_name
        if not col_name:
            # If no collection specified, use the first available one
            collections = self.get_collections()
            if not collections:
                raise ValueError("No collections found in database")
            col_name = collections[0]
            logger.info(f"Using collection: {col_name}")
        
        collection = self.db[col_name]
        
        # Build query
        query = query or {}
        cursor = collection.find(query)
        
        if limit:
            cursor = cursor.limit(limit)
        
        documents = list(cursor)
        logger.info(f"Extracted {len(documents)} documents from collection '{col_name}'")
        
        return documents
    
    def extract_as_dataframe(self, collection_name: Optional[str] = None,
                           limit: Optional[int] = None,
                           query: Optional[Dict] = None) -> pd.DataFrame:
        """
        Extract data as pandas DataFrame.
        
        Args:
            collection_name: Name of the collection to extract from
            limit: Maximum number of documents to extract
            query: MongoDB query filter
            
        Returns:
            DataFrame containing the documents
        """
        documents = self.extract_data(collection_name, limit, query)
        
        if not documents:
            logger.warning("No documents found")
            return pd.DataFrame()
        
        df = pd.DataFrame(documents)
        logger.info(f"Created DataFrame with shape: {df.shape}")
        return df
    
    def create_text_content(self, documents: List[Dict[str, Any]], 
                          text_fields: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Create text content for vector embedding from documents.
        
        Args:
            documents: List of MongoDB documents
            text_fields: List of field names to include in text content
            
        Returns:
            List of documents with combined text content
        """
        if not documents:
            return []
        
        # Auto-detect text fields if not provided
        if not text_fields:
            text_fields = []
            sample_doc = documents[0]
            for key, value in sample_doc.items():
                # Include string fields longer than 10 chars
                if isinstance(value, str) and len(value) > 10:
                    text_fields.append(key)
                # Include important rating/numeric fields
                elif key.lower() in ['stars', 'rating', 'price', 'discount', 'category', 'brand', 'actualPrice', 'discountPrice']:
                    text_fields.append(key)
            logger.info(f"Auto-detected text fields: {text_fields}")
        
        processed_docs = []
        for doc in documents:
            # Create combined text content
            text_parts = []
            for field in text_fields:
                if field in doc and doc[field]:
                    text_parts.append(f"{field}: {str(doc[field])}")
            
            combined_text = " | ".join(text_parts)
            
            processed_doc = {
                "id": str(doc.get("_id", "")),
                "text_content": combined_text,
                "metadata": {k: v for k, v in doc.items() if k != "_id"},
                "original_doc": doc
            }
            processed_docs.append(processed_doc)
        
        logger.info(f"Processed {len(processed_docs)} documents for vectorization")
        return processed_docs
    
    def close(self):
        """Close MongoDB connection."""
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")


def main():
    """Test the MongoDB extractor."""
    try:
        extractor = MongoDBExtractor()
        
        if extractor.connect():
            # Get available collections
            collections = extractor.get_collections()
            print(f"Available collections: {collections}")
            
            # Extract sample data (limit to 5 documents for testing)
            documents = extractor.extract_data(limit=5)
            
            if documents:
                print(f"Sample document keys: {list(documents[0].keys())}")
                
                # Create text content
                processed_docs = extractor.create_text_content(documents)
                
                if processed_docs:
                    print(f"Sample processed document:")
                    print(f"ID: {processed_docs[0]['id']}")
                    print(f"Text content preview: {processed_docs[0]['text_content'][:200]}...")
        
        extractor.close()
        
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")


if __name__ == "__main__":
    main()