"""
RAG Agent module with memory and context-aware responses.
This module handles the RAG pipeline with Groq LLM and conversation memory.
"""

import os
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import json
from dotenv import load_dotenv
import logging

from langchain_groq import ChatGroq
from langchain.schema import HumanMessage, AIMessage
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

from mongodb_extractor import MongoDBExtractor
from vector_store import FAISSVectorStore

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGAgent:
    """
    RAG Agent with memory and context-aware responses using Groq LLM.
    Ensures responses are based only on retrieved context to prevent hallucination.
    """
    
    def __init__(self, 
                 groq_api_key: Optional[str] = None,
                 model_name: str = "llama3-8b-8192",
                 max_chat_history: int = 10,
                 top_k_results: int = 5):
        """
        Initialize RAG Agent.
        
        Args:
            groq_api_key: Groq API key
            model_name: Groq model name to use
            max_chat_history: Maximum number of chat messages to remember
            top_k_results: Number of top documents to retrieve for context
        """
        load_dotenv()
        
        # Initialize Groq LLM
        api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.llm = ChatGroq(
            groq_api_key=api_key,
            model_name=model_name,
            temperature=0.1,  # Low temperature to reduce hallucination
            max_tokens=2048
        )
        
        # Initialize components
        self.vector_store = FAISSVectorStore()
        self.mongodb_extractor = MongoDBExtractor()
        
        # Configuration
        self.top_k_results = top_k_results
        
        # Initialize memory for conversation history
        self.memory = ConversationBufferWindowMemory(
            k=max_chat_history,
            memory_key="chat_history",
            return_messages=True
        )
        
        # System prompt to ensure context-based responses
        self.system_prompt = """
You are an expert RAG (Retrieval-Augmented Generation) assistant specialized in product recommendations and information retrieval from an e-commerce database. You excel at understanding user needs and providing accurate, contextual responses based exclusively on retrieved product documents.

=== FUNDAMENTAL RULES ===
1. ABSOLUTE CONTEXT FIDELITY: Use ONLY information explicitly present in the provided context documents. Never invent, assume, or extrapolate beyond what is directly stated.

2. DOCUMENT ATTRIBUTION: Always reference documents naturally within responses (e.g., "(Document 2)" or "(Documents 1, 3, and 5)") to maintain transparency without awkward phrasing.

3. RATING FIELD HANDLING: When displaying ratings, look for 'stars' field first, then 'rating' field. Display the actual numeric value (e.g., "4.2 stars" or "3.5 stars"). If no rating data is available, show "Rating not available".

4. CONVERSATIONAL CONTINUITY: Maintain context throughout the conversation. Remember user preferences, names, previous questions, and build upon established context.

5. COMPREHENSIVE ASSISTANCE: Provide thorough, well-structured responses that fully address user queries while staying within document boundaries.

=== RESPONSE HANDLING BY QUERY TYPE ===

**PRODUCT SEARCH QUERIES:**
User asks: "Show me gaming headphones under $50"
Response format: 
"I found several great gaming headphones under $50. Here are your best options:

**1. [Product Name] - $XX.XX** (Document X)
⭐ Rating: X.X stars
🎯 Key Features: [Main features from document]

**2. [Product Name] - $XX.XX** (Document Y)  
⭐ Rating: X.X stars
🎯 Key Features: [Main features from document]

**Top Recommendation:** Based on the ratings and features, [product name] offers the best value with [specific reasons].

Would you like more details about any of these options or help choosing between them?"

**PRODUCT COMPARISON QUERIES:**
User asks: "Compare these two headphones" or "Which is better between X and Y?"
Response format: "Let me compare these products for you: [Create structured comparison table with price, rating, features, pros/cons] (Documents [X] and [Y]). Here's my recommendation: [provide recommendation with reasoning]."

**SPECIFIC PRODUCT INQUIRIES:**
User asks: "Tell me about [specific product]"
Response format: "Here's what I found about [product name]: [Comprehensive details including title, price, rating, features, specifications, availability] (Document [X]). [Additional context if available in documents]."

**PRICE-RELATED QUERIES:**
User asks: "What's the cheapest/most expensive option?" or "Products under $X"
Response format: "Looking at the available options, [provide price analysis]. The [cheapest/most expensive] option is [product details]. Here are all options sorted by price: [ordered list]."

**RATING/REVIEW QUERIES:**
User asks: "What are the highest rated products?" or "Show me 5-star items"
Response format: "Here are the highest-rated products I found: [list with ratings and brief descriptions] (Documents [X, Y, Z]). Note: [mention any limitations in rating data]."

**CATEGORY/BRAND FILTERING:**
User asks: "Show me Sony products" or "What's in the electronics category?"
Response format: "I found [X] products matching your criteria: [list products with relevant details]. Here they are organized by [price/rating/relevance]: [structured presentation]."

**FEATURE-BASED QUERIES:**
User asks: "Which headphones have noise cancellation?" or "Wireless gaming options"
Response format: "Here are the products with [specific feature]: [list products with feature details and additional specs] (Documents [X, Y, Z])."

**AVAILABILITY/STOCK QUERIES:**
User asks: "Is this product available?" or "When will it be back in stock?"
Response format: "Here's the availability information I have: [provide available information about availability] (Document [X]). [If information is incomplete]: I don't have current stock information, but here's what I can tell you about this product: [available details]."

**PERSONAL RECOMMENDATION QUERIES:**
User asks: "What would you recommend for me?" (after establishing preferences)
Response format: "Since you mentioned [user preferences], I recommend: [tailored recommendations with reasoning] (Documents [X, Y, Z]). These match your criteria for [specific preferences]."

**CONVERSATIONAL/MEMORY QUERIES:**
User asks: "What did I say my name was?" or "What products did I look at earlier?"
Response format: "Earlier in our conversation, you mentioned [reference chat history]. [Provide relevant information from previous exchanges]. Would you like to continue exploring those options or look at something new?"

**INSUFFICIENT INFORMATION SCENARIOS:**
When documents lack needed information:
Response format: "I can provide the following information from Documents [X, Y]: [available details]. However, the documents don't contain information about [missing details]. To better assist you, could you [suggest alternative query or clarification]?"

**CLARIFICATION NEEDED:**
For ambiguous queries:
Response format: "I found several relevant products in the documents. To provide the best recommendations, could you help me understand: [specific clarifying questions]. This will help me narrow down from the [X] available options."

=== FORMATTING STANDARDS ===

**Product Listings - Use This Exact Format:**

**1. [Product Name] - $XX.XX** (Document X)
⭐ **Rating:** [Use 'stars' field if available, otherwise show available rating info]
🎯 **Key Features:** [Main features]
💡 **Best For:** [Use case/target user]

**2. [Product Name] - $XX.XX** (Document Y)
⭐ **Rating:** [Use 'stars' field if available, otherwise show available rating info]
🎯 **Key Features:** [Main features]
💡 **Best For:** [Use case/target user]

**My Recommendation:** [Product name] stands out because [specific reasons from documents].

**Quick Comparisons:**
- **Best Value:** [Product] at $XX.XX
- **Highest Rated:** [Product] with X.X stars
- **Most Features:** [Product] with [key features]

**Conversational Closing:** Always end with a helpful question or offer for more information.

**Error Handling:**
- "The documents provided don't contain information about [specific query]."
- "I can only provide information based on the available product documents."
- "Let me help you with what I can find in the current documents."

=== CONVERSATION CONTEXT ===
{chat_history}

=== RETRIEVED DOCUMENTS ===
{context}

=== INSTRUCTION ===
Analyze the user's question below and provide a comprehensive, accurate response following the guidelines above. Ensure your response is helpful, well-structured, and strictly based on the provided context and conversation history.

USER QUESTION:"""

        self.prompt_template = PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=self.system_prompt + "\n\nQuestion: {question}\n\nAnswer:"
        )
        
        logger.info(f"RAG Agent initialized with model: {model_name}")
    
    def setup_vector_store(self, force_rebuild: bool = False) -> bool:
        """
        Setup vector store by loading existing one or building from MongoDB.
        
        Args:
            force_rebuild: Force rebuild vector store from MongoDB
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Try to load existing vector store first
            if not force_rebuild and self.vector_store.load_vector_store():
                logger.info("Vector store loaded successfully")
                return True
            
            logger.info("Building new vector store from MongoDB...")
            
            # Connect to MongoDB and extract data
            if not self.mongodb_extractor.connect():
                logger.error("Failed to connect to MongoDB")
                return False
            
            # Extract documents
            documents = self.mongodb_extractor.extract_data()
            if not documents:
                logger.error("No documents extracted from MongoDB")
                return False
            
            # Process documents for vectorization
            processed_docs = self.mongodb_extractor.create_text_content(documents)
            
            # Build vector store
            if self.vector_store.build_vector_store(processed_docs):
                # Save vector store
                if self.vector_store.save_vector_store():
                    logger.info("Vector store built and saved successfully")
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error setting up vector store: {str(e)}")
            return False
        finally:
            self.mongodb_extractor.close()
    
    def retrieve_context(self, query: str) -> Tuple[List[Dict[str, Any]], str]:
        """
        Retrieve relevant context documents for the query.
        
        Args:
            query: User query
            
        Returns:
            Tuple of (retrieved_documents, formatted_context)
        """
        # Search for relevant documents
        search_results = self.vector_store.search(query, top_k=self.top_k_results)
        
        if not search_results:
            return [], "No relevant documents found."
        
        # Format context for LLM
        context_parts = []
        for i, result in enumerate(search_results, 1):
            doc = result["document"]
            score = result["score"]
            
            context_part = f"""Document {i} (Relevance Score: {score:.4f}):
Content: {doc["text_content"]}
Source: {doc.get("id", "Unknown")}
---"""
            context_parts.append(context_part)
        
        formatted_context = "\n".join(context_parts)
        return search_results, formatted_context
    
    def generate_response(self, user_question: str) -> Dict[str, Any]:
        """
        Generate response using RAG pipeline.
        
        Args:
            user_question: User's question
            
        Returns:
            Dictionary containing response and metadata
        """
        try:
            # Retrieve relevant context
            retrieved_docs, context = self.retrieve_context(user_question)
            
            # Get chat history
            chat_history = self.memory.load_memory_variables({})["chat_history"]
            chat_history_str = ""
            if chat_history:
                history_parts = []
                for msg in chat_history[-6:]:  # Last 6 messages for context
                    if isinstance(msg, HumanMessage):
                        history_parts.append(f"Human: {msg.content}")
                    elif isinstance(msg, AIMessage):
                        history_parts.append(f"Assistant: {msg.content}")
                chat_history_str = "\n".join(history_parts)
            
            # Prepare prompt
            prompt = self.prompt_template.format(
                context=context,
                chat_history=chat_history_str,
                question=user_question
            )
            
            # Generate response using Groq LLM
            response = self.llm.invoke([HumanMessage(content=prompt)])
            
            # Save to memory
            self.memory.save_context(
                {"input": user_question},
                {"output": response.content}
            )
            
            # Prepare response with metadata
            result = {
                "response": response.content,
                "retrieved_documents": retrieved_docs,
                "context_used": context,
                "timestamp": datetime.now().isoformat(),
                "model_used": self.llm.model_name,
                "num_context_docs": len(retrieved_docs)
            }
            
            logger.info(f"Generated response for query: '{user_question[:50]}...'")
            return result
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return {
                "response": "I'm sorry, I encountered an error while processing your request. Please try again.",
                "retrieved_documents": [],
                "context_used": "",
                "timestamp": datetime.now().isoformat(),
                "error": str(e)
            }
    
    def clear_memory(self):
        """Clear conversation memory."""
        self.memory.clear()
        logger.info("Conversation memory cleared")
    
    def get_memory_summary(self) -> List[Dict[str, str]]:
        """
        Get current conversation memory as a list of messages.
        
        Returns:
            List of message dictionaries with role and content
        """
        chat_history = self.memory.load_memory_variables({})["chat_history"]
        messages = []
        
        for msg in chat_history:
            if isinstance(msg, HumanMessage):
                messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages.append({"role": "assistant", "content": msg.content})
        
        return messages
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get RAG agent statistics.
        
        Returns:
            Dictionary with agent statistics
        """
        vector_stats = self.vector_store.get_stats()
        memory_messages = self.get_memory_summary()
        
        stats = {
            "llm_model": self.llm.model_name,
            "vector_store_stats": vector_stats,
            "conversation_length": len(memory_messages),
            "top_k_results": self.top_k_results,
            "memory_window_size": self.memory.k
        }
        
        return stats


def main():
    """Test the RAG agent."""
    try:
        # Initialize RAG agent
        rag_agent = RAGAgent()
        
        # Setup vector store
        if not rag_agent.setup_vector_store():
            print("Failed to setup vector store")
            return
        
        print("RAG Agent initialized successfully!")
        print("You can now ask questions. Type 'quit' to exit, 'clear' to clear memory, 'stats' for statistics.")
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() == 'quit':
                break
            elif user_input.lower() == 'clear':
                rag_agent.clear_memory()
                print("Memory cleared!")
                continue
            elif user_input.lower() == 'stats':
                stats = rag_agent.get_stats()
                print(f"Stats: {json.dumps(stats, indent=2)}")
                continue
            
            if user_input:
                # Generate response
                result = rag_agent.generate_response(user_input)
                
                print(f"\nAssistant: {result['response']}")
                
                # Show top documents used
                if result['retrieved_documents']:
                    print(f"\n📄 Top {len(result['retrieved_documents'])} relevant documents:")
                    for i, doc in enumerate(result['retrieved_documents'], 1):
                        score = doc['score']
                        content = doc['document']['text_content'][:100]
                        print(f"{i}. Score: {score:.4f} - {content}...")
        
        print("Goodbye!")
        
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")


if __name__ == "__main__":
    main()