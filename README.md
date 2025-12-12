# RAG System - MongoDB + FAISS + Groq

A comprehensive Retrieval-Augmented Generation (RAG) system that extracts data from MongoDB, creates FAISS vector embeddings, and provides an intelligent chat interface using Groq LLM.

## 🚀 Features

- **MongoDB Integration**: Connects to MongoDB cluster "ragsystem" and database "appmixo"
- **FAISS Vector Store**: Creates efficient vector embeddings for fast similarity search
- **Groq LLM**: Uses Groq's powerful language models via `langchain-groq`
- **Memory Management**: Maintains chat history and context across conversations
- **Anti-Hallucination**: Responses are strictly based on retrieved context documents
- **Streamlit Interface**: Beautiful web-based chat interface
- **Document Display**: Shows top 5 most relevant documents with relevance scores
- **CLI Interface**: Command-line chat for testing and development

## 📋 Prerequisites

- Python 3.8+
- MongoDB cluster access
- Groq API key
- Required Python packages (see requirements.txt)

## 🛠️ Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Setup environment variables**:
   Copy `.env.example` to `.env` and fill in your credentials:
   ```bash
   cp .env.example .env
   ```

   Edit `.env` with your actual values:
   ```env
   # MongoDB Configuration
   MONGODB_URI=mongodb+srv://username:password@ragsystem.mongodb.net/
   MONGODB_DB_NAME=appmixo
   MONGODB_COLLECTION_NAME=your_collection_name

   # Groq API Configuration
   GROQ_API_KEY=your_groq_api_key_here

   # Optional Configuration
   VECTOR_STORE_PATH=./vector_store
   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
   MAX_CHAT_HISTORY=10
   TOP_K_RESULTS=5
   GROQ_MODEL=llama3-8b-8192
   ```

## 🔧 Configuration

### MongoDB Setup
- Cluster Name: `ragsystem`
- Database Name: `appmixo`
- The system will auto-detect collections if `MONGODB_COLLECTION_NAME` is not specified

### Groq Model Options
You can use different Groq models by changing `GROQ_MODEL` in your `.env` file:
- `mixtral-8x7b-32768` (default - good balance of speed and quality)
- `llama2-70b-4096` (higher quality, slower)
- `gemma-7b-it` (faster, lighter)

## 🚀 Quick Start

### 1. Check System Status
```bash
python main.py check
```
This will verify:
- MongoDB connection
- Environment variables
- Vector store status

### 2. Build Vector Store
```bash
python main.py build
```
This will:
- Connect to MongoDB
- Extract all documents
- Create embeddings using sentence transformers
- Build and save FAISS index

### 3. Start Chat Interface

**Web Interface (Recommended)**:
```bash
python main.py web
```
Opens Streamlit web interface at `http://localhost:8501`

**CLI Interface**:
```bash
python main.py chat
```

## 📱 Using the Streamlit Web Interface

The web interface provides:

### Chat Features
- **Conversational Memory**: Remembers previous messages in the conversation
- **Context-Based Responses**: Answers only based on retrieved documents
- **Source References**: Shows which documents were used for each answer

### Document Display
- **Top 5 Results**: Shows the most relevant documents for each query
- **Relevance Scores**: Displays similarity scores for each document
- **Full Metadata**: Expandable view of document metadata
- **Document Content**: Preview of document content

### Controls
- **Clear Conversation**: Reset chat history and memory
- **Rebuild Vector Store**: Refresh the vector store from MongoDB
- **System Statistics**: View system metrics and configuration

### Example Conversations

```
You: Hi, my name is John
Assistant: Hello John! Nice to meet you. I'm here to help you find information from the documents in our database. What would you like to know?

You: What's my name?
Assistant: Your name is John, as you mentioned earlier in our conversation.

You: What products do you have in electronics?
Assistant: Based on the documents in our database, here are the electronics products we have:
[Shows relevant products with source documents]
```

## 🔄 CLI Commands

### Available Commands
```bash
# Check system status
python main.py check

# Build vector store (first time)
python main.py build

# Rebuild vector store (refresh data)
python main.py rebuild

# Start CLI chat
python main.py chat

# Launch web interface
python main.py web

# Enable verbose logging
python main.py check --verbose
```

### CLI Chat Commands
While in chat mode:
- Type questions normally
- `clear` - Clear conversation memory
- `stats` - Show system statistics
- `help` - Show available commands
- `quit` or `exit` - Exit chat

## 📂 Project Structure

```
Rag_system/
├── main.py                 # Main application entry point
├── mongodb_extractor.py    # MongoDB data extraction
├── vector_store.py         # FAISS vector store management
├── rag_agent.py           # RAG agent with Groq LLM
├── streamlit_app.py       # Streamlit web interface
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── .env                  # Your environment variables (create this)
├── vector_store/         # Vector store files (auto-created)
│   ├── faiss_index.bin
│   ├── documents.pkl
│   └── config.pkl
└── data/                 # Optional: local data files
    └── ...
```

## 🧩 System Components

### 1. MongoDB Extractor (`mongodb_extractor.py`)
- Connects to MongoDB cluster
- Extracts documents from collections
- Processes text content for vectorization
- Auto-detects text fields in documents

### 2. FAISS Vector Store (`vector_store.py`)
- Creates embeddings using sentence transformers
- Builds FAISS index for similarity search
- Saves/loads vector store to/from disk
- Provides efficient similarity search

### 3. RAG Agent (`rag_agent.py`)
- Integrates with Groq LLM via langchain-groq
- Maintains conversation memory
- Retrieves relevant context documents
- Generates responses based only on context
- Prevents hallucination through strict prompting

### 4. Streamlit Interface (`streamlit_app.py`)
- Web-based chat interface
- Real-time document display
- System controls and statistics
- Responsive design with custom styling

## 🔍 Troubleshooting

### Common Issues

1. **MongoDB Connection Failed**
   - Check your `MONGODB_URI` in `.env`
   - Ensure network access to MongoDB cluster
   - Verify database and collection names

2. **Groq API Error**
   - Verify `GROQ_API_KEY` is correct
   - Check API quota and rate limits
   - Ensure internet connectivity

3. **No Documents Found**
   - Check if your MongoDB collection has data
   - Verify collection name in `.env`
   - Try running `python main.py check` to diagnose

4. **Vector Store Build Failed**
   - Ensure sufficient disk space
   - Check write permissions in project directory
   - Try rebuilding with `python main.py rebuild`

5. **Streamlit Won't Start**
   - Install streamlit: `pip install streamlit`
   - Check if port 8501 is available
   - Try running directly: `streamlit run streamlit_app.py`

### Debug Mode
Enable verbose logging for detailed error information:
```bash
python main.py check --verbose
```

## 📊 Performance Optimization

### Vector Store
- **Embedding Model**: Default uses `all-MiniLM-L6-v2` for speed/quality balance
- **Index Type**: Uses FAISS IndexFlatIP for cosine similarity
- **Batch Processing**: Processes embeddings in batches for efficiency

### Memory Management
- **Chat History**: Limited to 10 messages by default (configurable)
- **Document Retrieval**: Returns top 5 documents (configurable)
- **Context Window**: Optimized for Groq model limits

### Groq Model Selection
Choose based on your needs:
- **Speed**: `gemma-7b-it`
- **Balance**: `mixtral-8x7b-32768` (default)
- **Quality**: `llama2-70b-4096`

## 🔐 Security Best Practices

1. **Environment Variables**: Never commit `.env` file to version control
2. **API Keys**: Rotate API keys regularly
3. **MongoDB**: Use connection strings with appropriate access levels
4. **Network**: Consider VPN for MongoDB access if required

## 📈 Monitoring and Analytics

The system provides built-in monitoring:
- **Document Count**: Total documents in vector store
- **Query Performance**: Response times and relevance scores
- **Memory Usage**: Conversation history length
- **Error Tracking**: Comprehensive logging

## 🤝 Contributing

To extend the system:

1. **Add New Data Sources**: Modify `mongodb_extractor.py`
2. **Custom Embeddings**: Update `vector_store.py`
3. **Different LLMs**: Modify `rag_agent.py`
4. **UI Improvements**: Enhance `streamlit_app.py`

## 📝 License

This project is provided as-is for educational and development purposes.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review logs with verbose mode
3. Verify all configuration settings
4. Test individual components with provided test functions

## 🌐 Streamlit Cloud Deployment

### Prerequisites for Deployment
1. GitHub repository with your code
2. Streamlit Cloud account (free)
3. All environment variables configured

### Step-by-Step Deployment

1. **Push to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/yourusername/rag-system.git
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click "New app"
   - Connect your GitHub repository
   - Set main file path: `streamlit_app.py`
   - Click "Deploy"

3. **Configure Secrets**:
   In your Streamlit Cloud app settings, add these secrets:
   ```toml
   MONGODB_URI = "mongodb+srv://username:password@ragsystem.mongodb.net/"
   MONGODB_DB_NAME = "appmixo"
   GROQ_API_KEY = "your_groq_api_key_here"
   ```

### Important Notes for Deployment

- **Vector Store**: Will be automatically built on first run (may take a few minutes)
- **Memory**: Streamlit Cloud has memory limits - consider using `--limit` parameter for large datasets
- **Cold Starts**: First load may be slow as dependencies install
- **Logs**: Check Streamlit Cloud logs for debugging deployment issues

### Environment Variables for Production

Make sure these are set in Streamlit Cloud secrets:
- `MONGODB_URI` - Your MongoDB connection string
- `MONGODB_DB_NAME` - Database name (appmixo)
- `GROQ_API_KEY` - Your Groq API key
- `MONGODB_COLLECTION_NAME` - Collection name (optional)

---

**Happy Chatting! 🤖✨**

Built with ❤️ for intelligent product discovery and information retrieval.