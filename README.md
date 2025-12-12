# RAG System

Retrieval-Augmented Generation system using MongoDB, FAISS vector store, and Groq LLM for intelligent product recommendations.

## Features

- MongoDB integration for data extraction
- FAISS vector store for similarity search  
- Groq LLM integration with conversation memory
- Streamlit web interface
- CLI tools for system management

## Tech Stack

- Python 3.8+
- MongoDB Atlas
- FAISS (Facebook AI Similarity Search)
- Groq API (Llama3-8b-8192)
- Streamlit
- LangChain

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Nit2312/Mongo_RAG.git
   cd Mongo_RAG
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create `.env` file:
   ```env
   MONGODB_URI=your_mongodb_connection_string
   MONGODB_DATABASE=appmixo
   GROQ_API_KEY=your_groq_api_key
   ```

## Usage

### Build Vector Store
```bash
python main.py check                 # Verify MongoDB connection
python main.py build --limit 1000    # Build FAISS index
```

### Run Application
```bash
python main.py web                   # Streamlit web interface
python main.py chat                  # CLI interface
```

## Project Structure
```
├── main.py                 # CLI orchestration
├── streamlit_app.py        # Web interface  
├── rag_agent.py           # RAG pipeline with Groq
├── vector_store.py        # FAISS vector store
├── mongodb_extractor.py   # MongoDB data extraction
├── requirements.txt       # Dependencies
└── README.md              # Documentation
```

## Deployment

### Streamlit Cloud

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repository and set main file as `streamlit_app.py`
4. Add environment variables in app settings:
   ```
   MONGODB_URI = "your_connection_string"
   MONGODB_DATABASE = "appmixo"  
   GROQ_API_KEY = "your_groq_key"
   ```

Vector store builds automatically on first deployment.

## License

MIT License