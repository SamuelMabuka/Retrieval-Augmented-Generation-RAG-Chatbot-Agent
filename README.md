# Retrieval-Augmented Generation (RAG) Chatbot Agent
This project is a Python-based Retrieval-Augmented Generation (RAG) chatbot agent that leverages the Mistral API for both embeddings and chat completions. It retrieves context from a knowledge base (Paul Graham’s essay), indexes it with FAISS, and answers user questions using relevant retrieved content and a large language model.

# Features:

1. Downloads and chunks a knowledge document
2. Generates embeddings using Mistral’s embedding model
3. Stores embeddings in a FAISS vector database for efficient similarity search
4. Retrieves relevant context for a user query
5. Constructs a prompt and gets an answer from Mistral’s chat model

# Requirements:
- Python 3.8+
- Mistral API key (set in .env as mistral_api_key)
- Dependencies: mistralai, faiss, numpy, requests, python-dotenv

Usage:

-> Clone the repo and install dependencies.
-> Add your Mistral API key to a .env file.
-> Run python chatbot.py to interact with the agent.