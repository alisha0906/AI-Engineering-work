# Agent with long-term memory

A chat loop using [mem0](https://github.com/mem0ai/mem0) with Qdrant as the memory store and local `all-MiniLM-L6-v2` embeddings. Each turn retrieves relevant past memories into the system prompt, answers with a Groq model, and saves the exchange.

```bash
pip install mem0ai groq sentence-transformers python-dotenv
docker compose up -d     # Qdrant on :6333
python memory.py
```
Needs `GROQ_API_KEY`.
