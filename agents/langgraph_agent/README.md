# LangGraph chatbot with persistent memory

A `StateGraph` (START → chatbot → END) whose conversation state is checkpointed in MongoDB per `thread_id`, so the bot remembers earlier turns.

```bash
pip install langgraph langgraph-checkpoint-mongodb langchain langchain-openai python-dotenv
docker compose up -d     # MongoDB on :27017 (local dev credentials only)
python chat.py
```
Needs `OPENAI_API_KEY`. Override the DB with `MONGODB_URL`.
