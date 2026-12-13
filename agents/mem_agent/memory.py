from mem0 import Memory
import os
from groq import Groq
from dotenv import load_dotenv
import json
from sentence_transformers import SentenceTransformer

load_dotenv()

client = Groq()

# embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def local_embed(text, mode="search"):
    return model.encode(text).tolist()

config = {
    "version": "v1.1",
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333
        }
    }
}

mem_client = Memory(config=config, embedding_model=local_embed)

while True:

    user_query = input("Ask something: ")

    search_memory = mem_client.search(
        query=user_query,
        user_id="alishasethi"
    )

    memories = [
        f"ID: {mem.get('id')}\nMemory: {mem.get('memory')}"
        for mem in search_memory.get("results", [])
    ]

    SYSTEM_PROMPT = f"""
    Here is the context about the user:
    {json.dumps(memories)}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query}
        ]
    )

    ai_response = response.choices[0].message.content
    print("AI response is:", ai_response)

    mem_client.add(
        user_id="alishasethi",
        messages=[
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": ai_response}
        ]
    )

    print("Memory Saved...")