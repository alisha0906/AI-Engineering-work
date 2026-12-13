"""Multimodal request (text + image URL) sent to a Groq-hosted model."""
import sys

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

image_url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com/image.jpg"

client = Groq()  # reads GROQ_API_KEY

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Generate a caption for this image"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }
    ],
)
print("Response:", response.choices[0].message.content)
