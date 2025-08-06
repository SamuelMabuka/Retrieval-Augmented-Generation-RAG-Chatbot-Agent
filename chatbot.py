from mistralai import Mistral
import requests
import numpy as np
import faiss
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
api_key = os.environ["mistral_api_key"]
client = Mistral(api_key=api_key)

# Download and chunk the text
url = "https://raw.githubusercontent.com/run-llama/llama_index/main/docs/docs/examples/data/paul_graham/paul_graham_essay.txt"
response = requests.get(url)
text = response.text

chunk_size = 2048
chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

# Embedding function
def get_embeddings(input):
    # Use the correct model name for embeddings
    embeddings_batch_response = client.embeddings.create(model="mistral-embed", inputs=input)
    return [item.embedding for item in embeddings_batch_response.data]

# Get embeddings for all chunks
text_embeddings = get_embeddings(chunks)
text_embedding = np.array(text_embeddings)

# Store in FAISS
d = text_embedding.shape[1]
index = faiss.IndexFlatL2(d)
index.add(text_embedding)

# Question and embedding
question = "what were the two main things the author worked on before college"
question_embedding = np.array(get_embeddings([question]))

# Retrieval
D, I = index.search(question_embedding, k=1)
retrieved_chunk = [chunks[i] for i in I[0]]

# Prompt engineering
prompt = f"""
The context information is as below:
    {retrieved_chunk}
Given the context information and without prior knowledge answer the query
query: {question}
Answer:
"""

# Chat completion function
def run_mistra(user_message, model="mistral-large-latest"):
    messages = [
        {
            "role": "user",
            "content": user_message
        }
    ]
    chat_response = client.chat.complete(model=model, messages=messages)
    print("Raw chat response:", chat_response)
    return chat_response.choices[0].message.content

# Run the chat
answer = run_mistra(prompt)
print("Type of answer:", type(answer))
print("Answer:", answer)

try:
    # All your main code goes here
    answer = run_mistra(prompt)
    print("Type of answer:", type(answer))
    print("Answer:", answer)
except Exception as e:
    print("Error:", e)