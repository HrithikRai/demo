import os, json
from openai import OpenAI
from typing import List, Optional
import weaviate
from rerankers import Reranker, Document
from transformers import CLIPModel, CLIPProcessor
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter
import torch
from dotenv import load_dotenv
load_dotenv()

weaviate_url = os.environ["WEAVIATE_URL"]
weaviate_api_key = os.environ["WEAVIATE_API_KEY"]
weaviate_collection = os.environ.get("WEAVIATE_CLASS")

ranker = Reranker('flashrank')

client = weaviate.connect_to_weaviate_cloud(
  cluster_url=weaviate_url,
  auth_credentials=Auth.api_key(weaviate_api_key),
)

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def embed_text(query: str):
    inputs = clip_processor(text=[query], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        return clip_model.get_text_features(**inputs).cpu().numpy().flatten()

def embed_image(image_path: str):
    from PIL import Image
    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        return clip_model.get_image_features(**inputs).cpu().numpy().flatten()

def retrieve_items(query: str, gender:str, image_path:str = None, category: list = None, max_price: float = 350, k: int = 5):
    
    text_vector = embed_text(query)
    if image_path:
        image_vector = embed_image(image_path) 
    filters = Filter.all_of([
    Filter.by_property("category").equal(category),
    Filter.by_property("gender").equal(gender),
    Filter.by_property("price").less_or_equal(max_price)
    ])

    if image_path:
        vector = image_vector
    else:
        vector = text_vector

    result = client.collections.get("Estyl_articles").query.hybrid(
        query = query,
        vector=vector,  
        alpha=0.6,
        target_vector='image_vector',
        query_properties=['title','image_caption','description'],
        limit=10,
        filters=filters,
        return_properties=['title','brand','price','gcs_image_path','product_url','description','image_caption','color','unique_features']
    )

    docs = [
        Document(
            doc_id=obj.uuid, 
            text=f"""{obj.properties.get('title','')} 
            {obj.properties.get('image_caption','')} 
            {obj.properties.get('unique_features','')}
            {obj.properties.get('color','')}"""
        )
        for obj in result.objects
    ]
    reranked = ranker.rank(query, docs)
    reranked_ids = [doc.doc_id for doc in reranked[:k]]
    top_results = [obj for obj in result.objects if obj.uuid in reranked_ids]

    return top_results

client_ = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# --- Categories whitelist ---
CATEGORIES = [
    "Tops","Bottoms","Shoes","Outerwear","Jewelry & Watches","Accessories",
    "Activewear","Suits & Tailoring","Underwear","Bags","Dresses & One-Pieces",
    "Lingerie/Underwear","Small Leather Goods","Swimwear"
]

# --- Tool schema for OpenAI ---
tools = [
    {
        "type": "function",
        "function": {
            "name": "retrieve_items",
            "description": "Retrieve 5 fashion products from vector DB using text/image query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise retrieval query with vibe/occasion/style (e.g. 'formal business shirt', 'casual summer t-shirt'), NOT just a repeat of user text."
                    },
                    "gender": {
                        "type": "string",
                        "enum": ["male", "female", "unisex"],
                        "description": "Intended gender for the product"
                    },
                    "image_path": {
                        "type": ["string", "null"],
                        "description": "Path to reference image if provided, else null"
                    },
                    "category": {
                        "type": "string",
                        "enum": CATEGORIES,
                        "description": "Product category chosen from allowed list"
                    },
                    "max_price": {
                        "type": "number",
                        "description": "Maximum budget user is willing to spend"
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of top results to return",
                        "enum": [5]
                    }
                },
                "required": ["query", "gender"]
            }
        }
    }
]

# --- Chat state ---
chat_history = [
    {"role": "system", "content": "You are Estyl, a friendly fashion shopping assistant. "
     "Talk casually with the user, understand their intent, and when appropriate, "
     "call `retrieve_items` to suggest products. Avoid repeating products with similar titles and already shown"
     "Ask user followup questions if context is missing like gender, budget, occasion"
     "unless user explicitly asks. Be concise and stylish in tone."}
]

shown_uuids = set()  # keep track of items already displayed

def run_chat(user_message: str, image_path: Optional[str] = None):
    global chat_history, shown_uuids

    chat_history.append({"role": "user", "content": user_message})
    if image_path:
        chat_history.append({"role": "user", "content": f"[Reference image: {image_path}]"})

    # First model call
    response = client_.chat.completions.create(
        model="gpt-4.1",
        messages=chat_history,
        tools=tools,
        tool_choice="auto",
    )

    message = response.choices[0].message
    chat_history.append(message)

    MAX_TURNS = 5
    if len(chat_history) > MAX_TURNS:
        chat_history = [chat_history[0]] + chat_history[-MAX_TURNS:]

    if message.tool_calls:
        for tool_call in message.tool_calls:
            if tool_call.function.name == "retrieve_items":
                args = json.loads(tool_call.function.arguments)

                results = retrieve_items(**args)

                # filter already shown
                fresh_results = [obj for obj in results if obj.uuid not in shown_uuids]
                for obj in fresh_results:
                    shown_uuids.add(obj.uuid)

                formatted = [
                    {
                        "title": obj.properties.get("title"),
                        "brand": obj.properties.get("brand"),
                        "price": obj.properties.get("price"),
                        "image_url": obj.properties.get("gcs_image_path"),
                        "url": obj.properties.get("product_url"),
                    }
                    for obj in fresh_results
                ]

                # Append tool response so model "sees" it
                chat_history.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(formatted)
                })

                # Directly return formatted products for fast UX
                return formatted

    # Fallback: if no tool call, return assistant's natural reply
    return message.content.strip() if message.content else "[No reply]"

if __name__ == "__main__":
    print("👗 Estyl — Fashion Chat Assistant")
    while True:
        user_in = input("You: ")
        if user_in.lower() in {"exit", "quit"}:
            break
        reply = run_chat(user_in)
        print("Estyl:", reply)
