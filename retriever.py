# %%
import os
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

# %% 
query = "nike shoes men"
query_vector = embed_text(query)
image_vector = embed_image("nike.jpg") 

filters = Filter.all_of([
    Filter.by_property("category").equal("Shoes"),
    Filter.by_property("gender").equal("male"),
    Filter.by_property("price").less_or_equal(400)
    ])

result = client.collections.get("Estyl_articles").query.hybrid(
    query = query,
    vector=image_vector,  
    alpha=0.5,
    target_vector='image_vector',
    query_properties=['title','image_caption','description'],
    limit=5,
    filters=filters,
    return_properties=['title','brand','price','gcs_image_path','product_url']
)

for obj in result.objects:
    print(f"ID: {obj.uuid}")
    print(f"Properties: {obj.properties}")
    print("-" * 50)
 #%%
def retrieve_items(query: str, gender:str, image_path:str, category: list = None, max_price: float = 350, k: int = 5):
    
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
        alpha = 0.8
    else:
        vector = text_vector
        alpha = 0

    result = client.collections.get("Estyl_articles").query.hybrid(
        query = f"{category} " + query +f"{category} "+f"{category} ",
        vector=vector,  
        alpha=0.6,
        target_vector='image_vector',
        query_properties=['title','category','description'],
        limit=20,
        filters=filters,
        return_properties=['title','gcs_image_path','category','image_caption','unique_features','color']
    )

    docs = [
        Document(
            doc_id=obj.uuid, 
            text=f"""{obj.properties.get('title','')} 
            {obj.properties.get('category','')} 
            {obj.properties.get('image_caption','')}"""
        )
        for obj in result.objects
    ]
    reranked = ranker.rank(query, docs)
    reranked_ids = [doc.doc_id for doc in reranked[:k]]
    top_results = [obj for obj in result.objects if obj.uuid in reranked_ids]

    return top_results

# %%
retrieve_items(
    query = "Suede loafers in rich espresso brown",
    gender = "male",
    image_path=None,
    category = "Shoes",
    max_price = 100)

# %%
