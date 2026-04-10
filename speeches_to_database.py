import pandas as pd
from tqdm import tqdm

from FlagEmbedding import BGEM3FlagModel
from qdrant_client.models import PointStruct
from qdrant_client import QdrantClient

qdrant_client = QdrantClient(url="http://localhost:6333")

df = pd.read_parquet('data/speeches_en_de_nl.parquet')

model_embedding = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

def create_chunks(speech, max_chars=1200, overlap=50):
    n = len(speech)
    if n <= max_chars:
        return [speech]
    return [speech[i:i+max_chars] for i in range(0, n, max_chars - overlap)]

def embed_chunks(chunks):
    result = model_embedding.encode(
        chunks,
        batch_size=12,
        max_length=1024
    )
    return result["dense_vecs"]

all_points = []
point_id = 0

for _, row in tqdm(df.iterrows(), total=len(df)):
    chunks = create_chunks(row['speech'])
    embeddings = embed_chunks(chunks)
    
    for emb, chunk in zip(embeddings, chunks):
        payload = {
            "country": row['country'],
            "language": row['language'],
            "date": str(row['date']),
            "ep_group": row['epg_long'],
            "speaker": f"{row['lastname']}, {row['firstname']}",
            "doc_id": str(row['doc_id']),
        }
        all_points.append(PointStruct(id=point_id, vector=emb, payload=payload))
        point_id += 1

    if len(all_points) >= 250:
        qdrant_client.upsert(
            collection_name="talis",
            wait=True,
            points=all_points
        )
        all_points = []

if all_points:
    qdrant_client.upsert(
        collection_name="talis",
        wait=True,
        points=all_points
    )