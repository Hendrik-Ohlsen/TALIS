import re

import pandas as pd

from llama_cpp import Llama
from FlagEmbedding import BGEM3FlagModel
from qdrant_client.models import PointStruct
from qdrant_client import QdrantClient

qdrant_client = QdrantClient(url="http://localhost:6333")

df_speeches = pd.read_parquet('data/speeches_en_de_nl.parquet')

path_llama = "/Users/hendrikohlsen/.cache/lm-studio/models/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/Meta-Llama-3.1-8B-Instruct-Q4_K_S.gguf"

prompt = (
  "You are a factual assistant. Answer based on provided EU Parliament speeches."
  "Use only the context. No fabrications. Summarize relevant statements neutrally."
)

llm = Llama(
    model_path=path_llama,
    n_ctx=8192,
    n_threads=10,
    n_gpu_layers=50
)

model_embedding = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

def embed_query(qeury):
    result = model_embedding.encode(
        qeury,
        batch_size=12,
        max_length=1024
    )
    return result["dense_vecs"]

def summarize_speech(speech):
    prompt_summarize = f"Fasse die folgende Rede aus dem EU-Parlament in 2–3 Sätzen sachlich zusammen. Gib zentrale Aussagen, Ziele oder Kritikpunkte wieder. " \
    "Kein persönlicher Kommentar.\n\n" \
    "{speech}Zusammenfassung:"
    prompt_summarize = f"Summarize the following speech from the European Parliament in 2-3 sentences. Highlight the key statements, objectives, or criticisms." \
    "{speech}Summarization:"
    response = llm(
    prompt_summarize,
    max_tokens=200,
    temperature=0.2
    )
    return(response["choices"][0]["text"])

def get_relevant_speeches(query_as_embedding):
    search_result = qdrant_client.query_points(
        collection_name="talis",
        query=query_as_embedding,
        with_payload=True,
        limit=3
        ).points
    relevant_speeches = []
    metadata_speeches = []
    for result in search_result:
        doc_id_found = int(float(result.payload['doc_id']))
        metadata_speeches.append({"speaker": result.payload['speaker'], 
                               "epg": result.payload['ep_group'],
                               "date": result.payload['date']})
        relevant_speeches.append(summarize_speech(str(df_speeches[df_speeches['doc_id'] == doc_id_found].speech.iloc[0])))
        print((df_speeches[df_speeches['doc_id'] == doc_id_found].speech.iloc[0]))
    return relevant_speeches, metadata_speeches

def add_metadata(metadata_speeches):
    metadata_combined = str()
    for speech in metadata_speeches:
        metadata_combined += f"Speaker: {speech['speaker']} Group: {speech['epg']} Date: {speech['date']}\n\n"
    return metadata_combined

def remove_unfinished_sentences(llm_output):
    sentences = re.split(r'(?<=[.!?])\s+', llm_output)
    if not llm_output.strip().endswith(('.', '!', '?')) and len(sentences) > 1:
        llm_output = ' '.join(sentences[:-1])
    return llm_output.strip()

def formate_answer(answer_llm, metadata_speeches):
    return ( "Answer:\n"
    f"{answer_llm}\n\n"
    "---------------\n\n"
    "Speeches:\n\n"
    f"{metadata_speeches}")


def generate_answer(query_user):
    query_as_embedding = embed_query(query_user)
    kontext, metadata_speeches = get_relevant_speeches(query_as_embedding)
    context_combined = ' '.join(kontext)
    prompt_combined = (
    "Du bist ein neutraler Assistent für politische Fragen.\n\n"
    f"Frage: {query_user}\n\n"
    f"Kontext:\n{context_combined}\n\n"
    "Antwort:"
    )
    response = llm(
        prompt_combined,
        max_tokens=300,
        temperature=0.2,
        stop=["</s>"]
    )
    answer_llm = remove_unfinished_sentences(response["choices"][0]["text"])
    answer = formate_answer(answer_llm, add_metadata(metadata_speeches))
    return(answer)

while(True):
    input_text = input("Hi, talk to me about european politics.\n")
    answer = generate_answer(input_text)
    print(answer)