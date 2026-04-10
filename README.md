# TALIS 
**The Tri-lingual AI Language Information System** *Bridging meaning across German, Dutch, and English texts.*

---

## Project Overview
**TALIS (Tri-lingual AI Language Information System)** is an experimental retrieval-augmented NLP project for exploring political texts across German, Dutch, and English. 

The current prototype focuses on **European Parliament speeches** and combines multilingual embeddings, vector search, and local LLM-based answer generation.

### Project Idea
TALIS is designed to support semantic access to political speech data across multiple languages. Instead of relying only on keyword matching, the system retrieves contextually relevant speeches and generates a concise answer based on them.

### Current Status
> **Note:** This repository currently represents a research and prototype project rather than a production-ready application.

**The current workflow includes:**
1. Loading and preparing parliamentary speech data
2. Creating multilingual embeddings
3. Storing and querying vectors in **Qdrant**
4. Retrieving relevant speeches for a user query
5. Summarizing retrieved speeches
6. Generating a final answer grounded in the retrieved context

## Example

### How has the European Parliament addressed the erosion of democratic freedoms in Hong Kong, and what positions have Members of the European Parliament taken regarding EU–China relations in this context?

![TALIS Example 1](hk.png)

### Why is the Greendeal important for Europe?

![TALIS Example 2](Greendeal.png)

---

## Tech Stack
* **Language:** Python, pandas
* **AI/ML:** `llama-cpp-python`, `FlagEmbedding` / `BAAI-bge-m3`
* **Vector DB:** Qdrant
* **Tooling:** Jupyter Notebooks

---

## Repository Structure
* `TALIS_chat.py` – Main prototype script for querying speeches and generating answers.
* `speeches_to_database.py` – Script for importing speech data into Qdrant.
* `read_clean_convert_data.ipynb` – Data preparation notebook.
* `read_parquet.ipynb` – Parquet inspection notebook.
* `test_embedding.ipynb` – Embedding experiments.
* `test_model.ipynb` – Model experiments.
* `test_qdrant.ipynb` – Qdrant experiments.

---

## Data & Requirements
The prototype works with a Parquet dataset of European Parliament speeches.

**Expected local file structure:** `data/speeches_en_de_nl.parquet`

**System Requirements:**
* A running **Qdrant** instance.
* A local **Llama model** path configured.
* The speech dataset available locally.
* Required Python packages installed.

**Example Dependencies:**
```bash
pip install pandas llama-cpp-python FlagEmbedding qdrant-client pyarrow
