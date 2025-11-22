from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os

load_dotenv()

# -----------------------------
# Step 1: Load raw data
# -----------------------------
path_data = "data/"

def load_data(data: str):
    if not os.path.exists(data):
        print(f"[ERROR] Directory not found: {data}")
        return []
    
    print(f"[INFO] Loading PDFs from: {data}")
    loader = DirectoryLoader(data, glob="*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()
    print(f"[INFO] Documents loaded: {len(docs)}")
    return docs

docs = load_data(path_data)

# -----------------------------
# Step 2: Create chunks
# -----------------------------
def chunks_create(data_extracted):
    if not data_extracted:
        print("[WARN] No documents found. Skipping chunking.")
        return []
    
    print("[INFO] Creating chunks...")
    # Use larger chunks to reduce total number of embeddings
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,       # was 300
        chunk_overlap=100     # was 50
    )
    chunk_texts = splitter.split_documents(data_extracted)
    print(f"[INFO] Chunks created: {len(chunk_texts)}")
    return chunk_texts

chunk_texts = chunks_create(docs)

# -----------------------------
# Step 3: Load embedding model
# -----------------------------
def get_embedding_model():
    print("[INFO] Loading embedding model...")
    emb_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
        
    )
    print("[INFO] Embedding model loaded.")
    return emb_model

emb_model = get_embedding_model()

# -----------------------------
# Step 4: Store embeddings in FAISS (batched)
# -----------------------------
path_db = "store/faiss_db"

def build_faiss_index(chunks, embed_model, db_path):
    if not chunks:
        print("[WARN] No chunks to index. FAISS index will not be created.")
        return

    # Ensure directory exists
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    print("[INFO] Building FAISS index in batches...")
    batch_size = 200 
    total = len(chunks)
    db = None

    for i in range(0, total, batch_size):
        batch = chunks[i:i + batch_size]
        print(f"[DEBUG] Embedding batch {i} to {i + len(batch) - 1} of {total - 1}")

        # First batch: create the index
        if db is None:
            db = FAISS.from_documents(batch, embed_model)
        else:
            # Next batches: create a temporary index then merge
            db_batch = FAISS.from_documents(batch, embed_model)
            db.merge_from(db_batch)

    db.save_local(db_path)
    print(f"[INFO] FAISS index saved to: {db_path}")

build_faiss_index(chunk_texts, emb_model, path_db)
