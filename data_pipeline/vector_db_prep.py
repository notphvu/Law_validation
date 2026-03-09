import os
import json
import glob
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Initialize OpenAI client (using OpenRouter)
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# Initialize embedding model
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

# Initialize ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="vietnamese_law_v2")

def clean_text(text):
    """Normalize whitespace in text."""
    return ' '.join(text.split())

def get_summary(text):
    """Generate a summary using OpenAI."""
    if not os.getenv("OPENROUTER_API_KEY"):
        return ""  # Skip if no API key
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"Tóm tắt văn bản pháp luật này bằng tiếng Việt, giữ lại các điểm chính trong 50-75 từ: {text}"}],
            max_tokens=100
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error generating summary: {e}")
        return ""  # Fallback to empty summary

def parse_hierarchy_path(chunk, current_path):
    """Parse and update hierarchy path."""
    path = current_path.copy()
    if chunk.get('chapter'):
        path = [chunk['chapter']]
    if chunk.get('section_number'):
        if 'Điều' in chunk['section_number'] or 'Chương' in chunk['section_number']:
            path.append(chunk['section_number'])
    return path

def re_chunk_content(content, chunk_id):
    """Re-chunk content using semantic splitting with overlap."""
    word_count = len(content.split())
    if word_count <= 200:
        return [(chunk_id, content)]
    
    # Use RecursiveCharacterTextSplitter for better semantic chunking
    splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '. ', ' '],  # Prioritize paragraph, line, sentence, word breaks
        chunk_size=800,  # ~160 words in Vietnamese
        chunk_overlap=200,  # ~40 words overlap for context continuity
        length_function=len  # Character-based
    )
    
    chunks = splitter.split_text(content)
    return [(f"{chunk_id}_p{i+1}", chunk) for i, chunk in enumerate(chunks)]

def load_and_process_documents(data_dir):
    """Load JSON documents and process chunks."""
    docs = []
    json_files = glob.glob(os.path.join(data_dir, "*.json"))
    for file in tqdm(json_files, desc="Loading documents"):
        with open(file, 'r', encoding='utf-8') as f:
            doc = json.load(f)
            docs.append(doc)
    
    processed_chunks = []
    for doc in tqdm(docs, desc="Processing documents"):
        current_path = []
        for chunk in doc['chunks']:
            content = clean_text(chunk['content'])
            current_path = parse_hierarchy_path(chunk, current_path)
            hierarchy_path = ' > '.join(current_path)
            
            # Re-chunk if necessary
            chunk_parts = re_chunk_content(content, chunk['chunk_id'])
            
            for part_id, part_content in chunk_parts:
                summary = get_summary(part_content)
                full_text = part_content + " " + summary
                
                metadata = {
                    'document_id': doc['document_id'],
                    'chunk_id': part_id,
                    'hierarchy_path': hierarchy_path,
                    'content_type': chunk.get('content_type', ''),
                    'issuing_organization': doc['metadata'].get('issuing_organization', ''),
                    'date': doc['metadata'].get('date', ''),
                    'doc_type': doc['metadata'].get('doc_type', '')
                }
                
                # Ensure no None values in metadata
                for k, v in metadata.items():
                    if v is None:
                        metadata[k] = ""
                
                processed_chunks.append({
                    'id': f"{doc['document_id']}_{part_id}",
                    'text': full_text,
                    'metadata': metadata
                })
    
    return processed_chunks

def embed_and_index_chunks(chunks):
    """Generate embeddings and index in ChromaDB."""
    ids = []
    embeddings = []
    metadatas = []
    documents = []
    
    for chunk in tqdm(chunks, desc="Embedding chunks"):
        embedding = model.encode(chunk['text'])
        ids.append(chunk['id'])
        embeddings.append(embedding.tolist())
        metadatas.append(chunk['metadata'])
        documents.append(chunk['text'])
    
    # Batch add to collection
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            metadatas=metadatas[i:end],
            documents=documents[i:end]
        )

if __name__ == "__main__":
    data_dir = "law_data"
    if not os.path.exists(data_dir):
        print(f"Data directory {data_dir} not found.")
        exit(1)
    
    print("Starting RAG pipeline...")
    chunks = load_and_process_documents(data_dir)
    print(f"Processed {len(chunks)} chunks.")
    
    embed_and_index_chunks(chunks)
    print("Indexing complete. Vector database ready.")