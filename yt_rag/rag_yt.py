
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()



# 1. Indexing
video = "DsewHeVbL-0"

try:
    ytt_api = YouTubeTranscriptApi()
    transcript = ytt_api.fetch(video, languages=["en"])

    transcript_list = transcript.to_raw_data()
    ts = " ".join(chunk["text"] for chunk in transcript_list)

except TranscriptsDisabled:
    print("No captions available")
    raise SystemExit

# 2. Chunking
# Manual chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([ts])

print("Total chunks:", len(chunks))

# 3. Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    batch_size=80
)
# 4. Vector database
vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory="my_chroma_db2",
    collection_name="sample"
)
import time

for i in range(0, len(chunks), 80):
    batch = chunks[i:i + 80]

    vector_store.add_documents(
        batch,
        ids=[f"{video}_{j}" for j in range(i, i + len(batch))]
    )

    print(f"Added {i + len(batch)}/{len(chunks)}")

    if i + 80 < len(chunks):
        time.sleep(45)

# 5. Retrieval
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2}
)

ans = retriever.invoke("What's DeepMind?")

for doc in ans:
    print(doc.page_content)
