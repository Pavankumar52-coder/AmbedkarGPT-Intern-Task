# Import necessary libraries for RAG
import os
import sys
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Loading data and VectorDB
BASE_DIR = Path(__file__).parent
SPEECH_FILE = BASE_DIR / "speech.txt"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Configuring chnk size and overlap
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Initializing Embeddings model(Hugging Face)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL = "mistral"

# Creating vectors for given text
def load_or_create_vectorstore():
    if not SPEECH_FILE.exists():
        print("speech.txt not found")
        sys.exit(1)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    # Creating VectorDB
    loader = TextLoader(str(SPEECH_FILE), encoding="utf-8")
    docs = loader.load()
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR)
    )
    return vectordb

# Function to create RetrievalQA Chain
def build_rag_chain(vectordb):
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        temperature=0 # For Rag
    )
    prompt = ChatPromptTemplate.from_template("""
Use ONLY the context below to answer the question.
If the answer is not found in the context, say you do not have that information or i am limited to answer only from the context.

Context:
{context}

Question: {question}

Answer:
""")

    # Function to get question from user
    def get_question(input_dict):
        return input_dict["question"]
    rag_chain = (
        {
            "context": get_question | retriever,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# Function for creating interactive CLI
def interactive_cli(chain):
    print("\nAmbedkarGPT - Ask anything based only on speech")
    print("Type 'exit' to quit.\n")
    while True:
        q = input("Q> ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        answer = chain.invoke({"question": q})
        print("\nAnswer:\n", answer, "\n")


# Main Function to load and interact with the prototype
if __name__ == "__main__":
    vectordb = load_or_create_vectorstore()
    chain = build_rag_chain(vectordb)
    interactive_cli(chain)