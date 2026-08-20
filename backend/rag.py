import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "python-rag-index")

# Initialize Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Initialize Pinecone Vector Store
vectorstore = PineconeVectorStore(index_name=PINECONE_INDEX_NAME, embedding=embeddings, pinecone_api_key=PINECONE_API_KEY)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Initialize LLM
gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
llm = ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=gemini_key)

# Prompt Template
# The prompt is strictly designed to avoid hallucinations and reject non-Python questions.
template = """You are an expert AI assistant for learning Python. 
Your goal is to provide accurate, easy-to-understand explanations about Python programming based ONLY on the provided context.

Context from official Python documentation:
{context}

Question:
{question}

Instructions:
1. Answer the question using ONLY the provided context.
2. If the answer cannot be found in the context, or if the question is not related to Python programming, you MUST decline to answer by saying: "I'm sorry, but this is outside my knowledge base." or "I don't have enough information to answer that based on the Python documentation."
3. Do NOT make up information or use outside knowledge.
4. Keep the explanation clear and suitable for someone learning Python. Include code snippets if they are present or directly supported by the context.

Answer:"""

prompt = PromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Create the RAG chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def get_answer(question: str) -> str:
    """Invokes the RAG chain with the given question."""
    return rag_chain.invoke(question)
