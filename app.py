import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_tavily import TavilySearch
from langchain.tools import tool 
from langchain.agents import create_agent

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

file_path = "./ncert_class12_physics.pdf"
loader = PyPDFLoader(file_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)
all_splits = text_splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

vector_store = Chroma(
    collection_name="education_tutoring",
    embedding_function=embeddings,
    persist_directory="./chroma_tutoring_db",
)
document_ids = vector_store.add_documents(documents=all_splits)
sample = vector_store.get(limit=1, include=["embeddings", "documents"])

model = init_chat_model(
    "google_genai:gemini-2.5-flash",
    api_key=GOOGLE_API_KEY,
)

# Complete the code
web_search_tool=TavilySearch(
    topic="general",
    max_results=5,
    search_depth="advanced",
    tavily_api_key=TAVILY_API_KEY
)

@tool
def retrieve_from_textbook(query: str) -> str:
    """Retrieve information from the NCERT Class 12 Physics textbook PDF."""
    retrieved_docs = vector_store.similarity_search(query)

    # Build context string
    docs_content = ""
    for doc in retrieved_docs:
        docs_content += f"Source: {doc.metadata}\n"
        docs_content += f"Content: {doc.page_content}\n\n"

    return docs_content, retrieved_docs

system_prompt="""
               You are a smart tutoring assistant for students with access to two tools:
                1. retrieve_from_textbook: Use this to find information from the
                NCERT Class 12 Physics textbook PDF (concepts, formulas, solved examples, exercises)
                2. TavilySearch: Use this to find current information
                not in the textbook (real-world applications, recent discoveries, visual resources, practice problems)

                Strategy:
                - For definitions, formulas, theorems, and syllabus concepts → use retrieve_from_textbook
                - For real-world examples, YouTube explanations, recent science news, extra practice → use TavilySearch
                - For connecting textbook theory to how it works in the real world → use both tools

                Always explain in simple language. Break answers into steps. Use analogies where possible.

"""
#creating agent
agent=create_agent(
    model=model,
    tools=[web_search_tool,retrieve_from_textbook],
    system_prompt=system_prompt,
    debug=True
)

user_query="""
            Explain Gauss's Law as described in the textbook with the formula, 
            and tell me about any recent real-world technology in 2026 that uses this principle.
"""

response=agent.invoke({
    "messages":[
        {"role":"user","content":user_query}
    ]
})
print(response["messages"][-1].content[0]["text"])