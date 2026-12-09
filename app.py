import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Load Environment Variables (API Key from .env file)
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY is not set in your environment or .env file.")

# 2. Load PDF Documents from 'data' folder
print("📂 Loading banking policy documents from 'data' folder...")
loader = PyPDFDirectoryLoader("data")
documents = loader.load()
print(f"✅ Successfully loaded {len(documents)} page(s) of documents.")

# 3. Split Documents into Chunks
print("✂️ Splitting documents into manageable chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(documents)

# 4. Create Embeddings & Vector Database (Using the updated embedding model)
print("🧠 Generating vector embeddings and building Chroma database...")
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = Chroma.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 5. Initialize the Gemini LLM
print("🤖 Connecting to Google Gemini...")
# Update the model string to gemini-3.8-flash
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)

# 6. Set up Retrieval-QA Chain
system_prompt = (
    "You are an expert banking AI assistant. Answer the user's question "
    "strictly using the provided context below. If you do not know the answer, "
    "say that you don't know.\n\n"
    "Context:\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

print("\n" + "=" * 50)
print("🎉 Gemini Banking RAG Application is ready and running!")
print("Type your questions below. Type 'exit' to quit.")
print("=" * 50 + "\n")

# 7. Interactive Query Loop
while True:
    query = input("📝 Ask a question about your banking policy: ")
    if query.lower() == 'exit':
        print("Goodbye!")
        break
    
    if not query.strip():
        continue

    print("\n⏳ Searching policies and generating answer...")
    try:
        response = rag_chain.invoke({"input": query})
        print(f"\n💡 Answer:\n{response['answer']}\n")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}\n")