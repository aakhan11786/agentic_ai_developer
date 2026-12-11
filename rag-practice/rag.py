import os

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings,ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

#1.Load documents
def load_documents(folder):
    documents = []

    for filename in os.listdir(folder):
        path = os.path.join(folder,filename)

        if filename.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
            documents.extend(loader.load())

        elif filename.endswith(".pdf"):
            loader = PyPDFLoader(path)
            documents.extend(loader.load())
    print(documents)
    return documents;

#2.Split documents into chunks
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap =100
    )    

    return splitter.split_documents(documents)


#3. Create embedding and vector database
def create_vector_db(chunk):
    embeddings = OllamaEmbeddings(
        model = "nomic-embed-text"
    )

    vector_db = FAISS.from_documents(
        documents=chunk,
        embedding=embeddings
    )
    return vector_db


#4. Retrieve relevant documents
def retrieve_documents(vector_db, question):
    retriever = vector_db.as_retriever(
        search_kwargs = {"k":3}
    )

    return retriever.invoke(question)

#5. Generate answwrs using LLM
def generate_answer(question, retrieved_docs):
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = ChatPromptTemplate.from_template("""
     You have a company policy assistant.

     Answer the question using ONLY the context below.

     If the answer is not available in the context,
     say: Information not available in the documents.

     Context:
     {context}

     Question:
     {question}

     Answer:
    """)

    llm = ChatOllama(
        model = "llama3.2:1b",
        temperature=0
    )

    chain = prompt | llm

    response = chain.invoke({
        "context":context,
        "question": question
    })

    return response.content


#6. Main Application
if __name__=="__main__":
    print("Loading documnets...")

    docs = load_documents("documents")

    print("Splitting documents...")
    chunks = split_documents(docs)

    print("Creating vector database...")
    vector_db = create_vector_db(chunks)

    print("RAG application is ready!")

    while True:
        question = input("\n Ask your question:")

        if question.lower() in ["exit","quit"]:
            break

        retrieve_docs = retrieve_documents(vector_db,question)

        answer = generate_answer(
            question,retrieve_docs
        )

        print("]nAnswer:",answer)
        print("\nSource:")

        for doc in retrieve_docs:
            print("-",doc.metadata)