import os
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain 
from dotenv import load_dotenv

load_dotenv()

#first we setup llm 
Groq_token =  os.environ.get("GROQ_API_KEY")
groq_model = "openai/gpt-oss-120b"

llm = ChatGroq(
    model=groq_model,
    temperature=0.5,
    max_tokens=512,
    api_key=Groq_token
)


#coonect llm with Faiss
path_db = "store/faiss_db"
emb_model= HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(path_db, emb_model, allow_dangerous_deserialization=True)

#create chain

retrieval_prompt = hub.pull("langchain-ai/retrieval-qa-chat")

doc_chain_combine= create_stuff_documents_chain(llm, retrieval_prompt)

rag_chain = create_retrieval_chain(db.as_retriever(search_kwarg={"k":3}), doc_chain_combine)

#Chain start 
user_input= input("Write User Query Here:")
resp= rag_chain.invoke({"input": user_input})
print("\nAnswer:", resp.get("answer"))
if "context" in resp:
    print("\nSources:")
    for i, doc in enumerate(resp["context"], 1):
        print(f"{i}. {doc.metadata.get('source', 'Unknown')}")
