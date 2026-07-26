from pdf_loader import load_pdf
from document_splitter import split_document
from embeddings import create_embedding_model
from langchain_community.vectorstores import FAISS
from llm import create_llm
def main():    
    documents = load_pdf("data/UserManual.pdf")    
    chunks= split_document(documents)

    #print(document_split[:4])

    embedding_model= create_embedding_model()
    #print(embedding_model)

    ##chunk_texts=[]
    ##for chunk in chunks[:3]:
    ##    chunk_texts.append(chunk.page_content)
    
    vector_store = FAISS.from_documents(documents= chunks , embedding= embedding_model)

    #print(vector_store)

    question = input("Enter your question: ")
    results = vector_store.similarity_search(question)
    context = ""
    for result in results:
        context += result.page_content + "\n\n"

    llm = create_llm()
    prompt = f"""
    Context:
    {context}
    Question:
    {question}
    """

    response = llm.invoke(prompt)
    print(response.content)
     


if __name__ =="__main__":
    main()
