import streamlit as st
import tempfile
import hashlib

from pdf_loader import load_pdf
from document_splitter import split_document
from embeddings import create_embedding_model
from langchain_community.vectorstores import FAISS
from llm import create_llm


st.title("CHAT WITH YOUR PDF")
state = st.session_state

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)


if uploaded_file:

    pdf_bytes = uploaded_file.getvalue()
    current_pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # If this is a new PDF, clear data belonging to the old PDF
    if "pdf_hash" not in state or state.pdf_hash != current_pdf_hash:
        st.write("New PDF detected")
        state.pop("chunks", None)
        state.pop("vector_store", None)
        state.pdf_hash = current_pdf_hash

    # Save the uploaded PDF as a temporary file
    with tempfile.NamedTemporaryFile(
        mode="wb",
        delete=False,
        suffix=".pdf"
    ) as temp_file:
        temp_file.write(pdf_bytes)
        temp_path = temp_file.name

    
    if "chunks" not in state:
        # Load the PDF
        documents = load_pdf(temp_path)

        # Split the PDF into chunks
        chunks = split_document(documents)

        if len(chunks)==0:
            st.error("No text could be extracted from this PDF. " "It may contain scanned images instead of selectable text.")
            st.stop()

        state.chunks = chunks

    chunks = state.chunks

    # Create 
    if "embedding_model" not in state:
        state.embedding_model = create_embedding_model()

    embedding_model = state.embedding_model


    # Create the FAISS vector store
    if "vector_store"  not in state:
         state.vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=embedding_model
        )

    vector_store = state.vector_store
    st.success("PDF processed successfully!")

    # Create a question box
    question = st.text_input(
        "Ask a question about your PDF"
    )

    if question:

        # Find the chunks most related to the question
        results = vector_store.similarity_search(question)

        # Combine the retrieved chunks into context
        context = ""

        for result in results:
            context += result.page_content + "\n\n"

        # Create the language model
        llm = create_llm()

        # Build the prompt
        prompt = f"""
Use the context below to answer the question.

If the answer is not in the context, say that you do not know.

Context:
{context}

Question:
{question}
"""

        # Ask the model
        response = llm.invoke(prompt)

        # Display the answer
        st.subheader("Answer")
        st.write(response.content)
