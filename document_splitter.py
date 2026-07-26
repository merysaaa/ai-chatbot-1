from langchain_text_splitters import TokenTextSplitter

def split_document(doc_list):

    splitter =TokenTextSplitter(encoding_name="cl100k_base", chunk_size=40,chunk_overlap= 7)
    document_split = splitter.split_documents(doc_list)
    return document_split



