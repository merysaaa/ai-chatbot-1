from langchain_ollama import ChatOllama


def create_llm():
    model = ChatOllama(model="llama3.2", 
                       validate_model_on_init= True, 
                       temperature=0,)
    return model

