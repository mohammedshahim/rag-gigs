import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

from openrouter_embeddings import OpenRouterEmbeddings

load_dotenv()

print("Initializing components...")

embeddings = OpenRouterEmbeddings(
        model=os.environ['OPENROUTER_EMBEDDING_MODEL'],
        api_key=os.environ['OPENROUTER_API_KEY'],
        base_url=os.environ['OPENROUTER_BASE_URL']
    )


llm = ChatOpenAI(
        model=os.environ['OPENROUTER_LLM_MODEL'],
        api_key=os.environ['OPENROUTER_API_KEY'],
        base_url=os.environ['OPENROUTER_BASE_URL']
    )


vectorstore = PineconeVectorStore(
    index_name=os.environ['INDEX_NAME'], embedding=embeddings
)


retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


prompt_template = ChatPromptTemplate.from_template(
    """ Answer the question based on the following context:
    
    {context}
    
    Question: {question}
    
    Provide a detailed answer:"""
)


def format_docs(docs):
    """Format retrived documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


def retrieval_chain_without_lcel(query: str):
    """Simple retrieval chain (without langchain pipe)"""
    
    # Step 1
    docs = retriever.invoke(query)
    
    # Step 2
    context = format_docs(docs)
    
    # Step 3
    messages = prompt_template.format_messages(context=context, question=query)
    
    # Step 4
    response = llm.invoke(messages)
    
    # Step 5
    return response.content


def create_retrieval_chain_with_lcel():
    """Create a retrieval chain using LCEL (Langchain Expression Language)"""
    retrieval_chain = (
        RunnablePassthrough.assign (
            context=itemgetter("question") | retriever| format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain

    

if __name__ == "__main__":
    print("Retrieving...")
    
    # Query
    query = "who written this blog?"
    
    # print("Implementation 1:")
    # resutl_raw = llm.invoke([HumanMessage(content=query)])
    # print(resutl_raw.content)
    
    # print("Implimentation 2:")
    # result_with_simple_chain = retrieval_chain_without_lcel(query)
    # print("\nAnswer:")
    # print(result_with_simple_chain)
    
    print("Implimentation 3:")
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_chain_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_chain_with_lcel)