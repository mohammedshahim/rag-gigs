import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings 
from langchain_pinecone import PineconeVectorStore

from openrouter_embeddings import OpenRouterEmbeddings

load_dotenv()

if __name__ == '__main__':
    print("Ingesting...")
    loader = TextLoader("blog.txt", encoding='UTF-8')
    document = loader.load()
    
    print("Splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")
    
    embeddings = OpenRouterEmbeddings(
        model=os.environ['OPENROUTER_EMBEDDING_MODEL'],
        api_key=os.environ['OPENROUTER_API_KEY'],
        base_url=os.environ['OPENROUTER_BASE_URL']
    )
    
    print("Ingesting...")
    PineconeVectorStore.from_documents(texts, embeddings, index_name=os.environ['INDEX_NAME'])
    print("Finish...")