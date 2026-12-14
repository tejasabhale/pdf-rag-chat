from langchain_community.document_loaders import UnstructuredEPubLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

loader = UnstructuredEPubLoader('document-loaders/book.epub')

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

chunks = splitter.split_documents(docs)

template = ChatPromptTemplate.from_messages([
    ("system", "You are AI that summarize text"),
    ("human", "{data}")
])

llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

prompt = template.format_messages(data= docs[0].page_content)

result = llm.invoke(prompt)

print(result.content)
