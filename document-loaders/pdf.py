from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

loader = PyPDFLoader("document-loaders/syllabus.pdf")

doc = loader.load()

template = ChatPromptTemplate.from_messages([
    ("system", "You are AI that summarize text"),
    ("human", "{data}")
])

llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

prompt = template.format_messages(data= doc[0].page_content)

result = llm.invoke(prompt)

print(result.content)
