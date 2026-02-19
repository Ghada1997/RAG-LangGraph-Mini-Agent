from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def build_documents() -> List[Document]:
    # Dummy policy snippets (safe for GitHub)
    return [
        Document(page_content="Employees are entitled to 20 days of annual leave."),
        Document(page_content="Leave requests must be approved by the HR department."),
        Document(page_content="Remote work is allowed twice per week."),
        Document(page_content="Sick leave requires submitting a medical certificate if absent for more than two days."),
    ]

def split_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    return splitter.split_documents(docs)