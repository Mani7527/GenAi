from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf


def split_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.create_documents([text])
    return chunks
if __name__ == "__main__":
    chunks = split_text(load_pdf("sample.pdf/digital.pdf"))
    print(len(chunks))
    print(chunks[0].page_content)
 