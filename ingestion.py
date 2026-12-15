
import re
import json
from pathlib import Path
from datetime import date

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Use the actual date on which you run ingestion.
# This is a collection date, not a claimed publication date.
COLLECTION_DATE = date.today().isoformat()

ROLE_FOLDERS = {
    "admin": DATA_DIR / "admin",
    "customer": DATA_DIR / "customer",
}


# ==================================================
# 2. INITIALIZE EMBEDDINGS
# ==================================================

embeddings = FastEmbedEmbeddings(
    model_name=EMBEDDING_MODEL
)


# ==================================================
# 3. TEXT CLEANING
# ==================================================

def clean_text(text):
    """
    Normalize whitespace and remove unwanted control characters.
    Preserve meaningful paragraph breaks.
    """

    original_text = text or ""

    cleaned_text = original_text.replace("\r\n", "\n")
    cleaned_text = cleaned_text.replace("\r", "\n")

    # Remove control characters except newline and tab.
    cleaned_text = re.sub(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]",
        "",
        cleaned_text
    )

    # Normalize spaces and tabs.
    cleaned_text = re.sub(
        r"[ \t]+",
        " ",
        cleaned_text
    )

    # Remove spaces around line breaks.
    cleaned_text = re.sub(
        r" *\n *",
        "\n",
        cleaned_text
    )

    # Reduce excessive blank lines.
    cleaned_text = re.sub(
        r"\n{3,}",
        "\n\n",
        cleaned_text
    )

    cleaned_text = cleaned_text.strip()

    return original_text, cleaned_text


# ==================================================
# 4. LOAD AND CLEAN DOCUMENTS
# ==================================================

def load_documents(role, folder):

    documents = []

    before_chars = 0
    after_chars = 0

    seen_content = set()

    if not folder.exists():
        print(f"[WARNING] Folder not found: {folder}")
        return documents, before_chars, after_chars

    files = sorted(folder.rglob("*"))

    for file_path in files:

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in [".txt", ".pdf"]:
            continue

        try:

            # Load TXT documents.
            if file_path.suffix.lower() == ".txt":

                raw_text = file_path.read_text(
                    encoding="utf-8-sig"
                )

                pages = [
                    Document(page_content=raw_text)
                ]

            # Load PDF documents.
            else:

                from langchain_community.document_loaders import PyPDFLoader

                loader = PyPDFLoader(str(file_path))
                pages = loader.load()

            for page_number, page in enumerate(pages):

                original_text, cleaned_text = clean_text(
                    page.page_content
                )

                before_chars += len(original_text)
                after_chars += len(cleaned_text)

                if not cleaned_text:
                    print(
                        f"[SKIPPED] Empty document/page: "
                        f"{file_path.name}"
                    )
                    continue

                # Duplicate detection within the same role.
                content_hash = cleaned_text.casefold()

                if content_hash in seen_content:
                    print(
                        f"[SKIPPED] Duplicate content: "
                        f"{file_path.name}"
                    )
                    continue

                seen_content.add(content_hash)

                category = file_path.stem.lower()

                metadata = {
                    "source": file_path.name,
                    "date": COLLECTION_DATE,
                    "category": category,
                    "role": role,
                    "page": page_number + 1,
                    "date_type": "collection_date"
                }

                documents.append(
                    Document(
                        page_content=cleaned_text,
                        metadata=metadata
                    )
                )

                print(
                    f"[LOADED] {file_path.name} "
                    f"| Role: {role}"
                )

        except Exception as error:

            print(
                f"[ERROR] Could not load {file_path.name}: {error}"
            )

    return documents, before_chars, after_chars


# ==================================================
# 5. SPLIT DOCUMENTS INTO CHUNKS
# ==================================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    # Validate required metadata.
    required_fields = [
        "source",
        "date",
        "category",
        "role"
    ]

    for index, chunk in enumerate(chunks):

        for field in required_fields:

            if not chunk.metadata.get(field):
                raise ValueError(
                    f"Missing metadata '{field}' "
                    f"in chunk {index}"
                )

    return chunks


# ==================================================
# 6. SAVE ROLE-SPECIFIC FAISS INDEX
# ==================================================

def save_vectorstore(chunks, role):

    if not chunks:
        print(
            f"[WARNING] No chunks available for {role}. "
            "Index was not created."
        )
        return None

    output_dir = VECTORSTORE_DIR / role

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(
        str(output_dir)
    )

    print(
        f"[SUCCESS] {role.upper()} FAISS index saved."
    )

    return vectorstore


# ==================================================
# 7. DISPLAY METADATA SAMPLE
# ==================================================

def display_sample_chunk(chunks, role):

    if not chunks:
        return

    print(f"\n{role.upper()} SAMPLE CHUNK")

    print("-" * 50)

    print(chunks[0].page_content[:300])

    print("\nMETADATA:")

    print(
        json.dumps(
            chunks[0].metadata,
            indent=4
        )
    )


# ==================================================
# 8. MAIN INGESTION PROCESS
# ==================================================

def main():

    print("\n====================================")
    print("       VIVPAY DOCUMENT INGESTION")
    print("====================================")

    print(f"Collection date: {COLLECTION_DATE}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    summary = {}

    for role, folder in ROLE_FOLDERS.items():

        print(f"\n\nPROCESSING ROLE: {role.upper()}")

        print("-" * 50)

        documents, before_chars, after_chars = load_documents(
            role,
            folder
        )

        chunks = split_documents(documents)

        if chunks:
            save_vectorstore(chunks, role)
            display_sample_chunk(chunks, role)

        reduction = before_chars - after_chars

        reduction_percentage = (
            (reduction / before_chars) * 100
            if before_chars > 0 else 0
        )

        summary[role] = {
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "characters_before_cleaning": before_chars,
            "characters_after_cleaning": after_chars,
            "characters_removed": reduction,
            "reduction_percentage": round(
                reduction_percentage,
                2
            )
        }

    print("\n====================================")
    print("          INGESTION SUMMARY")
    print("====================================")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    report_path = BASE_DIR / "ingestion_report.json"

    report_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    print(f"\nReport saved: {report_path}")

    print("\nINGESTION COMPLETED.")


if __name__ == "__main__":
    main()
