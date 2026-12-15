# VivPay – Role-Based Retrieval-Augmented Generation (RAG)

## 1. Project Overview

VivPay is an AI-powered Financial Operations and Customer Service Platform. This project implements a Role-Based Retrieval-Augmented Generation (RAG) system that retrieves relevant information from project knowledge documents and generates context-aware responses using a Large Language Model.

The system separates Admin and Customer knowledge sources to ensure that questions are answered using the appropriate role-specific documents.

### Main Objectives

- Organize financial knowledge documents into role-specific collections.
- Clean and prepare documents for RAG ingestion.
- Split documents into smaller chunks while preserving metadata.
- Generate vector embeddings using FastEmbed.
- Store and retrieve document chunks using FAISS.
- Generate responses using the Groq LLM.
- Evaluate retrieval quality using expected and actual source documents.

## 2. Document Inventory

The initial RAG knowledge dataset contains four text documents organized into two categories.

| No. | Document Name | Role | Category | Format |
|---|---|---|---|---|
| 1 | fraud_policy.txt | Admin | Fraud Policy | TXT |
| 2 | sla_guidelines.txt | Admin | SLA Guidelines | TXT |
| 3 | customer_faq.txt | Customer | Customer FAQ | TXT |
| 4 | payment_guide.txt | Customer | Payment Guide | TXT |

**Total documents: 4**

### Document Sources

The documents are maintained in the project's local data directory.

- Admin documents: `data/admin/`
- Customer documents: `data/customer/`

Document origin and authorship should be recorded for each file. Where a document was created specifically for this project, identify it as project-created content. Where it came from an external source, record the original publisher and URL.

### Dataset Organization

```text
data/
├── admin/
│   ├── fraud_policy.txt
│   └── sla_guidelines.txt
│
└── customer/
    ├── customer_faq.txt
    └── payment_guide.txt
```

## 3. Data Cleaning and Preprocessing

The document preparation workflow is designed to prepare consistent text before embedding generation.

The following cleaning operations should be applied and verified in the ingestion pipeline:

1. Whitespace normalization: remove unnecessary leading and trailing whitespace.
2. Repeated whitespace cleanup: normalize unnecessary spaces and tabs.
3. Line-break normalization: reduce excessive consecutive line breaks while preserving meaningful paragraph boundaries.
4. Empty-content validation: skip documents that contain no usable text.
5. Duplicate checking: identify duplicate document content before ingestion.
6. Text validation: inspect extracted content to ensure important headings and financial terminology remain intact.
7. Metadata assignment: attach document identification and classification fields before chunking.

Cleaning is performed before text splitting so that unnecessary formatting does not create poor-quality chunks.

## 4. Document Metadata Structure

Metadata is important for identifying the original source and classification of every retrieved chunk.

Each document chunk should contain the following metadata fields:

| Field | Description | Example |
|---|---|---|
| source | Original document filename | fraud_policy.txt |
| date | Actual document or collection date | YYYY-MM-DD |
| category | Document classification | fraud_policy |
| role | Access category | admin |

### Sample Chunk Metadata

```python
{
    "source": "fraud_policy.txt",
    "date": "YYYY-MM-DD",
    "category": "fraud_policy",
    "role": "admin"
}
```

The date must be populated using the actual document date or a consistently defined collection date.

### Metadata Preservation

Metadata should be assigned to each document before text splitting.

The text splitter should preserve the metadata when generating individual chunks.

This allows the retrieval system to identify:

- Which document a chunk originated from.
- When the document was published or collected.
- Which knowledge category it belongs to.
- Whether it belongs to the Admin or Customer collection.

**Implementation verification:** Confirm that all four fields are present in the metadata of every chunk in both FAISS indexes before claiming this requirement is complete.

## 5. Project Folder Structure

```text
vivpay-role-based-rag/
│
├── data/
│   ├── admin/
│   │   ├── fraud_policy.txt
│   │   └── sla_guidelines.txt
│   │
│   └── customer/
│       ├── customer_faq.txt
│       └── payment_guide.txt
│
├── vectorstore/
│   ├── admin/
│   │   ├── index.faiss
│   │   └── index.pkl
│   │
│   └── customer/
│       ├── index.faiss
│       └── index.pkl
│
├── ingestion.py
├── retrieval_test.py
├── rag_pipeline.py
├── statement_processor.py
├── statement_rag.py
├── app.py
├── streamlit_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. RAG Architecture

The VivPay RAG pipeline follows these stages:

1. Document Collection – Admin and Customer documents are organized separately.
2. Document Loading – The ingestion pipeline loads the knowledge documents.
3. Text Preprocessing – Document text is cleaned and validated.
4. Text Chunking – Documents are divided into smaller overlapping chunks.
5. Metadata Assignment – Source, date, category, and role information are associated with chunks.
6. Embedding Generation – FastEmbed converts text chunks into vector representations.
7. Vector Storage – FAISS stores the embeddings for similarity-based retrieval.
8. Query Processing – The system receives a user question and selects the appropriate role-specific vectorstore.
9. Context Retrieval – FAISS retrieves the most relevant document chunks.
10. Answer Generation – Groq generates an answer using the retrieved context.

### Architecture Diagram

```text
       Admin Documents       Customer Documents
              |                     |
              v                     v
        Document Loading       Document Loading
              |                     |
              v                     v
        Text Cleaning           Text Cleaning
              |                     |
              v                     v
        Text Chunking           Text Chunking
              |                     |
              v                     v
        Metadata Assignment    Metadata Assignment
              |                     |
              v                     v
        FastEmbed Embeddings   FastEmbed Embeddings
              |                     |
              v                     v
        Admin FAISS            Customer FAISS
              |                     |
              +----------+----------+
                         |
                    User Question
                         |
                    Role Selection
                         |
                  Similarity Search
                         |
                  Retrieved Context
                         |
                     Groq LLM
                         |
                    Final Answer
```

## 7. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| LangChain | Document processing and RAG integration |
| FastEmbed | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector database |
| Groq | LLM inference |
| FastAPI | Backend API |
| Streamlit | User interface |
| Supabase | Conversation and chat history storage |

## 8. Chunk Configuration

The configured document chunking settings are:

| Parameter | Value |
|---|---:|
| Chunk Size | 800 |
| Chunk Overlap | 120 |
| Retrieval Top-K | 2 |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |

### Chunking Explanation

A chunk size of 800 helps divide large documents into smaller searchable sections.

An overlap of 120 retains some contextual information between consecutive chunks.

The retrieval system uses similarity search to select the top two matching chunks for a query.

## 9. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/vinay566/vivpay-role-based-rag.git
```

### Step 2: Navigate to the project

```bash
cd vivpay-role-based-rag
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure environment variables

Create a local `.env` file containing the required API keys.

Never commit `.env` or expose API keys in GitHub.

## 10. Running the Project

### Document Ingestion

```bash
python ingestion.py
```

This loads the role-specific documents, processes their content, generates embeddings, and creates the FAISS indexes.

### Retrieval Evaluation

```bash
python retrieval_test.py
```

This executes the retrieval evaluation questions and compares the retrieved document sources against the expected sources.

### FastAPI Backend

```bash
uvicorn app:app --reload
```

### Streamlit Application

```bash
streamlit run streamlit_app.py
```

## 11. Retrieval Evaluation

Retrieval quality was initially evaluated using 10 test questions across Admin and Customer roles.

The evaluation uses FAISS similarity search with top-k set to 2.

### Initial Evaluation Results

| No. | Test Question | Expected Source | Actual Top-2 Sources | Result |
|---:|---|---|---|---|
| 1 | What is the fraud investigation policy? | fraud_policy.txt | fraud_policy.txt, sla_guidelines.txt | Correct |
| 2 | How are high-risk transactions handled? | fraud_policy.txt | fraud_policy.txt, sla_guidelines.txt | Correct |
| 3 | What is the SLA for resolving cases? | sla_guidelines.txt | sla_guidelines.txt, fraud_policy.txt | Correct |
| 4 | What happens when an SLA is breached? | sla_guidelines.txt | sla_guidelines.txt, fraud_policy.txt | Correct |
| 5 | How do I check a pending payment? | customer_faq.txt | customer_faq.txt, payment_guide.txt | Correct |
| 6 | Why did my payment fail? | customer_faq.txt | customer_faq.txt, payment_guide.txt | Correct |
| 7 | How do I make a UPI payment? | payment_guide.txt | customer_faq.txt, payment_guide.txt | Correct |
| 8 | How can I verify a payment? | payment_guide.txt | customer_faq.txt, payment_guide.txt | Correct |
| 9 | What should I do about a delayed payment? | customer_faq.txt | customer_faq.txt, payment_guide.txt | Correct |
| 10 | What payment methods are supported? | payment_guide.txt | customer_faq.txt, payment_guide.txt | Correct |

**Note:** Verify these full source names against the complete terminal output. The earlier terminal screenshot truncated the displayed source names.

### Initial Evaluation Summary

| Metric | Result |
|---|---:|
| Total Test Questions | 10 |
| Correct Retrievals | 10 |
| Incorrect Retrievals | 0 |
| Retrieval Hit Rate | 100% |

### Hit Rate Calculation

```text
Hit Rate = (Correct Retrievals / Total Questions) * 100

Hit Rate = (10 / 10) * 100

Hit Rate = 100%
```

A retrieval is counted as correct when the expected source document appears within the top two retrieved results.

### Additional Challenging Evaluation

The following questions are proposed for further testing:

1. If a payment is pending and the customer raises a complaint, which document should be consulted?
2. Which Admin document should be used when investigating a suspicious transaction?
3. What guidance is available when money is deducted but the payment fails?
4. Which document provides information about payment verification and transaction delays?
5. Which questions require Admin knowledge rather than Customer knowledge?

These additional questions must be executed against the actual vectorstores. Their results should be reported separately from the initial 10-question evaluation.

## 12. Personal Contribution and Work Completed

My contribution to the VivPay Phase II project includes:

- Organized Admin and Customer knowledge documents into separate directories.
- Worked on the document ingestion pipeline for loading and preparing knowledge documents.
- Configured document chunking with a chunk size of 800 and overlap of 120.
- Integrated FastEmbed for embedding generation.
- Used FAISS for role-specific vector storage and similarity search.
- Worked on the retrieval pipeline to retrieve relevant document context.
- Integrated the Groq language model for context-based answer generation.
- Created a retrieval evaluation script with 10 test questions.
- Compared expected source documents with retrieved source documents.
- Achieved an initial top-2 retrieval hit rate of 100% on the 10-question test set.
- Worked on integrating the RAG application with FastAPI and Streamlit.
- Worked on Supabase integration for conversation storage and chat history.

## 13. Challenges and Learnings

During implementation, I worked through challenges involving:

- Separating Admin and Customer knowledge sources.
- Configuring compatible embedding models and FAISS vectorstores.
- Preparing documents for reliable retrieval.
- Maintaining conversation context for follow-up questions.
- Testing expected versus retrieved document sources.
- Integrating the backend, frontend, and Supabase.

This work improved my understanding of document ingestion, chunking, embeddings, metadata, vector databases, retrieval evaluation, and role-based RAG architecture.

## 14. Project Links and Evidence

### GitHub Repository

https://github.com/vinay566/vivpay-role-based-rag

### Demo Application

Add the deployed Streamlit application URL here.

### Additional Evidence

Add links to:

- Retrieval evaluation terminal output.
- Document inventory screenshots.
- Metadata verification output.
- Working Admin and Customer RAG demonstrations.
- Demonstration video.

## 15. Future Improvements

- Expand the knowledge base with additional verified documents.
- Improve metadata validation and document source tracking.
- Evaluate retrieval using more difficult and ambiguous questions.
- Improve retrieval ranking and relevance.
- Add more comprehensive evaluation metrics.
- Improve conversation history persistence and retrieval.
- Strengthen role-based access control and customer data isolation.

---

**Project:** VivPay – AI Financial Operations & Customer Service Platform

**Module:** Phase II – Role-Based Retrieval-Augmented Generation

**Focus:** Document Preparation, Metadata, Embeddings, Vector Storage, and Retrieval Evaluation
