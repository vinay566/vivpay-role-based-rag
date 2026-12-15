# VivPay - Role-Based RAG

## 1. Project Overview

## 2. Document Inventory
- Document names
- Document count
- Sources
- File formats

## 3. Data Cleaning and Preprocessing

## 4. Metadata Structure
- source
- date
- category
- role

## 5. Project Folder Structure

## 6. RAG Architecture

## 7. Chunk Configuration
- Chunk size: 800
- Chunk overlap: 120
- Retrieval top-k: 2

## 8. Technologies Used
- Python
- LangChain
- Groq
- FastEmbed
- FAISS
- FastAPI
- Streamlit

## 9. Installation and Setup

## 10. How to Run the Project

## 11. Retrieval Evaluation
- Test questions
- Expected sources
- Actual retrieved sources
- Correct/Incorrect
- Hit rate

## 12. Results and Learnings






## Retrieval Evaluation Results

The VivPay Role-Based RAG system was evaluated
using 10 test questions across Admin and Customer roles.

### Evaluation Configuration

- Embedding Model: sentence-transformers/all-MiniLM-L6-v2
- Vector Database: FAISS
- Retrieval Method: Similarity Search
- Top-K: 2
- Total Test Questions: 10

### Results

| Metric | Result |
|---|---:|
| Total Questions | 10 |
| Correct Retrievals | 10 |
| Incorrect Retrievals | 0 |
| Retrieval Hit Rate | 100% |

### Evaluation Summary

All 10 test questions retrieved their expected
source document within the top 2 results.

Admin retrieval was tested using fraud policy
and SLA guideline questions.

Customer retrieval was tested using FAQ and
payment guide questions.

Hit Rate = (Correct Retrievals / Total Questions) * 100

Hit Rate = (10 / 10) * 100 = 100%
