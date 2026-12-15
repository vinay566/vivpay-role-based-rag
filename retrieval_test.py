
import csv
import json
from pathlib import Path
from datetime import datetime

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
REPORT_DIR = BASE_DIR / "evaluation_reports"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 2

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 2. TEST QUESTIONS
# ==================================================

TEST_CASES = [

    {
        "id": 1,
        "role": "admin",
        "question": "What should analysts do when a critical risk fraud alert is generated?",
        "expected_source": "fraud_policy.txt"
    },
    {
        "id": 2,
        "role": "admin",
        "question": "Does a fraud alert automatically prove that a transaction is fraudulent?",
        "expected_source": "fraud_policy.txt"
    },
    {
        "id": 3,
        "role": "admin",
        "question": "What action is required for medium risk fraud alerts?",
        "expected_source": "fraud_policy.txt"
    },
    {
        "id": 4,
        "role": "admin",
        "question": "What does SLA mean in VivPay?",
        "expected_source": "sla_guidelines.txt"
    },
    {
        "id": 5,
        "role": "admin",
        "question": "When does a service case become an SLA breach?",
        "expected_source": "sla_guidelines.txt"
    },
    {
        "id": 6,
        "role": "customer",
        "question": "What should I do if my payment is pending?",
        "expected_source": "customer_faq.txt"
    },
    {
        "id": 7,
        "role": "customer",
        "question": "What should I do if my payment failed but the amount was debited?",
        "expected_source": "customer_faq.txt"
    },
    {
        "id": 8,
        "role": "customer",
        "question": "What is a transaction ID?",
        "expected_source": "customer_faq.txt"
    },
    {
        "id": 9,
        "role": "customer",
        "question": "Which details are available in a transaction record?",
        "expected_source": "payment_guide.txt"
    },
    {
        "id": 10,
        "role": "customer",
        "question": "Should I share my password, PIN, or OTP with anyone?",
        "expected_source": "payment_guide.txt"
    }

]


# ==================================================
# 3. INITIALIZE EMBEDDINGS
# ==================================================

print("\nInitializing FastEmbed...")

embeddings = FastEmbedEmbeddings(
    model_name=EMBEDDING_MODEL
)


# ==================================================
# 4. LOAD ROLE-BASED VECTORSTORES
# ==================================================

def load_vectorstore(role):

    index_path = VECTORSTORE_DIR / role

    if not index_path.exists():
        raise FileNotFoundError(
            f"Vectorstore folder not found: {index_path}\n"
            "Run ingestion.py first."
        )

    faiss_file = index_path / "index.faiss"
    pickle_file = index_path / "index.pkl"

    if not faiss_file.exists() or not pickle_file.exists():
        raise FileNotFoundError(
            f"FAISS index files are missing in: {index_path}\n"
            "Run ingestion.py first."
        )

    vectorstore = FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore


print("Loading Admin and Customer indexes...")

vectorstores = {
    "admin": load_vectorstore("admin"),
    "customer": load_vectorstore("customer")
}

print("Both vectorstores loaded successfully.")


# ==================================================
# 5. RUN RETRIEVAL TESTS
# ==================================================

def run_tests():

    results = []

    print("\n==========================================")
    print("       VIVPAY RETRIEVAL EVALUATION")
    print("==========================================")

    for test in TEST_CASES:

        role = test["role"]
        question = test["question"]
        expected_source = test["expected_source"]

        vectorstore = vectorstores[role]

        retrieved = vectorstore.similarity_search_with_score(
            question,
            k=TOP_K
        )

        retrieved_sources = []
        retrieved_details = []

        for rank, (document, distance) in enumerate(
            retrieved,
            start=1
        ):

            metadata = document.metadata

            source = metadata.get(
                "source",
                "Unknown"
            )

            retrieved_sources.append(source)

            retrieved_details.append({
                "rank": rank,
                "source": source,
                "date": metadata.get("date"),
                "category": metadata.get("category"),
                "role": metadata.get("role"),
                "page": metadata.get("page"),
                "distance_score": float(distance),
                "content_preview": document.page_content[:250]
            })

        passed = expected_source in retrieved_sources

        result = {
            "test_id": test["id"],
            "role": role,
            "question": question,
            "expected_source": expected_source,
            "actual_top_2_sources": retrieved_sources,
            "retrieved_details": retrieved_details,
            "status": "PASS" if passed else "FAIL"
        }

        results.append(result)

        print("\n------------------------------------------")
        print(f"Test ID: {test['id']}")
        print(f"Role: {role.upper()}")
        print(f"Question: {question}")
        print(f"Expected source: {expected_source}")

        print("\nActual retrieved sources:")

        if not retrieved_details:
            print("No documents retrieved.")

        for item in retrieved_details:

            print(
                f"  Rank {item['rank']}: {item['source']}"
            )

            print(
                f"    Category: {item['category']}"
            )

            print(
                f"    Date: {item['date']}"
            )

            print(
                f"    Distance score: "
                f"{item['distance_score']:.4f}"
            )

        print(
            f"\nRESULT: {result['status']}"
        )

    return results


# ==================================================
# 6. DISPLAY SUMMARY
# ==================================================

def display_summary(results):

    total = len(results)

    passed = sum(
        1 for result in results
        if result["status"] == "PASS"
    )

    failed = total - passed

    accuracy = (
        (passed / total) * 100
        if total else 0
    )

    print("\n==========================================")
    print("             TEST SUMMARY")
    print("==========================================")

    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print(f"Accuracy    : {accuracy:.2f}%")

    print("\nTest results:")

    for result in results:

        print(
            f"{result['test_id']:02d}. "
            f"{result['status']} | "
            f"{result['role']} | "
            f"{result['expected_source']}"
        )

    return {
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "accuracy_percentage": round(accuracy, 2)
    }


# ==================================================
# 7. SAVE JSON REPORT
# ==================================================

def save_json_report(results, summary):

    report = {
        "project": "VivPay",
        "evaluation_type": "Role-Based Document Retrieval",
        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "top_k": TOP_K,
        "summary": summary,
        "results": results
    }

    output_file = REPORT_DIR / "retrieval_results.json"

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nJSON report saved: {output_file}")


# ==================================================
# 8. SAVE CSV REPORT
# ==================================================

def save_csv_report(results):

    output_file = REPORT_DIR / "retrieval_results.csv"

    fieldnames = [
        "test_id",
        "role",
        "question",
        "expected_source",
        "actual_top_2_sources",
        "status"
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            writer.writerow({
                "test_id": result["test_id"],
                "role": result["role"],
                "question": result["question"],
                "expected_source": result["expected_source"],
                "actual_top_2_sources": " | ".join(
                    result["actual_top_2_sources"]
                ),
                "status": result["status"]
            })

    print(f"CSV report saved: {output_file}")


# ==================================================
# 9. SAVE MARKDOWN REPORT
# ==================================================

def save_markdown_report(results, summary):

    output_file = REPORT_DIR / "retrieval_results.md"

    lines = [
        "# VivPay Retrieval Evaluation",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"- Total tests: {summary['total_tests']}",
        f"- Passed: {summary['passed']}",
        f"- Failed: {summary['failed']}",
        f"- Accuracy: {summary['accuracy_percentage']}%",
        "",
        "## Detailed Results",
        "",
        "| ID | Role | Question | Expected Source | Actual Top-2 Sources | Status |",
        "|---:|---|---|---|---|---|"
    ]

    for result in results:

        question = result["question"].replace("|", "/")

        sources = ", ".join(
            result["actual_top_2_sources"]
        ).replace("|", "/")

        lines.append(
            f"| {result['test_id']} "
            f"| {result['role']} "
            f"| {question} "
            f"| {result['expected_source']} "
            f"| {sources} "
            f"| {result['status']} |"
        )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(lines))

    print(f"Markdown report saved: {output_file}")


# ==================================================
# 10. MAIN
# ==================================================

if __name__ == "__main__":

    results = run_tests()

    summary = display_summary(results)

    save_json_report(
        results,
        summary
    )

    save_csv_report(results)

    save_markdown_report(
        results,
        summary
    )

    print("\n==========================================")
    print("       EVALUATION COMPLETED")
    print("==========================================")
