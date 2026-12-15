
import os
import secrets
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from pydantic import BaseModel, Field

from rag_pipeline import get_answer


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

ADMIN_API_TOKEN = os.getenv("ADMIN_API_TOKEN")
CUSTOMER_API_TOKEN = os.getenv("CUSTOMER_API_TOKEN")


# ==================================================
# 2. FASTAPI INITIALIZATION
# ==================================================

app = FastAPI(
    title="VivPay Role-Based RAG API",
    description=(
        "Role-based AI assistant for VivPay "
        "Admin and Customer documentation."
    ),
    version="1.0.0"
)

security = HTTPBearer(auto_error=False)


# ==================================================
# 3. REQUEST MODELS
# ==================================================

class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=5000
    )


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    chat_history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20
    )


# ==================================================
# 4. ROLE-BASED AUTHENTICATION
# ==================================================

def verify_role(role):

    if role == "admin":
        expected_token = ADMIN_API_TOKEN

    elif role == "customer":
        expected_token = CUSTOMER_API_TOKEN

    else:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid user role."
        )

    # Do not allow access if the token is not configured.
    if not expected_token:

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{role.upper()} API token is not configured."
        )

    def authentication_dependency(
        credentials: HTTPAuthorizationCredentials = Depends(security)
    ):

        if credentials is None:

            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication token is required.",
                headers={"WWW-Authenticate": "Bearer"}
            )

        supplied_token = credentials.credentials

        if not secrets.compare_digest(
            supplied_token,
            expected_token
        ):

            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication token.",
                headers={"WWW-Authenticate": "Bearer"}
            )

        return role

    return authentication_dependency


# ==================================================
# 5. HEALTH CHECK
# ==================================================

@app.get("/")
def root():

    return {
        "project": "VivPay",
        "message": "VivPay Role-Based RAG API is running.",
        "status": "healthy",
        "version": "1.0.0"
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "VivPay RAG API"
    }


# ==================================================
# 6. COMMON CHAT PROCESSING
# ==================================================

def process_question(role, request):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty."
        )

    # Convert Pydantic message objects into dictionaries.
    chat_history = [
        message.model_dump()
        for message in request.chat_history
    ]

    try:

        result = get_answer(
            role=role,
            question=question,
            chat_history=chat_history
        )

        if not isinstance(result, dict):

            raise RuntimeError(
                "Unexpected response from the RAG pipeline."
            )

        if result.get("error"):

            raise RuntimeError(
                result["error"]
            )

        return {
            "role": role,
            "question": question,
            "answer": result.get(
                "answer",
                "No answer was generated."
            ),
            "sources": result.get(
                "sources",
                []
            )
        }

    except Exception as error:

        print(
            f"[API ERROR] {role.upper()}: "
            f"{type(error).__name__}: {error}"
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="VivPay could not process the question."
        )


# ==================================================
# 7. ADMIN CHAT ENDPOINT
# ==================================================

@app.post("/admin/chat")
def admin_chat(
    request: ChatRequest,
    authenticated_role: str = Depends(
        verify_role("admin")
    )
):

    return process_question(
        role=authenticated_role,
        request=request
    )


# ==================================================
# 8. CUSTOMER CHAT ENDPOINT
# ==================================================

@app.post("/customer/chat")
def customer_chat(
    request: ChatRequest,
    authenticated_role: str = Depends(
        verify_role("customer")
    )
):

    return process_question(
        role=authenticated_role,
        request=request
    )


# ==================================================
# 9. RUN DIRECTLY
# ==================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
