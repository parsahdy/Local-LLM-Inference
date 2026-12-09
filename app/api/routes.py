from fastapi import APIRouter, HTTPException

from app.schemas.request import ChatCompletionRequest
from app.services.inference import generate_completion


router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "llama-cpp-api"
    }


@router.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    try:
        result = await generate_completion(request)
        return result

    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc

    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc