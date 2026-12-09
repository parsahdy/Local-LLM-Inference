import httpx

from app.core.config import settings
from app.schemas.request import ChatCompletionRequest


async def generate_completion(request: ChatCompletionRequest) -> dict:

    url = (
        f"{settings.LLAMA_SERVER_BASE_URL.rstrip('/')}"
        "/chat/completions"
    )

    if request.stream:
        raise NotImplementedError(
            "Streaming is not implemented yet."
        )

    payload = request.model_dump()

    try:
        async with httpx.AsyncClient(timeout=settings.LLAMA_SERVER_TIMEOUT) as client:
            response = await client.post(url, json=payload)

            response.raise_for_status()

            return response.json()
        
    except httpx.TimeoutException as exc:
        raise RuntimeError(
            "The inference server request timed out."
        ) from exc

    except httpx.ConnectError as exc:
        raise RuntimeError(
            "Could not connect to the llama.cpp server."
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"Inference server returned HTTP "
            f"{exc.response.status_code}: "
            f"{exc.response.text}"
        ) from exc