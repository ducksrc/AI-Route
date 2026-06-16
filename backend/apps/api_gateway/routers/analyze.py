from fastapi import APIRouter, Depends, HTTPException
from shared.models import AnalyzeRequest, AnalyzeResponse
from services.prompt_analyzer.application.use_cases import AnalyzePromptUseCase
from apps.api_gateway.dependencies import get_analyze_use_case

router = APIRouter(prefix="/api/v1", tags=["Analysis"])


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Analyze a prompt",
    response_description=(
        "task_type, complexity (1-10), risk (1-10), estimated_tokens — "
        "all scores determined by Claude."
    ),
)
async def analyze_prompt(
    request: AnalyzeRequest,
    use_case: AnalyzePromptUseCase = Depends(get_analyze_use_case),
) -> AnalyzeResponse:
    """
    **Prompt Analyzer**

    Sends the prompt to Claude with a detailed scoring rubric.
    Claude returns `task_type`, `complexity`, and `risk`.
    `estimated_tokens` is computed locally with tiktoken (exact, not estimated).

    | Field | Source | Range |
    |---|---|---|
    | task_type | Claude LLM | 10 fixed labels |
    | complexity | Claude LLM | 1.0 – 10.0 |
    | risk | Claude LLM | 1.0 – 10.0 |
    | estimated_tokens | tiktoken cl100k_base | 1+ |
    """
    try:
        result = await use_case.execute(request.prompt)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return AnalyzeResponse(
        task_type=result.task_type,
        complexity=result.complexity,
        risk=result.risk,
        estimated_tokens=result.estimated_tokens,
    )
