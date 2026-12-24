import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from redis.exceptions import RedisError
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from tomato_shared.database import get_db_session
from tomato_shared.models import EvalDataset, EvalResult, EvalRun, Prompt, PromptVersion
from tomato_shared.redis_client import STREAM_EVALS, get_redis
from tomato_shared.schemas import EvalJobEvent

router = APIRouter(prefix="/api/evals", tags=["evals"])
logger = logging.getLogger("tomato.control_plane.evals")


class EvalDatasetItem(BaseModel):
    input_variables: dict[str, Any] = Field(default_factory=dict)
    user_message: str | None = None
    expected_output: str = ""
    match_mode: Literal["contains", "exact", "json_fields", "semantic"] = "contains"
    expected_keywords: list[str] = Field(default_factory=list)
    expected_json_fields: dict[str, Any] | None = None


class EvalDatasetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    items: list[EvalDatasetItem] = Field(min_length=1)


class EvalModelSpec(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class EvalRunCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    dataset_id: str
    prompt_name: str
    versions: list[int] = Field(min_length=1)
    models: list[EvalModelSpec] = Field(min_length=1)
    team_id: str | None = None


def _dataset_dict(ds: EvalDataset) -> dict[str, Any]:
    return {
        "id": ds.id,
        "name": ds.name,
        "description": ds.description,
        "item_count": len(ds.items or []),
        "items": list(ds.items or []),
        "created_at": ds.created_at.isoformat(),
    }


def _run_dict(run: EvalRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "name": run.name,
        "dataset_id": run.dataset_id,
        "prompt_name": run.prompt_name,
        "versions": list(run.versions or []),
        "models": list(run.models or []),
        "team_id": run.team_id,
        "status": run.status,
        "summary": run.summary,
        "error": run.error,
        "created_at": run.created_at.isoformat(),
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
    }


@router.post("/datasets", status_code=status.HTTP_201_CREATED)
async def create_eval_dataset(
    payload: EvalDatasetCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    existing = (
        await session.execute(select(EvalDataset).where(EvalDataset.name == payload.name))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Eval dataset '{payload.name}' already exists.")

    ds = EvalDataset(
        name=payload.name,
        description=payload.description,
        items=[item.model_dump() for item in payload.items],
    )
    session.add(ds)
    await session.commit()
    await session.refresh(ds)
    return _dataset_dict(ds)


@router.get("/datasets")
async def list_eval_datasets(session: AsyncSession = Depends(get_db_session)):
    rows = (
        await session.execute(select(EvalDataset).order_by(desc(EvalDataset.created_at)))
    ).scalars().all()
    return [_dataset_dict(r) for r in rows]


@router.get("/datasets/{dataset_id}")
async def get_eval_dataset(dataset_id: str, session: AsyncSession = Depends(get_db_session)):
    ds = await session.get(EvalDataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Eval dataset not found.")
    return _dataset_dict(ds)


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_eval_dataset(dataset_id: str, session: AsyncSession = Depends(get_db_session)):
    ds = await session.get(EvalDataset, dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Eval dataset not found.")
    await session.delete(ds)
    await session.commit()


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
async def create_eval_run(
    payload: EvalRunCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    ds = await session.get(EvalDataset, payload.dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Eval dataset not found.")

    prompt = (
        await session.execute(select(Prompt).where(Prompt.name == payload.prompt_name))
    ).scalar_one_or_none()
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt '{payload.prompt_name}' not found.")

    existing_versions = set(
        (
            await session.execute(
                select(PromptVersion.version).where(PromptVersion.prompt_id == prompt.id)
            )
        )
        .scalars()
        .all()
    )
    missing = [v for v in payload.versions if v not in existing_versions]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt '{payload.prompt_name}' is missing versions: {missing}",
        )

    run = EvalRun(
        name=payload.name,
        dataset_id=ds.id,
        prompt_name=payload.prompt_name,
        versions=list(payload.versions),
        models=[m.model_dump() for m in payload.models],
        team_id=payload.team_id,
        status="queued",
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    # Enqueue background job onto Redis Stream `tomato:evals`
    try:
        job = EvalJobEvent(run_id=run.id)
        await get_redis().xadd(STREAM_EVALS, {"payload": job.model_dump_json()})
    except RedisError as exc:
        logger.warning("Failed to enqueue eval run %s to Redis: %s", run.id, exc)

    return _run_dict(run)


@router.get("/runs")
async def list_eval_runs(session: AsyncSession = Depends(get_db_session)):
    runs = (
        await session.execute(select(EvalRun).order_by(desc(EvalRun.created_at)))
    ).scalars().all()
    return [_run_dict(r) for r in runs]


@router.get("/runs/{run_id}")
async def get_eval_run(run_id: str, session: AsyncSession = Depends(get_db_session)):
    run = await session.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Eval run not found.")

    results = (
        await session.execute(
            select(EvalResult)
            .where(EvalResult.run_id == run_id)
            .order_by(EvalResult.prompt_version, EvalResult.model, EvalResult.item_index)
        )
    ).scalars().all()

    data = _run_dict(run)
    data["results"] = [
        {
            "id": r.id,
            "item_index": r.item_index,
            "prompt_version": r.prompt_version,
            "provider": r.provider,
            "model": r.model,
            "rendered_prompt": r.rendered_prompt,
            "actual_output": r.actual_output,
            "expected_output": r.expected_output,
            "accuracy_score": round(float(r.accuracy_score), 4),
            "passed": r.passed,
            "latency_ms": round(float(r.latency_ms), 2),
            "cost_inr": round(float(r.cost_inr), 6),
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "error": r.error,
        }
        for r in results
    ]
    return data
