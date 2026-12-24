import difflib
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from tomato_shared.database import get_db_session
from tomato_shared.models import Prompt, PromptVersion
from tomato_shared.prompts import (
    ResolvedPrompt,
    cache_live_prompt,
    extract_template_variables,
    invalidate_live_prompt_cache,
    render_prompt_template,
    resolve_prompt,
)
from tomato_shared.redis_client import get_redis

router = APIRouter(prefix="/api/prompts", tags=["prompt-registry"])


class PromptCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    template: str = Field(min_length=1)
    recommended_model: str | None = None
    changelog: str = "Initial version"
    auto_promote: bool = True


class PromptVersionCreateRequest(BaseModel):
    template: str = Field(min_length=1)
    recommended_model: str | None = None
    changelog: str = ""
    promote: bool = False


class PromptPromoteRequest(BaseModel):
    version: int = Field(ge=1)


class PromptRenderRequest(BaseModel):
    variables: dict[str, Any] = Field(default_factory=dict)
    version: int | None = None
    strict: bool = False


def _version_dict(pv: PromptVersion, live_version: int | None) -> dict[str, Any]:
    return {
        "id": pv.id,
        "version": pv.version,
        "template": pv.template,
        "variables": list(pv.variables or []),
        "recommended_model": pv.recommended_model,
        "changelog": pv.changelog,
        "is_live": pv.version == live_version,
        "created_at": pv.created_at.isoformat(),
    }


def _prompt_dict(prompt: Prompt) -> dict[str, Any]:
    versions = sorted(prompt.versions, key=lambda v: v.version)
    return {
        "id": prompt.id,
        "name": prompt.name,
        "description": prompt.description,
        "live_version": prompt.live_version,
        "latest_version": versions[-1].version if versions else None,
        "version_count": len(versions),
        "created_at": prompt.created_at.isoformat(),
        "updated_at": prompt.updated_at.isoformat(),
        "versions": [_version_dict(v, prompt.live_version) for v in versions],
    }


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_prompt(
    payload: PromptCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    existing = (
        await session.execute(select(Prompt).where(Prompt.name == payload.name))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Prompt '{payload.name}' already exists.")

    variables = extract_template_variables(payload.template)
    prompt = Prompt(
        name=payload.name,
        description=payload.description,
        live_version=1 if payload.auto_promote else None,
    )
    session.add(prompt)
    await session.flush()

    pv = PromptVersion(
        prompt_id=prompt.id,
        version=1,
        template=payload.template,
        variables=variables,
        recommended_model=payload.recommended_model,
        changelog=payload.changelog,
    )
    session.add(pv)
    await session.commit()

    if payload.auto_promote:
        await cache_live_prompt(
            get_redis(),
            ResolvedPrompt(
                prompt_id=prompt.id,
                name=prompt.name,
                version=1,
                template=pv.template,
                variables=variables,
                recommended_model=pv.recommended_model,
                is_live=True,
            ),
        )

    loaded = (
        await session.execute(
            select(Prompt).options(selectinload(Prompt.versions)).where(Prompt.id == prompt.id)
        )
    ).scalar_one()
    return _prompt_dict(loaded)


@router.get("")
async def list_prompts(session: AsyncSession = Depends(get_db_session)):
    prompts = (
        await session.execute(
            select(Prompt).options(selectinload(Prompt.versions)).order_by(Prompt.created_at.desc())
        )
    ).scalars().all()
    return [_prompt_dict(p) for p in prompts]


@router.get("/{name}")
async def get_prompt(name: str, session: AsyncSession = Depends(get_db_session)):
    prompt = (
        await session.execute(
            select(Prompt).options(selectinload(Prompt.versions)).where(Prompt.name == name)
        )
    ).scalar_one_or_none()
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found.")
    return _prompt_dict(prompt)


@router.post("/{name}/versions", status_code=status.HTTP_201_CREATED)
async def create_prompt_version(
    name: str,
    payload: PromptVersionCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    prompt = (
        await session.execute(select(Prompt).where(Prompt.name == name))
    ).scalar_one_or_none()
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found.")

    max_ver = (
        await session.execute(
            select(func.coalesce(func.max(PromptVersion.version), 0)).where(
                PromptVersion.prompt_id == prompt.id
            )
        )
    ).scalar_one()
    next_version = int(max_ver) + 1
    variables = extract_template_variables(payload.template)

    pv = PromptVersion(
        prompt_id=prompt.id,
        version=next_version,
        template=payload.template,
        variables=variables,
        recommended_model=payload.recommended_model,
        changelog=payload.changelog,
    )
    session.add(pv)
    if payload.promote:
        prompt.live_version = next_version
    await session.commit()
    await session.refresh(pv)

    if payload.promote:
        await cache_live_prompt(
            get_redis(),
            ResolvedPrompt(
                prompt_id=prompt.id,
                name=prompt.name,
                version=next_version,
                template=pv.template,
                variables=variables,
                recommended_model=pv.recommended_model,
                is_live=True,
            ),
        )

    return _version_dict(pv, prompt.live_version)


@router.post("/{name}/promote")
async def promote_prompt_version(
    name: str,
    payload: PromptPromoteRequest,
    session: AsyncSession = Depends(get_db_session),
):
    """Zero-deploy promotion: atomically flips live_version in Postgres and Redis hot cache."""
    prompt = (
        await session.execute(select(Prompt).where(Prompt.name == name))
    ).scalar_one_or_none()
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found.")

    pv = (
        await session.execute(
            select(PromptVersion).where(
                PromptVersion.prompt_id == prompt.id,
                PromptVersion.version == payload.version,
            )
        )
    ).scalar_one_or_none()
    if pv is None:
        raise HTTPException(
            status_code=404,
            detail=f"Version {payload.version} not found for prompt '{name}'.",
        )

    previous_version = prompt.live_version
    prompt.live_version = pv.version
    await session.commit()

    resolved = ResolvedPrompt(
        prompt_id=prompt.id,
        name=prompt.name,
        version=pv.version,
        template=pv.template,
        variables=list(pv.variables or []),
        recommended_model=pv.recommended_model,
        is_live=True,
    )
    await cache_live_prompt(get_redis(), resolved)

    return {
        "name": prompt.name,
        "previous_live_version": previous_version,
        "live_version": prompt.live_version,
        "variables": resolved.variables,
    }


@router.get("/{name}/live")
async def get_live_prompt(name: str, session: AsyncSession = Depends(get_db_session)):
    resolved = await resolve_prompt(name, get_redis(), session, version=None)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"No live version found for prompt '{name}'.")
    return resolved.model_dump()


@router.post("/{name}/render")
async def render_prompt(
    name: str,
    payload: PromptRenderRequest,
    session: AsyncSession = Depends(get_db_session),
):
    resolved = await resolve_prompt(name, get_redis(), session, version=payload.version)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' version not found.")
    try:
        rendered = render_prompt_template(
            resolved.template,
            variables=payload.variables,
            strict=payload.strict,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "name": resolved.name,
        "version": resolved.version,
        "is_live": resolved.is_live,
        "rendered": rendered,
        "variables": resolved.variables,
    }


@router.get("/{name}/diff")
async def diff_prompt_versions(
    name: str,
    from_version: int = Query(..., ge=1),
    to_version: int = Query(..., ge=1),
    session: AsyncSession = Depends(get_db_session),
):
    prompt = (
        await session.execute(select(Prompt).where(Prompt.name == name))
    ).scalar_one_or_none()
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found.")

    v_from = (
        await session.execute(
            select(PromptVersion).where(
                PromptVersion.prompt_id == prompt.id,
                PromptVersion.version == from_version,
            )
        )
    ).scalar_one_or_none()
    v_to = (
        await session.execute(
            select(PromptVersion).where(
                PromptVersion.prompt_id == prompt.id,
                PromptVersion.version == to_version,
            )
        )
    ).scalar_one_or_none()
    if v_from is None or v_to is None:
        raise HTTPException(status_code=404, detail="One or both prompt versions not found.")

    diff_lines = list(
        difflib.unified_diff(
            v_from.template.splitlines(),
            v_to.template.splitlines(),
            fromfile=f"{name}@v{from_version}",
            tofile=f"{name}@v{to_version}",
            lineterm="",
        )
    )
    return {
        "name": name,
        "from_version": from_version,
        "to_version": to_version,
        "diff": "\n".join(diff_lines),
    }


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_prompt(name: str, session: AsyncSession = Depends(get_db_session)):
    prompt = (
        await session.execute(select(Prompt).where(Prompt.name == name))
    ).scalar_one_or_none()
    if prompt is None:
        raise HTTPException(status_code=404, detail=f"Prompt '{name}' not found.")
    await session.delete(prompt)
    await session.commit()
    await invalidate_live_prompt_cache(get_redis(), name)
