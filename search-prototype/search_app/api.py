"""FastAPI transport for SearchService. Run: uvicorn search_app.api:create_app --factory"""

from __future__ import annotations

import hmac
from typing import Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .encoder import Encoder, build_encoder
from .errors import ConfigError, ForbiddenError, InvalidInputError, SearchError
from .service import SearchService, validate_client_id


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8_000)
    top_k: int = Field(default=5, ge=1, le=50)


class UpsertRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(min_length=1, max_length=10_000)
    allowed_clients: list[str] | None = Field(default=None, max_length=100)
    state: Literal["active", "archived"] = "active"


def require_client_id(
    client_id: str | None = Query(default=None, description="Client scope; alternative to X-Client-ID."),
    x_client_id: str | None = Header(default=None, alias="X-Client-ID"),
) -> str:
    if client_id is not None and x_client_id is not None and client_id != x_client_id:
        raise InvalidInputError("Conflicting client identity in X-Client-ID and client_id query parameter")
    chosen = x_client_id if x_client_id is not None else client_id
    if chosen is None:
        raise InvalidInputError("Missing client identity: supply X-Client-ID header or client_id query parameter")
    return validate_client_id(chosen)


def get_service(request: Request) -> SearchService:
    return request.app.state.service


def create_app(
    service: SearchService | None = None, *, encoder: Encoder | None = None, settings: Settings | None = None,
) -> FastAPI:
    """App factory: inject an encoder+Settings or a prebuilt SearchService (useful in tests)."""
    settings = settings or Settings()
    if service is not None and encoder is not None:
        raise ConfigError("Pass either service or encoder to create_app, not both")
    admin_token = settings.admin_token
    if service is None:
        service = SearchService(
            settings.data_dir, encoder or build_encoder(settings), index_version=settings.index_version,
            default_top_k=settings.top_k, max_top_k=settings.max_top_k, backend=settings.backend,
        )
    app = FastAPI(title="Search prototype", version="0.1.0",
                  description="Prototype only: client-scoped exact vector search. Not production-hardened.")
    app.state.service, app.state.settings = service, settings

    def require_admin(x_admin_token: str | None = Header(default=None, alias="X-Admin-Token")) -> None:
        if admin_token and not hmac.compare_digest((x_admin_token or "").encode("utf-8"), admin_token.encode("utf-8")):
            raise ForbiddenError("A valid X-Admin-Token header is required to rebuild the index")

    @app.exception_handler(SearchError)
    async def search_error_handler(_: Request, exc: SearchError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "code": exc.code})

    @app.get("/health")
    def health(svc: SearchService = Depends(get_service)) -> dict:
        return {"status": "ok", **svc.status()}

    @app.get("/v1/index/status")
    def index_status(svc: SearchService = Depends(get_service)) -> dict:
        return svc.status()

    @app.post("/v1/search")
    def search(
        payload: SearchRequest, client_id: str = Depends(require_client_id),
        x_model_version: str | None = Header(default=None, alias="X-Model-Version"),
        x_tokenizer_version: str | None = Header(default=None, alias="X-Tokenizer-Version"),
        x_index_version: str | None = Header(default=None, alias="X-Index-Version"),
        svc: SearchService = Depends(get_service),
    ) -> dict:
        return svc.search(client_id, payload.query, top_k=payload.top_k, model_version=x_model_version,
                          tokenizer_version=x_tokenizer_version, index_version=x_index_version)

    @app.put("/v1/assets/{asset_id}")
    def upsert_asset(
        asset_id: str, payload: UpsertRequest, client_id: str = Depends(require_client_id),
        svc: SearchService = Depends(get_service),
    ) -> dict:
        asset = svc.upsert_asset(client_id, asset_id, payload.description,
                                 allowed_clients=payload.allowed_clients, state=payload.state)
        return {"asset": asset, "index": svc.status()}

    @app.delete("/v1/assets/{asset_id}")
    def delete_asset(
        asset_id: str, client_id: str = Depends(require_client_id), svc: SearchService = Depends(get_service),
    ) -> dict:
        svc.delete_asset(client_id, asset_id)
        return {"deleted": True, "asset_id": asset_id, "client_id": client_id, "index": svc.status()}

    @app.post("/v1/index/rebuild", dependencies=[Depends(require_admin)])
    def rebuild_index(svc: SearchService = Depends(get_service)) -> dict:
        return svc.rebuild(reembed=True)

    return app
