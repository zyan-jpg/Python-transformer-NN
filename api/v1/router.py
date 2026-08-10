"""
app/api/v1/router.py

Aggregates all v1 endpoint routers under a single APIRouter.
"""
from fastapi import APIRouter

from app.api.v1.endpoints import auth, search

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(auth.router)
api_router.include_router(search.router)
