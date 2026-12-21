"""Prototype-grade, client-scoped exact search service."""

from .encoder import Encoder, HashingEncoder, OnnxEncoder, build_encoder
from .service import SearchService

__all__ = ["Encoder", "HashingEncoder", "OnnxEncoder", "SearchService", "build_encoder"]
