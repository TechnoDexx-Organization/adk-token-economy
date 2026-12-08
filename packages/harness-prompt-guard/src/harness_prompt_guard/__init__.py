"""Плагин защиты agent-harness от prompt injection."""

from .guard import PromptChunkGuard

__all__ = ["PromptChunkGuard"]
