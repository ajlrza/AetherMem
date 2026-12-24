from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


@dataclass(slots=True)
class ChatCompletionMessage:
    role: Literal["assistant"]
    content: Optional[str] = None
    refusal: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    function_call: Optional[Dict[str, Any]] = None 
    audio: Optional[Dict[str, Any]] = None
    annotations: Optional[List[Dict[str, Any]]] = None


@dataclass(slots=True)
class Choice:
    index: int
    message: ChatCompletionMessage
    finish_reason: Optional[str] = None  # e.g., "stop", "length", "tool_calls", "content_filter"
    logprobs: Optional[Dict[str, Any]] = None


@dataclass(slots=True)
class CompletionUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: Optional[Dict[str, Any]] = None
    completion_tokens_details: Optional[Dict[str, Any]] = None

@dataclass(slots=True)
class ChatCompletion:
    id: str
    choices: List[Choice]
    created: int
    model: str
    object: Literal["chat.completion"] = "chat.completion"
    usage: Optional[CompletionUsage] = None
    system_fingerprint: Optional[str] = None
    service_tier: Optional[str] = None
    metadata: Optional[Dict[str, str]] = field(default=None)
