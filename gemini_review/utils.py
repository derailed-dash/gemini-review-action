"""General core primitives, token estimation, and facade utilities.

This module provides common primitives (token counting, response extraction,
workspace rules discovery), while re-exporting functions from the specialised
multimodal, diff, and repo modules to ensure full backward compatibility.
"""

import hashlib
import os
import sys
import time
from typing import Any, Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# Re-export diff & patch parsing utilities
from gemini_review.diff import (
    _auto_align_suggestion_indentation,
    _auto_correct_suggestion_range,
    filter_review_comments,
    format_diff_patch_with_line_numbers,
    format_file_content_with_line_numbers,
    get_valid_changed_lines,
    get_valid_diff_lines,
    sanitize_code_suggestion,
)

# Re-export multimodal utilities
from gemini_review.multimodal import (
    DEFAULT_MAX_REMOTE_IMAGE_BYTES,
    DEFAULT_MAX_TRIAGE_IMAGES,
    GEMINI_SUPPORTED_PART_MIMES,
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_MULTIMODAL_EXTENSIONS,
    build_media_part,
    build_triage_multimodal_parts,
    extract_markdown_image_references,
    extract_remote_image_urls,
    fetch_remote_image,
    get_mime_type,
    is_gemini_supported_mime,
    is_supported_image,
    is_supported_multimodal_file,
    optimize_image_bytes,
    rasterize_svg_bytes,
    resolve_part_media_resolution,
    strip_media_resolution,
)

# Re-export repository and filesystem utilities
from gemini_review.repo import (
    ensure_git_ref_available,
    extract_import_references,
    filter_excluded_diff_files,
    generate_file_tree,
    get_all_repo_files,
    get_file_content,
    get_git_blob,
    get_local_git_files,
    is_core_file,
    is_text_file,
    list_git_tree_files,
    matches_exclude_patterns,
    rank_and_bound_candidates,
    read_git_tree_texts,
)

__all__ = [
    # Core utils primitives
    "_get_pr_review_func",
    "_normalize_model_name",
    "context_cache_fingerprint",
    "load_workspace_rules",
    "count_text_tokens",
    "extract_response_text_or_raise",
    "generate_content_with_stream_fallback",
    "resolve_tool_calls_loop",
    "is_vertexai_enabled",
    "create_genai_client",
    "build_cache_tools",
    "is_thinking_config_error",
    "is_media_resolution_error",
    # Multimodal re-exports
    "DEFAULT_MAX_REMOTE_IMAGE_BYTES",
    "DEFAULT_MAX_TRIAGE_IMAGES",
    "GEMINI_SUPPORTED_PART_MIMES",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "SUPPORTED_MULTIMODAL_EXTENSIONS",
    "is_gemini_supported_mime",
    "is_supported_image",
    "is_supported_multimodal_file",
    "get_mime_type",
    "rasterize_svg_bytes",
    "optimize_image_bytes",
    "extract_markdown_image_references",
    "extract_remote_image_urls",
    "fetch_remote_image",
    "resolve_part_media_resolution",
    "build_media_part",
    "strip_media_resolution",
    "build_triage_multimodal_parts",
    # Diff re-exports
    "format_file_content_with_line_numbers",
    "format_diff_patch_with_line_numbers",
    "get_valid_diff_lines",
    "get_valid_changed_lines",
    "_auto_correct_suggestion_range",
    "_auto_align_suggestion_indentation",
    "sanitize_code_suggestion",
    "filter_review_comments",
    # Repo re-exports
    "ensure_git_ref_available",
    "is_text_file",
    "list_git_tree_files",
    "matches_exclude_patterns",
    "filter_excluded_diff_files",
    "get_file_content",
    "get_local_git_files",
    "get_git_blob",
    "get_all_repo_files",
    "is_core_file",
    "generate_file_tree",
    "extract_import_references",
    "rank_and_bound_candidates",
    "read_git_tree_texts",
]


def _get_pr_review_func(name: str, fallback: Any) -> Any:
    """Retrieve function from gemini_review or gemini_pr_review if patched to support test mocks."""
    for mod_name in (
        "gemini_pr_review",
        "gemini_review.prompts",
        "gemini_review.context",
        "gemini_review.diff",
        "gemini_review.repo",
        "gemini_review.utils",
        "gemini_review",
    ):
        mod = sys.modules.get(mod_name)
        if mod and hasattr(mod, name):
            val = getattr(mod, name)
            if val is not fallback:
                return val
    return fallback


def _normalize_model_name(model: str | None) -> str:
    """Normalise model string by stripping leading 'models/' or publisher prefixes and converting to lowercase."""
    if not model:
        return ""
    name = model.strip().lower()
    if "models/" in name:
        name = name.split("models/")[-1]
    return name


def context_cache_fingerprint(system_instruction: str | None, contents: Any) -> str:
    """Return a short hash of everything a context cache stores: system instruction and cached contents.

    Put into the cache display name so a live cache is only reused by a run that would have created
    an identical one. Without it, two PRs on the same repository within the TTL share the first PR's
    selected context files, and a job with different instructions reuses another job's prompt.
    """
    digest = hashlib.sha256()
    digest.update((system_instruction or "").encode("utf-8"))
    parts = contents if isinstance(contents, list) else [contents]
    for part in parts:
        digest.update(b"\x00")
        if isinstance(part, str):
            digest.update(part.encode("utf-8"))
        elif hasattr(part, "model_dump_json"):
            digest.update(part.model_dump_json().encode("utf-8"))
        else:
            digest.update(repr(part).encode("utf-8"))
    return digest.hexdigest()[:12]


def load_workspace_rules() -> str:
    """Check for workspace rule files (.agents/AGENTS.md, AGENTS.md, etc.) and return their combined contents."""
    possible_paths = [".agents/AGENTS.md", "AGENTS.md", ".agents/GEMINI.md", "GEMINI.md"]
    rules_content = []
    for path in possible_paths:
        if os.path.exists(path) and os.path.isfile(path):
            try:
                print(f"Loading workspace rules from {path}...", file=sys.stderr)
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        rules_content.append(f"=== Rules from {path} ===\n{content}\n")
            except Exception as e:
                print(f"Warning: Failed to load workspace rules from {path}: {e}", file=sys.stderr)

    return "\n".join(rules_content) if rules_content else ""


def _estimate_part_tokens(item: Any) -> int:
    """Estimate offline tokens for a single prompt item (text, Content, dict, or multimodal Part)."""
    if isinstance(item, str):
        return len(item) // 4
    if isinstance(item, types.Content):
        return sum(_estimate_part_tokens(p) for p in (item.parts or ()))
    if isinstance(item, dict):
        text_dict = item.get("text")
        if isinstance(text_dict, str) and "inline_data" not in item and "file_data" not in item:
            return len(text_dict) // 4
        media_res = item.get("media_resolution")
    else:
        text_val = getattr(item, "text", None)
        if (
            isinstance(text_val, str)
            and getattr(item, "inline_data", None) is None
            and getattr(item, "file_data", None) is None
        ):
            return len(text_val) // 4
        media_res = getattr(item, "media_resolution", None)

    level = (
        (media_res.get("level") if isinstance(media_res, dict) else getattr(media_res, "level", media_res))
        if media_res is not None
        else None
    )
    if level is not None:
        level_str = str(getattr(level, "value", level)).strip().upper()
        if level_str.endswith("LOW"):
            return 280
        if level_str.endswith("MEDIUM"):
            return 560
        if level_str.endswith("ULTRA_HIGH"):
            return 2240
        if level_str.endswith("HIGH"):
            return 1120
    # Unspecified media_resolution defaults to high (1,120 tokens/image on Gemini 4/3)
    return 1120


def count_text_tokens(client, model_name: str, text: str | list | tuple) -> int:
    """Count or estimate the number of tokens in a text string or multimodal contents list."""
    if not text:
        return 0
    if client and hasattr(client, "models") and hasattr(client.models, "count_tokens"):
        try:
            resp = client.models.count_tokens(model=model_name, contents=text)
            total = getattr(resp, "total_tokens", None)
            # Must be a real int. A bool is an int in Python and a stub/mock client can
            # return anything at all; either would be used in arithmetic and formatting
            # downstream, so an unusable value falls through to the estimate rather than
            # raising inside a review that is about to be posted.
            if isinstance(total, int) and not isinstance(total, bool) and total >= 0:
                return total
        except Exception:
            pass
    # Fallback heuristic (~4 chars per token for text, resolution-aware 560/1120 tokens per multimodal part)
    if isinstance(text, (list, tuple)):
        est = sum(_estimate_part_tokens(item) for item in text)
        return max(1, est)
    return max(1, len(text) // 4)


def extract_response_text_or_raise(response: Any) -> str:
    """Extract text content from a Gemini model response or raise RuntimeError with detailed diagnostics.

    Inspects candidates, finish reasons, block reasons, and function call attempts when response.text is None.
    Safely wraps property accesses in try-except to catch ValueError or AttributeError raised by SDK getters.
    """
    text = None
    try:
        text = getattr(response, "text", None)
    except Exception:
        text = None

    if text:
        return text

    diag_lines = ["Gemini model returned empty or non-text response."]

    candidates = None
    try:
        candidates = getattr(response, "candidates", None)
    except Exception:
        candidates = None

    if candidates:
        for idx, candidate in enumerate(candidates):
            try:
                finish_reason = getattr(candidate, "finish_reason", "UNKNOWN")
            except Exception:
                finish_reason = "UNKNOWN"

            try:
                finish_msg = getattr(candidate, "finish_message", None)
            except Exception:
                finish_msg = None

            msg_str = f" ({finish_msg})" if finish_msg else ""
            diag_lines.append(f"Candidate {idx}: finish_reason={finish_reason}{msg_str}")

            try:
                safety_ratings = getattr(candidate, "safety_ratings", None)
            except Exception:
                safety_ratings = None

            if safety_ratings:
                diag_lines.append(f"Candidate {idx} safety ratings: {safety_ratings}")

    try:
        function_calls = getattr(response, "function_calls", None)
    except Exception:
        function_calls = None

    if function_calls:
        diag_lines.append(f"Model emitted function call(s) instead of text: {function_calls}")

    try:
        prompt_feedback = getattr(response, "prompt_feedback", None)
    except Exception:
        prompt_feedback = None

    if prompt_feedback:
        try:
            block_reason = getattr(prompt_feedback, "block_reason", None)
        except Exception:
            block_reason = None

        if block_reason:
            diag_lines.append(f"Prompt blocked: block_reason={block_reason}")

    error_msg = "\n".join(diag_lines)
    print(f"Error: {error_msg}", file=sys.stderr)
    raise RuntimeError(error_msg)


def _has_usable_text(response: Any) -> bool:
    """Return True if the response has a non-empty text string."""
    if not response:
        return False
    try:
        text = getattr(response, "text", None)
        return isinstance(text, str) and bool(text.strip())
    except Exception:
        return False


def _extract_function_call_parts(response: Any) -> tuple[Any, list[Any]]:
    """Extract the model's Content object and any FunctionCall objects from a response."""
    model_content = None
    fc_list: list[Any] = []

    try:
        candidates = getattr(response, "candidates", None)
        if candidates and len(candidates) > 0:
            cand_content = getattr(candidates[0], "content", None)
            if cand_content is not None:
                parts = getattr(cand_content, "parts", None) or []
                for p in parts:
                    fc = getattr(p, "function_call", None)
                    if fc is not None and getattr(fc, "name", None):
                        fc_list.append(fc)
                if fc_list:
                    model_content = cand_content
    except Exception:
        pass

    if not fc_list:
        try:
            raw_fcs = getattr(response, "function_calls", None)
            if raw_fcs:
                for fc in raw_fcs:
                    if getattr(fc, "name", None) or (isinstance(fc, dict) and fc.get("name")):
                        fc_list.append(fc)
        except Exception:
            pass

    return model_content, fc_list


def _accumulate_usage(accumulated: dict[str, int], response: Any) -> None:
    """Accumulate token usage metrics across multi-turn tool calls."""
    usage = getattr(response, "usage_metadata", None) if response else None
    if not usage:
        return
    for key in (
        "prompt_token_count",
        "cached_content_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "total_token_count",
    ):
        raw = getattr(usage, key, 0)
        val = int(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0
        accumulated[key] = accumulated.get(key, 0) + val


def is_vertexai_enabled() -> bool:
    """Determine whether Vertex AI / Enterprise mode is active via environment variables.

    Mirrors google-genai SDK precedence where GOOGLE_GENAI_USE_ENTERPRISE takes priority
    over GOOGLE_GENAI_USE_VERTEXAI.
    """
    env_enterprise = os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE")
    if env_enterprise is not None:
        return env_enterprise.strip().lower() in ("true", "1")
    env_vertexai = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")
    if env_vertexai is not None:
        return env_vertexai.strip().lower() in ("true", "1")
    return False


def create_genai_client(
    *,
    model_name: str,
    timeout: int,
    api_key: str | None = None,
    project: str | None = None,
    location: str = "global",
    use_vertexai: bool | None = None,
    service_tier: str = "standard",
    client_cls: Any = None,
) -> tuple[Any, bool]:
    """Initialise a GenAI client with timeout floor and Developer API v1beta pinning.

    google-genai >= 3.0.0 defaults the Gemini Developer API to v1, whereas explicit context
    caching (cachedContents), preview/-latest aliases, and the Decisions API require v1beta;
    Vertex AI / Enterprise endpoints keep their native v1beta1 default. Explicit ``vertexai=False``
    prevents GOOGLE_GENAI_USE_ENTERPRISE from colliding with Developer API v1beta options.
    AI Studio Flex inference enforces a 600s minimum HTTP timeout floor to accommodate 1-15 min
    tail latency, whereas Vertex AI warns and uses Standard tier (300s floor). Both paths enable
    ``types.HttpRetryOptions()`` (up to 5 attempts with truncated exponential backoff and jitter on
    HTTP 408/429/5xx and transient transport errors) so a single transient 429/503 does not fail a
    review job.
    """
    effective_vertexai = is_vertexai_enabled() if use_vertexai is None else use_vertexai
    req_tier = (service_tier or "standard").strip().lower()
    min_timeout_seconds = 300
    if req_tier == "flex":
        if effective_vertexai:
            print(
                "Warning: service_tier='flex' is supported on Google AI Studio (GEMINI_API_KEY) only; "
                "using Standard tier on Vertex AI.",
                file=sys.stderr,
            )
        else:
            min_timeout_seconds = 600
    timeout_ms = max(timeout, min_timeout_seconds) * 1000
    retry_options = types.HttpRetryOptions()
    factory = client_cls or genai.Client

    if effective_vertexai:
        print(f"Initialising GenAI Client (Model: {model_name}) using Vertex AI authentication...", file=sys.stderr)
        http_options = types.HttpOptions(timeout=timeout_ms, retry_options=retry_options)
        client = factory(vertexai=True, project=project, location=location, http_options=http_options)
    else:
        print(
            f"Initialising GenAI Client (Model: {model_name}) using Google AI Studio API Key authentication...",
            file=sys.stderr,
        )
        http_options = types.HttpOptions(timeout=timeout_ms, api_version="v1beta", retry_options=retry_options)
        client = factory(vertexai=False, api_key=api_key, http_options=http_options)

    return client, effective_vertexai


def build_cache_tools(tools: list[Any] | None, *, use_vertexai: bool = False) -> list[types.Tool] | None:
    """Convert Python callables and Tool instances into explicit types.Tool declarations for caches.create."""
    if not tools:
        return None

    api_option: Literal["ENTERPRISE", "GEMINI_API"] = "ENTERPRISE" if use_vertexai else "GEMINI_API"
    parsed_tools: list[types.Tool] = []
    function_declarations: list[types.FunctionDeclaration] = []

    for tool in tools:
        if isinstance(tool, types.Tool):
            parsed_tools.append(tool)
        elif callable(tool):
            function_declarations.append(
                types.FunctionDeclaration.from_callable_with_api_option(
                    callable=tool,
                    api_option=api_option,
                    use_json_schema=True,
                )
            )

    if function_declarations:
        parsed_tools.append(types.Tool(function_declarations=function_declarations))

    return parsed_tools or None


def is_thinking_config_error(err: Exception) -> bool:
    """Return True only when an API error indicates unsupported or rejected thinking configuration."""
    err_msg = str(err).lower()
    non_thinking_markers = (
        "exceeds the maximum number of tokens",
        "token count exceeds",
        "maximum number of tokens",
        "context length",
        "api key",
        "api_key",
        "permission denied",
        "quota",
        "resource_exhausted",
        "unsupported mime",
        "unable to process input image",
        "media_resolution",
        "mediaresolution",
        "media resolution",
    )
    if any(marker in err_msg for marker in non_thinking_markers):
        return False

    if "thinking" in err_msg:
        return True

    if "400" in err_msg or "invalid_argument" in err_msg:
        thinking_hints = (
            "thinking",
            "budget",
            "level",
            "unknown name",
            "cannot find field",
            "not supported",
            "unsupported",
        )
        return any(hint in err_msg for hint in thinking_hints)

    return False


def is_media_resolution_error(err: Exception) -> bool:
    """Return True when a 400/INVALID_ARGUMENT error may indicate unsupported per-part media_resolution."""
    err_msg = str(err).lower()
    non_resolution_markers = (
        "exceeds the maximum number of tokens",
        "token count exceeds",
        "maximum number of tokens",
        "context length",
        "api key",
        "api_key",
        "permission denied",
        "quota",
        "resource_exhausted",
        "unsupported mime",
        "unable to process input image",
        "min_total_token_count",
        "too small",
        "thinking",
    )
    if any(marker in err_msg for marker in non_resolution_markers):
        return False
    return "400" in err_msg or "invalid_argument" in err_msg


def _is_connection_or_timeout_error(err: Exception) -> bool:
    """Return True if the exception represents a dropped connection, gateway reset, or read timeout."""
    if isinstance(err, genai_errors.ClientError):
        return False
    if isinstance(err, (ConnectionError, TimeoutError)):
        return True

    mro_names = " ".join(cls.__name__.lower() for cls in type(err).__mro__)
    transport_class_markers = (
        "readerror",
        "writeerror",
        "connecterror",
        "networkerror",
        "closeerror",
        "remoteprotocolerror",
        "serverdisconnected",
        "transporterror",
        "timeoutexception",
        "readtimeout",
        "connecttimeout",
        "writetimeout",
        "pooltimeout",
    )
    if any(marker in mro_names for marker in transport_class_markers):
        return True

    if isinstance(err, (ValueError, TypeError, KeyError, AttributeError)):
        return False

    msg = str(err).lower()
    socket_message_markers = (
        "timed out",
        "connection reset",
        "incomplete chunked read",
        "errno 104",
        "connection aborted",
        "broken pipe",
        "server disconnected",
    )
    return any(marker in msg for marker in socket_message_markers)


class _AggregatedStreamResponse:
    """Lightweight container holding aggregated fields from `generate_content_stream` chunks."""

    def __init__(
        self,
        text: str | None,
        candidates: list[Any],
        function_calls: list[Any] | None,
        prompt_feedback: Any,
        usage_metadata: Any,
    ) -> None:
        self.text = text
        self.candidates = candidates
        self.function_calls = function_calls
        self.prompt_feedback = prompt_feedback
        self.usage_metadata = usage_metadata


def _is_flex_tier_config(config: Any) -> bool:
    """Return True if `config.service_tier` targets the Flex inference tier."""
    tier = getattr(config, "service_tier", None) if config is not None else None
    if tier is None:
        return False
    val = getattr(tier, "value", tier)
    return str(val).strip().lower().endswith("flex")


def _is_flex_capacity_error(err: Exception) -> bool:
    """Return True for transient Flex capacity-shedding, quota (429/503/504), or timeout errors."""
    if isinstance(err, (ValueError, TypeError, KeyError, AttributeError)):
        return False

    code = getattr(err, "code", None)
    status_code = getattr(err, "status_code", None)
    for numeric in (code, status_code):
        if numeric in (429, 503, 504):
            return True
        if isinstance(numeric, int) and 400 <= numeric < 500:
            return False

    if _is_connection_or_timeout_error(err):
        return True

    msg = str(err).lower()
    capacity_markers = (
        "503",
        "429",
        "504",
        "unavailable",
        "resource_exhausted",
        "deadline_exceeded",
        "capacity",
        "overloaded",
    )
    return any(marker in msg for marker in capacity_markers)


def _generate_once_with_stream_fallback(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Any,
) -> Any:
    """Call `client.models.generate_content` once and retry with `generate_content_stream` on resets."""
    try:
        return client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
    except Exception as err:
        if not _is_connection_or_timeout_error(err) or not hasattr(client.models, "generate_content_stream"):
            raise
        print(
            f"Warning: Synchronous generate_content interrupted by connection/timeout ({err}). "
            "Retrying with streaming (generate_content_stream)...",
            file=sys.stderr,
        )
        stream = client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config,
        )
        text_parts: list[str] = []
        accumulated_parts: list[Any] = []
        last_candidates: list[Any] = []
        function_calls: list[Any] = []
        last_prompt_feedback: Any = None
        last_usage: Any = None

        for chunk in stream:
            try:
                c_text = getattr(chunk, "text", None)
                if isinstance(c_text, str) and c_text:
                    text_parts.append(c_text)
            except Exception:
                pass
            try:
                c_cands = getattr(chunk, "candidates", None)
                if c_cands:
                    last_candidates = list(c_cands)
                    cand0_content = getattr(c_cands[0], "content", None)
                    cand0_parts = getattr(cand0_content, "parts", None) if cand0_content is not None else None
                    if cand0_parts:
                        accumulated_parts.extend(cand0_parts)
            except Exception:
                pass
            try:
                c_fcs = getattr(chunk, "function_calls", None)
                if c_fcs:
                    function_calls.extend(c_fcs)
            except Exception:
                pass
            try:
                c_pf = getattr(chunk, "prompt_feedback", None)
                if c_pf is not None:
                    last_prompt_feedback = c_pf
            except Exception:
                pass
            try:
                c_usage = getattr(chunk, "usage_metadata", None)
                if c_usage is not None:
                    last_usage = c_usage
            except Exception:
                pass

        if last_candidates and accumulated_parts:
            try:
                cand0_content = getattr(last_candidates[0], "content", None)
                if cand0_content is not None and hasattr(cand0_content, "parts"):
                    cand0_content.parts = accumulated_parts
            except Exception:
                pass

        return _AggregatedStreamResponse(
            text="".join(text_parts) if text_parts else None,
            candidates=last_candidates,
            function_calls=function_calls or None,
            prompt_feedback=last_prompt_feedback,
            usage_metadata=last_usage,
        )


def generate_content_with_stream_fallback(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Any,
    service_tier_fallback: bool = True,
    tier_state: dict[str, Any] | None = None,
    retry_delays: tuple[float, ...] = (5.0, 15.0),
) -> Any:
    """Invoke Gemini generation with streaming reset fallback and Flex capacity retry/fallback.

    Large uncached prompts with thinking tokens enabled can take several minutes before the first
    byte is returned in non-streaming mode, causing GFE or NAT gateways to drop the idle TCP socket
    with `[Errno 104] Connection reset by peer`. Streaming keeps chunks flowing continuously over
    the connection so idle timeouts do not trigger.

    When ``config.service_tier`` is Flex, transient ``503``/``429``/timeout capacity errors are
    retried up to ``len(retry_delays)`` times before falling back to Standard tier (unless
    ``service_tier_fallback`` is False).
    """
    if not _is_flex_tier_config(config):
        if tier_state is not None and "effective_service_tier" not in tier_state:
            tier_state["effective_service_tier"] = "standard"
            tier_state.setdefault("flex_fallback", False)
        return _generate_once_with_stream_fallback(client, model=model, contents=contents, config=config)

    total_attempts = 1 + len(retry_delays)
    last_err: Exception | None = None
    # Suppress client-level SDK retries during bounded Flex attempts so Flex does not stack
    # 5 SDK retries x 3 Flex attempts before falling back to Standard tier.
    overrode_http_options = False
    if getattr(config, "http_options", None) is None:
        try:
            config.http_options = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
            overrode_http_options = True
        except (AttributeError, TypeError):
            pass

    try:
        for attempt in range(total_attempts):
            try:
                response = _generate_once_with_stream_fallback(client, model=model, contents=contents, config=config)
                if tier_state is not None:
                    tier_state["effective_service_tier"] = "flex"
                    tier_state.setdefault("flex_fallback", False)
                return response
            except Exception as err:
                if not _is_flex_capacity_error(err):
                    raise
                last_err = err
                if attempt < len(retry_delays):
                    delay = retry_delays[attempt]
                    print(
                        f"Warning: Flex tier capacity unavailable ({err}); retrying Flex "
                        f"(attempt {attempt + 2}/{total_attempts}) in {delay:.0f}s...",
                        file=sys.stderr,
                    )
                    if delay > 0:
                        time.sleep(delay)
    finally:
        if overrode_http_options:
            try:
                config.http_options = None
            except (AttributeError, TypeError):
                pass

    if not service_tier_fallback or last_err is None:
        if last_err is not None:
            raise last_err
        raise RuntimeError("Flex generation failed without an exception.")

    print(
        f"Warning: Flex tier capacity exhausted after {total_attempts} attempts ({last_err}); "
        "falling back to Standard tier...",
        file=sys.stderr,
    )
    try:
        config.service_tier = None
    except Exception:
        pass
    if tier_state is not None:
        tier_state["effective_service_tier"] = "standard"
        tier_state["flex_fallback"] = True
    return _generate_once_with_stream_fallback(client, model=model, contents=contents, config=config)


def resolve_tool_calls_loop(
    client: Any,
    model_name: str,
    initial_contents: Any,
    gen_config: Any,
    tools: list[Any] | None,
    response: Any,
    fallback_contents: Any = None,
    system_instruction: str | None = None,
    billing_labels: dict[str, str] | None = None,
    thinking_cfg: Any = None,
    max_turns: int = 5,
    *,
    service_tier_fallback: bool = True,
    tier_state: dict[str, Any] | None = None,
) -> Any:
    """Resolve function_call-only responses and fall back to tool-free generation if needed.

    When Gemini is invoked with `cached_content` (where tool declarations are stored in the
    cache and `gen_config.tools` is None) or when `response_schema` + `tools` causes the SDK's
    automatic function calling loop to return a `function_call` part with no text (Issue #42),
    this loop executes the requested Python tool callables, sends the `function_response` parts
    back to the model, and repeats up to `max_turns`.

    If the response still lacks usable text after the tool loop (e.g. due to a safety/prohibited
    content block on a tool turn or exhausted turns), it falls back to a clean tool-free
    `generate_content` call so the review degrades gracefully instead of crashing the CI run.
    """
    from google.genai import types

    if _has_usable_text(response):
        return response

    function_map: dict[str, Any] = {}
    for tool_fn in tools or []:
        if callable(tool_fn):
            tool_name = getattr(tool_fn, "__name__", None)
            if isinstance(tool_name, str) and tool_name:
                # Resolve via _get_pr_review_func so unit test mocks on gemini_review/gemini_pr_review are respected
                function_map[tool_name] = _get_pr_review_func(tool_name, tool_fn)

    accumulated_usage: dict[str, int] = {}
    _accumulate_usage(accumulated_usage, response)

    # Normalise initial contents into a single user Content turn (or preserve existing Content list)
    if isinstance(initial_contents, types.Content):
        history: list[Any] = [initial_contents]
    elif isinstance(initial_contents, list) and all(isinstance(c, types.Content) for c in initial_contents):
        history = list(initial_contents)
    else:
        init_parts: list[Any] = []
        items = initial_contents if isinstance(initial_contents, (list, tuple)) else [initial_contents]
        for item in items:
            if isinstance(item, str):
                init_parts.append(types.Part.from_text(text=item))
            elif isinstance(item, types.Part):
                init_parts.append(item)
            elif isinstance(item, types.Content):
                init_parts.extend(getattr(item, "parts", None) or [])
        history = [types.Content(role="user", parts=init_parts)]

    turn = 0
    while not _has_usable_text(response) and turn < max_turns:
        model_content, fc_list = _extract_function_call_parts(response)
        if not fc_list or not function_map:
            break

        turn += 1
        response_parts: list[Any] = []
        model_call_parts: list[Any] = []

        for fc in fc_list:
            raw_name = getattr(fc, "name", None) if not isinstance(fc, dict) else fc.get("name")
            if not isinstance(raw_name, str) or not raw_name:
                continue
            fn_name: str = raw_name
            raw_args = getattr(fc, "args", None) if not isinstance(fc, dict) else fc.get("args")
            call_args = dict(raw_args) if isinstance(raw_args, dict) else {}

            if model_content is None:
                model_call_parts.append(types.Part.from_function_call(name=fn_name, args=call_args))

            func = function_map.get(fn_name)
            if func is None:
                func_result: dict[str, Any] = {"error": f"Unknown tool '{fn_name}'"}
            else:
                try:
                    func_result = {"result": func(**call_args)}
                except Exception as tool_err:
                    func_result = {"error": str(tool_err)}

            response_parts.append(types.Part.from_function_response(name=fn_name, response=func_result))

        if not response_parts:
            break

        if model_content is not None:
            history.append(model_content)
        elif model_call_parts:
            history.append(types.Content(role="model", parts=model_call_parts))

        history.append(types.Content(role="user", parts=response_parts))

        print(
            f"Resolving {len(fc_list)} tool call(s) (turn {turn}/{max_turns})...",
            file=sys.stderr,
        )
        try:
            response = generate_content_with_stream_fallback(
                client,
                model=model_name,
                contents=history,
                config=gen_config,
                service_tier_fallback=service_tier_fallback,
                tier_state=tier_state,
            )
            _accumulate_usage(accumulated_usage, response)
        except Exception as turn_err:
            print(
                f"Warning: Tool resolution turn {turn} failed ({turn_err}). Proceeding to tool-free fallback...",
                file=sys.stderr,
            )
            break

    # If the response still has no usable text (e.g. blocked on a tool turn, or model returned
    # function_call when tools were active, or exhausted max_turns), fall back to a tool-free review
    if not _has_usable_text(response) and (tools or getattr(gen_config, "cached_content", None)):
        # Log why the tool-enabled response had no text before falling back
        try:
            prompt_fb = getattr(response, "prompt_feedback", None)
            block_reason = getattr(prompt_fb, "block_reason", None) if prompt_fb else None
            if block_reason:
                print(
                    f"Warning: Tool-enabled response blocked (block_reason={block_reason}). "
                    "Falling back to review without tools...",
                    file=sys.stderr,
                )
            else:
                print(
                    "Warning: Model returned non-text response during tool execution. "
                    "Falling back to review without tools...",
                    file=sys.stderr,
                )
        except Exception:
            pass

        fallback_cfg = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=None,
            response_mime_type="application/json",
            response_schema=getattr(gen_config, "response_schema", None),
            labels=billing_labels,
            thinking_config=thinking_cfg,
            service_tier=getattr(gen_config, "service_tier", None),
        )
        target_contents = fallback_contents if fallback_contents is not None else initial_contents
        try:
            response = generate_content_with_stream_fallback(
                client,
                model=model_name,
                contents=target_contents,
                config=fallback_cfg,
                service_tier_fallback=service_tier_fallback,
                tier_state=tier_state,
            )
            _accumulate_usage(accumulated_usage, response)
        except Exception as fb_err:
            print(f"Warning: Tool-free fallback failed ({fb_err}).", file=sys.stderr)

    # Update usage_metadata on the final response if multiple turns occurred so cost telemetry
    # accurately reflects all tokens billed across the session.
    if (
        turn > 0
        and response is not None
        and getattr(response, "usage_metadata", None) is not None
        and accumulated_usage
    ):
        try:
            usage_obj = response.usage_metadata
            for key, total_val in accumulated_usage.items():
                if hasattr(usage_obj, key):
                    setattr(usage_obj, key, total_val)
        except Exception:
            pass

    return response
