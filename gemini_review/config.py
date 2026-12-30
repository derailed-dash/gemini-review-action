"""
Description: Configuration loader for Gemini PR review action.
Loads settings from gemini-review.toml or starter default configurations.
"""

import math
import os
import sys
import tomllib

from google.genai import types

DEFAULT_TIMEOUT = 60
DEFAULT_MODEL = "gemini-helium"
DEFAULT_MAX_CONTEXT_BYTES = 1024 * 1024
VALID_CONTEXT_MODES = ("auto", "full", "sparse", "diff_only")
VALID_ATTACH_MARKDOWN_IMAGES = ("all", "core", "diff", "none")
DEFAULT_ATTACH_MARKDOWN_IMAGES = "core"
VALID_SERVICE_TIERS = ("standard", "flex")
VALID_MEDIA_RESOLUTIONS = ("medium", "high")
VALID_TRIAGE_ENGINES = ("auto", "decisions", "generate_content")
DEFAULT_CONTEXT_MEDIA_RESOLUTION = "medium"
DEFAULT_VISUAL_DIFF_MEDIA_RESOLUTION = "high"
DEFAULT_TRIAGE_MEDIA_RESOLUTION = "medium"
DEFAULT_TRIAGE_ENGINE = "auto"
DEFAULT_TRIAGE_THRESHOLD = 0.70
DEFAULT_ENABLE_PREFLIGHT_ROUTER = True
DEFAULT_PREFLIGHT_CONFIDENCE_THRESHOLD = 0.75
DEFAULT_PREFLIGHT_MAX_SKILLS = 3
DEFAULT_THINKING_LEVEL = "medium"


def get_default_model(explicit_model: str | None = None) -> str:
    """Return the default Gemini model configured via argument, environment, or fallback."""
    model = explicit_model or os.environ.get("GEMINI_MODEL") or os.environ.get("MODEL")
    return model.strip() if model and model.strip() else DEFAULT_MODEL


def load_config() -> dict:
    """Load configuration from gemini-review.toml."""
    path = ".github/commands/gemini-review.toml"
    if not os.path.exists(path):
        action_default_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "starter-examples", "gemini-review.toml"
        )
        if os.path.exists(action_default_path):
            path = action_default_path
        else:
            return {}

    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except Exception as e:
        print(f"Warning: Failed to load config from {path}: {e}", file=sys.stderr)
        return {}


def normalise_model_id(model: str | None) -> str:
    """Return a lowercased bare model identifier stripped of any models/ resource prefix."""
    if not model:
        return ""
    return model.strip().lower().split("models/")[-1]


def _is_gemini_3(model: str | None) -> bool:
    """Return True if the normalised model identifier targets the legacy Gemini 3.x family."""
    return normalise_model_id(model).startswith("gemini-3.")


def supports_explicit_context_cache(model: str | None) -> bool:
    """Return True only for legacy Gemini 3.x models that use explicit CachedContent.

    Modern models (Gemini Helium, Gemini 4, and future named generations) use automatic
    implicit prefix caching and do not support explicit client.caches.create().
    """
    return _is_gemini_3(model)


def _is_legacy_budget_model(model: str | None) -> bool:
    """Return True for legacy Gemini 3.x models that accept thinking_budget=0."""
    return _is_gemini_3(model)


def _rejects_minimal_thinking(model: str | None) -> bool:
    """Return True for Gemini 4 models that reject thinking_level='minimal' with HTTP 400."""
    return normalise_model_id(model).startswith("gemini-4")


def build_thinking_config(
    thinking_level: str | int | None = None,
    model: str | None = None,
) -> types.ThinkingConfig | None:
    """Build a ThinkingConfig from a level string ('minimal'..'xhigh') or integer token budget."""
    val = None
    if thinking_level is not None:
        if isinstance(thinking_level, str):
            val = thinking_level.strip()
        else:
            val = str(thinking_level).strip()

    if not val:
        val = os.environ.get("GEMINI_THINKING_LEVEL", "").strip()

    if not val:
        budget_env = os.environ.get("GEMINI_THINKING_BUDGET", "").strip()
        if budget_env:
            val = budget_env
        else:
            return None

    has_modern_model = bool(normalise_model_id(model)) and not _is_legacy_budget_model(model)
    rejects_minimal = _rejects_minimal_thinking(model)

    # Check if value is a numeric token budget
    if val.isdigit() or (val.startswith("-") and val[1:].isdigit()):
        try:
            budget = int(val)
            if budget == 0 and has_modern_model:
                fallback = "low" if rejects_minimal else "minimal"
                fallback_enum = types.ThinkingLevel.LOW if rejects_minimal else types.ThinkingLevel.MINIMAL
                print(
                    f"Warning: thinking_level='{val}' is not supported by model '{model}'; clamping to '{fallback}'.",
                    file=sys.stderr,
                )
                return types.ThinkingConfig(thinking_level=fallback_enum)
            return types.ThinkingConfig(thinking_budget=budget)
        except ValueError:
            pass

    # Treat as thinking level string (e.g. 'minimal', 'low', 'medium', 'high', 'xhigh', 'off')
    level_str = val.lower()
    if level_str in ("off", "false", "disabled"):
        if has_modern_model:
            fallback = "low" if rejects_minimal else "minimal"
            print(
                f"Warning: thinking_level='{val}' is not supported by model '{model}'; clamping to '{fallback}'.",
                file=sys.stderr,
            )
            level_str = fallback
        else:
            return types.ThinkingConfig(thinking_budget=0)
    if level_str in ("none", "default", "auto"):
        return None
    if level_str == "minimal" and rejects_minimal:
        print(
            f"Warning: thinking_level='{val}' is not supported by Gemini 4 model '{model}'; clamping to 'low'.",
            file=sys.stderr,
        )
        level_str = "low"

    try:
        level_enum = getattr(types.ThinkingLevel, level_str.upper(), None)
        if level_enum is not None:
            return types.ThinkingConfig(thinking_level=level_enum)
        return types.ThinkingConfig(thinking_level=level_str)  # type: ignore[arg-type]
    except Exception as e:
        print(f"Warning: Failed to construct ThinkingConfig with thinking_level='{val}': {e}", file=sys.stderr)
        return None


def get_max_candidate_files(config: dict | None = None) -> int:
    """Maximum candidate files to consider during dynamic context selection (default: 500)."""
    default_val = 500
    env_val = os.environ.get("GEMINI_MAX_CANDIDATE_FILES")
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    if config:
        cfg_val = config.get("max_candidate_files")
        if cfg_val is not None:
            try:
                return int(cfg_val)
            except ValueError:
                pass
    return default_val


def _parse_path_list(raw: object, *, strip_leading_slash: bool = False) -> list[str]:
    """Parse a comma- or newline-separated path/glob setting into normalised POSIX strings."""
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        items = [str(p).strip() for p in raw]
    else:
        items = [p.strip() for line in str(raw).splitlines() for p in line.split(",")]

    result: list[str] = []
    for item in items:
        norm = item.replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if strip_leading_slash:
            norm = norm.lstrip("/")
            while norm.startswith("./"):
                norm = norm[2:]
        if norm:
            result.append(norm)
    return result


def get_extra_context_files(config: dict | None = None) -> list[str]:
    """Return explicit list of static extra context files from env or config."""
    raw = os.environ.get("GEMINI_EXTRA_CONTEXT_FILES")
    if not raw and config:
        raw = config.get("extra_context_files")
    return _parse_path_list(raw, strip_leading_slash=False)


def get_context_diff_directories_only(config: dict | None = None) -> bool:
    """Whether dynamic context candidates must be restricted to directories touched in diff."""
    env_val = os.environ.get("GEMINI_CONTEXT_DIFF_DIRECTORIES_ONLY", "").strip().lower()
    if env_val in ("true", "1", "yes"):
        return True
    if env_val in ("false", "0", "no"):
        return False
    if config:
        return bool(config.get("context_diff_directories_only", False))
    return False


def get_context_exclude_patterns(config: dict | None = None) -> list[str]:
    """Return exclusion glob patterns for codebase context filtering."""
    raw = os.environ.get("GEMINI_CONTEXT_EXCLUDE_PATTERNS")
    if not raw and config:
        raw = config.get("context_exclude_patterns")
    return _parse_path_list(raw, strip_leading_slash=True)


def get_diff_exclude_patterns(raw: str | list[str] | None = None) -> list[str]:
    """Return comma/newline-separated glob patterns excluded from PR diff and visual diff review."""
    value: object = os.environ.get("GEMINI_DIFF_EXCLUDE_PATTERNS") if raw is None else raw
    return _parse_path_list(value, strip_leading_slash=True)


def get_max_multimodal_images(config: dict | None = None) -> int:
    """Return maximum number of multimodal images to attach in review context."""
    default_val = 20
    env_val = os.environ.get("GEMINI_MAX_MULTIMODAL_IMAGES")
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    if config:
        cfg_val = config.get("max_multimodal_images")
        if cfg_val is not None:
            try:
                return int(cfg_val)
            except ValueError:
                pass
    return default_val


def get_max_triage_images(config: dict | None = None) -> int:
    """Return maximum number of remote screenshots to attach during issue triage (default 5)."""
    default_val = 5
    env_val = os.environ.get("GEMINI_MAX_TRIAGE_IMAGES")
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    if config:
        cfg_val = config.get("max_triage_images")
        if cfg_val is not None:
            try:
                return int(cfg_val)
            except ValueError:
                pass
    return default_val


def get_image_trigger_bytes(config: dict | None = None) -> int:
    """Return byte size threshold above which images are downscaled (default 600 KB)."""
    default_val = 614400
    env_val = os.environ.get("GEMINI_IMAGE_TRIGGER_BYTES")
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    if config:
        cfg_val = config.get("image_trigger_bytes")
        if cfg_val is not None:
            try:
                return int(cfg_val)
            except ValueError:
                pass
    return default_val


def get_image_target_bytes(config: dict | None = None) -> int:
    """Return target byte size for downscaling large images (default 300 KB)."""
    default_val = 307200
    env_val = os.environ.get("GEMINI_IMAGE_TARGET_BYTES")
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    if config:
        cfg_val = config.get("image_target_bytes")
        if cfg_val is not None:
            try:
                return int(cfg_val)
            except ValueError:
                pass
    return default_val


def _resolve_choice_setting(
    env_var: str,
    config: dict | None,
    config_key: str,
    valid_choices: tuple[str, ...],
    default: str,
) -> str:
    """Resolve a normalised string choice from env or config, warning and defaulting on invalid values."""
    raw = os.environ.get(env_var)
    source = env_var
    if raw is None or not raw.strip():
        cfg_val = config.get(config_key) if config else None
        raw = str(cfg_val) if cfg_val is not None else ""
        source = config_key

    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in valid_choices:
        return cleaned

    print(
        f"Warning: Invalid {source}='{raw.strip()}' (expected one of {', '.join(valid_choices)}). "
        f"Defaulting to '{default}'.",
        file=sys.stderr,
    )
    return default


def get_attach_markdown_images(config: dict | None = None) -> str:
    """Return Markdown image attachment scope ('all', 'core', 'diff', or 'none'; default 'core')."""
    return _resolve_choice_setting(
        "GEMINI_ATTACH_MARKDOWN_IMAGES",
        config,
        "attach_markdown_images",
        VALID_ATTACH_MARKDOWN_IMAGES,
        DEFAULT_ATTACH_MARKDOWN_IMAGES,
    )


def get_context_mode(config: dict | None = None) -> str:
    """Return codebase context mode ('auto', 'full', 'sparse', or 'diff_only'; default 'auto')."""
    return _resolve_choice_setting(
        "GEMINI_CONTEXT_MODE",
        config,
        "context_mode",
        VALID_CONTEXT_MODES,
        "auto",
    )


def get_max_context_bytes(config: dict | None = None) -> int:
    """Return positive repository context threshold in bytes (default 1048576 / 1 MB)."""
    for source, raw in (
        ("GEMINI_MAX_CONTEXT_BYTES", os.environ.get("GEMINI_MAX_CONTEXT_BYTES")),
        ("max_context_bytes", config.get("max_context_bytes") if config else None),
    ):
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        try:
            parsed = int(raw)
        except (TypeError, ValueError):
            print(
                f"Warning: Invalid {source}='{raw}'. Defaulting to {DEFAULT_MAX_CONTEXT_BYTES}.",
                file=sys.stderr,
            )
            return DEFAULT_MAX_CONTEXT_BYTES
        if parsed <= 0:
            print(
                f"Warning: {source} must be positive (got {parsed}). Defaulting to {DEFAULT_MAX_CONTEXT_BYTES}.",
                file=sys.stderr,
            )
            return DEFAULT_MAX_CONTEXT_BYTES
        return parsed
    return DEFAULT_MAX_CONTEXT_BYTES


def get_service_tier(config: dict | None = None) -> str:
    """Return inference service tier ('standard' or 'flex'; default 'standard')."""
    return _resolve_choice_setting(
        "GEMINI_SERVICE_TIER",
        config,
        "service_tier",
        VALID_SERVICE_TIERS,
        "standard",
    )


def _resolve_bool_setting(
    env_var: str,
    config: dict | None,
    config_key: str,
    default: bool,
) -> bool:
    """Resolve a boolean setting (env > config), warning and falling back to default on invalid values."""
    candidates: list[tuple[str, object]] = []
    if env_var in os.environ:
        env_raw = os.environ.get(env_var, "")
        if env_raw.strip():
            candidates.append((env_var, env_raw))
    if config and config.get(config_key) is not None:
        candidates.append((config_key, config.get(config_key)))

    for source, val in candidates:
        if isinstance(val, bool):
            return val
        cleaned = str(val).strip().lower()
        if not cleaned:
            continue
        if cleaned in ("true", "1", "yes"):
            return True
        if cleaned in ("false", "0", "no"):
            return False
        print(
            f"Warning: Invalid {source}='{str(val).strip()}'. Defaulting to {default}.",
            file=sys.stderr,
        )
        return default
    return default


def _resolve_probability_threshold(
    env_var: str,
    config: dict | None,
    config_key: str,
    default: float,
) -> float:
    """Resolve a probability threshold in (0.0, 1.0] (env > config), rejecting bools and non-finite floats."""
    for source, raw in (
        (env_var, os.environ.get(env_var)),
        (config_key, config.get(config_key) if config else None),
    ):
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if isinstance(raw, bool):
            print(
                f"Warning: Invalid {source}='{raw}'. Defaulting to {default:.2f}.",
                file=sys.stderr,
            )
            return default
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            print(
                f"Warning: Invalid {source}='{raw}'. Defaulting to {default:.2f}.",
                file=sys.stderr,
            )
            return default
        if not math.isfinite(parsed) or not (0.0 < parsed <= 1.0):
            print(
                f"Warning: {source} must be in (0.0, 1.0] (got {parsed}). Defaulting to {default:.2f}.",
                file=sys.stderr,
            )
            return default
        return parsed
    return default


def get_thinking_level(config: dict | None = None) -> str:
    """Return configured thinking_level (env > config > 'medium'), preserving explicit '0' or 'false' values."""
    env_val = os.environ.get("GEMINI_THINKING_LEVEL")
    if env_val is not None and env_val.strip():
        return env_val.strip()
    if config is not None:
        cfg_val = config.get("thinking_level")
        if cfg_val is not None:
            cleaned = str(cfg_val).strip()
            if cleaned:
                return cleaned
    return DEFAULT_THINKING_LEVEL


def get_service_tier_fallback(config: dict | None = None) -> bool:
    """Whether exhausted/shed Flex requests automatically fall back to Standard tier (default True)."""
    return _resolve_bool_setting("GEMINI_SERVICE_TIER_FALLBACK", config, "service_tier_fallback", True)


def get_context_media_resolution(config: dict | None = None) -> str:
    """Return media_resolution for background Markdown images and PDFs ('medium' or 'high'; default 'medium')."""
    return _resolve_choice_setting(
        "GEMINI_CONTEXT_MEDIA_RESOLUTION",
        config,
        "context_media_resolution",
        VALID_MEDIA_RESOLUTIONS,
        DEFAULT_CONTEXT_MEDIA_RESOLUTION,
    )


def get_visual_diff_media_resolution(config: dict | None = None) -> str:
    """Return per-part media_resolution for active PR visual diff images ('medium' or 'high'; default 'high')."""
    return _resolve_choice_setting(
        "GEMINI_VISUAL_DIFF_MEDIA_RESOLUTION",
        config,
        "visual_diff_media_resolution",
        VALID_MEDIA_RESOLUTIONS,
        DEFAULT_VISUAL_DIFF_MEDIA_RESOLUTION,
    )


def get_triage_media_resolution(config: dict | None = None) -> str:
    """Return per-part media_resolution for remote issue triage screenshots ('medium' or 'high'; default 'medium')."""
    return _resolve_choice_setting(
        "GEMINI_TRIAGE_MEDIA_RESOLUTION",
        config,
        "triage_media_resolution",
        VALID_MEDIA_RESOLUTIONS,
        DEFAULT_TRIAGE_MEDIA_RESOLUTION,
    )


def get_triage_engine(config: dict | None = None) -> str:
    """Return issue triage classification engine ('auto', 'decisions', or 'generate_content'; default 'auto')."""
    return _resolve_choice_setting(
        "GEMINI_TRIAGE_ENGINE",
        config,
        "triage_engine",
        VALID_TRIAGE_ENGINES,
        DEFAULT_TRIAGE_ENGINE,
    )


def get_triage_threshold(config: dict | None = None) -> float:
    """Return probability threshold in (0.0, 1.0] for Decisions issue triage (default 0.70)."""
    return _resolve_probability_threshold(
        "GEMINI_TRIAGE_THRESHOLD", config, "triage_threshold", DEFAULT_TRIAGE_THRESHOLD
    )


def get_enable_preflight_router(config: dict | None = None) -> bool:
    """Whether the Decisions API pre-flight PR router runs on Gemini Developer API (default True)."""
    return _resolve_bool_setting(
        "GEMINI_ENABLE_PREFLIGHT_ROUTER",
        config,
        "enable_preflight_router",
        DEFAULT_ENABLE_PREFLIGHT_ROUTER,
    )


def get_preflight_confidence_threshold(config: dict | None = None) -> float:
    """Return probability confidence threshold in (0.0, 1.0] for pre-flight routing (default 0.75)."""
    return _resolve_probability_threshold(
        "GEMINI_PREFLIGHT_CONFIDENCE_THRESHOLD",
        config,
        "preflight_confidence_threshold",
        DEFAULT_PREFLIGHT_CONFIDENCE_THRESHOLD,
    )
