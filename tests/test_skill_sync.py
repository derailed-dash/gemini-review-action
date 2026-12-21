"""
Unit tests verifying that the bundled installation skill (.agents/skills/install-gemini-code-review-action/SKILL.md)
stays synchronised with the action inputs in action.yml and reviewer personas in gemini_review/personas.py.

Why it exists:
Prevents documentation and skill drift when new action inputs or reviewer personas are added to
gemini-review-action, reminding maintainers to update both the local SKILL.md and the canonical
dazbo-agent-skills repository.
"""

from __future__ import annotations

import re
from pathlib import Path

from gemini_review.config import (
    DEFAULT_ATTACH_MARKDOWN_IMAGES,
    DEFAULT_MAX_CONTEXT_BYTES,
    DEFAULT_MODEL,
)
from gemini_review.personas import (
    PERSONA_DAZBO,
    PERSONA_PALPATINE,
    PERSONA_RICK,
    PERSONA_STRAIGHT,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_MD_PATH = REPO_ROOT / ".agents" / "skills" / "install-gemini-code-review-action" / "SKILL.md"
ACTION_YML_PATH = REPO_ROOT / "action.yml"


def _parse_action_yml_inputs(action_yml_text: str) -> list[str]:
    """Extract top-level input names under the 'inputs:' section of action.yml."""
    inputs: list[str] = []
    in_inputs = False
    for line in action_yml_text.splitlines():
        if re.match(r"^inputs:\s*$", line):
            in_inputs = True
            continue
        if in_inputs:
            # Stop when another top-level YAML key starts
            if re.match(r"^[a-zA-Z0-9_-]+:\s*", line):
                break
            match = re.match(r"^  ([a-zA-Z0-9_-]+):\s*$", line)
            if match:
                inputs.append(match.group(1))
    return inputs


def test_install_skill_exists_and_has_frontmatter() -> None:
    """Verify the installation skill exists in .agents/skills/ with valid frontmatter."""
    assert SKILL_MD_PATH.is_file(), f"Expected skill file at {SKILL_MD_PATH}"
    content = SKILL_MD_PATH.read_text(encoding="utf-8")
    assert content.startswith("---\nname: install-gemini-code-review-action\n")


def test_install_skill_documents_all_action_inputs() -> None:
    """Verify every input defined in action.yml is documented in SKILL.md."""
    action_inputs = _parse_action_yml_inputs(ACTION_YML_PATH.read_text(encoding="utf-8"))
    assert len(action_inputs) > 0, "Failed to parse any inputs from action.yml"

    skill_content = SKILL_MD_PATH.read_text(encoding="utf-8")
    missing_inputs = [inp for inp in action_inputs if f"`{inp}`" not in skill_content]
    assert not missing_inputs, (
        f"The following action.yml inputs are missing from {SKILL_MD_PATH.relative_to(REPO_ROOT)}: "
        f"{missing_inputs}. Please update SKILL.md (and sync to derailed-dash/dazbo-agent-skills)."
    )


def test_install_skill_documents_all_personas() -> None:
    """Verify all supported reviewer personas are documented in SKILL.md."""
    skill_content = SKILL_MD_PATH.read_text(encoding="utf-8")
    expected_personas = [
        PERSONA_STRAIGHT,
        PERSONA_DAZBO,
        PERSONA_PALPATINE,
        PERSONA_RICK,
    ]
    missing_personas = [p for p in expected_personas if f"`{p}`" not in skill_content]
    assert not missing_personas, (
        f"The following personas are missing from {SKILL_MD_PATH.relative_to(REPO_ROOT)}: "
        f"{missing_personas}. Please update SKILL.md (and sync to derailed-dash/dazbo-agent-skills)."
    )


def test_install_skill_matches_action_default_model() -> None:
    """Verify gemini_model default in action.yml matches DEFAULT_MODEL and SKILL.md."""
    action_yml_text = ACTION_YML_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"^  gemini_model:\s*\n(?:    [^\n]+\n)*?    default:\s*['\"]?([^'\"\n]+)['\"]?\s*$",
        action_yml_text,
        re.MULTILINE,
    )
    assert match is not None, "Could not find default under gemini_model in action.yml"
    action_default_model = match.group(1).strip()
    assert action_default_model == DEFAULT_MODEL, (
        f"action.yml gemini_model default ({action_default_model!r}) != DEFAULT_MODEL ({DEFAULT_MODEL!r})"
    )

    skill_content = SKILL_MD_PATH.read_text(encoding="utf-8")
    row_match = re.search(
        r"^\|\s*`gemini_model`\s*\|[^|]+\|\s*`['\"]?([^'\"`|]+)['\"]?`\s*\|",
        skill_content,
        re.MULTILINE,
    )
    assert row_match is not None, "Could not find gemini_model row in Action Input Reference table of SKILL.md"
    skill_default_model = row_match.group(1).strip()
    assert skill_default_model == DEFAULT_MODEL, (
        f"SKILL.md Action Input Reference gemini_model default ({skill_default_model!r}) != "
        f"DEFAULT_MODEL ({DEFAULT_MODEL!r}). Please update SKILL.md (and sync to derailed-dash/dazbo-agent-skills)."
    )


def test_install_skill_matches_action_default_attach_markdown_images() -> None:
    """Verify attach_markdown_images default in action.yml matches DEFAULT_ATTACH_MARKDOWN_IMAGES and SKILL.md."""
    action_yml_text = ACTION_YML_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"^  attach_markdown_images:\s*\n(?:    [^\n]+\n)*?    default:\s*['\"]?([^'\"\n]+)['\"]?\s*$",
        action_yml_text,
        re.MULTILINE,
    )
    assert match is not None, "Could not find default under attach_markdown_images in action.yml"
    action_default = match.group(1).strip()
    assert action_default == DEFAULT_ATTACH_MARKDOWN_IMAGES, (
        f"action.yml attach_markdown_images default ({action_default!r}) != "
        f"DEFAULT_ATTACH_MARKDOWN_IMAGES ({DEFAULT_ATTACH_MARKDOWN_IMAGES!r})"
    )

    skill_content = SKILL_MD_PATH.read_text(encoding="utf-8")
    row_match = re.search(
        r"^\|\s*`attach_markdown_images`\s*\|[^|]+\|\s*`['\"]?([^'\"`|]+)['\"]?`\s*\|",
        skill_content,
        re.MULTILINE,
    )
    assert row_match is not None, (
        "Could not find attach_markdown_images row in Action Input Reference table of SKILL.md"
    )
    skill_default = row_match.group(1).strip()
    assert skill_default == DEFAULT_ATTACH_MARKDOWN_IMAGES, (
        f"SKILL.md Action Input Reference attach_markdown_images default ({skill_default!r}) != "
        f"DEFAULT_ATTACH_MARKDOWN_IMAGES ({DEFAULT_ATTACH_MARKDOWN_IMAGES!r}). "
        "Please update SKILL.md (and sync to derailed-dash/dazbo-agent-skills)."
    )


def test_install_skill_matches_action_default_max_context_bytes() -> None:
    """Verify max_context_bytes default in action.yml matches DEFAULT_MAX_CONTEXT_BYTES and SKILL.md."""
    action_yml_text = ACTION_YML_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"^  max_context_bytes:\s*\n(?:    [^\n]+\n)*?    default:\s*['\"]?([^'\"\n]+)['\"]?\s*$",
        action_yml_text,
        re.MULTILINE,
    )
    assert match is not None, "Could not find default under max_context_bytes in action.yml"
    expected = str(DEFAULT_MAX_CONTEXT_BYTES)
    action_default = match.group(1).strip()
    assert action_default == expected, (
        f"action.yml max_context_bytes default ({action_default!r}) != DEFAULT_MAX_CONTEXT_BYTES ({expected!r})"
    )

    skill_content = SKILL_MD_PATH.read_text(encoding="utf-8")
    row_match = re.search(
        r"^\|\s*`max_context_bytes`\s*\|[^|]+\|\s*`['\"]?([^'\"`|]+)['\"]?`\s*\|",
        skill_content,
        re.MULTILINE,
    )
    assert row_match is not None, "Could not find max_context_bytes row in Action Input Reference table of SKILL.md"
    skill_default = row_match.group(1).strip()
    assert skill_default == expected, (
        f"SKILL.md Action Input Reference max_context_bytes default ({skill_default!r}) != "
        f"DEFAULT_MAX_CONTEXT_BYTES ({expected!r}). "
        "Please update SKILL.md (and sync to derailed-dash/dazbo-agent-skills)."
    )


def test_action_gemini_api_key_is_optional_for_wif() -> None:
    """gemini_api_key in action.yml must be required: false so Vertex AI WIF workflows can omit it."""
    action_yml_text = ACTION_YML_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"^  gemini_api_key:\s*\n(?:    [^\n]+\n)*?    required:\s*(true|false)\s*$",
        action_yml_text,
        re.MULTILINE,
    )
    assert match is not None, "Could not find required setting under gemini_api_key in action.yml"
    assert match.group(1) == "false", "gemini_api_key must have required: false for Vertex AI WIF/ADC support."


def test_install_skill_documents_vertex_wif_setup() -> None:
    """Verify SKILL.md documents Vertex AI WIF workflows, env vars, and guide without hardcoded project IDs."""
    skill_content = SKILL_MD_PATH.read_text(encoding="utf-8")
    required_markers = [
        "id-token: write",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_LOCATION",
        "google-github-actions/auth@",
        "vertex-ai-wif-setup.md",
    ]
    missing = [marker for marker in required_markers if marker not in skill_content]
    assert not missing, (
        f"Missing Vertex AI WIF setup markers in {SKILL_MD_PATH.relative_to(REPO_ROOT)}: {missing}. "
        "Please update SKILL.md (and sync to derailed-dash/dazbo-agent-skills)."
    )
    assert not re.search(r"projects/\d+/", skill_content), (
        "SKILL.md must use secret placeholders (GCP_PROJECT_NUMBER) rather than a hardcoded GCP project number."
    )
    assert "dazbo-github-automation" not in skill_content, "SKILL.md must not contain personal GCP project IDs."
