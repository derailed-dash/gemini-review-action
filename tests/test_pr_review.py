"""
Unit tests for Pull Request code review script (gemini_pr_review.py).
Tests include verifying the file filtering rules (text file checking) and
ensuring the prompt construction substitutes placeholders (e.g. repository,
PR number, and language) correctly.
"""

import os

import pytest
from google.genai import types

from gemini_review import (
    DEFAULT_MODEL,
    DynamicContextSelection,
    InlineComment,
    ReviewResult,
    build_codebase_context,
    build_prompt,
    count_text_tokens,
    extract_response_text_or_raise,
    filter_review_comments,
    format_diff_patch_with_line_numbers,
    format_file_content_with_line_numbers,
    format_pr_comment_history,
    generate_file_tree,
    get_all_repo_files,
    get_google_auth_headers,
    get_pr_comments,
    get_pr_files,
    get_valid_changed_lines,
    get_valid_diff_lines,
    is_core_file,
    is_inline_suggestion_commit,
    is_text_file,
    list_available_skills,
    load_config,
    load_skill_instructions,
    load_system_instruction,
    parse_skill_metadata,
    post_commit_status,
    post_review,
    sanitize_code_suggestion,
    select_dynamic_context_files,
)


def test_is_text_file():
    # Text files
    assert is_text_file("main.py") is True
    assert is_text_file("src/utils.go") is True
    assert is_text_file("README.md") is True
    assert is_text_file("config.toml") is True

    # Excluded extensions
    assert is_text_file("image.png") is False
    assert is_text_file("doc.pdf") is False
    assert is_text_file("archive.zip") is False
    assert is_text_file("data.db") is False
    assert is_text_file("script.pyc") is False

    # Excluded exact filenames
    assert is_text_file("package-lock.json") is False
    assert is_text_file("uv.lock") is False
    assert is_text_file(".env") is False
    assert is_text_file("src/api/.envrc") is False


def test_load_system_instruction(mocker):
    # Mocking existence of the default action TOML configuration
    mock_exists = mocker.patch("os.path.exists")
    mock_exists.side_effect = lambda path: "gemini-review.toml" in path

    mock_toml_content = {
        "prompt": "Review repo !{echo $REPOSITORY} PR #!{echo $PULL_REQUEST_NUMBER} in !{echo $LANGUAGE}."
    }

    # Mock environment variable for language and persona
    mocker.patch.dict(os.environ, {"GEMINI_LANGUAGE": "English (US)", "GEMINI_PERSONA": "straight"})

    result = load_system_instruction("derailed-dash/gemini-review-action", 42, mock_toml_content)
    assert "Review repo derailed-dash/gemini-review-action PR #42 in English (US)." in result
    assert "IMPORTANT FOR INLINE CODE SUGGESTIONS" in result


def test_load_system_instruction_fallback(mocker):
    """Test load_system_instruction uses default fallback prompt with sweeping claims guidance."""
    mocker.patch.dict(os.environ, {"GEMINI_LANGUAGE": "English (UK)", "GEMINI_PERSONA": "straight"})
    result = load_system_instruction("derailed-dash/gemini-review-action", 42, {})
    assert "Do not make sweeping or universal claims" in result
    assert "IMPORTANT FOR INLINE CODE SUGGESTIONS" in result
    assert "English (UK)" in result


def test_is_core_file():
    patterns = [
        "README*",
        "DESIGN*",
        "SPEC*",
        "DEPLOYMENT*",
        "INSTALL*",
        "PRODUCT*",
        "PROD*",
        "SDD*",
        "TDD*",
        "TODO*",
        "docs/*.md",
        "*template*",
        "*shared*",
        "*util*",
        "*utils*",
        "*common*",
        "*core*",
        "*helper*",
        "*helpers*",
        "*base*",
        "pyproject.toml",
        "Cargo.toml",
        "src/*.py",
    ]
    assert is_core_file("README.md", patterns) is True
    assert is_core_file("readme.rst", patterns) is True
    assert is_core_file("DESIGN.md", patterns) is True
    assert is_core_file("design_doc.txt", patterns) is True
    assert is_core_file("spec.md", patterns) is True
    assert is_core_file("deployment.md", patterns) is True
    assert is_core_file("install.md", patterns) is True
    assert is_core_file("product_reqs.md", patterns) is True
    assert is_core_file("sdd.md", patterns) is True
    assert is_core_file("tdd_plan.md", patterns) is True
    assert is_core_file("TODO.md", patterns) is True
    assert is_core_file("docs/architecture.md", patterns) is True
    assert is_core_file("docs/nested/deep/random_notes.md", patterns) is False
    assert is_core_file("src/template.py", patterns) is True
    assert is_core_file("src/shared/types.ts", patterns) is True
    assert is_core_file("src/utils.py", patterns) is True
    assert is_core_file("src/aoc_commons.py", patterns) is True
    assert is_core_file("lib/core_engine.go", patterns) is True
    assert is_core_file("helpers/test_helper.rb", patterns) is True
    assert is_core_file("base_model.py", patterns) is True
    assert is_core_file("pyproject.toml", patterns) is True

    assert is_core_file("main.py", patterns) is False


def test_generate_file_tree():
    files = ["src/utils.py", "src/main.py", "tests/test_utils.py", "README.md"]
    expected = ".\n├── README.md\n├── src/\n│   ├── main.py\n│   └── utils.py\n└── tests/\n    └── test_utils.py"
    assert generate_file_tree(files) == expected


def test_get_all_repo_files_git_success(mocker):
    mock_run = mocker.patch("subprocess.run")
    mock_res = mocker.Mock()
    mock_res.stdout = "README.md\nsrc/main.py\nnon_existent.py\n"
    mock_run.return_value = mock_res

    # Mock os.path.exists to return True for README.md and src/main.py but False for non_existent.py
    mock_exists = mocker.patch("os.path.exists")
    mock_exists.side_effect = lambda path: path in ["README.md", "src/main.py"]

    files = get_all_repo_files()
    assert files == ["README.md", "src/main.py"]


def test_get_all_repo_files_git_fallback(mocker):
    # Mock subprocess.run to raise exception to trigger fallback
    mocker.patch("subprocess.run", side_effect=Exception("git not installed"))

    # Mock os.walk
    mocker.patch(
        "os.walk",
        return_value=[(".", ["dir1", ".git"], ["README.md", "image.png"]), ("./dir1", [], ["main.py", "non_text.zip"])],
    )

    mocker.patch("os.path.exists", return_value=True)

    files = get_all_repo_files()
    # image.png and non_text.zip should be filtered out by is_text_file
    assert sorted(files) == sorted(["README.md", "dir1/main.py"])


def test_build_prompt_full_context(mocker):
    # Setup mock files in repo
    mocker.patch("gemini_review.get_all_repo_files", return_value=["README.md", "src/utils.py"])
    mocker.patch("os.path.getsize", return_value=100)
    mocker.patch("gemini_review.get_file_content", side_effect=lambda path: f"Content of {path}")

    pr_files = [{"filename": "src/main.py", "status": "modified", "patch": "+++ diff"}]
    config = {"max_context_bytes": 500}

    prompt = build_prompt(pr_files, config)
    assert "=== Repository Context (Full Codebase) ===" in prompt
    assert "Content of README.md" in prompt
    assert "Content of src/utils.py" in prompt


def test_build_prompt_sparse_context(mocker):
    # Setup mock files in repo where size exceeds limit
    mocker.patch("gemini_review.get_all_repo_files", return_value=["README.md", "large_file.py", "src/utils.py"])
    mocker.patch("os.path.getsize", return_value=1000)  # 3 files * 1000 = 3000 bytes
    mocker.patch("gemini_review.get_file_content", side_effect=lambda path: f"Content of {path}")

    pr_files = [{"filename": "src/main.py", "status": "modified", "patch": "+++ diff"}]
    config = {
        "max_context_bytes": 500,  # threshold is 500, total is 3000 -> Sparse Context Mode
        "core_file_patterns": ["README.md"],
    }

    prompt = build_prompt(pr_files, config)
    assert "=== Repository Context (Large Codebase) ===" in prompt
    assert "--- Repository File Structure ---" in prompt
    assert "├── README.md" in prompt
    assert "--- File: README.md ---" in prompt
    assert "Content of README.md" in prompt
    assert "Content of large_file.py" not in prompt  # Not a core file content block


def test_load_config_fallback(mocker):
    mock_exists = mocker.patch("os.path.exists")
    # Simulate first path (.github/commands/gemini-review.toml) doesn't exist,
    # but second path (starter-examples/gemini-review.toml) exists.
    mock_exists.side_effect = lambda path: "starter-examples" in path

    mock_toml_content = {"max_context_bytes": 1234}
    mocker.patch("tomllib.load", return_value=mock_toml_content)
    mocker.patch("builtins.open", mocker.mock_open())

    config = load_config()
    assert config == {"max_context_bytes": 1234}


def test_load_config_invalid(mocker):
    mocker.patch("os.path.exists", return_value=True)
    # Simulate corrupted TOML
    mocker.patch("tomllib.load", side_effect=ValueError("Invalid TOML syntax"))
    mocker.patch("builtins.open", mocker.mock_open())

    config = load_config()
    assert config == {}


def test_generate_file_tree_windows_paths():
    # Mix of Windows path separators and Unix path separators
    files = ["src\\utils.py", "src/main.py", "README.md"]
    expected = ".\n├── README.md\n└── src/\n    ├── main.py\n    └── utils.py"
    assert generate_file_tree(files) == expected


def test_get_pr_files(mocker):
    mock_get = mocker.patch("requests.get")

    # Simulate paginated files list from GitHub API
    mock_res_1 = mocker.Mock()
    mock_res_1.status_code = 200
    mock_res_1.json.return_value = [{"filename": "main.py"}, {"filename": "utils.py"}]
    # GitHub pagination link header for page 1
    mock_res_1.headers = {"Link": '<https://api.github.com/...page=2>; rel="next"'}

    mock_res_2 = mocker.Mock()
    mock_res_2.status_code = 200
    mock_res_2.json.return_value = [{"filename": "README.md"}]
    mock_res_2.headers = {}

    # Empty list response to terminate the page iteration loop
    mock_res_3 = mocker.Mock()
    mock_res_3.status_code = 200
    mock_res_3.json.return_value = []
    mock_res_3.headers = {}

    mock_get.side_effect = [mock_res_1, mock_res_2, mock_res_3]

    files = get_pr_files("derailed-dash/gemini-review-action", 42, {"Authorization": "token test"})
    assert files == [{"filename": "main.py"}, {"filename": "utils.py"}, {"filename": "README.md"}]


@pytest.mark.parametrize("event_name,expected_calls", [("pull_request", 1), ("issue_comment", 2)])
def test_post_review_atomic(mocker, event_name, expected_calls):
    mock_post = mocker.patch("requests.post", return_value=mocker.Mock(status_code=200))
    review = ReviewResult(summary="Looks good", general_feedback=["Clean code"], comments=[])

    post_review(
        "derailed-dash/gemini-review-action",
        42,
        "head_sha_123",
        review,
        {"Authorization": "token test"},
        event_name=event_name,
    )

    assert mock_post.call_count == expected_calls
    assert (
        mock_post.call_args_list[0][0][0]
        == "https://api.github.com/repos/derailed-dash/gemini-review-action/pulls/42/reviews"
    )
    if event_name == "issue_comment":
        assert (
            mock_post.call_args_list[1][0][0]
            == "https://api.github.com/repos/derailed-dash/gemini-review-action/statuses/head_sha_123"
        )


@pytest.mark.parametrize("event_name,expected_calls", [("pull_request", 3), ("issue_comment", 4)])
def test_post_review_fallback(mocker, event_name, expected_calls):
    mock_res_atomic = mocker.Mock(status_code=422)
    mock_res_ok = mocker.Mock(status_code=201)
    mock_post = mocker.patch("requests.post", side_effect=[mock_res_atomic, mock_res_ok, mock_res_ok, mock_res_ok])

    review = ReviewResult(
        summary="Some bugs",
        general_feedback=["Needs fix"],
        comments=[
            {
                "path": "main.py",
                "line": 10,
                "side": "RIGHT",
                "severity": "🔴",
                "comment_text": "Fix this crash",
                "code_suggestion": "print('fixed')",
            }
        ],
    )

    post_review(
        "derailed-dash/gemini-review-action",
        42,
        "head_sha_123",
        review,
        {"Authorization": "token test"},
        event_name=event_name,
    )

    assert mock_post.call_count == expected_calls
    if event_name == "issue_comment":
        assert (
            mock_post.call_args_list[3][0][0]
            == "https://api.github.com/repos/derailed-dash/gemini-review-action/statuses/head_sha_123"
        )


@pytest.mark.parametrize("event_name,expected_calls", [("pull_request", 2), ("issue_comment", 3)])
def test_post_review_complete_failure(mocker, event_name, expected_calls):
    mock_res_fail = mocker.Mock(status_code=403, text="Forbidden")
    mock_res_status = mocker.Mock(status_code=201)
    mock_post = mocker.patch("requests.post", side_effect=[mock_res_fail, mock_res_fail, mock_res_status])
    review = ReviewResult(summary="Clean", general_feedback=[], comments=[])

    with pytest.raises(RuntimeError, match="Failed to post PR review to GitHub"):
        post_review(
            "derailed-dash/gemini-review-action",
            42,
            "head_sha_123",
            review,
            {"Authorization": "token test"},
            event_name=event_name,
        )

    assert mock_post.call_count == expected_calls
    if event_name == "issue_comment":
        status_call = mock_post.call_args_list[-1]
        assert (
            status_call[0][0] == "https://api.github.com/repos/derailed-dash/gemini-review-action/statuses/head_sha_123"
        )
        assert status_call[1]["json"]["state"] == "failure"


def test_get_valid_changed_lines():
    patch = "@@ -10,3 +10,4 @@ context\n line1\n-line2\n+added1\n+added2\n line3\n"
    # The start is 10 on RIGHT.
    # context line1: 10
    # added1: 11
    # added2: 12
    # context line3: 13
    expected = {10, 11, 12, 13}
    assert get_valid_changed_lines(patch) == expected


def test_filter_review_comments():
    text_files = [
        {"filename": "src/main.py", "patch": ("@@ -10,3 +10,4 @@ context\n line1\n-line2\n+added1\n+added2\n line3\n")},
        {"filename": "README.md", "patch": ("@@ -1,3 +1,3 @@\n # Test\n-old\n+new\n")},
    ]

    comments = [
        InlineComment(path="src/main.py", line=11, side="RIGHT", severity="🟢", comment_text="Valid comment"),
        InlineComment(
            path="src/main.py",
            line=5,
            side="RIGHT",
            severity="🟡",
            comment_text="Invalid line comment",
            code_suggestion="print('suggested')",
        ),
        InlineComment(path="invalid_file.py", line=1, side="RIGHT", severity="🔴", comment_text="Invalid path comment"),
    ]

    review = ReviewResult(summary="A summary", general_feedback=["Feedback 1"], comments=comments)

    filtered_review = filter_review_comments(review, text_files)

    # 1. Check that only the valid comment remains inline
    assert len(filtered_review.comments) == 1
    assert filtered_review.comments[0].comment_text == "Valid comment"

    # 2. Check that general feedback was updated with redirected comments
    assert len(filtered_review.general_feedback) == 4
    assert "💡 **Additional Feedback on Unmodified Lines:**" in filtered_review.general_feedback[1]
    assert any("src/main.py" in item for item in filtered_review.general_feedback[2:])
    assert any("Line 5" in item for item in filtered_review.general_feedback[2:])
    assert any("print('suggested')" in item for item in filtered_review.general_feedback[2:])
    assert any("invalid_file.py" in item for item in filtered_review.general_feedback[2:])


def test_filter_review_comments_auto_correct_suggestion_range(mocker):
    mock_file_content = "Line 1\n### Heading Line 95\n- Item Line 96\nLine 97\n"
    mocker.patch("gemini_review.utils.get_file_content", return_value=mock_file_content)

    text_files = [
        {
            "filename": "SKILL.md",
            "patch": "@@ -1,4 +1,4 @@\n Line 1\n+### Heading Line 95\n+- Item Line 96\n Line 97\n",
        }
    ]

    comment = InlineComment(
        path="SKILL.md",
        line=2,
        start_line=None,
        side="RIGHT",
        severity="🟡",
        comment_text="Insert blank line after heading",
        code_suggestion="### Heading Line 95\n\n- Item Line 96",
    )

    review = ReviewResult(summary="Summary", general_feedback=[], comments=[comment])
    filtered = filter_review_comments(review, text_files)

    assert len(filtered.comments) == 1
    assert filtered.comments[0].start_line == 2
    assert filtered.comments[0].line == 3


def test_get_google_auth_headers_api_key(mocker):
    mocker.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    headers = get_google_auth_headers()
    assert headers["X-Goog-Api-Key"] == "test-key"
    assert headers["Content-Type"] == "application/json"


def test_get_google_auth_headers_adc(mocker):
    mocker.patch.dict(os.environ, {}, clear=True)

    mock_creds = mocker.Mock()
    mock_creds.token = "fake-oauth-token"
    mocker.patch("google.auth.default", return_value=(mock_creds, "fake-project"))
    mocker.patch("google.auth.transport.requests.Request")

    headers = get_google_auth_headers()
    assert headers["Authorization"] == "Bearer fake-oauth-token"
    assert headers["Content-Type"] == "application/json"


def test_get_google_auth_headers_none(mocker):
    mocker.patch.dict(os.environ, {}, clear=True)
    mocker.patch("google.auth.default", side_effect=Exception("No credentials"))

    headers = get_google_auth_headers()
    assert headers == {}


@pytest.mark.parametrize(
    "func_name,arg,content_items,expected_text,error_code",
    [
        (
            "search_google_developer_knowledge",
            "query",
            [{"type": "text", "text": "Match 1"}, {"type": "text", "text": "Match 2"}],
            "Match 1\n\nMatch 2",
            500,
        ),
        (
            "get_google_developer_documents",
            ["documents/docs.cloud.google.com/gke"],
            [{"type": "text", "text": "Detailed setup instructions for GKE."}],
            "Detailed setup instructions for GKE.",
            404,
        ),
    ],
)
def test_google_developer_knowledge_tools(mocker, func_name, arg, content_items, expected_text, error_code):
    import gemini_review as gr

    func = getattr(gr, func_name)

    # 1. Success case
    mocker.patch("gemini_review.get_google_auth_headers", return_value={"X-Goog-Api-Key": "key"})
    mock_post = mocker.patch(
        "requests.post",
        return_value=mocker.Mock(status_code=200, json=lambda: {"result": {"content": content_items}}),
    )
    assert expected_text in func(arg)
    assert mock_post.called

    # 2. No auth case
    mocker.patch("gemini_review.get_google_auth_headers", return_value={})
    assert "Error: No API key or Application Default Credentials found" in func(arg)

    # 3. API error case
    mocker.patch("gemini_review.get_google_auth_headers", return_value={"X-Goog-Api-Key": "key"})
    mocker.patch("requests.post", return_value=mocker.Mock(status_code=error_code, text="API error"))
    assert f"Error from Google Developer Knowledge API: {error_code}" in func(arg)


@pytest.mark.parametrize(
    "dir_marker,skill_dir,meta_name,meta_desc,expected_id",
    [
        ("starter-examples", "my-skill", "My Skill", "Dummy skill", "builtin:my-skill/SKILL.md"),
        (".agents/skills", "custom-skill", "Custom Skill", "Project rules", "custom-skill/SKILL.md"),
    ],
)
def test_list_available_skills(mocker, dir_marker, skill_dir, meta_name, meta_desc, expected_id):
    mocker.patch("os.path.isdir", side_effect=lambda path: dir_marker in path or skill_dir in path)
    mocker.patch("os.listdir", return_value=[skill_dir])
    mocker.patch("os.path.isfile", side_effect=lambda path: "SKILL.md" in path)
    mocker.patch("gemini_review.parse_skill_metadata", return_value={"name": meta_name, "description": meta_desc})

    skills = list_available_skills()
    assert len(skills) == 1
    assert skills[0]["id"] == expected_id
    assert skills[0]["name"] == meta_name


@pytest.mark.parametrize(
    "skill_id,expected_text",
    [
        ("builtin:agent-aware-cli/SKILL.md", "Built-in instructions"),
        ("custom-rules.md", "Workspace instructions"),
    ],
)
def test_load_skill_instructions(mocker, skill_id, expected_text):
    mocker.patch("os.path.exists", return_value=True)
    mocker.patch("os.path.isfile", return_value=True)
    mocker.patch("builtins.open", mocker.mock_open(read_data=expected_text))

    assert load_skill_instructions(skill_id) == expected_text


def test_load_skill_instructions_path_traversal():
    content = load_skill_instructions("builtin:../../../../etc/passwd")
    assert "Error: Access denied (path traversal blocked)." in content


def test_parse_skill_metadata(mocker):

    # 1. Folder-structured skill (e.g. SKILL.md)
    mocker.patch("builtins.open", mocker.mock_open(read_data="---\nname: Specific Folder Skill\n---\n"))
    meta = parse_skill_metadata("some/folder/path/SKILL.md")
    assert meta["name"] == "Specific Folder Skill"

    # 2. File-structured skill without YAML metadata (falls back to file stem)
    mocker.patch("builtins.open", mocker.mock_open(read_data="# Heading Skill\nSome content"))
    meta = parse_skill_metadata("some/folder/path/file-based-skill.md")
    assert meta["name"] == "Heading Skill"

    # 3. Multiline frontmatter block scalar (using >-)
    yaml_multiline_block = """---
name: Multiline Block Skill
description: >-
  This is a long description
  that spans multiple lines
---
"""
    mocker.patch("builtins.open", mocker.mock_open(read_data=yaml_multiline_block))
    meta = parse_skill_metadata("some/folder/path/SKILL.md")
    assert meta["name"] == "Multiline Block Skill"
    assert meta["description"] == "This is a long description that spans multiple lines"

    # 4. Standard multiline indented append (without block scalar)
    yaml_multiline_append = """---
name: Standard Multiline Skill
description: First line
  and second line
---
"""
    mocker.patch("builtins.open", mocker.mock_open(read_data=yaml_multiline_append))
    meta = parse_skill_metadata("some/folder/path/SKILL.md")
    assert meta["name"] == "Standard Multiline Skill"
    assert meta["description"] == "First line and second line"

    # 5. Nested metadata: block between name: and description:
    yaml_nested_before = """---
name: nested-before-skill
metadata:
  version: "1.0.4"
  category: AiAndMachineLearning
description: >-
  Clean description after metadata block.
---
"""
    mocker.patch("builtins.open", mocker.mock_open(read_data=yaml_nested_before))
    meta = parse_skill_metadata("some/folder/path/SKILL.md")
    assert meta["name"] == "nested-before-skill"
    assert meta["description"] == "Clean description after metadata block."

    # 6. Nested metadata: block after multiline description:
    yaml_nested_after = """---
name: nested-after-skill
description: >-
  First part of description
  second part of description.
metadata:
  author: Google
  license: Apache-2.0
  install: "uv tool install google-agents-cli"
---
"""
    mocker.patch("builtins.open", mocker.mock_open(read_data=yaml_nested_after))
    meta = parse_skill_metadata("some/folder/path/SKILL.md")
    assert meta["name"] == "nested-after-skill"
    assert meta["description"] == "First part of description second part of description."


def test_all_bundled_starter_skills_parse_cleanly():
    """Verify all bundled starter skills parse cleanly without leaking nested metadata keys."""
    from pathlib import Path

    skills_root = Path(__file__).resolve().parent.parent / "starter-examples" / "skills"
    skill_files = sorted(skills_root.glob("*/SKILL.md"))
    assert len(skill_files) >= 25

    leaked_markers = ("author:", "license:", "version:", "uv tool install", "category:")
    for skill_md in skill_files:
        meta = parse_skill_metadata(str(skill_md))
        assert meta["name"].strip(), f"Empty name in {skill_md}"
        assert meta["description"].strip(), f"Empty description in {skill_md}"
        for marker in leaked_markers:
            assert marker not in meta["name"].lower(), f"Leaked {marker!r} into name in {skill_md}: {meta['name']}"
            assert marker not in meta["description"].lower(), (
                f"Leaked {marker!r} into description in {skill_md}: {meta['description']}"
            )


def test_load_workspace_rules_success(mocker):
    from gemini_review import load_workspace_rules

    mocker.patch("os.path.exists", side_effect=lambda path: path == "AGENTS.md")
    mocker.patch("os.path.isfile", side_effect=lambda path: path == "AGENTS.md")
    mocker.patch("builtins.open", mocker.mock_open(read_data="My Project Rules"))

    rules = load_workspace_rules()
    assert "=== Rules from AGENTS.md ===" in rules
    assert "My Project Rules" in rules


def _setup_dry_run_main(mocker, extra_env: dict[str, str] | None = None, clear_env: bool = False):
    """Configure common dry-run mocks for gemini_pr_review.main() context-caching and tool tests."""
    import sys

    env = {
        "GEMINI_API_KEY": "test-key",
        "GITHUB_REPOSITORY": "test-owner/test-repo",
        "GITHUB_EVENT_PATH": "",
    }
    if extra_env:
        env.update(extra_env)
    mocker.patch.dict(os.environ, env, clear=clear_env)
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[{"filename": "large.py", "status": "modified", "patch": "diff patch"}],
    )
    mocker.patch("gemini_review.get_all_repo_files", return_value=["other.py"])
    mocker.patch("gemini_review.get_file_content", return_value="a" * 120000)

    mock_client = mocker.Mock()
    mock_response = mocker.Mock(
        text='{"summary": "OK", "general_feedback": [], "comments": []}',
        usage_metadata=mocker.Mock(
            prompt_token_count=150000,
            candidates_token_count=100,
            total_token_count=150100,
            cached_content_token_count=145000,
        ),
    )
    mock_client.models.generate_content.return_value = mock_response
    mocker.patch("google.genai.Client", return_value=mock_client)
    mocker.patch.object(sys, "argv", ["gemini_pr_review.py"])
    return mock_client, mock_response


def test_context_caching_logic(mocker):
    """Test that context caching creates a cache on Gemini 3 when prompt is large enough."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_MODEL": "gemini-3.8-flash"})
    mock_client.caches.create.return_value = mocker.Mock(name="cachedContents/test-cache-123")
    mock_client.caches.create.return_value.name = "cachedContents/test-cache-123"

    main()

    assert mock_client.caches.create.called
    cache_cfg = mock_client.caches.create.call_args.kwargs["config"]
    assert "repo-cache-test-owner-test-repo" in cache_cfg.display_name
    assert cache_cfg.tools is not None
    assert len(cache_cfg.tools) == 1
    decl_names = [fn.name for fn in cache_cfg.tools[0].function_declarations]
    assert "list_available_skills" in decl_names
    assert "load_skill_instructions" in decl_names
    assert (
        mock_client.models.generate_content.call_args.kwargs["config"].cached_content == "cachedContents/test-cache-123"
    )


def test_build_cache_tools_converts_callables_for_developer_and_enterprise():
    """Verify build_cache_tools converts all action tools into types.Tool declarations and preserves Tool instances."""
    from gemini_review import (
        build_cache_tools,
        get_google_developer_documents,
        list_available_skills,
        load_skill_instructions,
        search_google_developer_knowledge,
    )

    action_tools = [
        list_available_skills,
        load_skill_instructions,
        search_google_developer_knowledge,
        get_google_developer_documents,
    ]
    existing_tool = types.Tool(
        function_declarations=[types.FunctionDeclaration(name="custom_tool", description="Custom tool")]
    )

    for use_vertexai in (False, True):
        built = build_cache_tools([existing_tool, *action_tools], use_vertexai=use_vertexai)
        assert built is not None
        assert len(built) == 2
        assert built[0] is existing_tool
        assert isinstance(built[1], types.Tool)
        decl_names = [fn.name for fn in (built[1].function_declarations or [])]
        assert decl_names == [
            "list_available_skills",
            "load_skill_instructions",
            "search_google_developer_knowledge",
            "get_google_developer_documents",
        ]

    assert build_cache_tools([]) is None
    assert build_cache_tools(None) is None


def test_context_caching_reuse_existing_cache(mocker):
    """Test that existing active cache is reused without calling caches.create."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    mocker.patch("gemini_review.context_cache_fingerprint", return_value="fp0123456789")
    existing_cache = mocker.Mock(
        display_name="repo-cache-test-owner-test-repo-gemini-3.8-flash-straight-fp0123456789",
        model="gemini-3.8-flash",
    )
    existing_cache.name = "cachedContents/existing-cache-456"
    mock_client.caches.list.return_value = [existing_cache]

    main()

    assert not mock_client.caches.create.called
    assert (
        mock_client.models.generate_content.call_args.kwargs["config"].cached_content
        == "cachedContents/existing-cache-456"
    )


def test_context_caching_model_mismatch_skips_cache(mocker):
    """Test that an active cache for a different model is skipped and a new cache is created."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_MODEL": "gemini-3.8-flash"})
    existing_cache = mocker.Mock(display_name="repo-cache-test-owner-test-repo", model="models/gemini-3.5-flash")
    existing_cache.name = "cachedContents/old-model-cache-789"
    mock_client.caches.list.return_value = [existing_cache]

    mock_new_cache = mocker.Mock()
    mock_new_cache.name = "cachedContents/new-model-cache-101"
    mock_client.caches.create.return_value = mock_new_cache

    main()

    assert mock_client.caches.create.called
    create_call_args = mock_client.caches.create.call_args
    assert create_call_args.kwargs["model"] == "gemini-3.8-flash"
    assert "repo-cache-test-owner-test-repo-gemini-3.8-flash" in create_call_args.kwargs["config"].display_name
    assert (
        mock_client.models.generate_content.call_args.kwargs["config"].cached_content
        == "cachedContents/new-model-cache-101"
    )


def test_context_caching_persona_mismatch_skips_cache(mocker):
    """Test that an active cache for a different persona is skipped and a fresh persona cache created."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "rick"}, clear_env=True
    )
    mocker.patch("gemini_review.context_cache_fingerprint", return_value="fp0123456789")
    existing_cache = mocker.Mock(
        display_name="repo-cache-test-owner-test-repo-gemini-3.8-flash-dazbo-fp0123456789",
        model="gemini-3.8-flash",
    )
    existing_cache.name = "cachedContents/old-dazbo-cache-123"
    mock_client.caches.list.return_value = [existing_cache]

    mock_new_cache = mocker.Mock()
    mock_new_cache.name = "cachedContents/new-rick-cache-789"
    mock_client.caches.create.return_value = mock_new_cache

    main()

    assert mock_client.caches.create.called
    create_call_args = mock_client.caches.create.call_args
    assert (
        create_call_args.kwargs["config"].display_name
        == "repo-cache-test-owner-test-repo-gemini-3.8-flash-rick-fp0123456789"
    )
    assert (
        mock_client.models.generate_content.call_args.kwargs["config"].cached_content
        == "cachedContents/new-rick-cache-789"
    )


def _created_cache_name(mocker, mock_client) -> str:
    """Run main() once with no live caches and return the display name of the cache it created."""
    from gemini_pr_review import main

    mock_client.caches.list.return_value = []
    created = mocker.Mock()
    created.name = "cachedContents/first-run"
    mock_client.caches.create.return_value = created
    main()
    display_name = mock_client.caches.create.call_args.kwargs["config"].display_name
    mock_client.caches.create.reset_mock()
    return display_name


def _live_cache(mocker, display_name: str, model: str = "gemini-3.8-flash"):
    cache = mocker.Mock(display_name=display_name, model=model)
    cache.name = "cachedContents/first-run"
    return cache


def test_context_caching_reuses_cache_for_identical_context(mocker):
    """A second run with the same instruction and context reuses the first run's cache."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    display_name = _created_cache_name(mocker, mock_client)
    mock_client.caches.list.return_value = [_live_cache(mocker, display_name)]

    main()

    assert not mock_client.caches.create.called
    assert mock_client.models.generate_content.call_args.kwargs["config"].cached_content == "cachedContents/first-run"


def test_context_caching_different_context_skips_cache(mocker):
    """A PR whose selected context differs must not be reviewed against another PR's cached files."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    first_name = _created_cache_name(mocker, mock_client)
    mock_client.caches.list.return_value = [_live_cache(mocker, first_name)]
    mocker.patch("gemini_review.get_file_content", return_value="b" * 120000)

    main()

    assert mock_client.caches.create.called
    assert mock_client.caches.create.call_args.kwargs["config"].display_name != first_name


def test_context_caching_different_instructions_skips_cache(mocker):
    """A job with different review instructions must not reuse another job's cached system instruction."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    first_name = _created_cache_name(mocker, mock_client)
    mock_client.caches.list.return_value = [_live_cache(mocker, first_name)]
    mocker.patch(
        "gemini_review.load_custom_instructions", return_value="Security review only. Report only exploitable issues."
    )

    main()

    assert mock_client.caches.create.called
    assert "Security review only" in mock_client.caches.create.call_args.kwargs["config"].system_instruction
    assert mock_client.caches.create.call_args.kwargs["config"].display_name != first_name


def test_context_caching_ignores_unhashed_legacy_cache(mocker):
    """A live cache named by an earlier release (no fingerprint) is never reused."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    mock_client.caches.list.return_value = [
        _live_cache(mocker, "repo-cache-test-owner-test-repo-gemini-3.8-flash-straight")
    ]
    created = mocker.Mock()
    created.name = "cachedContents/fresh"
    mock_client.caches.create.return_value = created

    main()

    assert mock_client.caches.create.called


def test_context_cache_fingerprint():
    """The fingerprint is stable for identical inputs and changes with the instruction or any content part."""
    from gemini_review import context_cache_fingerprint

    base = context_cache_fingerprint("instruction", "context")
    assert base == context_cache_fingerprint("instruction", "context")
    assert len(base) == 12
    assert base != context_cache_fingerprint("other instruction", "context")
    assert base != context_cache_fingerprint("instruction", "other context")
    assert context_cache_fingerprint(None, "context") == context_cache_fingerprint("", "context")
    # Boundaries between parts count: moving text from one part to the next is a different cache.
    assert context_cache_fingerprint("i", ["ab", "c"]) != context_cache_fingerprint("i", ["a", "bc"])

    part_a = types.Part.from_bytes(data=b"image-a", mime_type="image/png")
    part_b = types.Part.from_bytes(data=b"image-b", mime_type="image/png")
    assert context_cache_fingerprint("i", ["ctx", part_a]) != context_cache_fingerprint("i", ["ctx", part_b])
    assert context_cache_fingerprint("i", ["ctx", part_a]) == context_cache_fingerprint("i", ["ctx", part_a])


def test_context_caching_generate_content_fallback(mocker):
    """Test that if generate_content with cached_content fails, it falls back to direct context."""
    from gemini_pr_review import main

    mock_client, mock_response = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    mocker.patch("gemini_review.context_cache_fingerprint", return_value="fp0123456789")
    existing_cache = mocker.Mock(
        display_name="repo-cache-test-owner-test-repo-gemini-3.8-flash-straight-fp0123456789",
        model="gemini-3.8-flash",
    )
    existing_cache.name = "cachedContents/invalid-cache-999"
    mock_client.caches.list.return_value = [existing_cache]
    mock_client.models.generate_content.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: Model mismatch or invalid cache handle"),
        mock_response,
    ]

    main()

    assert mock_client.models.generate_content.call_count == 2
    first_call_args, second_call_args = mock_client.models.generate_content.call_args_list
    assert first_call_args.kwargs["config"].cached_content == "cachedContents/invalid-cache-999"
    assert second_call_args.kwargs["config"].cached_content is None


@pytest.mark.parametrize(
    "extra_env",
    [{}, {"GEMINI_MODEL": "publishers/google/models/gemini-4-argon"}],
)
def test_gemini_4_skips_explicit_context_caching(mocker, capsys, extra_env):
    """Gemini 4 models use implicit prefix caching and must skip caches.list() and caches.create()."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(mocker, extra_env, clear_env=True)

    main()

    assert not mock_client.caches.list.called
    assert not mock_client.caches.create.called
    gen_config = mock_client.models.generate_content.call_args.kwargs["config"]
    assert gen_config.cached_content is None
    assert "Skipping explicit context cache creation" in capsys.readouterr().err


def _flatten_content_texts(sent_contents):
    """Collect all text strings across str, list, or list[types.Content] payloads."""
    if isinstance(sent_contents, str):
        return sent_contents
    texts = []
    for item in sent_contents:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, types.Content):
            for part in item.parts or ():
                if getattr(part, "text", None):
                    texts.append(part.text)
        elif getattr(item, "text", None):
            texts.append(item.text)
    return "\n".join(texts)


def _extract_binary_parts(sent_contents):
    """Collect all non-text types.Part instances (with inline_data/file_data) from request contents."""
    parts = []
    if isinstance(sent_contents, str):
        return parts
    for item in sent_contents:
        if isinstance(item, types.Content):
            for part in item.parts or ():
                if getattr(part, "inline_data", None) is not None or getattr(part, "file_data", None) is not None:
                    parts.append(part)
        elif isinstance(item, types.Part):
            if getattr(item, "inline_data", None) is not None or getattr(item, "file_data", None) is not None:
                parts.append(item)
    return parts


def test_uncached_prompt_places_codebase_context_before_dynamic_diff(mocker):
    """Uncached prompts isolate static codebase_context in Turn 0 ahead of dynamic PR diff in Turn 2."""
    from gemini_pr_review import BASELINE_CONTEXT_ACK, main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_MODEL": "gemini-4-hydrogen"}, clear_env=True)
    mocker.patch("gemini_review.build_codebase_context", return_value="STATIC_REPO_CONTEXT_MARKER")

    main()

    sent_contents = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert isinstance(sent_contents, list)
    assert len(sent_contents) == 3
    assert sent_contents[0].role == "user"
    assert sent_contents[1].role == "model"
    assert sent_contents[1].parts[0].text == BASELINE_CONTEXT_ACK
    assert sent_contents[2].role == "user"
    assert "STATIC_REPO_CONTEXT_MARKER" in (sent_contents[0].parts[0].text or "")
    turn2_text = sent_contents[2].parts[0].text or ""
    assert "large.py" in turn2_text
    assert "Pull Request Number" in turn2_text


def test_uncached_multimodal_places_static_images_before_dynamic_diff(mocker):
    """Uncached multimodal requests isolate static context + images in Turn 0 and dynamic diff in Turn 2."""
    from gemini_pr_review import BASELINE_CONTEXT_ACK, main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_MODEL": "gemini-4-hydrogen"}, clear_env=True)
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {"filename": "large.py", "status": "modified", "patch": "diff patch"},
            {"filename": "assets/demo.png", "status": "modified"},
        ],
    )
    static_part = types.Part.from_bytes(data=b"static-png", mime_type="image/png")
    diff_part = types.Part.from_bytes(data=b"diff-png", mime_type="image/png")

    def _fake_build_ctx(*args, multimodal_parts=None, **kwargs):
        if multimodal_parts is not None:
            multimodal_parts.extend(["Static Image Label", static_part])
        return "STATIC_REPO_CONTEXT_MARKER"

    mocker.patch("gemini_review.build_codebase_context", side_effect=_fake_build_ctx)
    mocker.patch(
        "gemini_review.build_visual_diff_parts",
        return_value=("VISUAL_DIFF_SUMMARY", ["Visual Diff Label", diff_part]),
    )

    main()

    sent_contents = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert isinstance(sent_contents, list)
    assert len(sent_contents) == 3
    assert [c.role for c in sent_contents] == ["user", "model", "user"]
    turn0_parts = sent_contents[0].parts
    turn1_parts = sent_contents[1].parts
    turn2_parts = sent_contents[2].parts

    assert turn0_parts[0].text == "STATIC_REPO_CONTEXT_MARKER"
    assert [p.text for p in turn0_parts if getattr(p, "text", None)] == [
        "STATIC_REPO_CONTEXT_MARKER",
        "Static Image Label",
    ]
    assert turn0_parts.index(static_part) == 2
    assert turn1_parts[0].text == BASELINE_CONTEXT_ACK

    assert "large.py" in (turn2_parts[0].text or "")
    assert "VISUAL_DIFF_SUMMARY" in (turn2_parts[0].text or "")
    assert turn2_parts[1].text == "Visual Diff Label"
    assert turn2_parts[2] is diff_part


def test_normalize_model_name():
    """Test model name normalisation across various SDK and Vertex AI format strings."""
    from gemini_review import _normalize_model_name

    assert _normalize_model_name(None) == ""
    assert _normalize_model_name("") == ""
    assert _normalize_model_name("gemini-3.5-flash") == "gemini-3.5-flash"
    assert _normalize_model_name("models/gemini-3.5-flash") == "gemini-3.5-flash"
    assert _normalize_model_name("publishers/google/models/gemini-3.5-flash") == "gemini-3.5-flash"
    assert _normalize_model_name("  MODELS/GEMINI-3.7-FLASH  ") == "gemini-3.7-flash"


def test_get_pr_comments(mocker):
    """Test fetching PR review comments and issue comments from GitHub API."""
    mock_get = mocker.patch("requests.get")

    mock_review_response = mocker.Mock()
    mock_review_response.status_code = 200
    mock_review_response.json.return_value = [{"id": 101, "body": "Review comment"}]

    mock_issue_response = mocker.Mock()
    mock_issue_response.status_code = 200
    mock_issue_response.json.return_value = [{"id": 201, "body": "Issue comment"}]

    mock_get.side_effect = [mock_review_response, mock_issue_response]

    review_comments, issue_comments = get_pr_comments("owner/repo", 42, {"Authorization": "token abc"}, timeout=10)

    assert len(review_comments) == 1
    assert review_comments[0]["id"] == 101
    assert len(issue_comments) == 1
    assert issue_comments[0]["id"] == 201
    assert mock_get.call_count == 2


def test_get_pr_comments_pagination(mocker):
    """Test get_pr_comments paginating across multiple pages."""
    mock_get = mocker.patch("requests.get")

    page1_reviews = [{"id": i} for i in range(100)]
    page2_reviews = [{"id": 101}]

    res_review_p1 = mocker.Mock(status_code=200, json=lambda: page1_reviews)
    res_review_p2 = mocker.Mock(status_code=200, json=lambda: page2_reviews)
    res_issue_p1 = mocker.Mock(status_code=200, json=lambda: [{"id": 500}])

    mock_get.side_effect = [res_review_p1, res_review_p2, res_issue_p1]

    reviews, issues = get_pr_comments("owner/repo", 42, {}, timeout=10)

    assert len(reviews) == 101
    assert len(issues) == 1
    assert mock_get.call_count == 3


def test_get_pr_comments_error_handling(mocker):
    """Test get_pr_comments handling API failure gracefully."""
    mock_get = mocker.patch("requests.get")
    mock_get.side_effect = Exception("Network timeout")

    review_comments, issue_comments = get_pr_comments("owner/repo", 42, {}, timeout=10)

    assert review_comments == []
    assert issue_comments == []


def test_format_pr_comment_history():
    """Test thread grouping and string formatting of PR comments."""
    review_comments = [
        {
            "id": 1,
            "path": "src/main.py",
            "line": 42,
            "user": {"login": "gemini-bot"},
            "body": "Consider adding error handling here.",
        },
        {
            "id": 2,
            "in_reply_to_id": 1,
            "path": "src/main.py",
            "line": 42,
            "user": {"login": "dazbo"},
            "body": "Error is handled by caller function.",
        },
    ]

    issue_comments = [
        {
            "id": 10,
            "user": {"login": "dazbo"},
            "body": "PR updated with new tests.",
            "created_at": "2026-07-23T12:00:00Z",
        }
    ]

    formatted = format_pr_comment_history(review_comments, issue_comments)

    assert "=== Prior PR Discussion & Review Threads ===" in formatted
    assert "Thread on `src/main.py` (Line 42)" in formatted
    assert "- [gemini-bot]: Consider adding error handling here." in formatted
    assert "└─ [dazbo]: Error is handled by caller function." in formatted
    assert "--- General PR Conversation Comments ---" in formatted
    assert "• [dazbo] (2026-07-23): PR updated with new tests." in formatted


def test_count_text_tokens(mocker):
    """Test token counting helper function with SDK mock and fallback."""
    mock_client = mocker.Mock()
    mock_client.models.count_tokens.return_value = mocker.Mock(total_tokens=150)

    # With SDK support
    count = count_text_tokens(mock_client, DEFAULT_MODEL, "Hello world! " * 50)
    assert count == 150

    # Fallback heuristic when client is None
    fallback_count = count_text_tokens(None, DEFAULT_MODEL, "Hello world!")
    assert fallback_count == len("Hello world!") // 4


def test_build_prompt_with_comment_history(mocker):
    """Test build_prompt includes comment_history when provided."""
    mocker.patch("gemini_review.is_text_file", return_value=True)
    mocker.patch("gemini_review.get_file_content", return_value="def main(): pass")
    mocker.patch("gemini_review.build_codebase_context", return_value="")

    files = [{"filename": "main.py", "status": "modified", "patch": "@@ -1 +1 @@\n+def main(): pass"}]
    comment_history = "=== Prior PR Discussion & Review Threads ===\n[dazbo]: Handled upstream."

    prompt = build_prompt(files, {}, comment_history=comment_history)

    assert "=== File: main.py ===" in prompt
    assert "=== Prior PR Discussion & Review Threads ===" in prompt
    assert "[dazbo]: Handled upstream." in prompt


def test_post_review_with_resolved_items(mocker):
    """Test post_review formats resolved_items section into review body."""
    mock_post = mocker.patch("requests.post")
    mock_post.return_value = mocker.Mock(status_code=200)

    review = ReviewResult(
        summary="PR LGTM",
        resolved_items=["Added null check in main.py", "Updated docstrings"],
        general_feedback=["Good tests"],
        comments=[],
    )

    post_review("owner/repo", 42, "head_sha", review, {"Authorization": "token abc"})

    assert mock_post.call_count == 1
    posted_payload = mock_post.call_args[1]["json"]
    body = posted_payload["body"]

    assert "## 📋 Review Summary" in body
    assert "### ✅ Resolved Items from Prior Reviews" in body
    assert "- Added null check in main.py" in body
    assert "- Updated docstrings" in body
    assert "## 🔍 General Feedback" in body


def test_post_review_with_usage_metadata(mocker):
    """Test post_review formats collapsible token usage details when usage_metadata is provided."""
    mock_post = mocker.patch("requests.post")
    mock_post.return_value = mocker.Mock(status_code=200)

    review = ReviewResult(
        summary="PR LGTM",
        general_feedback=[],
        comments=[],
    )

    usage_metadata = {
        "prompt_tokens": 1000,
        "cached_tokens": 800,
        "fresh_tokens": 150,
        "comment_history_tokens": 50,
        "candidates_tokens": 100,
        "total_tokens": 1100,
        "cache_percentage": 80.0,
    }

    post_review("owner/repo", 42, "head_sha", review, {"Authorization": "token abc"}, usage_metadata=usage_metadata)

    assert mock_post.call_count == 1
    posted_payload = mock_post.call_args[1]["json"]
    body = posted_payload["body"]

    assert "<details>" in body
    assert "<summary>📊 Token Usage & Cost Efficiency</summary>" in body
    assert "| **Input Tokens (uncached)** | 150 |" in body
    assert "| **Input Tokens (cached)** | 800 (⚡ 80.0% cached) |" in body
    assert "| **PR Comments History Tokens** | 50 |" in body
    assert "| **Output Tokens** | 100 |" in body
    assert "| **Total Session Tokens** | **1,100** |" in body


def test_post_review_shows_zero_cached_tokens_row(mocker):
    """Test post_review still displays Input Tokens (cached) as 0 when there are no cache hits."""
    mock_post = mocker.patch("requests.post")
    mock_post.return_value = mocker.Mock(status_code=200)

    review = ReviewResult(
        summary="PR LGTM",
        general_feedback=[],
        comments=[],
    )

    usage_metadata = {
        "prompt_tokens": 280451,
        "fresh_tokens": 278603,
        "cached_tokens": 0,
        "candidates_tokens": 526,
        "thoughts_tokens": 1322,
        "total_tokens": 280451,
        "cache_percentage": 0.0,
        "model": "gemini-4-hydrogen",
    }

    post_review("owner/repo", 42, "head_sha", review, {"Authorization": "token abc"}, usage_metadata=usage_metadata)

    assert mock_post.call_count == 1
    body = mock_post.call_args[1]["json"]["body"]

    assert "| **Input Tokens (uncached)** | 278,603 |" in body
    assert "| **Input Tokens (cached)** | 0 |" in body
    assert "⚡" not in body
    assert "| **Cost (cached input)** |" not in body


# --- Personas Feature Tests ---


def test_get_persona_prompt_straight():
    """Test get_persona_prompt returns empty string for straight/default/empty personas."""
    from gemini_review import get_persona_prompt

    assert get_persona_prompt(None) == ""
    assert get_persona_prompt("") == ""
    assert get_persona_prompt("straight") == ""
    assert get_persona_prompt("Straight") == ""
    assert get_persona_prompt("default") == ""
    assert get_persona_prompt("none") == ""


@pytest.mark.parametrize(
    "persona,expected_header,expected_phrases,aliases",
    [
        ("dazbo", "## Mandatory Persona Directive: Dazbo", ["exasperation", "sarcasm"], ["  DAZBO  "]),
        (
            "palpatine",
            "## Mandatory Persona Directive: Emperor Palpatine",
            ["execute order 66", "unlimited power!", "dark side"],
            ["Palpatine"],
        ),
        (
            "rick",
            "## Mandatory Persona Directive: Rick Sanchez",
            ["wubba lubba dub-dub!", "jerry-"],
            ["Rick", "rick_sanchez"],
        ),
    ],
)
def test_get_persona_prompt_overlays(persona, expected_header, expected_phrases, aliases):
    """Test get_persona_prompt returns expected persona overlay directives and handles aliases."""
    from gemini_review import get_persona_prompt

    prompt = get_persona_prompt(persona)
    assert expected_header in prompt
    for phrase in expected_phrases:
        assert phrase in prompt.lower()
    for alias in aliases:
        assert get_persona_prompt(alias) == prompt


def test_get_persona_prompt_unknown(capsys):
    """Test get_persona_prompt prints warning and falls back to straight for unknown personas."""
    from gemini_review import get_persona_prompt

    prompt = get_persona_prompt("invalid_persona")
    assert prompt == ""

    captured = capsys.readouterr()
    assert "Warning: Unknown reviewer persona 'invalid_persona'" in captured.err


def test_resolve_persona_name(mocker):
    """Test resolve_persona_name environment and configuration precedence."""
    from gemini_review import resolve_persona_name

    # Default fallback
    mocker.patch.dict(os.environ, {}, clear=True)
    assert resolve_persona_name({}) == "straight"

    # From config
    assert resolve_persona_name({"persona": "dazbo"}) == "dazbo"

    # Environment variable overrides config
    mocker.patch.dict(os.environ, {"GEMINI_PERSONA": "palpatine"})
    assert resolve_persona_name({"persona": "dazbo"}) == "palpatine"


def test_load_system_instruction_with_persona(mocker):
    """Test load_system_instruction appends persona prompt overlays correctly."""
    from gemini_review import load_system_instruction

    mocker.patch.dict(os.environ, {"GEMINI_PERSONA": "dazbo"})
    config = {"prompt": "You are a review bot."}

    instruction = load_system_instruction("owner/repo", 1, config)
    assert "You are a review bot." in instruction
    assert "## Mandatory Persona Directive: Dazbo" in instruction


# --- Line Number Formatting & Multi-Line Comment Tests ---


def test_format_file_content_with_line_numbers():
    content = "first line\nsecond line\nthird line"
    formatted = format_file_content_with_line_numbers(content)
    lines = formatted.splitlines()
    assert len(lines) == 3
    assert "   1 | first line" in lines[0]
    assert "   2 | second line" in lines[1]
    assert "   3 | third line" in lines[2]


def test_format_diff_patch_with_line_numbers():
    patch = "@@ -10,3 +20,4 @@\n context line\n-old line\n+new line 1\n+new line 2\n"
    formatted = format_diff_patch_with_line_numbers(patch)
    assert "@@ -10,3 +20,4 @@" in formatted
    assert "   20   | context line" in formatted
    assert "   11 - | old line" in formatted
    assert "   21 + | new line 1" in formatted
    assert "   22 + | new line 2" in formatted


def test_get_valid_diff_lines():
    patch = "@@ -10,3 +20,4 @@\n context line\n-old line\n+new line 1\n+new line 2\n"
    right_lines, left_lines = get_valid_diff_lines(patch)
    assert right_lines == {20, 21, 22}
    assert left_lines == {10, 11}


def test_filter_review_comments_multiline_and_left_side():
    text_files = [
        {
            "filename": "src/main.py",
            "patch": "@@ -10,3 +20,4 @@\n context line\n-old line\n+new line 1\n+new line 2\n",
        }
    ]

    comments = [
        InlineComment(
            path="src/main.py",
            start_line=20,
            line=22,
            side="RIGHT",
            severity="🟢",
            comment_text="Valid multi-line comment",
        ),
        InlineComment(
            path="src/main.py",
            line=11,
            side="LEFT",
            severity="🔴",
            comment_text="Valid left side deletion comment",
        ),
        InlineComment(
            path="src/main.py",
            start_line=5,
            line=20,
            side="RIGHT",
            severity="🟠",
            comment_text="start_line outside diff hunk",
        ),
    ]

    review = ReviewResult(summary="Test", general_feedback=[], comments=comments)
    filtered = filter_review_comments(review, text_files)

    assert len(filtered.comments) == 3
    # 1. Multi-line comment retained
    assert filtered.comments[0].start_line == 20
    assert filtered.comments[0].line == 22

    # 2. LEFT side comment retained
    assert filtered.comments[1].side == "LEFT"
    assert filtered.comments[1].line == 11

    # 3. start_line outside diff hunk (5 not in {20, 21, 22}) resets start_line to None
    assert filtered.comments[2].start_line is None
    assert filtered.comments[2].line == 20


def test_post_review_multiline_payload(mocker):
    mock_post = mocker.patch("requests.post")
    mock_res = mocker.Mock()
    mock_res.status_code = 200
    mock_post.return_value = mock_res

    review = ReviewResult(
        summary="Looks good",
        general_feedback=[],
        comments=[
            InlineComment(
                path="main.py",
                start_line=10,
                line=15,
                side="RIGHT",
                severity="🟢",
                comment_text="Multi-line refactor",
                code_suggestion="new_code()",
            )
        ],
    )

    post_review("owner/repo", 1, "sha", review, {"Authorization": "token test"})

    assert mock_post.call_count == 1
    payload = mock_post.call_args[1]["json"]
    assert len(payload["comments"]) == 1
    assert payload["comments"][0]["start_line"] == 10
    assert payload["comments"][0]["start_side"] == "RIGHT"
    assert payload["comments"][0]["line"] == 15


def test_extract_response_text_or_raise_success(mocker):
    mock_response = mocker.Mock()
    mock_response.text = '{"summary": "All good"}'
    assert extract_response_text_or_raise(mock_response) == '{"summary": "All good"}'


def test_extract_response_text_or_raise_none_with_candidates(mocker):
    mock_candidate = mocker.Mock()
    mock_candidate.finish_reason = "SAFETY"
    mock_candidate.finish_message = "Blocked due to safety settings"
    mock_candidate.safety_ratings = [{"category": "HARM", "probability": "HIGH"}]

    mock_response = mocker.Mock()
    mock_response.text = None
    mock_response.candidates = [mock_candidate]
    mock_response.function_calls = None
    mock_response.prompt_feedback = None

    with pytest.raises(RuntimeError) as exc_info:
        extract_response_text_or_raise(mock_response)

    assert "finish_reason=SAFETY" in str(exc_info.value)
    assert "Blocked due to safety settings" in str(exc_info.value)


def test_extract_response_text_or_raise_none_with_function_calls(mocker):
    mock_response = mocker.Mock()
    mock_response.text = None
    mock_response.candidates = []
    mock_response.function_calls = [{"name": "search_google_developer_knowledge"}]
    mock_response.prompt_feedback = None

    with pytest.raises(RuntimeError) as exc_info:
        extract_response_text_or_raise(mock_response)

    assert "Model emitted function call(s)" in str(exc_info.value)


def test_extract_response_text_or_raise_property_getter_exception(mocker):
    mock_response = mocker.Mock()
    type(mock_response).text = property(mocker.Mock(side_effect=ValueError("Response candidate was blocked")))
    mock_response.candidates = []
    mock_response.function_calls = None
    mock_response.prompt_feedback = None

    with pytest.raises(RuntimeError) as exc_info:
        extract_response_text_or_raise(mock_response)

    assert "Gemini model returned empty or non-text response" in str(exc_info.value)


def test_post_commit_status(mocker, monkeypatch):
    mock_post = mocker.patch("requests.post")
    mock_res = mocker.Mock()
    mock_res.status_code = 201
    mock_post.return_value = mock_res

    monkeypatch.delenv("GITHUB_WORKFLOW", raising=False)
    post_commit_status("owner/repo", "sha123456", "success", "All good", {"Authorization": "token test"})

    mock_post.assert_called_once()
    args, kwargs = mock_post.call_args
    assert args[0] == "https://api.github.com/repos/owner/repo/statuses/sha123456"
    assert kwargs["json"]["state"] == "success"
    assert kwargs["json"]["description"] == "All good"
    assert kwargs["json"]["context"] == "Gemini Code Review / review"


def test_post_commit_status_custom_workflow_and_context(mocker, monkeypatch):
    mock_post = mocker.patch("requests.post")
    mock_res = mocker.Mock()
    mock_res.status_code = 201
    mock_post.return_value = mock_res

    monkeypatch.setenv("GITHUB_WORKFLOW", "🔎 Dazbo's Gemini Code Review")
    post_commit_status("owner/repo", "sha123456", "success", "All good", {"Authorization": "token test"})

    args, kwargs = mock_post.call_args
    assert kwargs["json"]["context"] == "🔎 Dazbo's Gemini Code Review / review"

    # With explicit context override
    post_commit_status(
        "owner/repo",
        "sha123456",
        "success",
        "All good",
        {"Authorization": "token test"},
        context="Custom Context",
    )
    args, kwargs = mock_post.call_args
    assert kwargs["json"]["context"] == "Custom Context"


@pytest.mark.parametrize(
    ("commit_json", "expected"),
    [
        (
            {
                "committer": {"login": "web-flow"},
                "commit": {
                    "committer": {"email": "noreply@github.com"},
                    "message": "Update SKILL.md\n\nCo-authored-by: github-actions[bot] <bot@users.noreply.github.com>",
                },
            },
            True,
        ),
        (
            {
                "committer": {"login": "derailed-dash"},
                "commit": {
                    "committer": {"email": "dazbo@example.com"},
                    "message": "Manual developer commit",
                },
            },
            False,
        ),
    ],
)
def test_is_inline_suggestion_commit(mocker, commit_json, expected):
    mock_get = mocker.patch("requests.get")
    mock_get.return_value = mocker.Mock(status_code=200, json=lambda: commit_json)
    assert is_inline_suggestion_commit("owner/repo", "sha123", {"Authorization": "token test"}) is expected


def test_sanitize_code_suggestion():
    # None or empty
    assert sanitize_code_suggestion(None) is None
    assert sanitize_code_suggestion("   ") is None

    # Line number pipe prefixes (the exact bug case)
    dirty = "105 | 3. For any newly relocated skill:\n106 |     - Prompt the user\n107 |     - Insert the skill"
    clean = "3. For any newly relocated skill:\n    - Prompt the user\n    - Insert the skill"
    assert sanitize_code_suggestion(dirty) == clean

    # Diff annotated line numbers
    dirty_diff = "  105 + |     - Prompt the user\n  106 + |     - Insert the skill"
    clean_diff = "    - Prompt the user\n    - Insert the skill"
    assert sanitize_code_suggestion(dirty_diff) == clean_diff

    # Colon line numbers or L-prefixes
    dirty_colon = "L105: return True\nL106: return False"
    clean_colon = "return True\nreturn False"
    assert sanitize_code_suggestion(dirty_colon) == clean_colon

    # Outer markdown code block fences
    fenced = "```suggestion\ndef foo():\n    pass\n```"
    assert sanitize_code_suggestion(fenced) == "def foo():\n    pass"

    # Untouched valid code (including dict keys with integer labels like '105: "foo"')
    valid_code = "def bar():\n    d = {105: 'foo'}\n    return 42"
    assert sanitize_code_suggestion(valid_code) == valid_code

    dict_key_line = "105: 'foo'"
    assert sanitize_code_suggestion(dict_key_line) == dict_key_line


def test_filter_review_comments_sanitizes_line_prefixes(mocker):
    mock_file_content = (
        "Dummy\n" * 104
    ) + "3. For any newly relocated skill:\n    - Prompt the user\n    - Insert the skill\nLine 108\n"
    mocker.patch("gemini_review.utils.get_file_content", return_value=mock_file_content)

    text_files = [
        {
            "filename": "SKILL.md",
            "patch": (
                "@@ -104,5 +104,5 @@\n Line 104\n+3. For any newly relocated skill:\n+    - Prompt the"
                " user\n+    - Insert the skill\n Line 108\n"
            ),
        }
    ]

    comment = InlineComment(
        path="SKILL.md",
        line=105,
        start_line=None,
        side="RIGHT",
        severity="🟡",
        comment_text="Fix indentation",
        code_suggestion=(
            "105 | 3. For any newly relocated skill:\n106 |     - Prompt the user\n107 |     - Insert the skill"
        ),
    )

    review = ReviewResult(summary="Summary", general_feedback=[], comments=[comment])
    filtered = filter_review_comments(review, text_files)

    assert len(filtered.comments) == 1
    c = filtered.comments[0]
    assert c.code_suggestion == "3. For any newly relocated skill:\n    - Prompt the user\n    - Insert the skill"
    assert c.start_line == 105
    assert c.line == 107


def test_filter_review_comments_auto_aligns_indentation(mocker):
    mock_file_content = ("Dummy\n" * 257) + "    prefix_pattern = re.compile(r'old')\nLine 259\n"
    mocker.patch("gemini_review.utils.get_file_content", return_value=mock_file_content)

    text_files = [
        {
            "filename": "utils.py",
            "patch": "@@ -257,3 +257,3 @@\n Dummy\n+    prefix_pattern = re.compile(r'old')\n Line 259\n",
        }
    ]

    comment = InlineComment(
        path="utils.py",
        line=258,
        start_line=None,
        side="RIGHT",
        severity="🟡",
        comment_text="Refine regex pattern",
        code_suggestion="prefix_pattern = re.compile(r'new')",
    )

    review = ReviewResult(summary="Summary", general_feedback=[], comments=[comment])
    filtered = filter_review_comments(review, text_files)

    assert len(filtered.comments) == 1
    assert filtered.comments[0].code_suggestion == "    prefix_pattern = re.compile(r'new')"


def test_auto_align_suggestion_indentation_deep_nesting(mocker):
    # Target line at line 10 has 12 spaces of indentation
    mock_file_content = ("Line\n" * 9) + "            deeply_nested_func(a, b)\nLine 11\n"
    mocker.patch("gemini_review.utils.get_file_content", return_value=mock_file_content)

    text_files = [
        {
            "filename": "deep.py",
            "patch": "@@ -9,3 +9,3 @@\n Line\n+            deeply_nested_func(a, b)\n Line 11\n",
        }
    ]

    # Case 1: 0 spaces base in suggestion -> shifted by 12 spaces
    comment_0 = InlineComment(
        path="deep.py",
        line=10,
        start_line=None,
        side="RIGHT",
        severity="🟡",
        comment_text="Refactor",
        code_suggestion="deeply_nested_func(a, b,\n    c=1)",
    )
    review_0 = filter_review_comments(ReviewResult(summary="S", general_feedback=[], comments=[comment_0]), text_files)
    assert review_0.comments[0].code_suggestion == "            deeply_nested_func(a, b,\n                c=1)"

    s_input = (" " * 4) + "deeply_nested_func(a, b,\n" + (" " * 8) + "c=1)"
    expected = (" " * 12) + "deeply_nested_func(a, b,\n" + (" " * 16) + "c=1)"
    comment_4 = InlineComment(
        path="deep.py",
        line=10,
        start_line=None,
        side="RIGHT",
        severity="🟡",
        comment_text="Refactor",
        code_suggestion=s_input,
    )
    review_4 = filter_review_comments(ReviewResult(summary="S", general_feedback=[], comments=[comment_4]), text_files)
    assert review_4.comments[0].code_suggestion == expected


def test_auto_align_suggestion_indentation_tabs(mocker):
    # Target line at line 5 has 2 tabs of indentation
    mock_file_content = ("Line\n" * 4) + "\t\tfunc()\nLine 6\n"
    mocker.patch("gemini_review.utils.get_file_content", return_value=mock_file_content)

    text_files = [
        {
            "filename": "tabs.go",
            "patch": "@@ -4,3 +4,3 @@\n Line\n+\t\tfunc()\n Line 6\n",
        }
    ]

    comment = InlineComment(
        path="tabs.go",
        line=5,
        start_line=None,
        side="RIGHT",
        severity="🟡",
        comment_text="Refactor Go",
        code_suggestion="func()\n\tmore()",
    )
    review = filter_review_comments(ReviewResult(summary="S", general_feedback=[], comments=[comment]), text_files)
    assert review.comments[0].code_suggestion == "\t\tfunc()\n\t\t\tmore()"


def test_select_dynamic_context_files_success(mocker):
    """Test select_dynamic_context_files successfully queries model and returns validated file paths."""
    mock_client = mocker.Mock()
    mock_response = mocker.Mock()
    mock_response.text = (
        '{"selected_files": ["gemini_review/prompts.py", "gemini_review/utils.py"], "reasoning": "Core helpers"}'
    )
    mock_client.models.generate_content.return_value = mock_response

    files = [{"filename": "gemini_pr_review.py", "status": "modified", "patch": "@@ -1 +1 @@\n+import utils"}]
    candidates = ["gemini_review/prompts.py", "gemini_review/utils.py", "unrelated/asset.txt"]

    selected, reasoning, usage_dict = select_dynamic_context_files(
        client=mock_client,
        model=DEFAULT_MODEL,
        files=files,
        candidate_files=candidates,
    )

    assert selected == ["gemini_review/prompts.py", "gemini_review/utils.py"]
    assert reasoning == "Core helpers"
    assert isinstance(usage_dict, dict)
    assert mock_client.models.generate_content.called
    call_args = mock_client.models.generate_content.call_args
    assert call_args.kwargs["model"] == DEFAULT_MODEL
    assert call_args.kwargs["config"].response_schema == DynamicContextSelection
    assert call_args.kwargs["config"].temperature is None


def test_select_dynamic_context_files_filters_hallucinated_files(mocker):
    """Test select_dynamic_context_files filters out paths not present in candidate_files."""
    mock_client = mocker.Mock()
    mock_response = mocker.Mock()
    mock_response.text = (
        '{"selected_files": ["gemini_review/utils.py", "non_existent/fake.py", "./gemini_review/prompts.py"],'
        ' "reasoning": "Test rationale"}'
    )
    mock_client.models.generate_content.return_value = mock_response

    files = [{"filename": "main.py", "status": "modified", "patch": "diff"}]
    candidates = ["gemini_review/prompts.py", "gemini_review/utils.py"]

    selected, reasoning, usage_dict = select_dynamic_context_files(
        client=mock_client,
        model=DEFAULT_MODEL,
        files=files,
        candidate_files=candidates,
    )

    assert selected == ["gemini_review/utils.py", "gemini_review/prompts.py"]
    assert "non_existent/fake.py" not in selected
    assert reasoning == "Test rationale"
    assert isinstance(usage_dict, dict)


def test_select_dynamic_context_files_handles_exception(mocker):
    """Test select_dynamic_context_files gracefully handles API exceptions without crashing."""
    mock_client = mocker.Mock()
    mock_client.models.generate_content.side_effect = RuntimeError("API quota exceeded")

    files = [{"filename": "main.py", "status": "modified", "patch": "diff"}]
    candidates = ["gemini_review/prompts.py"]

    selected, reasoning, usage_dict = select_dynamic_context_files(
        client=mock_client,
        model=DEFAULT_MODEL,
        files=files,
        candidate_files=candidates,
    )

    assert selected == []
    assert reasoning == ""
    assert usage_dict == {}


def test_select_dynamic_context_files_no_client():
    """Test select_dynamic_context_files returns empty selection when client is None."""
    selected, reasoning, usage_dict = select_dynamic_context_files(
        client=None,
        model=DEFAULT_MODEL,
        files=[],
        candidate_files=["foo.py"],
    )
    assert selected == []
    assert reasoning == ""
    assert usage_dict == {}


def test_build_codebase_context_sparse_mode_with_dynamic_selection(mocker):
    """Test build_codebase_context in sparse mode invokes dynamic context selection and appends files."""
    mocker.patch("gemini_review.get_all_repo_files", return_value=["main.py", "core.md", "helper.py", "extra.py"])
    mocker.patch("os.path.getsize", return_value=100000)  # 3 * 100k = 300k bytes > 100k max
    mocker.patch("gemini_review.is_core_file", side_effect=lambda f, pats: f.endswith(".md"))
    mocker.patch(
        "gemini_review.get_file_content",
        side_effect=lambda f: f"# Content of {f}",
    )
    mock_select = mocker.patch(
        "gemini_review.select_dynamic_context_files",
        return_value=(["helper.py"], "Helper is imported by main.py"),
    )

    mock_client = mocker.Mock()
    files = [{"filename": "main.py", "status": "modified", "patch": "diff"}]
    config = {"max_context_bytes": 1000}

    context = build_codebase_context(
        files=files,
        config=config,
        client=mock_client,
        model=DEFAULT_MODEL,
    )

    assert "=== Repository Context (Large Codebase) ===" in context
    assert "--- Repository File Structure ---" in context
    assert "--- Key Configuration and Documentation Files ---" in context
    assert "# Content of core.md" in context
    assert "--- Relevant Codebase Context (Dynamically Selected) ---" in context
    assert "Selection Rationale: Helper is imported by main.py" in context
    assert "# Content of helper.py" in context

    # Verify select_dynamic_context_files was called with candidates excluding core files
    assert mock_select.called
    call_kwargs = mock_select.call_args.kwargs
    assert call_kwargs["candidate_files"] == ["helper.py", "extra.py"]
    assert call_kwargs["model"] == DEFAULT_MODEL


def test_main_passes_model_to_build_codebase_context(mocker):
    """Test main() retrieves GEMINI_MODEL and passes client + model to build_codebase_context."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_MODEL": DEFAULT_MODEL})
    mock_build_ctx = mocker.patch("gemini_review.build_codebase_context", return_value="")

    main()

    assert mock_build_ctx.called
    call_kwargs = mock_build_ctx.call_args.kwargs
    assert call_kwargs["client"] == mock_client
    assert call_kwargs["model"] == DEFAULT_MODEL


def test_build_codebase_context_sparse_mode_enforces_max_core_context_bytes(mocker):
    """Test build_codebase_context in sparse mode respects max_core_context_bytes limit."""
    mocker.patch("gemini_review.get_all_repo_files", return_value=["main.py", "README.md", "GEMINI.md", "helper.py"])
    mocker.patch("os.path.getsize", side_effect=lambda f: 300000 if f.endswith(".md") else 100000)
    mocker.patch("gemini_review.is_core_file", side_effect=lambda f, pats: f.endswith(".md"))
    mocker.patch("gemini_review.get_file_content", side_effect=lambda f: f"# Content of {f}")
    mock_select = mocker.patch("gemini_review.select_dynamic_context_files", return_value=([], ""))

    mock_client = mocker.Mock()
    files = [{"filename": "main.py", "status": "modified", "patch": "diff"}]
    # max_context_bytes triggers sparse mode (100k < total size ~700k)
    # max_core_context_bytes is 400k (so only first 300k core file fits, second 300k is skipped)
    config = {"max_context_bytes": 100000, "max_core_context_bytes": 400000}

    context = build_codebase_context(
        files=files,
        config=config,
        client=mock_client,
        model=DEFAULT_MODEL,
    )

    assert "# Content of README.md" in context
    assert "# Content of GEMINI.md" not in context  # Skipped due to 400k limit
    # The skipped core file GEMINI.md and helper.py become candidates for dynamic selection
    assert mock_select.called
    assert "GEMINI.md" in mock_select.call_args.kwargs["candidate_files"]
    assert "helper.py" in mock_select.call_args.kwargs["candidate_files"]


def test_gemini_pr_review_getattr_backward_compatibility():
    """Verify that importing or accessing attributes on gemini_pr_review resolves via __getattr__."""
    import gemini_pr_review
    import gemini_review

    assert gemini_pr_review.DEFAULT_MODEL == gemini_review.DEFAULT_MODEL
    assert gemini_pr_review.build_codebase_context is gemini_review.build_codebase_context
    assert gemini_pr_review.ReviewResult is gemini_review.ReviewResult


def test_main_resolves_function_call_response_and_produces_review(mocker):
    """Test Issue #42: when generate_content returns a function_call response with no text,
    main() executes the tool, sends the tool result back to the model, and succeeds.
    """
    from google.genai import types

    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_MODEL": "gemini-3.8-flash"}, clear_env=True)
    mock_skills = mocker.patch(
        "gemini_review.list_available_skills",
        return_value=[{"id": "builtin:test/SKILL.md", "name": "Test Skill", "description": "Test desc"}],
    )
    mock_skills.__name__ = "list_available_skills"

    mocker.patch("gemini_review.context_cache_fingerprint", return_value="fp0123456789")
    existing_cache = mocker.Mock(
        display_name="repo-cache-test-owner-test-repo-gemini-3.8-flash-straight-fp0123456789",
        model="gemini-3.8-flash",
    )
    existing_cache.name = "cachedContents/existing-cache-42"
    mock_client.caches.list.return_value = [existing_cache]

    fc_part = types.Part.from_function_call(name="list_available_skills", args={})
    fc_candidate = mocker.Mock(
        content=types.Content(role="model", parts=[fc_part]),
        finish_reason="STOP",
        finish_message=None,
        safety_ratings=None,
    )
    first_response = mocker.Mock(
        text=None,
        candidates=[fc_candidate],
        function_calls=[fc_part.function_call],
        prompt_feedback=None,
        usage_metadata=mocker.Mock(
            prompt_token_count=100000,
            candidates_token_count=50,
            thoughts_token_count=0,
            total_token_count=100050,
            cached_content_token_count=95000,
        ),
    )
    second_response = mocker.Mock(
        text='{"summary": "Reviewed with skill!", "general_feedback": [], "comments": []}',
        candidates=[],
        function_calls=None,
        prompt_feedback=None,
        usage_metadata=mocker.Mock(
            prompt_token_count=100200,
            candidates_token_count=200,
            thoughts_token_count=0,
            total_token_count=100400,
            cached_content_token_count=95000,
        ),
    )
    mock_client.models.generate_content.side_effect = [first_response, second_response]

    main()

    assert mock_skills.called
    assert mock_client.models.generate_content.call_count == 2


def test_main_falls_back_to_tool_free_review_when_tool_loop_still_has_no_text(mocker):
    """Test Issue #42 fallback: if the model still returns no text (e.g. blocked or repeated
    function_call) after tool resolution attempts, fall back to a tool-free review request
    so the run degrades gracefully rather than dying.
    """
    from google.genai import types

    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_MODEL": DEFAULT_MODEL}, clear_env=True)
    mocker.patch("gemini_review.build_codebase_context", return_value="short context")
    mock_skills = mocker.patch(
        "gemini_review.list_available_skills",
        return_value=[{"id": "builtin:test/SKILL.md", "name": "Test Skill", "description": "Test desc"}],
    )
    mock_skills.__name__ = "list_available_skills"

    fc_part = types.Part.from_function_call(name="list_available_skills", args={})
    fc_candidate = mocker.Mock(
        content=types.Content(role="model", parts=[fc_part]),
        finish_reason="STOP",
        finish_message=None,
        safety_ratings=None,
    )
    fc_response = mocker.Mock(
        text=None,
        candidates=[fc_candidate],
        function_calls=[fc_part.function_call],
        prompt_feedback=None,
        usage_metadata=None,
    )
    blocked_response = mocker.Mock(
        text=None,
        candidates=[],
        function_calls=None,
        prompt_feedback=mocker.Mock(block_reason="PROHIBITED_CONTENT"),
        usage_metadata=None,
    )
    fallback_response = mocker.Mock(
        text='{"summary": "Fallback tool-free review succeeded", "general_feedback": [], "comments": []}',
        candidates=[],
        function_calls=None,
        prompt_feedback=None,
        usage_metadata=None,
    )
    mock_client.models.generate_content.side_effect = [fc_response, blocked_response, fallback_response]

    main()

    assert mock_client.models.generate_content.call_count == 3
    final_call_cfg = mock_client.models.generate_content.call_args_list[-1].kwargs["config"]
    assert final_call_cfg.tools is None
    assert final_call_cfg.cached_content is None


def test_resolve_tool_calls_loop_handles_unknown_tool_and_exception(mocker):
    """Test resolve_tool_calls_loop gracefully handles unknown tool names, tool exceptions,
    and accumulates token usage across turns.
    """
    from google.genai import types

    import gemini_review as gr

    def failing_tool(query: str) -> str:
        raise ValueError(f"Tool failed on {query}")

    fc1 = types.Part.from_function_call(name="unknown_tool", args={"x": 1})
    fc2 = types.Part.from_function_call(name="failing_tool", args={"query": "test"})
    fc_content = types.Content(role="model", parts=[fc1, fc2])
    fc_candidate = mocker.Mock(content=fc_content)

    first_resp = mocker.Mock()
    first_resp.text = None
    first_resp.candidates = [fc_candidate]
    first_resp.function_calls = [fc1.function_call, fc2.function_call]
    first_resp.usage_metadata = mocker.Mock(
        prompt_token_count=100,
        cached_content_token_count=50,
        candidates_token_count=10,
        thoughts_token_count=5,
        total_token_count=115,
    )

    second_resp = mocker.Mock()
    second_resp.text = '{"summary": "Handled tool errors", "general_feedback": [], "comments": []}'
    second_resp.candidates = []
    second_resp.function_calls = None
    second_resp.usage_metadata = mocker.Mock(
        prompt_token_count=150,
        cached_content_token_count=50,
        candidates_token_count=40,
        thoughts_token_count=10,
        total_token_count=200,
    )

    mock_client = mocker.Mock()
    mock_client.models.generate_content.return_value = second_resp

    gen_config = types.GenerateContentConfig(response_mime_type="application/json")
    final_resp = gr.resolve_tool_calls_loop(
        client=mock_client,
        model_name=DEFAULT_MODEL,
        initial_contents=["Review this diff", types.Part.from_text(text="Extra part")],
        gen_config=gen_config,
        tools=[failing_tool],
        response=first_resp,
    )

    assert final_resp is second_resp
    sent_contents = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert len(sent_contents) == 3
    assert sent_contents[0].role == "user"
    assert len(sent_contents[0].parts) == 2
    assert sent_contents[1].role == "model"
    assert sent_contents[2].role == "user"
    assert final_resp.usage_metadata.prompt_token_count == 250
    assert final_resp.usage_metadata.candidates_token_count == 50
    assert final_resp.usage_metadata.thoughts_token_count == 15
    assert final_resp.usage_metadata.total_token_count == 315


def test_context_caching_multimodal_invalid_argument_retries_text_only(mocker):
    """When caches.create fails with 400 INVALID_ARGUMENT while codebase_multimodal_parts is non-empty,
    main() retries caches.create with text-only codebase_context and succeeds in caching.
    """
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    mock_client.caches.list.return_value = []

    def _fake_build_ctx(files, config, client=None, model=None, context_telemetry=None, multimodal_parts=None):
        if multimodal_parts is not None:
            multimodal_parts.append(types.Part.from_bytes(data=b"corrupt", mime_type="image/png"))
        return "a" * 120000

    mocker.patch("gemini_review.build_codebase_context", side_effect=_fake_build_ctx)

    created_cache = mocker.Mock()
    created_cache.name = "cachedContents/recovered-text-cache"
    mock_client.caches.create.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT. Request contains an invalid argument."),
        created_cache,
    ]

    main()

    assert mock_client.caches.create.call_count == 2
    second_cache_cfg = mock_client.caches.create.call_args_list[1].kwargs["config"]
    assert isinstance(second_cache_cfg.contents, str)
    assert (
        mock_client.models.generate_content.call_args.kwargs["config"].cached_content
        == "cachedContents/recovered-text-cache"
    )


def test_generate_content_stream_fallback_on_connection_reset(mocker):
    """When generate_content fails with ConnectionResetError ([Errno 104]), main() retries via
    generate_content_stream and aggregates the streamed response chunks.
    """
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_PERSONA": "straight"}, clear_env=True)
    mocker.patch("gemini_review.build_codebase_context", return_value="short context")

    mock_client.models.generate_content.side_effect = ConnectionResetError(104, "Connection reset by peer")

    chunk1 = mocker.Mock(
        text='{"summary": "Streamed ',
        candidates=[],
        function_calls=None,
        prompt_feedback=None,
        usage_metadata=None,
    )
    chunk2 = mocker.Mock(
        text='review success", "general_feedback": [], "comments": []}',
        candidates=[],
        function_calls=None,
        prompt_feedback=None,
        usage_metadata=mocker.Mock(
            prompt_token_count=1000,
            candidates_token_count=50,
            thoughts_token_count=10,
            total_token_count=1060,
            cached_content_token_count=0,
        ),
    )
    mock_client.models.generate_content_stream.return_value = iter([chunk1, chunk2])

    main()

    assert mock_client.models.generate_content.call_count == 1
    assert mock_client.models.generate_content_stream.call_count == 1


def test_client_initialised_with_http_options_timeout_in_ms(mocker):
    """Verify genai.Client is initialised with HttpOptions(timeout=..., api_version='v1beta') on Developer API."""
    from google import genai

    from gemini_pr_review import main

    _setup_dry_run_main(mocker, {"GEMINI_TIMEOUT": "420"}, clear_env=True)
    mocker.patch("gemini_review.build_codebase_context", return_value="short context")

    main()

    call_kwargs = genai.Client.call_args.kwargs
    assert call_kwargs["vertexai"] is False
    assert "http_options" in call_kwargs
    assert call_kwargs["http_options"].timeout == 420000
    assert call_kwargs["http_options"].api_version == "v1beta"


def test_vertex_client_preserves_default_api_version(mocker):
    """Verify Vertex AI client does not override api_version with Developer API v1beta."""
    from google import genai

    from gemini_pr_review import main

    _setup_dry_run_main(
        mocker,
        {
            "GOOGLE_GENAI_USE_VERTEXAI": "True",
            "GOOGLE_CLOUD_PROJECT": "test-project",
            "GOOGLE_CLOUD_LOCATION": "global",
            "GEMINI_TIMEOUT": "60",
        },
        clear_env=True,
    )
    mocker.patch("gemini_review.build_codebase_context", return_value="short context")

    main()

    call_kwargs = genai.Client.call_args.kwargs
    assert call_kwargs["vertexai"] is True
    assert call_kwargs["http_options"].timeout == 300000
    assert call_kwargs["http_options"].api_version is None


def test_enterprise_env_var_uses_vertex_branch_without_v1beta(mocker):
    """Verify GOOGLE_GENAI_USE_ENTERPRISE='true' selects vertexai=True and leaves api_version=None."""
    from google import genai

    from gemini_pr_review import main

    _setup_dry_run_main(
        mocker,
        {
            "GOOGLE_GENAI_USE_ENTERPRISE": "true",
            "GOOGLE_CLOUD_PROJECT": "test-project",
            "GOOGLE_CLOUD_LOCATION": "global",
            "GEMINI_TIMEOUT": "60",
        },
        clear_env=True,
    )
    mocker.patch("gemini_review.build_codebase_context", return_value="short context")

    main()

    call_kwargs = genai.Client.call_args.kwargs
    assert call_kwargs["vertexai"] is True
    assert call_kwargs["http_options"].timeout == 300000
    assert call_kwargs["http_options"].api_version is None


def test_is_connection_or_timeout_error_matches_httpx2_transient_errors():
    """Verify _is_connection_or_timeout_error recognises transient transport/socket errors without false positives."""
    import google.auth.exceptions
    import httpx2
    from google.genai import errors as genai_errors

    from gemini_review.utils import _is_connection_or_timeout_error

    for exc_cls in (
        httpx2.ReadError,
        httpx2.ReadTimeout,
        httpx2.ConnectTimeout,
        httpx2.WriteTimeout,
        httpx2.PoolTimeout,
        httpx2.RemoteProtocolError,
        httpx2.ConnectError,
        httpx2.NetworkError,
        httpx2.CloseError,
        httpx2.WriteError,
    ):
        assert _is_connection_or_timeout_error(exc_cls("simulated network failure")) is True

    assert _is_connection_or_timeout_error(google.auth.exceptions.TransportError("token refresh reset")) is True
    assert _is_connection_or_timeout_error(RuntimeError("[Errno 104] Connection reset by peer")) is True
    assert _is_connection_or_timeout_error(ValueError("bad input")) is False
    assert _is_connection_or_timeout_error(ValueError("timeout must be positive")) is False
    assert (
        _is_connection_or_timeout_error(genai_errors.ClientError(400, {"error": {"message": "invalid timeout"}}))
        is False
    )


def test_generate_content_with_stream_fallback_httpx2_and_client_error(mocker):
    """Verify stream fallback retries on httpx2/TransportError and re-raises ClientError/ValueError immediately."""
    import google.auth.exceptions
    import httpx2
    from google.genai import errors as genai_errors

    from gemini_review.utils import generate_content_with_stream_fallback

    for transient_err in (
        httpx2.ReadError("stream interrupted"),
        google.auth.exceptions.TransportError("auth transport failure"),
    ):
        mock_client = mocker.Mock()
        mock_client.models.generate_content.side_effect = transient_err
        chunk = mocker.Mock(
            text="streamed ok",
            candidates=[],
            function_calls=None,
            prompt_feedback=None,
            usage_metadata=None,
        )
        mock_client.models.generate_content_stream.return_value = iter([chunk])

        resp = generate_content_with_stream_fallback(
            mock_client,
            model="gemini-4-hydrogen",
            contents="prompt",
            config=mocker.Mock(),
        )
        assert resp.text == "streamed ok"
        assert mock_client.models.generate_content.call_count == 1
        assert mock_client.models.generate_content_stream.call_count == 1

    for non_transient_err in (
        genai_errors.ClientError(400, {"error": {"message": "request timeout invalid"}}),
        ValueError("invalid timeout"),
    ):
        mock_client = mocker.Mock()
        mock_client.models.generate_content.side_effect = non_transient_err
        with pytest.raises(type(non_transient_err)):
            generate_content_with_stream_fallback(
                mock_client,
                model="gemini-4-hydrogen",
                contents="prompt",
                config=mocker.Mock(),
            )
        assert mock_client.models.generate_content_stream.call_count == 0


def test_oversized_pr_diff_drops_full_file_contents_then_caps_patches(mocker):
    """Verify prompt budget fallback drops full file contents first, then caps oversized patches via water-fill."""
    from gemini_pr_review import main

    # Stage 2: dropping codebase_context leaves modified Full Current File Content over budget -> strips full content.
    mock_client, _ = _setup_dry_run_main(
        mocker,
        {"GEMINI_MAX_PROMPT_TOKENS": "2000", "GEMINI_PERSONA": "straight"},
        clear_env=True,
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[{"filename": "large.py", "status": "modified", "patch": "@@ -1 +1 @@\n-old\n+small_patch_only"}],
    )
    main()

    sent_prompt = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert isinstance(sent_prompt, str)
    assert "--- Full Current File Content ---" not in sent_prompt
    assert "+ | small_patch_only" in sent_prompt

    # Stage 3: when patches alone still exceed budget, water-fill preserves small patches and caps giant patches.
    giant_patch = "@@ -0,0 +1,500 @@\n" + "\n".join(f"+giant_diff_row_{i}_" + ("x" * 35) for i in range(500))
    mock_client_3, _ = _setup_dry_run_main(
        mocker,
        {"GEMINI_MAX_PROMPT_TOKENS": "4000", "GEMINI_PERSONA": "straight"},
        clear_env=True,
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {"filename": "small.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+tiny_keep_me"},
            {"filename": "giant.md", "status": "added", "patch": giant_patch},
        ],
    )
    main()

    sent_prompt_3 = mock_client_3.models.generate_content.call_args.kwargs["contents"]
    assert isinstance(sent_prompt_3, str)
    assert "+ | tiny_keep_me" in sent_prompt_3
    assert "TRUNCATED by gemini-review: diff patch for 'giant.md'" in sent_prompt_3
    assert len(sent_prompt_3) // 4 <= 4000


def test_is_thinking_config_error_distinguishes_thinking_from_token_limit():
    """Verify is_thinking_config_error matches unsupported thinking errors and rejects token-limit/auth/vision 400s."""
    from gemini_review import is_thinking_config_error

    assert is_thinking_config_error(
        RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported for this model")
    )
    assert is_thinking_config_error(RuntimeError("400 INVALID_ARGUMENT: Unknown name 'thinkingConfig'"))
    assert is_thinking_config_error(RuntimeError("400 INVALID_ARGUMENT: Cannot find field: thinking_budget"))

    assert not is_thinking_config_error(
        RuntimeError(
            "400 INVALID_ARGUMENT. {'error': {'code': 400, "
            "'message': 'The input token count exceeds the maximum number of tokens allowed (1048576); "
            "input token count: 1363891.', 'status': 'INVALID_ARGUMENT'}}"
        )
    )
    assert not is_thinking_config_error(RuntimeError("400 INVALID_ARGUMENT: API key not valid"))
    assert not is_thinking_config_error(RuntimeError("400 INVALID_ARGUMENT: Unable to process input image"))
    assert not is_thinking_config_error(
        RuntimeError("400 INVALID_ARGUMENT: Unknown name 'media_resolution' at 'contents[0].parts[1]'")
    )
    assert not is_thinking_config_error(RuntimeError("400 INVALID_ARGUMENT: Cannot find field: mediaResolution.level"))
    assert not is_thinking_config_error(RuntimeError("400 INVALID_ARGUMENT: Unsupported media resolution"))

    from gemini_review import is_media_resolution_error

    assert is_media_resolution_error(RuntimeError("400 INVALID_ARGUMENT: Unknown name 'mediaResolution'"))
    assert is_media_resolution_error(RuntimeError("400 INVALID_ARGUMENT: Request contains an invalid argument"))
    assert not is_media_resolution_error(
        RuntimeError("400 INVALID_ARGUMENT: The input token count exceeds the maximum number of tokens allowed")
    )
    assert not is_media_resolution_error(RuntimeError("400 INVALID_ARGUMENT: API key not valid"))
    assert not is_media_resolution_error(RuntimeError("400 INVALID_ARGUMENT: Unable to process input image"))
    assert not is_media_resolution_error(RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported"))


def test_pr_review_does_not_retry_thinking_config_on_token_limit_400(mocker):
    """Verify PR review does not waste a second doomed request retrying thinking_config on input token limit 400."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker,
        {"GEMINI_THINKING_LEVEL": "low", "GEMINI_PERSONA": "straight"},
        clear_env=True,
    )
    mocker.patch("gemini_review.build_codebase_context", return_value="short context")
    mock_client.models.generate_content.side_effect = RuntimeError(
        "400 INVALID_ARGUMENT: The input token count exceeds the maximum number of tokens allowed (1048576); "
        "input token count: 1363891."
    )

    with pytest.raises(RuntimeError, match="exceeds the maximum number of tokens"):
        main()

    assert mock_client.models.generate_content.call_count == 1


def test_matches_exclude_patterns_and_filter_excluded_diff_files():
    """Verify POSIX-normalised recursive globs, directory prefixes, and basename matching for diff exclusions."""
    from gemini_review import filter_excluded_diff_files, matches_exclude_patterns

    patterns = [
        "starter-examples/skills/**",
        "generated/",
        "*.snap",
        "generated_*.py",
        "**/foo.md",
        "a/**/b.py",
        "/root-only/**",
    ]

    assert matches_exclude_patterns("starter-examples/skills/skills-manifest.json", patterns) is True
    assert matches_exclude_patterns("starter-examples/skills/bigquery/SKILL.md", patterns) is True
    assert matches_exclude_patterns("starter-examples/skills/bigquery/references/a.md", patterns) is True
    assert matches_exclude_patterns(r"starter-examples\skills\a\SKILL.md", patterns) is True
    assert matches_exclude_patterns("././starter-examples/skills/a/SKILL.md", patterns) is True
    assert matches_exclude_patterns("generated/a.py", patterns) is True
    assert matches_exclude_patterns("generated/sub/b.json", patterns) is True
    assert matches_exclude_patterns("root.snap", patterns) is True
    assert matches_exclude_patterns("tests/__snapshots__/ui.snap", patterns) is True
    assert matches_exclude_patterns("tests/__snapshots__/ui.SNAP", ["*.snap"]) is False
    assert matches_exclude_patterns("src/pkg/generated_client.py", patterns) is True
    assert matches_exclude_patterns("docs/sub/foo.md", patterns) is True
    assert matches_exclude_patterns("a/b.py", patterns) is True
    assert matches_exclude_patterns("a/x/y/b.py", patterns) is True
    assert matches_exclude_patterns("root-only/file.py", patterns) is True

    assert matches_exclude_patterns("other/starter-examples/skills/a.md", patterns) is False
    assert matches_exclude_patterns("other/root-only/file.py", patterns) is False
    assert matches_exclude_patterns("src/app.py", patterns) is False
    assert matches_exclude_patterns("src/app.py", []) is False

    pr_files = [
        {"filename": "starter-examples/skills/a/SKILL.md", "status": "added", "patch": "+skill"},
        {"filename": "src/app.py", "status": "modified", "patch": "+app"},
        {"filename": "generated/schema.json", "status": "modified", "patch": "+schema"},
        {"filename": "tests/test_app.py", "status": "modified", "patch": "+test"},
    ]
    kept, excluded = filter_excluded_diff_files(pr_files, patterns)
    assert [f["filename"] for f in kept] == ["src/app.py", "tests/test_app.py"]
    assert excluded == ["starter-examples/skills/a/SKILL.md", "generated/schema.json"]


def test_pr_review_passes_visual_diff_files_to_build_codebase_context(mocker):
    """main() forwards PR image_files filenames to build_codebase_context via visual_diff_files."""
    from gemini_pr_review import main

    _setup_dry_run_main(mocker, {"GEMINI_MODEL": "gemini-4-hydrogen", "GEMINI_PERSONA": "straight"}, clear_env=True)
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {"filename": "README.md", "status": "modified", "patch": "+![Dia](assets/dia.png)"},
            {"filename": "assets/dia.png", "status": "modified"},
        ],
    )
    mocker.patch("gemini_review.build_visual_diff_parts", return_value=("", []))
    captured_kwargs: dict = {}

    def _fake_ctx(files, config, client=None, model=None, context_telemetry=None, multimodal_parts=None, **kwargs):
        captured_kwargs.update(kwargs)
        return "ctx"

    mocker.patch("gemini_review.build_codebase_context", side_effect=_fake_ctx)

    main()

    assert captured_kwargs.get("visual_diff_files") == ["assets/dia.png"]


def test_pr_review_strips_media_resolution_before_text_only_fallback(mocker):
    """On 400 INVALID_ARGUMENT, main() retries with media_resolution stripped while keeping images attached."""
    from gemini_pr_review import main
    from gemini_review.multimodal import build_media_part

    mock_client, mock_response = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-4-hydrogen", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {"filename": "app.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b"},
            {"filename": "assets/ui.png", "status": "modified"},
        ],
    )

    static_part = build_media_part(b"static-png", "image/png", media_resolution="medium")
    diff_part = build_media_part(b"diff-png", "image/png", media_resolution="high")

    def _fake_ctx(files, config, client=None, model=None, context_telemetry=None, multimodal_parts=None, **kwargs):
        if multimodal_parts is not None:
            multimodal_parts.extend(["Static Label", static_part])
        return "STATIC_CTX"

    mocker.patch("gemini_review.build_codebase_context", side_effect=_fake_ctx)
    mocker.patch(
        "gemini_review.build_visual_diff_parts",
        return_value=("Summary", ["Diff Label", diff_part]),
    )

    # First call fails with 400 rejecting media_resolution; second call (stripped, images preserved) succeeds.
    mock_client.models.generate_content.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: Unknown name 'mediaResolution'"),
        mock_response,
    ]

    main()

    assert mock_client.models.generate_content.call_count == 2
    retry_contents = mock_client.models.generate_content.call_args_list[1].kwargs["contents"]
    retry_parts = _extract_binary_parts(retry_contents)
    assert len(retry_parts) == 2
    assert all(p.media_resolution is None for p in retry_parts)

    # If the stripped multimodal retry ALSO fails with 400 INVALID_ARGUMENT, Stage 3 drops to text-only.
    mock_client.models.generate_content.reset_mock()
    mock_client.models.generate_content.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: Unknown name 'mediaResolution'"),
        RuntimeError("400 INVALID_ARGUMENT: Unable to process input image"),
        mock_response,
    ]

    main()

    assert mock_client.models.generate_content.call_count == 3
    text_only_contents = mock_client.models.generate_content.call_args_list[2].kwargs["contents"]
    assert _extract_binary_parts(text_only_contents) == []


def test_context_caching_strips_media_resolution_before_text_only_cache(mocker):
    """When caches.create rejects media_resolution with 400, retry cache creation with media_resolution stripped."""
    from gemini_pr_review import main
    from gemini_review.multimodal import build_media_part

    mock_client, _ = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    mock_client.caches.list.return_value = []

    res_part = build_media_part(b"diagram", "image/png", media_resolution="medium")

    def _fake_build_ctx(files, config, client=None, model=None, context_telemetry=None, multimodal_parts=None):
        if multimodal_parts is not None:
            multimodal_parts.append(res_part)
        return "a" * 120000

    mocker.patch("gemini_review.build_codebase_context", side_effect=_fake_build_ctx)

    created_cache = mocker.Mock()
    created_cache.name = "cachedContents/stripped-multimodal-cache"
    mock_client.caches.create.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: Unknown name 'mediaResolution'"),
        created_cache,
    ]

    main()

    assert mock_client.caches.create.call_count == 2
    second_cache_contents = mock_client.caches.create.call_args_list[1].kwargs["config"].contents
    assert isinstance(second_cache_contents, list)
    assert len(second_cache_contents) == 2
    assert isinstance(second_cache_contents[1], types.Part)
    assert second_cache_contents[1].media_resolution is None
    assert (
        mock_client.models.generate_content.call_args.kwargs["config"].cached_content
        == "cachedContents/stripped-multimodal-cache"
    )


def test_pr_review_cached_tail_strips_media_resolution_preserving_cache(mocker):
    """When cached_content is active and tail_visual_parts triggers a media_resolution 400, preserve the cache."""
    from gemini_pr_review import main
    from gemini_review.multimodal import build_media_part

    mock_client, mock_response = _setup_dry_run_main(
        mocker, {"GEMINI_MODEL": "gemini-3.8-flash", "GEMINI_PERSONA": "straight"}, clear_env=True
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {"filename": "app.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b"},
            {"filename": "assets/ui.png", "status": "modified"},
        ],
    )
    mock_client.caches.list.return_value = []
    created_cache = mocker.Mock()
    created_cache.name = "cachedContents/text-cache-keep-me"
    mock_client.caches.create.return_value = created_cache
    mocker.patch("gemini_review.build_codebase_context", return_value="a" * 120000)

    diff_part = build_media_part(b"diff-png", "image/png", media_resolution="high")
    mocker.patch("gemini_review.build_visual_diff_parts", return_value=("Summary", ["Diff Label", diff_part]))

    mock_client.models.generate_content.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: Unknown name 'mediaResolution'"),
        mock_response,
    ]

    main()

    assert mock_client.models.generate_content.call_count == 2
    second_call = mock_client.models.generate_content.call_args_list[1].kwargs
    assert second_call["config"].cached_content == "cachedContents/text-cache-keep-me"
    retry_parts = [item for item in second_call["contents"] if isinstance(item, types.Part)]
    assert len(retry_parts) == 1
    assert retry_parts[0].media_resolution is None


def test_pr_review_dual_media_resolution_and_thinking_rejection_and_token_limit_skip(mocker):
    """Dual mediaResolution + thinking_level 400s keep images; token-limit 400 skips media_resolution stripping."""
    from gemini_pr_review import main
    from gemini_review.multimodal import build_media_part

    mock_client, mock_response = _setup_dry_run_main(
        mocker,
        {"GEMINI_MODEL": "gemini-4-hydrogen", "GEMINI_THINKING_LEVEL": "low", "GEMINI_PERSONA": "straight"},
        clear_env=True,
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {"filename": "app.py", "status": "modified", "patch": "@@ -1 +1 @@\n-a\n+b"},
            {"filename": "assets/ui.png", "status": "modified"},
        ],
    )
    mocker.patch("gemini_review.build_codebase_context", return_value="short ctx")
    diff_part = build_media_part(b"diff-png", "image/png", media_resolution="medium")
    mocker.patch("gemini_review.build_visual_diff_parts", return_value=("Summary", ["Diff Label", diff_part]))

    # 1. Dual rejection: mediaResolution fails first, then thinking_level fails, 3rd call succeeds WITH image
    mock_client.models.generate_content.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: Unknown name 'mediaResolution'"),
        RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported for this model"),
        mock_response,
    ]

    main()

    assert mock_client.models.generate_content.call_count == 3
    third_call = mock_client.models.generate_content.call_args_list[2].kwargs
    assert third_call["config"].thinking_config is None
    third_binary_parts = _extract_binary_parts(third_call["contents"])
    assert len(third_binary_parts) == 1
    assert third_binary_parts[0].media_resolution is None

    # 2. Token-limit 400 must NOT retry with media_resolution stripped (which would double medium -> high tokens)
    mock_client.models.generate_content.reset_mock()
    mock_client.models.generate_content.side_effect = [
        RuntimeError("400 INVALID_ARGUMENT: The input token count exceeds the maximum number of tokens allowed"),
        mock_response,
    ]

    main()

    assert mock_client.models.generate_content.call_count == 2
    assert _extract_binary_parts(mock_client.models.generate_content.call_args_list[1].kwargs["contents"]) == []


def test_diff_exclude_patterns_filters_text_and_visual_diffs_and_exits_when_all_excluded(mocker):
    """Verify diff_exclude_patterns strips text/visual PR diffs before context assembly and exits 0 if empty."""
    from google import genai

    from gemini_pr_review import main

    # 1. Mixed PR: excluded skill text and excluded image never reach diff prompt, visual diff, or codebase context.
    mock_client, _ = _setup_dry_run_main(
        mocker,
        {
            "GEMINI_DIFF_EXCLUDE_PATTERNS": "starter-examples/skills/**,assets/generated/**",
            "GEMINI_PERSONA": "straight",
        },
        clear_env=True,
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {
                "filename": "starter-examples/skills/foo/SKILL.md",
                "status": "modified",
                "patch": "@@ -1 +1 @@\n+EXCLUDED_SKILL_DIFF_LINE",
            },
            {
                "filename": "assets/generated/shot.png",
                "status": "added",
                "patch": "",
            },
            {
                "filename": "assets/keep.png",
                "status": "modified",
                "patch": "",
            },
            {
                "filename": "src/app.py",
                "status": "modified",
                "patch": "@@ -1 +1 @@\n+keep_app_line",
            },
        ],
    )
    mocker.patch(
        "gemini_review.get_all_repo_files",
        return_value=["starter-examples/skills/foo/SKILL.md", "other.py"],
    )
    mocker.patch(
        "gemini_review.get_file_content",
        side_effect=lambda path: "EXCLUDED_SKILL_FULL_CONTENT" if "skills" in path else "keep_content",
    )
    mock_visual_diff = mocker.patch("gemini_review.build_visual_diff_parts", return_value=("", []))

    main()

    mock_visual_diff.assert_called_once()
    passed_visual_files = mock_visual_diff.call_args.args[0]
    assert [f["filename"] for f in passed_visual_files] == ["assets/keep.png"]
    sent_prompt = _flatten_content_texts(mock_client.models.generate_content.call_args.kwargs["contents"])
    assert "+ | keep_app_line" in sent_prompt
    assert "diff_exclude_patterns (starter-examples/skills/foo/SKILL.md, assets/generated/shot.png)" in sent_prompt
    assert "EXCLUDED_SKILL_DIFF_LINE" not in sent_prompt
    assert "EXCLUDED_SKILL_FULL_CONTENT" not in sent_prompt

    # 2. Budget fallback (include_full_content=False) preserves the diff_exclude_patterns omission notice.
    mock_client_2, _ = _setup_dry_run_main(
        mocker,
        {
            "GEMINI_DIFF_EXCLUDE_PATTERNS": "starter-examples/skills/**",
            "GEMINI_MAX_PROMPT_TOKENS": "2000",
            "GEMINI_PERSONA": "straight",
        },
        clear_env=True,
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[
            {"filename": "starter-examples/skills/a/SKILL.md", "status": "added", "patch": "+excl"},
            {"filename": "large.py", "status": "modified", "patch": "@@ -1 +1 @@\n-old\n+kept_after_fallback"},
        ],
    )
    main()
    sent_prompt_2 = mock_client_2.models.generate_content.call_args.kwargs["contents"]
    assert "--- Full Current File Content ---" not in sent_prompt_2
    assert "+ | kept_after_fallback" in sent_prompt_2
    assert "diff_exclude_patterns (starter-examples/skills/a/SKILL.md)" in sent_prompt_2

    # 3. All PR files excluded -> exit cleanly with code 0 without initialising Gemini client.
    _setup_dry_run_main(
        mocker,
        {"GEMINI_DIFF_EXCLUDE_PATTERNS": "starter-examples/skills/**"},
        clear_env=True,
    )
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[{"filename": "starter-examples/skills/a/SKILL.md", "status": "added", "patch": "+a"}],
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 0
    assert genai.Client.call_count == 0


def test_build_prompt_forwards_excluded_files(mocker):
    """Verify build_prompt() forwards excluded_files to both diff prompt and codebase context builders."""
    mocker.patch(
        "gemini_review.get_all_repo_files",
        return_value=["starter-examples/skills/a/SKILL.md", "src/helper.py"],
    )
    mocker.patch(
        "gemini_review.get_file_content",
        side_effect=lambda p: "EXCLUDED_BODY" if "skills" in p else f"BODY:{p}",
    )

    prompt = build_prompt(
        [{"filename": "src/app.py", "status": "modified", "patch": "@@ -1 +1 @@\n+x"}],
        {"max_context_bytes": 1_000_000},
        excluded_files=["starter-examples/skills/a/SKILL.md"],
    )
    assert "diff_exclude_patterns (starter-examples/skills/a/SKILL.md)" in prompt
    assert "BODY:src/helper.py" in prompt
    assert "EXCLUDED_BODY" not in prompt


def test_assemble_direct_contents_uses_three_turn_boundary_for_prefix_caching():
    """Verify static baseline context and dynamic diff stay isolated in separate Content turns."""
    from gemini_pr_review import BASELINE_CONTEXT_ACK, _assemble_direct_contents

    # 1. Text-only baseline must still use 3-turn [User(baseline), Model(ack), User(diff)] boundary
    res_text = _assemble_direct_contents("STATIC_REPO", [], "DYNAMIC_DIFF", [])
    assert isinstance(res_text, list)
    assert [c.role for c in res_text] == ["user", "model", "user"]
    assert [p.text for p in res_text[0].parts] == ["STATIC_REPO"]
    assert [p.text for p in res_text[1].parts] == [BASELINE_CONTEXT_ACK]
    assert [p.text for p in res_text[2].parts] == ["DYNAMIC_DIFF"]

    # 2. Multimodal baseline isolates static images in Turn 0 and visual diff parts in Turn 2
    img_static = types.Part.from_bytes(data=b"static", mime_type="image/png")
    img_diff = types.Part.from_bytes(data=b"diff", mime_type="image/png")
    res_mm = _assemble_direct_contents("STATIC_REPO", ["Static Label", img_static], "DYNAMIC_DIFF", [img_diff])
    assert isinstance(res_mm, list)
    assert [c.role for c in res_mm] == ["user", "model", "user"]
    assert res_mm[0].parts[0].text == "STATIC_REPO"
    assert res_mm[0].parts[1].text == "Static Label"
    assert res_mm[0].parts[2] is img_static
    assert res_mm[1].parts[0].text == BASELINE_CONTEXT_ACK
    assert res_mm[2].parts[0].text == "DYNAMIC_DIFF"
    assert res_mm[2].parts[1] is img_diff

    # 3. Empty baseline (diff_only / budget fallback) collapses cleanly to string or flat visual list
    assert _assemble_direct_contents("", [], "DYNAMIC_ONLY", []) == "DYNAMIC_ONLY"
    flat_mm = _assemble_direct_contents("", [], "DYNAMIC_ONLY", [img_diff])
    assert flat_mm == ["DYNAMIC_ONLY", img_diff]


def test_default_system_instruction_excludes_pr_number_for_cross_pr_caching():
    """Verify default gemini-review.toml system instruction stays byte-identical across PR numbers."""
    from gemini_review.config import load_config
    from gemini_review.prompts import load_system_instruction

    cfg = load_config()
    sys_86 = load_system_instruction("derailed-dash/gemini-review-action", 86, cfg)
    sys_87 = load_system_instruction("derailed-dash/gemini-review-action", 87, cfg)

    assert sys_86 == sys_87
    assert "86" not in sys_86
    assert "87" not in sys_87
    assert "Pull Request Number" not in sys_86


def test_main_skips_duplicate_workspace_rules_in_system_instruction_when_covered_by_baseline(
    mocker, tmp_path, monkeypatch
):
    """Avoid injecting HEAD AGENTS.md into system_instruction when codebase_context already contains it."""
    import json

    from gemini_pr_review import main

    (tmp_path / "AGENTS.md").write_text("UNIQUE_WORKSPACE_RULE_MARKER", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    # 1. Baseline includes AGENTS.md -> system_instruction omits duplicate Project Rules section
    mock_client, _ = _setup_dry_run_main(mocker, {"GEMINI_PERSONA": "straight"}, clear_env=True)
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[{"filename": "src/a.py", "status": "modified", "patch": "+x"}],
    )

    def _ctx_with_agents(*args, context_telemetry=None, **kwargs):
        if context_telemetry is not None:
            context_telemetry["baseline_included_files"] = {"AGENTS.md", "src/a.py"}
        return "=== Repository Context ===\n--- File: AGENTS.md ---\nUNIQUE_WORKSPACE_RULE_MARKER"

    mocker.patch("gemini_review.build_codebase_context", side_effect=_ctx_with_agents)
    main()

    sys_covered = mock_client.models.generate_content.call_args.kwargs["config"].system_instruction
    assert "Project Rules & Best Practices" not in sys_covered
    assert "UNIQUE_WORKSPACE_RULE_MARKER" not in sys_covered

    # 2. Diff-only mode (codebase_context empty, AGENTS.md not in PR diff) -> system_instruction includes rules fallback
    mock_client_2, resp_2 = _setup_dry_run_main(
        mocker, {"GEMINI_PERSONA": "straight", "GEMINI_CONTEXT_MODE": "diff_only"}, clear_env=True
    )
    resp_2.text = json.dumps({"summary": "OK", "general_feedback": [], "comments": []})
    mocker.patch(
        "gemini_review.get_local_git_files",
        return_value=[{"filename": "src/a.py", "status": "modified", "patch": "+x"}],
    )
    mocker.patch("gemini_review.build_codebase_context", return_value="")
    main()

    sys_uncovered = mock_client_2.models.generate_content.call_args.kwargs["config"].system_instruction
    assert "Project Rules & Best Practices" in sys_uncovered
    assert "UNIQUE_WORKSPACE_RULE_MARKER" in sys_uncovered


def test_main_preflight_router_applies_thinking_turn2_skills_and_dev_docs_hint(mocker, capsys):
    """Pre-flight router routes thinking_level, injects matched skills and Dev Docs hint into Turn 2 only."""
    from gemini_pr_review import main
    from gemini_review.preflight import PreflightRoutingResult, PreflightSkillMatch

    mock_client, _ = _setup_dry_run_main(
        mocker,
        {
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "GEMINI_THINKING_LEVEL": "auto",
            "GEMINI_ENABLE_PREFLIGHT_ROUTER": "true",
        },
        clear_env=True,
    )
    mocker.patch("gemini_review.get_google_auth_headers", return_value={"X-Goog-Api-Key": "dk-test-key"})
    mocker.patch(
        "gemini_review.discover_available_skills",
        return_value=[{"id": "builtin:s1/SKILL.md", "name": "skill-one", "description": "Matched skill"}],
    )
    mocker.patch("gemini_review.read_skill_instructions", return_value="PRELOADED_SKILL_CONTENT")
    mocker.patch(
        "gemini_review.run_preflight_router",
        return_value=PreflightRoutingResult(
            complexity="trivial",
            complexity_confidence=0.92,
            risk_flags={"touches_security_or_auth": 0.05},
            triggered_risk_flags=[],
            upward_fallback_applied=False,
            thinking_level="low",
            include_dev_knowledge=False,
            dev_docs_probability=0.04,
            matched_skills=[
                PreflightSkillMatch(
                    id="builtin:s1/SKILL.md",
                    name="skill-one",
                    description="Matched skill",
                    probability=0.91,
                )
            ],
            input_tokens=450,
            total_tokens=450,
            cost_usd=0.000045,
            elapsed_ms=210.0,
        ),
    )

    main()

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    gen_cfg = call_kwargs["config"]
    contents = call_kwargs["contents"]

    # 1. Routed thinking_level='low' applied
    assert gen_cfg.thinking_config == types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)

    # 2. Both skill tools AND Dev Docs tools stay registered (prefix cache invariance in Segments 2 & 3)
    tool_names = [getattr(t, "__name__", str(t)) for t in (gen_cfg.tools or [])]
    assert "list_available_skills" in tool_names
    assert "load_skill_instructions" in tool_names
    assert "search_google_developer_knowledge" in tool_names
    assert "get_google_developer_documents" in tool_names
    assert "Google Developer Knowledge search tools" in gen_cfg.system_instruction

    # 3. Pre-loaded skills and Dev Docs hint appear strictly in Turn 2, never in system_instruction or Turn 0
    assert "PRELOADED_SKILL_CONTENT" not in gen_cfg.system_instruction
    assert "PRELOADED_SKILL_CONTENT" not in contents[0].parts[0].text
    assert "PRELOADED_SKILL_CONTENT" in contents[2].parts[0].text
    assert "Pre-Flight Routing Hint" not in gen_cfg.system_instruction
    assert "Pre-Flight Routing Hint" not in contents[0].parts[0].text
    assert "### Pre-Flight Routing Hint:" in contents[2].parts[0].text
    assert "skip Google Developer Knowledge lookups" in contents[2].parts[0].text

    stderr_out = capsys.readouterr().err
    assert "dev docs hinted off (Turn 2)" in stderr_out
    assert "gated off Google Developer Knowledge tools" not in stderr_out


def test_main_dev_knowledge_prefix_invariance_across_preflight_toggle(mocker):
    """tools and system_instruction stay byte-identical whether include_dev_knowledge is True or False."""
    from gemini_pr_review import main
    from gemini_review.preflight import PreflightRoutingResult

    def _run_with_dev_docs(include_dev_knowledge: bool):
        mock_client, _ = _setup_dry_run_main(
            mocker,
            {
                "GEMINI_MODEL": "gemini-4-hydrogen",
                "GEMINI_THINKING_LEVEL": "medium",
                "GEMINI_ENABLE_PREFLIGHT_ROUTER": "true",
            },
            clear_env=True,
        )
        mocker.patch("gemini_review.get_google_auth_headers", return_value={"X-Goog-Api-Key": "dk-test-key"})
        mocker.patch("gemini_review.discover_available_skills", return_value=[])
        mocker.patch(
            "gemini_review.run_preflight_router",
            return_value=PreflightRoutingResult(
                complexity="standard",
                complexity_confidence=0.90,
                risk_flags={},
                triggered_risk_flags=[],
                upward_fallback_applied=False,
                thinking_level="medium",
                include_dev_knowledge=include_dev_knowledge,
                dev_docs_probability=0.91 if include_dev_knowledge else 0.04,
                matched_skills=[],
                input_tokens=300,
                total_tokens=300,
                cost_usd=0.00003,
                elapsed_ms=100.0,
            ),
        )
        main()
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        return call_kwargs["config"], call_kwargs["contents"]

    cfg_true, contents_true = _run_with_dev_docs(True)
    cfg_false, contents_false = _run_with_dev_docs(False)

    # Segments 2 (tools) and 3 (system_instruction) and Turn 0 MUST be byte-identical
    tools_true = [getattr(t, "__name__", str(t)) for t in (cfg_true.tools or [])]
    tools_false = [getattr(t, "__name__", str(t)) for t in (cfg_false.tools or [])]
    assert tools_true == tools_false
    assert "search_google_developer_knowledge" in tools_true
    assert "get_google_developer_documents" in tools_true
    assert cfg_true.system_instruction == cfg_false.system_instruction
    assert contents_true[0].parts[0].text == contents_false[0].parts[0].text

    # Turn 2 contains the skip hint ONLY when include_dev_knowledge=False
    assert "Pre-Flight Routing Hint" not in contents_true[2].parts[0].text
    assert "### Pre-Flight Routing Hint:" in contents_false[2].parts[0].text
    assert "skip Google Developer Knowledge lookups" in contents_false[2].parts[0].text


@pytest.mark.parametrize(
    ("env_extra", "auth_headers"),
    [
        ({"DISABLE_DEVELOPER_KNOWLEDGE": "true"}, {"X-Goog-Api-Key": "dk-test-key"}),
        ({}, {}),
    ],
)
def test_main_dev_knowledge_omits_tools_and_turn2_hint_when_unavailable(mocker, env_extra, auth_headers):
    """When DISABLE_DEVELOPER_KNOWLEDGE=true or auth is absent, omit both Dev Docs tools and the Turn 2 hint."""
    from gemini_pr_review import main
    from gemini_review.preflight import PreflightRoutingResult

    env_vars = {
        "GEMINI_MODEL": "gemini-4-hydrogen",
        "GEMINI_THINKING_LEVEL": "medium",
        "GEMINI_ENABLE_PREFLIGHT_ROUTER": "true",
        **env_extra,
    }
    mock_client, _ = _setup_dry_run_main(mocker, env_vars, clear_env=True)
    mocker.patch("gemini_review.get_google_auth_headers", return_value=auth_headers)
    mocker.patch("gemini_review.discover_available_skills", return_value=[])
    mocker.patch(
        "gemini_review.run_preflight_router",
        return_value=PreflightRoutingResult(
            complexity="standard",
            complexity_confidence=0.90,
            risk_flags={},
            triggered_risk_flags=[],
            upward_fallback_applied=False,
            thinking_level="medium",
            include_dev_knowledge=False,
            dev_docs_probability=None,
            matched_skills=[],
            input_tokens=300,
            total_tokens=300,
            cost_usd=0.00003,
            elapsed_ms=100.0,
        ),
    )

    main()

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    gen_cfg = call_kwargs["config"]
    contents = call_kwargs["contents"]
    tool_names = [getattr(t, "__name__", str(t)) for t in (gen_cfg.tools or [])]

    assert "search_google_developer_knowledge" not in tool_names
    assert "get_google_developer_documents" not in tool_names
    assert "Google Developer Knowledge search tools" not in gen_cfg.system_instruction
    assert "Pre-Flight Routing Hint" not in contents[2].parts[0].text


def test_main_unset_thinking_level_defaults_to_medium_with_preflight_turn2_routing(mocker, capsys):
    """Unset or empty GEMINI_THINKING_LEVEL defaults to fixed 'medium' while still running Turn 2 skill/docs routing."""
    from gemini_pr_review import main
    from gemini_review.preflight import PreflightRoutingResult, PreflightSkillMatch

    for extra_env in ({}, {"GEMINI_THINKING_LEVEL": ""}):
        mock_client, _ = _setup_dry_run_main(
            mocker,
            {
                "GEMINI_MODEL": "gemini-helium",
                "GEMINI_ENABLE_PREFLIGHT_ROUTER": "true",
                **extra_env,
            },
            clear_env=True,
        )
        mocker.patch("gemini_review.get_google_auth_headers", return_value={"X-Goog-Api-Key": "dk-test-key"})
        mocker.patch(
            "gemini_review.discover_available_skills",
            return_value=[{"id": "builtin:s1/SKILL.md", "name": "skill-one", "description": "Matched skill"}],
        )
        mocker.patch("gemini_review.read_skill_instructions", return_value="PRELOADED_MEDIUM_SKILL")
        mocker.patch(
            "gemini_review.run_preflight_router",
            return_value=PreflightRoutingResult(
                complexity="trivial",
                complexity_confidence=0.95,
                risk_flags={},
                triggered_risk_flags=[],
                upward_fallback_applied=False,
                thinking_level="low",
                include_dev_knowledge=False,
                dev_docs_probability=0.03,
                matched_skills=[
                    PreflightSkillMatch(
                        id="builtin:s1/SKILL.md",
                        name="skill-one",
                        description="Matched skill",
                        probability=0.92,
                    )
                ],
                input_tokens=300,
                total_tokens=300,
                cost_usd=0.00003,
                elapsed_ms=100.0,
            ),
        )

        main()

        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        gen_cfg = call_kwargs["config"]
        contents = call_kwargs["contents"]

        assert gen_cfg.thinking_config == types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM)
        assert "PRELOADED_MEDIUM_SKILL" in contents[2].parts[0].text
        assert "### Pre-Flight Routing Hint:" in contents[2].parts[0].text
        stderr_out = capsys.readouterr().err
        assert "thinking_level='medium' overrides routed 'low'" in stderr_out


def test_main_explicit_thinking_level_overrides_preflight_router(mocker):
    """Explicit GEMINI_THINKING_LEVEL overrides the router's thinking choice while keeping skill/tool routing."""
    from gemini_pr_review import main
    from gemini_review.preflight import PreflightRoutingResult

    mock_client, _ = _setup_dry_run_main(
        mocker,
        {
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "GEMINI_THINKING_LEVEL": "high",
            "GEMINI_ENABLE_PREFLIGHT_ROUTER": "true",
        },
        clear_env=True,
    )
    mocker.patch("gemini_review.discover_available_skills", return_value=[])
    mocker.patch(
        "gemini_review.run_preflight_router",
        return_value=PreflightRoutingResult(
            complexity="trivial",
            complexity_confidence=0.95,
            risk_flags={},
            triggered_risk_flags=[],
            upward_fallback_applied=False,
            thinking_level="low",
            include_dev_knowledge=True,
            dev_docs_probability=0.80,
            matched_skills=[],
            input_tokens=300,
            total_tokens=300,
            cost_usd=0.00003,
            elapsed_ms=180.0,
        ),
    )

    main()

    gen_cfg = mock_client.models.generate_content.call_args.kwargs["config"]
    assert gen_cfg.thinking_config == types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH)


def test_main_preflight_router_disabled_does_not_call_router(mocker):
    """Setting GEMINI_ENABLE_PREFLIGHT_ROUTER=false skips pre-flight routing completely."""
    from gemini_pr_review import main

    _setup_dry_run_main(
        mocker,
        {
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "GEMINI_ENABLE_PREFLIGHT_ROUTER": "false",
        },
        clear_env=True,
    )
    mock_router = mocker.patch("gemini_review.run_preflight_router")

    main()

    mock_router.assert_not_called()


def test_main_vertexai_bypasses_skill_scan_and_preflight_router_cleanly(mocker):
    """Under single-region Gemini Platform + thinking_level='auto', main() skips skill discovery/router cleanly."""
    from gemini_pr_review import main

    mock_client, _ = _setup_dry_run_main(
        mocker,
        {
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_CLOUD_PROJECT": "test-proj",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
            "GEMINI_THINKING_LEVEL": "auto",
            "GEMINI_ENABLE_PREFLIGHT_ROUTER": "true",
        },
        clear_env=True,
    )
    mock_discover = mocker.patch("gemini_review.discover_available_skills")
    mock_router = mocker.patch("gemini_review.run_preflight_router")

    main()

    mock_discover.assert_not_called()
    mock_router.assert_not_called()
    gen_cfg = mock_client.models.generate_content.call_args.kwargs["config"]
    assert gen_cfg.thinking_config is None


def test_main_vertexai_multiregion_runs_preflight_router(mocker):
    """Under supported Gemini Platform multi-region locations (global/us/eu), main() invokes the pre-flight router."""
    from gemini_pr_review import main
    from gemini_review.preflight import PreflightRoutingResult

    _setup_dry_run_main(
        mocker,
        {
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_CLOUD_PROJECT": "test-proj",
            "GOOGLE_CLOUD_LOCATION": "eu",
            "GEMINI_THINKING_LEVEL": "auto",
            "GEMINI_ENABLE_PREFLIGHT_ROUTER": "true",
        },
        clear_env=True,
    )
    mocker.patch("gemini_review.discover_available_skills", return_value=[])
    mock_router = mocker.patch(
        "gemini_review.run_preflight_router",
        return_value=PreflightRoutingResult(
            complexity="standard",
            complexity_confidence=0.9,
            risk_flags={},
            triggered_risk_flags=[],
            upward_fallback_applied=False,
            thinking_level="medium",
            include_dev_knowledge=True,
            dev_docs_probability=0.8,
            matched_skills=[],
            input_tokens=300,
            total_tokens=300,
            cost_usd=0.00003,
            elapsed_ms=110.0,
        ),
    )

    main()

    mock_router.assert_called_once()
    assert mock_router.call_args.kwargs["use_vertexai"] is True
    assert mock_router.call_args.kwargs["vertex_location"] == "eu"


def test_select_dynamic_context_files_auto_thinking_defaults_to_low(mocker):
    """When GEMINI_THINKING_LEVEL='auto', Sparse Mode candidate selection still uses 'low' thinking."""
    from gemini_review import select_dynamic_context_files

    mock_client = mocker.Mock()
    mock_client.models.generate_content.return_value = mocker.Mock(
        text='{"selected_files": [], "reasoning": "ok"}',
        usage_metadata=None,
    )
    mocker.patch.dict(os.environ, {"GEMINI_THINKING_LEVEL": "auto"})

    select_dynamic_context_files(
        mock_client,
        "gemini-4-hydrogen",
        [{"filename": "a.py", "patch": "+x"}],
        ["b.py"],
    )

    cfg = mock_client.models.generate_content.call_args.kwargs["config"]
    assert cfg.thinking_config == types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
