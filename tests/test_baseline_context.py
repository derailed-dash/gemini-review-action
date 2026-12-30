"""Tests for invariant base_sha baseline helpers, context_mode routing, and prefix caching stability."""

from __future__ import annotations

import subprocess
from pathlib import Path


def _git(cwd: Path, *args: str) -> str:
    """Run git in a temporary repository with minimal deterministic identity."""
    res = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_temp_repo(tmp_path: Path, files: dict[str, bytes | str]) -> tuple[Path, str]:
    """Create a real git repository at `tmp_path/repo` with an initial commit returning (repo, base_sha)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "core.autocrlf", "false")
    for rel_path, content in files.items():
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_bytes(content.encode("utf-8"))
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial baseline")
    base_sha = _git(repo, "rev-parse", "HEAD")
    return repo, base_sha


class TestGitBaselineTreeHelpers:
    def test_ensure_git_ref_available_rejects_unsafe_refs(self, mocker):
        from gemini_review.repo import ensure_git_ref_available

        mock_run = mocker.patch("gemini_review.repo.subprocess.run")
        for bad_ref in ("", "   ", "-flag", "--upload-pack=evil", "main;rm", "a..b", "ref with space", "bad\x00ref"):
            assert ensure_git_ref_available(bad_ref) is False
        mock_run.assert_not_called()

    def test_ensure_git_ref_available_returns_true_when_present_without_fetching(self, mocker):
        from gemini_review.repo import ensure_git_ref_available

        mock_run = mocker.patch(
            "gemini_review.repo.subprocess.run",
            return_value=mocker.Mock(returncode=0),
        )
        assert ensure_git_ref_available("abc123def456") is True
        assert mock_run.call_count == 1
        assert mock_run.call_args[0][0] == ["git", "rev-parse", "--verify", "--quiet", "abc123def456^{tree}"]

    def test_ensure_git_ref_available_fetches_shallow_when_missing(self, mocker, monkeypatch):
        from gemini_review.repo import ensure_git_ref_available

        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:2] == ["git", "rev-parse"]:
                # Missing on first check, present after fetch
                rev_calls = sum(1 for c in calls if c[:2] == ["git", "rev-parse"])
                return mocker.Mock(returncode=1 if rev_calls == 1 else 0)
            if cmd[:2] == ["git", "fetch"]:
                return mocker.Mock(returncode=0, stderr="")
            raise AssertionError(f"Unexpected command: {cmd}")

        mocker.patch("gemini_review.repo.subprocess.run", side_effect=_fake_run)
        assert ensure_git_ref_available("deadbeef1234", timeout=15) is True
        assert calls == [
            ["git", "rev-parse", "--verify", "--quiet", "deadbeef1234^{tree}"],
            ["git", "fetch", "--no-tags", "--depth=1", "origin", "deadbeef1234"],
            ["git", "rev-parse", "--verify", "--quiet", "deadbeef1234^{tree}"],
        ]

    def test_ensure_git_ref_available_uses_ephemeral_github_token_header(self, mocker, monkeypatch):
        import base64

        from gemini_review.repo import ensure_git_ref_available

        token = "ghs_test_ephemeral_token_123"
        expected_b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        monkeypatch.setenv("GITHUB_TOKEN", token)
        monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com/")

        captured_cmds: list[list[str]] = []
        captured_envs: list[dict | None] = []

        def _fake_run(cmd, **kwargs):
            captured_cmds.append(cmd)
            captured_envs.append(kwargs.get("env"))
            if cmd[:2] == ["git", "rev-parse"]:
                rev_calls = sum(1 for c in captured_cmds if c[:2] == ["git", "rev-parse"])
                return mocker.Mock(returncode=1 if rev_calls == 1 else 0)
            return mocker.Mock(returncode=0, stderr="")

        mocker.patch("gemini_review.repo.subprocess.run", side_effect=_fake_run)
        assert ensure_git_ref_available("deadbeef1234", timeout=15) is True
        assert captured_cmds[1] == ["git", "fetch", "--no-tags", "--depth=1", "origin", "deadbeef1234"]
        assert captured_envs[1] is not None
        assert captured_envs[1]["GIT_TERMINAL_PROMPT"] == "0"
        # Empty reset entry clears persisted actions/checkout extraheader (prevents HTTP 400 duplicate Authorization)
        assert captured_envs[1]["GIT_CONFIG_COUNT"] == "2"
        assert captured_envs[1]["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
        assert captured_envs[1]["GIT_CONFIG_VALUE_0"] == ""
        assert captured_envs[1]["GIT_CONFIG_KEY_1"] == "http.https://github.com/.extraheader"
        assert captured_envs[1]["GIT_CONFIG_VALUE_1"] == f"AUTHORIZATION: basic {expected_b64}"

    def test_ensure_git_ref_available_appends_to_existing_git_config_count(self, mocker, monkeypatch):
        import base64

        from gemini_review.repo import ensure_git_ref_available

        token = "ghs_test_append_token_456"
        expected_b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        monkeypatch.setenv("GITHUB_TOKEN", token)
        monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
        monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
        monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
        monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")

        captured_envs: list[dict | None] = []
        call_num = 0

        def _fake_run(cmd, **kwargs):
            nonlocal call_num
            call_num += 1
            captured_envs.append(kwargs.get("env"))
            if cmd[:2] == ["git", "rev-parse"]:
                return mocker.Mock(returncode=1 if call_num == 1 else 0)
            return mocker.Mock(returncode=0, stderr="")

        mocker.patch("gemini_review.repo.subprocess.run", side_effect=_fake_run)
        assert ensure_git_ref_available("deadbeef1234", timeout=15) is True
        assert captured_envs[1] is not None
        assert captured_envs[1]["GIT_CONFIG_COUNT"] == "3"
        assert captured_envs[1]["GIT_CONFIG_KEY_0"] == "core.autocrlf"
        assert captured_envs[1]["GIT_CONFIG_VALUE_0"] == "false"
        assert captured_envs[1]["GIT_CONFIG_KEY_1"] == "http.https://github.com/.extraheader"
        assert captured_envs[1]["GIT_CONFIG_VALUE_1"] == ""
        assert captured_envs[1]["GIT_CONFIG_KEY_2"] == "http.https://github.com/.extraheader"
        assert captured_envs[1]["GIT_CONFIG_VALUE_2"] == f"AUTHORIZATION: basic {expected_b64}"

    def test_ensure_git_ref_available_logs_warning_and_redacts_token_on_failure(self, mocker, monkeypatch, capsys):
        import base64

        from gemini_review.repo import ensure_git_ref_available

        token = "ghs_secret_do_not_leak_999"
        b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
        monkeypatch.setenv("GITHUB_TOKEN", token)
        monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")

        mocker.patch(
            "gemini_review.repo.subprocess.run",
            side_effect=[
                mocker.Mock(returncode=1),
                mocker.Mock(returncode=128, stderr=f"fatal: auth failed for {token} header {b64}"),
                mocker.Mock(returncode=1),
            ],
        )
        assert ensure_git_ref_available("deadbeef1234") is False
        err = capsys.readouterr().err
        assert "Warning:" in err
        assert "exit=128" in err
        assert token not in err
        assert b64 not in err
        assert "***" in err

    def test_ensure_git_ref_available_returns_false_on_fetch_failure(self, mocker, monkeypatch):
        from gemini_review.repo import ensure_git_ref_available

        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        mocker.patch(
            "gemini_review.repo.subprocess.run",
            side_effect=[mocker.Mock(returncode=1), mocker.Mock(returncode=128, stderr=""), mocker.Mock(returncode=1)],
        )
        assert ensure_git_ref_available("deadbeef1234") is False

    def test_list_and_read_git_tree_files_real_repo_and_multibyte_utf8(self, tmp_path, monkeypatch):
        from gemini_review.repo import ensure_git_ref_available, list_git_tree_files, read_git_tree_texts

        multibyte_text = "héllo — café 🚀\nline two\r\n"
        repo, base_sha = _init_temp_repo(
            tmp_path,
            {
                "src/app.py": multibyte_text,
                "docs/guide.md": "# Guide\nPlain ASCII\n",
                "assets/pixel.bin": b"\x89PNG\r\n\x1a\n\x00\x00\x00binary",
                "big/generated.txt": "x" * 2000,
            },
        )
        # Modify working tree afterwards to verify helpers read the base_sha commit, not HEAD/disk
        (repo / "src" / "app.py").write_text("MODIFIED_WORKING_TREE", encoding="utf-8")
        _git(repo, "commit", "-am", "pr commit")

        monkeypatch.chdir(repo)
        assert ensure_git_ref_available(base_sha) is True

        entries = list_git_tree_files(base_sha)
        paths_only = [p for p, _ in entries]
        assert paths_only == ["assets/pixel.bin", "big/generated.txt", "docs/guide.md", "src/app.py"]
        size_map = dict(entries)
        assert size_map["src/app.py"] == len(multibyte_text.encode("utf-8"))

        texts = read_git_tree_texts(
            base_sha,
            ["src/app.py", "docs/guide.md", "assets/pixel.bin", "big/generated.txt", "does/not/exist.py"],
            max_blob_bytes=500,
        )
        assert texts["src/app.py"] == multibyte_text
        assert texts["docs/guide.md"] == "# Guide\nPlain ASCII\n"
        assert "assets/pixel.bin" not in texts
        assert "big/generated.txt" not in texts
        assert "does/not/exist.py" not in texts


class TestInvariantBaselineContextAndModes:
    def test_baseline_prefix_is_byte_identical_across_different_prs(self, tmp_path, monkeypatch):
        from gemini_review.context import build_codebase_context

        repo, base_sha = _init_temp_repo(
            tmp_path,
            {
                "src/a.py": "def a():\n    return 1\n",
                "src/b.py": "def b():\n    return 2\n",
                "docs/arch.md": "# Architecture\nDetails\n",
                "generated/junk.py": "IGNORED_BASELINE\n",
            },
        )
        # Simulate working tree at PR head where a.py changed
        (repo / "src" / "a.py").write_text("def a():\n    return 99\n", encoding="utf-8")
        monkeypatch.chdir(repo)

        pr_a = [{"filename": "src/a.py", "status": "modified", "patch": "@@ -2 +2 @@\n-    return 1\n+    return 99"}]
        pr_b = [{"filename": "src/b.py", "status": "modified", "patch": "@@ -2 +2 @@\n-    return 2\n+    return 42"}]
        cfg = {"context_exclude_patterns": ["generated/**"]}

        telemetry_a: dict = {}
        ctx_a = build_codebase_context(
            files=pr_a,
            config=cfg,
            context_telemetry=telemetry_a,
            excluded_files=["some/diff_only_exclude.py"],
            base_sha=base_sha,
        )

        telemetry_b: dict = {}
        ctx_b = build_codebase_context(
            files=pr_b,
            config=cfg,
            context_telemetry=telemetry_b,
            base_sha=base_sha,
        )

        assert ctx_a == ctx_b
        assert telemetry_a["context_mode"] == "full_baseline"
        assert telemetry_a["baseline_included"] is True
        assert telemetry_a["baseline_included_files"] == {"docs/arch.md", "src/a.py", "src/b.py"}
        assert "def a():\n    return 1" in ctx_a
        assert "return 99" not in ctx_a
        assert "IGNORED_BASELINE" not in ctx_a

    def test_context_mode_diff_only_and_sparse_and_full_routing(self, tmp_path, monkeypatch):
        from gemini_review.context import build_codebase_context

        repo, base_sha = _init_temp_repo(
            tmp_path,
            {
                "README.md": "# Repo\nOverview\n",
                "src/mod.py": "def f():\n    return 'base'\n",
            },
        )
        monkeypatch.chdir(repo)
        pr_files = [{"filename": "src/mod.py", "status": "modified", "patch": "@@ -1 +1 @@\n+x"}]

        # diff_only skips repo dump
        tel_diff: dict = {}
        ctx_diff = build_codebase_context(
            files=pr_files,
            config={"context_mode": "diff_only"},
            context_telemetry=tel_diff,
            base_sha=base_sha,
        )
        assert ctx_diff == ""
        assert tel_diff["context_mode"] == "diff_only"

        # sparse forces Sparse Context Mode even for tiny repos
        tel_sparse: dict = {}
        ctx_sparse = build_codebase_context(
            files=pr_files,
            config={"context_mode": "sparse", "max_context_bytes": 1_000_000},
            context_telemetry=tel_sparse,
            base_sha=base_sha,
        )
        assert tel_sparse["context_mode"] == "sparse"
        assert "Large Codebase" in ctx_sparse
        assert "README.md" in ctx_sparse

        # auto with tiny max_context_bytes falls through baseline to sparse mode
        tel_auto_small: dict = {}
        ctx_auto_small = build_codebase_context(
            files=pr_files,
            config={"context_mode": "auto", "max_context_bytes": 5},
            context_telemetry=tel_auto_small,
            base_sha=base_sha,
        )
        assert tel_auto_small["context_mode"] == "sparse"
        assert "Large Codebase" in ctx_auto_small

        # full overrides small max_context_bytes threshold
        tel_full: dict = {}
        ctx_full = build_codebase_context(
            files=pr_files,
            config={"context_mode": "full", "max_context_bytes": 5},
            context_telemetry=tel_full,
            base_sha=base_sha,
        )
        assert tel_full["context_mode"] == "full_baseline"
        assert "return 'base'" in ctx_full

    def test_baseline_falls_back_gracefully_when_ref_missing(self, tmp_path, monkeypatch, mocker, capsys):
        from gemini_review.context import build_codebase_context

        repo, _ = _init_temp_repo(tmp_path, {"README.md": "# Hi", "helper.py": "HELPER_WORKING_TREE"})
        monkeypatch.chdir(repo)
        mocker.patch("gemini_review.repo.ensure_git_ref_available", return_value=False)

        telemetry: dict = {}
        ctx = build_codebase_context(
            files=[{"filename": "main.py", "status": "modified"}],
            config={"max_context_bytes": 100_000},
            context_telemetry=telemetry,
            base_sha="nonexistent_sha",
        )
        assert telemetry.get("context_mode") == "full"
        assert not telemetry.get("baseline_included")
        assert "HELPER_WORKING_TREE" in ctx
        err = capsys.readouterr().err
        assert "Warning:" in err
        assert "Working-Tree Context Mode" in err
        assert "implicit prefix caching will not hit across commits" in err

    def test_main_baseline_integration_eliminates_duplicate_full_content(self, tmp_path, monkeypatch, mocker):
        """End-to-end main() builds base_sha prefix first and omits redundant Full Current File Content."""
        import json

        from google.genai import types

        from gemini_pr_review import main

        orig_body = "BASE_APP_LINE_1\nBASE_APP_LINE_2\n"
        repo, base_sha = _init_temp_repo(
            tmp_path,
            {
                "src/app.py": orig_body,
                "helper.py": "HELPER_BODY\n",
            },
        )
        head_body = "BASE_APP_LINE_1\nHEAD_CHANGED_LINE_2\n"
        (repo / "src" / "app.py").write_text(head_body, encoding="utf-8")
        _git(repo, "commit", "-am", "pr change")
        head_sha = _git(repo, "rev-parse", "HEAD")

        event_file = tmp_path / "event.json"
        event_file.write_text(
            json.dumps(
                {
                    "pull_request": {
                        "number": 7,
                        "head": {"sha": head_sha},
                        "base": {"sha": base_sha},
                    }
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.chdir(repo)
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_file))
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_SKIP_INLINE_SUGGESTIONS", "false")
        monkeypatch.setenv("GEMINI_INCLUDE_COMMENT_HISTORY", "false")
        monkeypatch.setenv("GEMINI_PERSONA", "straight")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

        mocker.patch(
            "gemini_review.get_pr_files",
            return_value=[
                {
                    "filename": "src/app.py",
                    "status": "modified",
                    "patch": "@@ -1,2 +1,2 @@\n BASE_APP_LINE_1\n-BASE_APP_LINE_2\n+HEAD_CHANGED_LINE_2",
                }
            ],
        )
        mocker.patch("gemini_review.post_review")
        mocker.patch("gemini_review.post_commit_status")

        mock_client = mocker.MagicMock()
        mock_client.models.count_tokens.return_value = mocker.Mock(total_tokens=500)
        resp = mocker.Mock()
        resp.text = json.dumps({"summary": "LGTM", "general_feedback": [], "comments": []})
        resp.candidates = [
            mocker.Mock(content=types.Content(role="model", parts=[types.Part.from_text(text=resp.text)]))
        ]
        resp.function_calls = None
        resp.usage_metadata = mocker.Mock(
            prompt_token_count=500,
            cached_content_token_count=0,
            candidates_token_count=20,
            thoughts_token_count=0,
            total_token_count=520,
        )
        mock_client.models.generate_content.return_value = resp
        mocker.patch("google.genai.Client", return_value=mock_client)

        main()

        from gemini_pr_review import BASELINE_CONTEXT_ACK

        sent = mock_client.models.generate_content.call_args.kwargs["contents"]
        assert isinstance(sent, list)
        assert len(sent) == 3
        assert sent[0].role == "user"
        assert sent[1].role == "model"
        assert sent[1].parts[0].text == BASELINE_CONTEXT_ACK
        assert sent[2].role == "user"

        turn0_text = "\n".join(p.text for p in sent[0].parts if getattr(p, "text", None))
        turn2_text = "\n".join(p.text for p in sent[2].parts if getattr(p, "text", None))
        assert "Full Codebase Baseline" in turn0_text
        assert "HELPER_BODY" in turn0_text
        assert "--- Full Current File Content ---" not in turn2_text
        assert "Pre-PR baseline content is already included in Repository Context above." in turn2_text
        assert "+ | HEAD_CHANGED_LINE_2" in turn2_text
        assert "Pull Request Number" in turn2_text
        assert "#7" in turn2_text

        gen_cfg = mock_client.models.generate_content.call_args.kwargs["config"]
        assert "Pull Request Number" not in gen_cfg.system_instruction

    def test_get_git_blob_rejects_empty_path(self, mocker):
        from gemini_review.repo import get_git_blob

        mock_run = mocker.patch("gemini_review.repo.subprocess.run")
        assert get_git_blob("", "HEAD") is None
        assert get_git_blob("./", "HEAD") is None
        mock_run.assert_not_called()

    def test_stage1_budget_fallback_restores_full_content_when_baseline_dropped(self, tmp_path, monkeypatch, mocker):
        """When Stage 1 drops full_baseline context, pr_diff_prompt rebuilds without stale baseline note."""
        import json

        from google.genai import types

        from gemini_pr_review import main

        repo, base_sha = _init_temp_repo(
            tmp_path,
            {
                "src/app.py": "BASE_APP_1\nBASE_APP_2\n",
                "big_background.py": "BG " * 4000,
            },
        )
        (repo / "src" / "app.py").write_text("BASE_APP_1\nHEAD_APP_UNIQUE\n", encoding="utf-8")
        _git(repo, "commit", "-am", "pr edit")
        head_sha = _git(repo, "rev-parse", "HEAD")

        event_file = tmp_path / "event.json"
        event_file.write_text(
            json.dumps(
                {
                    "pull_request": {
                        "number": 9,
                        "head": {"sha": head_sha},
                        "base": {"sha": base_sha},
                    }
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.chdir(repo)
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_file))
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_SKIP_INLINE_SUGGESTIONS", "false")
        monkeypatch.setenv("GEMINI_INCLUDE_COMMENT_HISTORY", "false")
        monkeypatch.setenv("GEMINI_PERSONA", "straight")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
        monkeypatch.setenv("GEMINI_MAX_PROMPT_TOKENS", "500")
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

        mocker.patch(
            "gemini_review.get_pr_files",
            return_value=[
                {
                    "filename": "src/app.py",
                    "status": "modified",
                    "patch": "@@ -1,2 +1,2 @@\n BASE_APP_1\n-BASE_APP_2\n+HEAD_APP_UNIQUE",
                }
            ],
        )
        mocker.patch("gemini_review.post_review")
        mocker.patch("gemini_review.post_commit_status")

        mock_client = mocker.MagicMock()
        # First call (with background baseline) exceeds budget=500; second call (rebuilt diff only) fits <= 500
        mock_client.models.count_tokens.side_effect = [
            mocker.Mock(total_tokens=2000),
            mocker.Mock(total_tokens=200),
        ]
        resp = mocker.Mock()
        resp.text = json.dumps({"summary": "LGTM", "general_feedback": [], "comments": []})
        resp.candidates = [
            mocker.Mock(content=types.Content(role="model", parts=[types.Part.from_text(text=resp.text)]))
        ]
        resp.function_calls = None
        resp.usage_metadata = mocker.Mock(
            prompt_token_count=200,
            cached_content_token_count=0,
            candidates_token_count=20,
            thoughts_token_count=0,
            total_token_count=220,
        )
        mock_client.models.generate_content.return_value = resp
        mocker.patch("google.genai.Client", return_value=mock_client)

        main()

        sent = mock_client.models.generate_content.call_args.kwargs["contents"]
        assert isinstance(sent, str)
        assert "Pre-PR baseline content is already included" not in sent
        assert "--- Full Current File Content ---" in sent
        assert "HEAD_APP_UNIQUE" in sent


def test_auto_mode_switches_directly_to_sparse_when_baseline_exceeds_max_context_bytes(tmp_path, monkeypatch, capsys):
    """When baseline_total_size > max_context_bytes in auto mode, go straight to Sparse Mode.

    Regression guard: subtracting PR-modified files in Working-Tree fallback must NEVER shrink
    the remaining files back below max_context_bytes and accidentally enter Working-Tree Full Mode.
    """
    from gemini_review.context import build_codebase_context

    # Real git repo: big PR-modified file (700 B) + small other file (300 B) => 1,000 B > 800 B limit
    repo, base_sha = _init_temp_repo(
        tmp_path,
        {"README.md": "R" * 300, "big_pr_file.py": "X" * 700},
    )
    monkeypatch.chdir(repo)
    monkeypatch.setenv("GEMINI_CONTEXT_MODE", "auto")
    monkeypatch.setenv("GEMINI_MAX_CONTEXT_BYTES", "800")

    telemetry: dict = {}
    ctx = build_codebase_context(
        [{"filename": "big_pr_file.py", "status": "modified", "patch": "+y"}],
        {},
        base_sha=base_sha,
        context_telemetry=telemetry,
    )

    assert telemetry["context_mode"] == "sparse"
    assert telemetry["baseline_included"] is True
    assert telemetry["baseline_included_files"] == {"README.md"}
    assert "=== Repository Context (Large Codebase) ===" in ctx
    assert "=== Repository Context (Full Codebase) ===" not in ctx
    stderr_out = capsys.readouterr().err
    assert "exceeds max_context_bytes (800 bytes); switching directly to Sparse Context Mode" in stderr_out


def test_sparse_mode_invariant_turn0_across_different_prs_and_dynamic_selections(tmp_path, monkeypatch, mocker):
    """In Sparse Mode with base_sha, Turn 0 (file tree + core docs) stays byte-identical across PRs.

    PR edits to core docs, newly added files, and differing dynamic context selections must NEVER
    mutate Turn 0; dynamically selected files are routed into dynamic_context_parts (Turn 2).
    """
    import json

    from gemini_review.context import build_codebase_context

    repo, base_sha = _init_temp_repo(
        tmp_path,
        {
            "README.md": "BASE_README_" + ("R" * 200),
            "AGENTS.md": "BASE_AGENTS_" + ("A" * 150),
            "src/a.py": "BASE_A_" + ("a" * 400),
            "src/b.py": "BASE_B_" + ("b" * 400),
            "src/c.py": "BASE_C_" + ("c" * 400),
        },
    )
    monkeypatch.chdir(repo)
    monkeypatch.setenv("GEMINI_CONTEXT_MODE", "auto")
    monkeypatch.setenv("GEMINI_MAX_CONTEXT_BYTES", "800")

    mock_client = mocker.MagicMock()

    # PR 1: edits README.md (a core doc) and src/a.py; dynamic selection picks src/b.py
    (repo / "README.md").write_text("HEAD_EDITED_README_PR1", encoding="utf-8")
    (repo / "src/a.py").write_text("HEAD_EDITED_A_PR1", encoding="utf-8")
    mock_client.models.generate_content.return_value = mocker.Mock(
        text=json.dumps({"selected_files": ["src/b.py"], "reasoning": "PR1 needs src/b.py"}),
        usage_metadata=None,
    )
    dyn_1: list[str] = []
    tel_1: dict = {}
    ctx_1 = build_codebase_context(
        [
            {"filename": "README.md", "status": "modified", "patch": "+HEAD_EDITED_README_PR1"},
            {"filename": "src/a.py", "status": "modified", "patch": "+HEAD_EDITED_A_PR1"},
        ],
        {},
        client=mock_client,
        model="gemini-helium",
        base_sha=base_sha,
        context_telemetry=tel_1,
        dynamic_context_parts=dyn_1,
    )

    # PR 2: adds src/new_file.py and edits src/b.py; dynamic selection picks src/c.py
    (repo / "src/new_file.py").write_text("NEW_FILE_PR2", encoding="utf-8")
    (repo / "src/b.py").write_text("HEAD_EDITED_B_PR2", encoding="utf-8")
    mock_client.models.generate_content.return_value = mocker.Mock(
        text=json.dumps({"selected_files": ["src/c.py"], "reasoning": "PR2 needs src/c.py"}),
        usage_metadata=None,
    )
    dyn_2: list[str] = []
    tel_2: dict = {}
    ctx_2 = build_codebase_context(
        [
            {"filename": "src/new_file.py", "status": "added", "patch": "+NEW_FILE_PR2"},
            {"filename": "src/b.py", "status": "modified", "patch": "+HEAD_EDITED_B_PR2"},
        ],
        {},
        client=mock_client,
        model="gemini-helium",
        base_sha=base_sha,
        context_telemetry=tel_2,
        dynamic_context_parts=dyn_2,
    )

    # Turn 0 MUST be byte-identical across both PRs
    assert ctx_1 == ctx_2
    assert "BASE_README_" in ctx_1
    assert "BASE_AGENTS_" in ctx_1
    assert "HEAD_EDITED_README_PR1" not in ctx_1
    assert "src/new_file.py" not in ctx_1
    assert "Dynamically Selected" not in ctx_1
    assert "BASE_B_" not in ctx_1
    assert "BASE_C_" not in ctx_1

    # Dynamically selected files live strictly in dynamic_context_parts (Turn 2)
    dyn_1_text = "\n".join(dyn_1)
    dyn_2_text = "\n".join(dyn_2)
    assert "Dynamically Selected" in dyn_1_text
    assert "BASE_B_" in dyn_1_text
    assert "Dynamically Selected" in dyn_2_text
    assert "BASE_C_" in dyn_2_text

    # Core baseline files are recorded for Full Current File Content deduplication
    assert tel_1["context_mode"] == "sparse"
    assert tel_1["baseline_included"] is True
    assert tel_1["baseline_included_files"] == {"README.md", "AGENTS.md"}
    assert tel_2["baseline_included_files"] == {"README.md", "AGENTS.md"}
