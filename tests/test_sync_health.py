#!/usr/bin/env python3
"""/health answers 503 when a repo has been stuck for over 15 minutes.

Everything runs against throwaway local git repos: a bare repo stands in for
GitHub, a second clone for whoever rewrites its history.
"""

import logging
import os
import shutil
import tempfile
from unittest.mock import Mock

import git
from starlette.testclient import TestClient

from operations_queue import OperationsQueue
from persistence import PersistenceManager
from web_server import create_server
from webhook_handler import WebhookProcessor

RELAY = "aaaaaaaa-0000-0000-0000-000000000000"
FOLDER = "bbbbbbbb-0000-0000-0000-000000000000"
REPO_KEY = f"{RELAY}/{FOLDER}"
MINUTE = 60


class TestSyncHealth:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persistence = PersistenceManager(self.temp_dir)
        self.now = 1000.0
        self.persistence.health.clock = lambda: self.now

        self.remote_path = os.path.join(self.temp_dir, "remote.git")
        git.Repo.init(self.remote_path, bare=True, initial_branch="main")
        self.work_path = os.path.join(self.temp_dir, "work")
        self.repo = git.Repo.init(self.work_path, initial_branch="main")
        self.repo.create_remote("origin", self.remote_path)
        self._identity(self.repo)
        self._write("notes.md", "first\n")
        self.repo.git.add(A=True)
        self.repo.index.commit("seed")
        self.repo.git.push("-u", "origin", "main")
        self.persistence.git_repos[REPO_KEY] = self.repo

        server = create_server(
            Mock(spec=WebhookProcessor), Mock(spec=OperationsQueue), "", self.persistence
        )
        self.client = TestClient(server.app)

    def teardown_method(self):
        shutil.rmtree(self.temp_dir)

    @staticmethod
    def _identity(repo):
        with repo.config_writer() as cw:
            cw.set_value("user", "name", "Test Sync")
            cw.set_value("user", "email", "test@example.com")

    def _write(self, name, content, root=None):
        with open(os.path.join(root or self.work_path, name), "w") as f:
            f.write(content)

    def _tick(self, minutes_later=0):
        self.now += minutes_later * MINUTE
        self.persistence._push_retry_backoff.clear()  # it runs on wall clock time
        self.persistence.commit_changes()

    def _health(self):
        response = self.client.get("/health")
        return response.status_code, response.json()

    def _reject_pushes(self):
        hook = os.path.join(self.remote_path, "hooks", "pre-receive")
        self._write("pre-receive", "#!/bin/sh\nexit 1\n", os.path.dirname(hook))
        os.chmod(hook, 0o755)
        return hook

    def _rewrite_remote(self, content):
        """Force-push a new history for notes.md from another clone."""
        other = git.Repo.clone_from(self.remote_path, os.path.join(self.temp_dir, "other"))
        self._identity(other)
        self._write("notes.md", content, other.working_tree_dir)
        other.git.add(A=True)
        other.git.commit("--amend", "--reset-author", "-m", "rewritten")
        other.git.push("--force", "origin", "main")

    def _problem(self, step, minutes):
        return {"repo": FOLDER, "step": step, "minutes": minutes}

    def test_healthy(self):
        self._write("notes.md", "second\n")
        self._tick()
        self._tick(minutes_later=10)
        self._tick(minutes_later=10)

        assert self._health() == (200, {"status": "healthy"})

    def test_unpushed_for_over_15_minutes(self):
        self._reject_pushes()
        self._write("notes.md", "second\n")
        self._tick()
        self._tick(minutes_later=15)
        assert self._health()[0] == 200  # not yet over the limit

        self._tick(minutes_later=1)

        assert self._health() == (
            503,
            {"status": "unhealthy", "problems": [self._problem("push", 16)]},
        )

    def test_recovers(self):
        hook = self._reject_pushes()
        self._write("notes.md", "second\n")
        self._tick()
        self._tick(minutes_later=20)
        assert self._health()[0] == 503

        os.remove(hook)
        self._tick()

        assert self._health() == (200, {"status": "healthy"})

    def test_rewritten_remote_is_logged_once(self, caplog):
        self._rewrite_remote("someone else's history\n")
        self._write("notes.md", "second\n")

        with caplog.at_level(logging.WARNING, logger="persistence"):
            self._tick()
            self._tick(minutes_later=20)

        rewritten = [r for r in caplog.messages if "history was rewritten" in r]
        assert len(rewritten) == 1
        assert REPO_KEY in rewritten[0]
        assert self._health()[0] == 200  # this sync got through it

    def test_rewritten_remote_that_stays_stuck(self):
        self._rewrite_remote("someone else's history\n")
        self._reject_pushes()
        self._write("new.md", "not on the remote yet\n")
        self._tick()
        self._tick(minutes_later=20)

        status, body = self._health()
        assert status == 503
        assert "push" in [p["step"] for p in body["problems"]]

    def test_ordinary_remote_commit_is_not_called_a_rewrite(self, caplog):
        other = git.Repo.clone_from(self.remote_path, os.path.join(self.temp_dir, "other"))
        self._identity(other)
        self._write("other.md", "theirs\n", other.working_tree_dir)
        other.git.add(A=True)
        other.git.commit("-m", "theirs")
        other.git.push("origin", "main")
        self._write("notes.md", "second\n")

        with caplog.at_level(logging.WARNING, logger="persistence"):
            self._tick()

        assert not [r for r in caplog.messages if "history was rewritten" in r]
        assert self._health()[0] == 200

    def test_failed_commit_leaves_changes_uncommitted(self):
        hook = os.path.join(self.repo.git_dir, "hooks", "pre-commit")
        self._write("pre-commit", "#!/bin/sh\nexit 1\n", os.path.dirname(hook))
        os.chmod(hook, 0o755)
        self._write("notes.md", "second\n")
        self._tick()
        self._tick(minutes_later=16)
        assert self._health() == (
            503,
            {"status": "unhealthy", "problems": [self._problem("commit", 16)]},
        )

        os.remove(hook)
        self._tick()

        assert self._health()[0] == 200

    def test_failed_pull(self):
        shutil.move(self.remote_path, self.remote_path + ".gone")
        self._write("notes.md", "second\n")
        self._tick()
        self._tick(minutes_later=16)

        status, body = self._health()
        assert status == 503
        assert [p["step"] for p in body["problems"]] == ["pull", "push"]

        shutil.move(self.remote_path + ".gone", self.remote_path)
        self._tick()

        assert self._health()[0] == 200

    def test_detached_head_counts_as_unpushed(self):
        self.repo.git.checkout("--detach")
        self._tick()
        self._tick(minutes_later=16)

        assert self._health()[1]["problems"] == [self._problem("push", 16)]

    def test_commit_timer_that_stops_coming_round(self):
        self._tick()
        self.now += 16 * MINUTE

        assert self._health()[1]["problems"] == [self._problem("not checked", 16)]

        self.persistence.health.started(REPO_KEY)
        self.now += 16 * MINUTE

        assert self._health()[1]["problems"] == [self._problem("sync running", 16)]

    def test_answer_names_the_repository_only(self):
        config = os.path.join(self.temp_dir, "git_connectors.toml")
        self._write(
            "git_connectors.toml",
            f'[[git_connector]]\nshared_folder_id = "{FOLDER}"\nrelay_id = "{RELAY}"\n'
            'url = "https://sometoken@github.com/Org/team-notes.git"\n',
            os.path.dirname(config),
        )
        self.persistence.git_config.reload_config()
        self._reject_pushes()
        self._write("secret plan.md", "private words\n")
        self._tick()
        self._tick(minutes_later=16)

        assert self._health()[1] == {
            "status": "unhealthy",
            "problems": [{"repo": "team-notes", "step": "push", "minutes": 16}],
        }
