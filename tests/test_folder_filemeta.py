#!/usr/bin/env python3
"""Folder file lists without decoding whole folder docs (December 2026).

Edits in the Lens Edu folder took 3-4 minutes to reach lens-edu-staging. Prod
logs (11-17 Dec) showed why: every time the sync needed a folder's file list
(a folder-doc webhook, or a webhook for a doc it did not know yet, which
refreshes every folder) it downloaded the whole folder doc through as-update
and decoded it in Python, 88-138 s for Lens Edu, on the one worker every
sync waits on. A new file needed that twice. Then the folder sync read and
hashed every Lens Edu file again (about 15 s) to find the few that changed.

1. RelayClient.fetch_folder_filemeta asks the relay's GET /d/<doc>/filemeta
   for just the file list, and downloads the whole doc only when that route
   fails or the relay has none.
2. The sync engine gets every folder file list through it.
3. An ordinary folder sync leaves alone the paths whose entry is unchanged
   since the last sync applied it, whose file is on disk, and that have a
   hash to trust. A forced reconcile sweep still checks every path.
"""

import errno
import hashlib
import os
import shutil
import tempfile
from datetime import datetime, timezone
from unittest.mock import MagicMock

import git
import pytest
import requests
from pycrdt import Doc, Map

import relay_client as relay_client_module
from models import OperationType, SyncRequest
from persistence import PersistenceManager
from relay_client import RelayClient
from s3rn import S3RemoteFolder
from sync_engine import SyncEngine

RELAY_ID = "11111111-1111-4111-8111-111111111111"
FOLDER_ID = "22222222-2222-4222-8222-222222222222"
DOC_ID = "33333333-3333-4333-8333-333333333333"
OTHER_ID = "44444444-4444-4444-8444-444444444444"
IMAGE_ID = "55555555-5555-4555-8555-555555555555"
DOC_PATH = "/Lenses/test-lens.md"
OTHER_PATH = "/Lenses/other.md"
IMAGE_PATH = "/attachments/figure.png"
CONTENT = "---\ntitle: Test\n---\nsynced content\n"
NEW_CONTENT = "---\ntitle: Test\n---\nedited content\n"
T0 = datetime(2026, 12, 17, tzinfo=timezone.utc)

FILEMETA = {
    DOC_PATH: {"id": DOC_ID, "type": "markdown", "version": 0},
    "/Lenses": {"id": OTHER_ID, "type": "folder"},
}


# --- 1. RelayClient.fetch_folder_filemeta ------------------------------------


class FakeResponse:
    def __init__(self, status_code, body=None, text=None):
        self.status_code = status_code
        self._body = body
        self._text = text

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def folder_doc(filemeta):
    doc = Doc()
    meta = doc.get("filemeta_v0", type=Map)
    for path, entry in filemeta.items():
        meta[path] = entry
    return doc


@pytest.fixture
def client(monkeypatch):
    client = RelayClient("http://relay-server:8080/", "server-key")
    client.get_doc_object = MagicMock(return_value=folder_doc(FILEMETA))
    calls = []

    def answer(response):
        def fake_get(url, headers=None, timeout=None):
            calls.append({"url": url, "headers": headers, "timeout": timeout})
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(relay_client_module.requests, "get", fake_get)

    client.answer = answer
    client.route_calls = calls
    return client


FOLDER = S3RemoteFolder(RELAY_ID, FOLDER_ID)


def test_route_answer_is_used_without_downloading_the_doc(client):
    client.answer(FakeResponse(200, {"filemeta_v0": FILEMETA}))

    assert client.fetch_folder_filemeta(FOLDER) == FILEMETA

    client.get_doc_object.assert_not_called()
    (call,) = client.route_calls
    assert call["url"] == f"http://relay-server:8080/d/{RELAY_ID}-{FOLDER_ID}/filemeta"
    assert call["headers"] == {"Authorization": "Bearer server-key"}
    assert call["timeout"] is not None


def test_route_not_a_folder_answer_is_none_without_fallback(client):
    client.answer(FakeResponse(404, {"error": "not_a_folder"}))

    assert client.fetch_folder_filemeta(FOLDER) is None
    client.get_doc_object.assert_not_called()


def test_relay_without_the_route_falls_back_and_waits_before_trying_again(client, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(relay_client_module.time, "monotonic", lambda: now[0])
    client.answer(FakeResponse(404, None, text=""))  # axum's bare 404

    assert client.fetch_folder_filemeta(FOLDER) == FILEMETA
    assert client.get_doc_object.call_count == 1
    assert len(client.route_calls) == 1

    # Within the window the route is not asked again.
    now[0] += RelayClient.FILEMETA_ROUTE_RETRY_SECONDS - 1
    assert client.fetch_folder_filemeta(FOLDER) == FILEMETA
    assert len(client.route_calls) == 1
    assert client.get_doc_object.call_count == 2

    # After it, a relay upgraded meanwhile is picked up.
    now[0] += 2
    client.answer(FakeResponse(200, {"filemeta_v0": {"/new.md": {"id": DOC_ID}}}))
    assert client.fetch_folder_filemeta(FOLDER) == {"/new.md": {"id": DOC_ID}}
    assert len(client.route_calls) == 2
    assert client.get_doc_object.call_count == 2


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse(500, None),
        FakeResponse(401, {"error": "unauthorized"}),
        FakeResponse(200, {"something": "else"}),
        requests.ConnectionError("connection refused"),
        requests.Timeout("read timed out"),
    ],
)
def test_other_route_failures_fall_back_for_that_call_only(client, response):
    client.answer(response)

    assert client.fetch_folder_filemeta(FOLDER) == FILEMETA
    assert client.get_doc_object.call_count == 1

    client.answer(FakeResponse(200, {"filemeta_v0": {"/x.md": {"id": DOC_ID}}}))
    assert client.fetch_folder_filemeta(FOLDER) == {"/x.md": {"id": DOC_ID}}
    assert client.get_doc_object.call_count == 1


def test_fallback_doc_without_filemeta_is_none(client):
    client.answer(requests.ConnectionError("down"))
    client.get_doc_object.return_value = Doc()

    assert client.fetch_folder_filemeta(FOLDER) is None


# --- 2 and 3. The sync engine ---------------------------------------------------


class Harness:
    """Real PersistenceManager + SyncEngine over a tempdir, mocked relay client."""

    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.pm = PersistenceManager(self.temp_dir)
        self.relay_client = MagicMock()
        self.relay_client.fetch_document_content.return_value = CONTENT
        self.engine = SyncEngine(self.temp_dir, self.relay_client, self.pm)
        self.pm.load_persistent_data(RELAY_ID)
        self.pm.filemeta_folders[RELAY_ID][FOLDER_ID] = {}
        self.pm._build_resource_index(RELAY_ID)
        self.pm.init_git_repo(RELAY_ID, FOLDER_ID)
        self.filemeta = {path: dict(entry) for path, entry in FILEMETA.items()}
        self.checked = []
        real_check = self.engine.should_update_file

        def counting_check(relay_id, doc_id, metadata, full_path, force=False):
            self.checked.append(doc_id)
            return real_check(relay_id, doc_id, metadata, full_path, force)

        self.engine.should_update_file = counting_check

    def teardown_method(self):
        shutil.rmtree(self.temp_dir)

    def local_path(self, path):
        folder_path = self.pm.get_folder_path_with_prefix(RELAY_ID, FOLDER_ID)
        return os.path.join(folder_path, path.lstrip("/"))

    def sync(self, force=False):
        """One folder sync as the folder-doc webhook runs it."""
        old = self.pm.filemeta_folders[RELAY_ID].get(FOLDER_ID, {})
        new = {path: dict(entry) for path, entry in self.filemeta.items()}
        self.pm.filemeta_folders[RELAY_ID][FOLDER_ID] = new
        self.pm.rebuild_resource_index(RELAY_ID)
        self.checked.clear()
        return self.engine.apply_remote_folder_changes(
            RELAY_ID, S3RemoteFolder(RELAY_ID, FOLDER_ID), old, new, force=force
        )

    @staticmethod
    def ops_for(operations, path):
        return [op for op in operations if op.path == path]


class TestEngineUsesTheFileListRoute(Harness):
    def test_folder_webhook_fetches_only_the_file_list(self):
        self.relay_client.fetch_folder_filemeta.return_value = dict(self.filemeta)

        result = self.engine.process_document_change(RELAY_ID, FOLDER_ID, T0)

        assert result.success
        self.relay_client.fetch_folder_filemeta.assert_called_once()
        self.relay_client.get_doc_object.assert_not_called()
        self.relay_client.get_document_structure.assert_not_called()
        with open(self.local_path(DOC_PATH), encoding="utf-8") as f:
            assert f.read() == CONTENT

    def test_folder_webhook_without_filemeta_fails_as_before(self):
        self.relay_client.fetch_folder_filemeta.return_value = None

        result = self.engine.process_document_change(RELAY_ID, FOLDER_ID, T0)

        assert not result.success
        assert "missing filemeta_v0" in result.error

    def test_folder_sweep_request_fetches_only_the_file_list(self):
        self.relay_client.fetch_folder_filemeta.return_value = dict(self.filemeta)

        result = self.engine.process_sync_request(
            SyncRequest(resource=S3RemoteFolder(RELAY_ID, FOLDER_ID), timestamp=T0)
        )

        assert result.success
        self.relay_client.get_document_structure.assert_not_called()
        assert os.path.exists(self.local_path(DOC_PATH))

    def test_unknown_doc_refresh_uses_the_file_list_route(self):
        self.relay_client.fetch_folder_filemeta.return_value = dict(self.filemeta)

        result = self.engine.process_document_change(RELAY_ID, DOC_ID, T0)

        assert result.success
        self.relay_client.get_doc_object.assert_not_called()
        with open(self.local_path(DOC_PATH), encoding="utf-8") as f:
            assert f.read() == CONTENT


class TestOrdinarySyncLeavesSettledPathsAlone(Harness):
    def settle(self):
        """Write the files, then a second sync finds them right: settled."""
        self.sync()
        operations = self.sync()
        assert DOC_ID in self.checked
        assert self.ops_for(operations, DOC_PATH)[0].type == OperationType.NOOP

    def add_other_and_sync(self):
        """Some other change in the folder: an ordinary folder sync."""
        self.filemeta[OTHER_PATH] = {"id": OTHER_ID, "type": "markdown"}
        return self.sync()

    def read(self, path=DOC_PATH):
        with open(self.local_path(path), encoding="utf-8") as f:
            return f.read()

    def test_settled_doc_is_not_rechecked(self):
        self.settle()

        operations = self.add_other_and_sync()

        assert DOC_ID not in self.checked
        assert not self.ops_for(operations, DOC_PATH)
        # The new file is still created.
        assert self.ops_for(operations, OTHER_PATH)[0].type == OperationType.CREATE

    def test_a_file_written_by_a_sync_is_checked_once_more_before_it_settles(self):
        self.sync()  # CREATE

        self.add_other_and_sync()

        assert DOC_ID in self.checked

    def test_changed_entry_is_rechecked(self):
        self.settle()
        self.filemeta[DOC_PATH]["version"] = 1

        self.sync()

        assert DOC_ID in self.checked

    def test_file_missing_on_disk_is_recreated(self):
        self.settle()
        os.remove(self.local_path(DOC_PATH))

        operations = self.add_other_and_sync()

        assert self.ops_for(operations, DOC_PATH)[0].type == OperationType.CREATE
        assert self.read() == CONTENT

    def test_file_changed_on_disk_is_repaired(self):
        self.settle()
        with open(self.local_path(DOC_PATH), "w", encoding="utf-8") as f:
            f.write("---\ntit")  # e.g. truncated, or rewritten by a checkout

        self.add_other_and_sync()

        assert self.read() == CONTENT

    def test_external_push_pulled_in_is_reverted(self):
        # From review: init_git_repo pulls before each folder sync, and an
        # external push to the mirror lands in the working tree.
        self.settle()
        repo = self.pm.get_git_repo(RELAY_ID, FOLDER_ID)
        bare = os.path.join(self.temp_dir, "remote.git")
        git.Repo.init(bare, bare=True, initial_branch="main")
        repo.create_remote("origin", bare)
        repo.git.add(A=True)
        repo.index.commit("sync")
        repo.git.push("--set-upstream", "origin", "main")
        other = git.Repo.clone_from(bare, os.path.join(self.temp_dir, "other"))
        with open(os.path.join(other.working_tree_dir, DOC_PATH.lstrip("/")), "w") as f:
            f.write("an external edit\n")
        other.git.add(A=True)
        other.index.commit("external")
        other.git.push("origin", "main")
        self.pm.init_git_repo(RELAY_ID, FOLDER_ID)
        assert self.read() == "an external edit\n"

        self.add_other_and_sync()

        assert self.read() == CONTENT

    def test_doc_webhook_write_that_fails_half_way_is_repaired(self):
        # From review: the doc webhook's export truncates the file, then dies
        # (ENOSPC); the webhook still reports success, so nothing retries it.
        self.settle()
        real_write = self.pm.write_file_content

        def enospc(document_resource, path, content, file_hash=None):
            with open(self.local_path(path), "w", encoding="utf-8") as f:
                f.write(content[:7])
            raise OSError(errno.ENOSPC, "No space left on device")

        self.pm.write_file_content = enospc
        self.relay_client.fetch_document_content.return_value = NEW_CONTENT
        assert self.engine.process_document_change(RELAY_ID, DOC_ID, T0).success
        self.pm.write_file_content = real_write

        self.add_other_and_sync()

        assert self.read() == NEW_CONTENT

    def test_export_hash_moved_on_elsewhere_is_rechecked(self):
        # From review: a doc's own webhook can export it to another path (a
        # stale resource index entry) and move its export hash on, leaving
        # this file untouched but behind.
        self.settle()
        self.pm.document_hashes[RELAY_ID][DOC_ID] = hashlib.sha256(
            NEW_CONTENT.encode("utf-8")
        ).hexdigest()
        self.relay_client.fetch_document_content.return_value = NEW_CONTENT

        self.add_other_and_sync()

        assert self.read() == NEW_CONTENT

    def test_doc_never_exported_by_us_is_fetched(self):
        # On disk but with no export hash (e.g. state lost): fetch it once.
        self.settle()
        self.pm.document_hashes[RELAY_ID].pop(DOC_ID)
        self.relay_client.fetch_document_content.reset_mock()

        self.add_other_and_sync()

        assert DOC_ID in self.checked
        self.relay_client.fetch_document_content.assert_called()

    def test_failed_path_is_retried_by_the_next_sync(self):
        self.relay_client.fetch_document_content.return_value = None
        operations = self.sync()
        assert self.ops_for(operations, DOC_PATH)[0].error
        # A file appears there anyway, with an export hash: still not trusted.
        os.makedirs(os.path.dirname(self.local_path(DOC_PATH)), exist_ok=True)
        with open(self.local_path(DOC_PATH), "w", encoding="utf-8") as f:
            f.write("partial\n")
        self.pm.document_hashes[RELAY_ID][DOC_ID] = "stale"

        self.add_other_and_sync()

        assert DOC_ID in self.checked

    def test_forced_sweep_rechecks_everything(self):
        self.settle()

        self.sync(force=True)

        assert DOC_ID in self.checked

    def test_first_sync_after_restart_rechecks_everything(self):
        self.settle()
        self.engine = SyncEngine(self.temp_dir, self.relay_client, self.pm)
        real_check = self.engine.should_update_file
        self.engine.should_update_file = lambda *a, **k: (
            self.checked.append(a[1]),
            real_check(*a, **k),
        )[1]

        self.add_other_and_sync()

        assert DOC_ID in self.checked

    def test_blob_change_taken_in_by_an_unknown_doc_refresh_is_still_applied(self):
        """An unknown-doc webhook refreshes the stored file list, taking in
        changes no folder sync has applied. The next folder sync finds the
        stored list equal to the new one, but must still apply them."""
        old_png, new_png = b"\x89PNG old", b"\x89PNG new"
        self.filemeta[IMAGE_PATH] = {
            "id": IMAGE_ID,
            "type": "image",
            "hash": hashlib.sha256(old_png).hexdigest(),
        }
        self.relay_client.fetch_s3_file_content.return_value = old_png
        self.sync()
        self.sync()  # the image is now settled
        with open(self.local_path(IMAGE_PATH), "rb") as f:
            assert f.read() == old_png

        # The image is replaced on the relay; a webhook for an unknown doc
        # refreshes the stored file list before the folder webhook is handled.
        self.filemeta[IMAGE_PATH]["hash"] = hashlib.sha256(new_png).hexdigest()
        self.relay_client.fetch_folder_filemeta.return_value = {
            path: dict(entry) for path, entry in self.filemeta.items()
        }
        self.engine._refresh_filemeta_and_lookup_resource(RELAY_ID, "not-a-known-doc")
        assert self.pm.filemeta_folders[RELAY_ID][FOLDER_ID][IMAGE_PATH]["hash"] == (
            hashlib.sha256(new_png).hexdigest()
        )
        self.relay_client.fetch_s3_file_content.return_value = new_png

        self.sync()

        with open(self.local_path(IMAGE_PATH), "rb") as f:
            assert f.read() == new_png


def test_each_file_list_fetch_is_logged_with_its_way_and_time(client, caplog):
    caplog.set_level("INFO", logger="relay_client")
    client.answer(FakeResponse(200, {"filemeta_v0": FILEMETA}))
    client.fetch_folder_filemeta(FOLDER)
    client.answer(requests.ConnectionError("down"))
    client.fetch_folder_filemeta(FOLDER)

    lines = [r.getMessage() for r in caplog.records if "Folder file list" in r.getMessage()]
    assert len(lines) == 2
    assert lines[0].endswith("(filemeta route)") and "2 entries in" in lines[0]
    assert lines[1].endswith("(whole folder doc)")


def test_empty_file_list_from_the_route_is_none(client):
    # An empty list would make the folder sync delete every local file.
    client.answer(FakeResponse(200, {"filemeta_v0": {}}))

    assert client.fetch_folder_filemeta(FOLDER) is None
    client.get_doc_object.assert_not_called()


def test_empty_file_list_from_the_whole_doc_is_none(client):
    client.answer(requests.ConnectionError("down"))
    doc = Doc()
    doc.get("filemeta_v0", type=Map)
    client.get_doc_object.return_value = doc

    assert client.fetch_folder_filemeta(FOLDER) is None


@pytest.mark.parametrize(
    "configured, expected",
    [
        ("ys://relay-server:8080", "http://relay-server:8080"),
        ("yss://relay.example.org/", "https://relay.example.org"),
    ],
)
def test_ys_connection_strings_become_http_urls(client, configured, expected):
    client.relay_server_url = configured
    client.answer(FakeResponse(200, {"filemeta_v0": FILEMETA}))

    client.fetch_folder_filemeta(FOLDER)

    assert client.route_calls[0]["url"] == f"{expected}/d/{RELAY_ID}-{FOLDER_ID}/filemeta"
