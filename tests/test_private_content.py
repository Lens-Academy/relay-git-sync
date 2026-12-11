#!/usr/bin/env python3
"""Private videos reach git sealed: no link or transcript text in any commit."""

import base64
import os
import shutil
import tempfile
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

import private_content as pc
from persistence import PersistenceManager
from relay_client import RelayClient
from s3rn import S3RN, S3RemoteDocument, S3RemoteFile
from sync_engine import SyncEngine
from tests.test_authorship import AI, LUC, RelayDoc

KEY = bytes(range(32))
KEY_B64 = base64.b64encode(KEY).decode()

SECRET_URL = "https://www.youtube.com/watch?v=SECRETvideo1"
SECRET_WORDS = "Achilles sulks in his tent"
PRIVATE = (
    "---\n"
    'title: "Iliad, Lecture 3"\n'
    "channel: Iliad\n"
    f'url: "{SECRET_URL}"\n'
    "private: true\n"
    "---\n"
    "\n"
    f"0:00 - {SECRET_WORDS}.\n"
)
PUBLIC = PRIVATE.replace("private: true\n", "")
TIMINGS = b'[{"text":"Achilles","start":"0:00.40"}]'

# The same vector is in lens-platform core/content/tests/test_sealed.py: the
# platform must open what git sync seals.
VECTOR_SEALED = (
    "---\n"
    "title: Iliad, Lecture 3\n"
    "channel: Iliad\n"
    "private: true\n"
    "sealed: v1\n"
    "---\n"
    "\n"
    "lens-sealed:v1:\n"
    "VECTOR\n"
)
VECTOR_TOKEN = (
    "08xL6jzziy/p8HoBHQmG+YubKVj3FqCcnuLxkBYiTGRpPFtDEd+mfCNd2N8+OTs5tE3SVCHyn9VvOhRQ"
    "odeWOXNPrWP9O8Nb4hf6UhhvEsoaTL0J3BPSuiOt0nAZYL+q5otRLFdfj3FdZYQjBiRiN3jG9RfFcl5T"
    "QIWcSxu7g1T8kSK2VvGmcP0UxFRedUEvCemz2LDy94BZG0e7kJzrYSfbZy7hhzwnwDx11+KGmY/rmA0="
)


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv(pc.KEY_ENV, KEY_B64)


@pytest.mark.parametrize(
    "frontmatter, private",
    [
        ("private: true", True),
        ("Private: yes", True),
        ('"private": true', True),
        ("private:", True),
        ('private: "false"', True),
        ("  private: true", True),
        ("private: false\nprivate: true", True),
        ("private: false", False),
        ("private: False  # for now", False),
        ("privateNote: true", False),
        ("title: Private equity, explained", False),
        ("title: x", False),
        # The platform takes out comments and rejects pending changes before it
        # reads the frontmatter, so each of these is private there.
        ("{==private: true==}{>>Should this stay private?<<}", True),
        ("{--private: true--}", True),
        ("{--private--}: true", True),
        ("{~~private: true~>private: false~~}", True),
        ("%%licensed%%private: true", True),
        ("pri{++XYZ++}vate: true", True),
        # A flow mapping, and private: false in YAML the platform cannot read
        # (it then counts any private line).
        ("{title: A, url: u, private: true}", True),
        ('title: "a "quoted" b"\nprivate: false', True),
        ("title: a\ntitle: b\nprivate: false", True),
        ("private: false # {>>was true<<}", True),
    ],
)
def test_private_unless_certainly_public(frontmatter, private):
    assert pc.is_private_markdown(f"---\n{frontmatter}\n---\nbody\n") is private


def test_private_frontmatter_shapes():
    assert pc.is_private_markdown("﻿---\r\nprivate: true\r\n---\r\nbody")
    assert pc.is_private_markdown("--- \nprivate: true\n")  # no closing fence: errs to sealed
    # Not the shape the platform parses: sealed, though it says false.
    assert pc.is_private_markdown("---\r\nprivate: false\r\ntitle: x\r\n---\r\nbody")
    assert pc.is_private_markdown("\ufeff---\nprivate: false\n---\nbody")
    assert not pc.is_private_markdown("body\n---\nprivate: true\n---\n")
    assert not pc.is_private_markdown("private: true\n")


def test_sealed_by_content_in_any_folder():
    """Prevents: a private transcript moved out of video_transcripts/ being
    exported in the clear, while the platform still treats it as private."""
    assert pc.is_sealed_markdown(pc.text_for_git("/repo/articles/a.md", PRIVATE))
    assert pc.text_for_git("/repo/articles/a.md", PUBLIC) == PUBLIC


def test_a_title_that_says_the_marker_still_opens():
    tricky = PRIVATE.replace('"Iliad, Lecture 3"', '"About lens-sealed:v1: and ---"')
    sealed = pc.seal_markdown(tricky, KEY)
    assert pc.open_markdown(sealed, KEY) == tricky


def test_seal_is_deterministic_and_opens_only_with_its_key():
    token = pc.seal_bytes(b"words", KEY)
    assert token == pc.seal_bytes(b"words", KEY)
    assert pc.open_bytes(token, KEY) == b"words"
    with pytest.raises(Exception):
        pc.open_bytes(token, bytes(32))


def test_sealed_transcript_names_the_video_and_hides_the_rest():
    sealed = pc.text_for_git("/r/video_transcripts/a.md", PRIVATE)
    assert sealed.startswith(
        "---\ntitle: Iliad, Lecture 3\nchannel: Iliad\nprivate: true\nsealed: v1\n---\n"
    )
    assert "youtube" not in sealed and "Achilles" not in sealed
    assert all(len(line) <= 76 for line in sealed.splitlines())
    assert pc.open_markdown(sealed, KEY) == PRIVATE
    assert pc.plain("/r/video_transcripts/a.md", sealed.encode()) == PRIVATE.encode()
    assert pc.text_for_git("/r/video_transcripts/a.md", PUBLIC) == PUBLIC


def test_matches_the_vector_the_platform_opens():
    sealed = pc.seal_markdown(PRIVATE, KEY)
    token = "".join(sealed.split(pc.MARKER, 1)[1].split())
    assert sealed == VECTOR_SEALED.replace(
        "VECTOR\n", "\n".join(token[i : i + 76] for i in range(0, len(token), 76)) + "\n"
    )
    assert token == VECTOR_TOKEN


def test_names_left_out_when_the_frontmatter_does_not_parse():
    broken = "---\ntitle: a: b: c\nprivate: true\nurl: [\n---\nwords\n"
    sealed = pc.seal_markdown(broken, KEY)
    assert sealed.startswith("---\nprivate: true\nsealed: v1\n---\n")
    assert pc.open_markdown(sealed, KEY) == broken


def test_without_the_key_only_the_frontmatter_goes(monkeypatch):
    monkeypatch.setenv(pc.KEY_ENV, "not-a-key")
    sealed = pc.text_for_git("/r/video_transcripts/a.md", PRIVATE)
    assert (
        sealed == "---\ntitle: Iliad, Lecture 3\nchannel: Iliad\nprivate: true\nsealed: v1\n---\n"
    )
    assert pc.is_sealed_markdown(sealed) and pc.open_markdown(sealed, None) is None
    monkeypatch.delenv(pc.KEY_ENV)
    assert pc.load_key() is None


class TestTimings:
    def setup_method(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, "video_transcripts"))
        self.md = os.path.join(self.dir, "video_transcripts", "a.md")
        self.json = os.path.join(self.dir, "video_transcripts", "a.timestamps.json")

    def teardown_method(self):
        shutil.rmtree(self.dir)

    def write(self, path, data):
        with open(path, "wb") as f:
            f.write(data)

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def test_sealed_beside_a_private_transcript_or_none_yet(self):
        sealed = pc.bytes_for_git(self.json, TIMINGS)
        assert pc.is_sealed_sidecar(sealed) and b"Achilles" not in sealed
        assert pc.plain(self.json, sealed) == TIMINGS
        self.write(self.md, pc.text_for_git(self.md, PRIVATE).encode())
        assert pc.bytes_for_git(self.json, TIMINGS) == sealed
        self.write(self.md, PUBLIC.encode())
        assert pc.bytes_for_git(self.json, TIMINGS) == TIMINGS

    def test_sealed_beside_a_transcript_being_rewritten(self):
        """Prevents: a commit during a rewrite (the file truncated, not yet
        written) taking the transcript for public and opening its timings."""
        self.write(self.md, b"")
        assert pc.is_sealed_sidecar(pc.bytes_for_git(self.json, TIMINGS))
        for cut in (20, 40, 60):  # a sealed transcript, half written
            self.write(self.md, pc.text_for_git(self.md, PRIVATE).encode()[:cut])
            assert pc.is_sealed_sidecar(pc.bytes_for_git(self.json, TIMINGS))

    def test_timings_follow_their_transcript_whichever_came_first(self):
        # Timings first, then a public transcript: they open again.
        self.write(self.json, pc.bytes_for_git(self.json, TIMINGS))
        self.write(self.md, PUBLIC.encode())
        assert pc.seal_tree(self.dir, ["video_transcripts/a.md"]) == 1
        assert self.read(self.json) == TIMINGS
        # The transcript turns private: they seal.
        self.write(self.md, pc.text_for_git(self.md, PRIVATE).encode())
        assert pc.seal_tree(self.dir, ["video_transcripts/a.md"]) == 1
        assert pc.plain(self.json, self.read(self.json)) == TIMINGS
        assert pc.seal_tree(self.dir, ["video_transcripts/a.timestamps.json"]) == 0

    def test_a_transcript_moved_in_in_the_clear_is_sealed(self):
        self.write(self.md, PRIVATE.encode())
        self.write(self.json, TIMINGS)
        assert pc.seal_tree(self.dir, ["video_transcripts/a.md"]) == 2
        assert pc.open_markdown(self.read(self.md).decode(), KEY) == PRIVATE
        assert pc.plain(self.json, self.read(self.json)) == TIMINGS

    def test_timings_the_key_cannot_open_stay_sealed(self, monkeypatch):
        monkeypatch.delenv(pc.KEY_ENV)
        stub = pc.bytes_for_git(self.json, TIMINGS)
        self.write(self.json, stub)
        self.write(self.md, PUBLIC.encode())
        assert pc.seal_tree(self.dir, ["video_transcripts/a.md"]) == 0
        assert self.read(self.json) == stub


def test_files_in_the_clear_from_before_are_sealed_once(tmp_path):
    folder = tmp_path / "Lens Edu" / "video_transcripts"
    folder.mkdir(parents=True)
    (folder / "a.md").write_bytes(PRIVATE.replace("\n", "\r\n").encode())
    (folder / "a.timestamps.json").write_bytes(TIMINGS)
    (folder / "b.md").write_text(PUBLIC)
    (folder / "b.timestamps.json").write_bytes(TIMINGS)
    assert pc.seal_tree(str(tmp_path)) == 2
    sealed = (folder / "a.md").read_text()
    assert pc.open_markdown(sealed, KEY) == PRIVATE.replace("\n", "\r\n")
    assert (
        pc.plain(str(folder / "a.timestamps.json"), (folder / "a.timestamps.json").read_bytes())
        == TIMINGS
    )
    assert (folder / "b.md").read_text() == PUBLIC
    assert (folder / "b.timestamps.json").read_bytes() == TIMINGS
    assert pc.seal_tree(str(tmp_path)) == 0


RELAY_ID = "11111111-1111-4111-8111-111111111111"
FOLDER_ID = "22222222-2222-4222-8222-222222222222"
DOC_ID = "44444444-4444-4444-8444-444444444444"
FILE_ID = "55555555-5555-4555-8555-555555555555"
MD_PATH = "/Lens Edu/video_transcripts/iliad-lecture-3.md"
JSON_PATH = "/Lens Edu/video_transcripts/iliad-lecture-3.timestamps.json"


def replace_all(text):
    def change(t):
        del t[0 : len(t)]
        t.insert(0, text)

    return change


class TestCommits:
    """Relay doc -> export -> commit, with real git: nothing secret in history."""

    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.pm = PersistenceManager(self.temp_dir)
        self.relay_client = RelayClient("http://relay.test")
        self.relay_client.dm = MagicMock()
        self.doc = RelayDoc("---\ntitle: Draft\n---\n")
        compound = S3RN.get_compound_document_id(S3RemoteDocument(RELAY_ID, FOLDER_ID, DOC_ID))
        self.relay_client.dm.get_doc_as_update.side_effect = lambda cid: (
            self.doc.update() if cid == compound else None
        )
        self.engine = SyncEngine(self.temp_dir, self.relay_client, self.pm)
        self.pm.load_persistent_data(RELAY_ID)
        self.pm.filemeta_folders[RELAY_ID][FOLDER_ID] = {
            MD_PATH: {"id": DOC_ID, "type": "markdown"},
        }
        self.pm._build_resource_index(RELAY_ID)
        self.repo = self.pm.init_git_repo(RELAY_ID, FOLDER_ID)
        with self.repo.config_writer() as cw:
            cw.set_value("user", "name", "Relay Git Sync")
            cw.set_value("user", "email", "relay-git-sync@lensacademy.org")
        self.change()
        assert self.pm.commit_changes()

    def teardown_method(self):
        shutil.rmtree(self.temp_dir)

    def change(self):
        result = self.engine.process_document_change(RELAY_ID, DOC_ID, datetime.now(timezone.utc))
        assert result.success, result.error

    def write_timings(self, data):
        resource = S3RemoteFile(RELAY_ID, FOLDER_ID, FILE_ID)
        self.pm.write_binary_file_content(resource, JSON_PATH, data)

    def history(self):
        return self.repo.git.log("-p", "--all", "--format=%an %s%n%b")

    def head(self, path):
        return (self.repo.head.commit.tree / path.lstrip("/")).data_stream.read()

    def test_a_private_transcript_and_its_timings_never_reach_git_in_the_clear(self):
        # Luc and an AI make it private and paste the lecture in: their
        # authorship would split the commit by author, line by line.
        self.doc.edit(LUC, "human:Luc Brinkman", replace_all(PRIVATE))
        self.doc.edit(AI, "ai:opus-5.5:james", "1:00 - Patroclus falls.\n")
        self.write_timings(TIMINGS)  # while the transcript is still public
        self.change()
        assert self.pm.commit_changes()

        history = self.history()
        assert SECRET_URL not in history and "SECRETvideo1" not in history
        assert SECRET_WORDS not in history and "Patroclus" not in history
        assert b"Achilles" not in self.head(JSON_PATH)
        sealed = self.head(MD_PATH).decode()
        assert pc.open_markdown(sealed, KEY) == self.doc.text()
        assert not self.repo.is_dirty(untracked_files=True)

        # Exported once: the sealed file matches the Relay, so no re-fetch.
        full_path = os.path.join(self.repo.working_tree_dir, MD_PATH.lstrip("/"))
        assert not self.engine.should_update_file(RELAY_ID, DOC_ID, {}, full_path)

        # A transcript git sync wrote in the clear before it sealed them is
        # sealed when git sync next starts, once: not on every folder sync.
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(self.doc.text())
        restarted = PersistenceManager(self.temp_dir)
        restarted.init_git_repo(RELAY_ID, FOLDER_ID)
        with open(full_path, encoding="utf-8") as f:
            assert pc.open_markdown(f.read(), KEY) == self.doc.text()
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(self.doc.text())
        restarted.init_git_repo(RELAY_ID, FOLDER_ID)
        with open(full_path, encoding="utf-8") as f:
            assert f.read() == self.doc.text()
        self.pm.write_file_content(
            S3RemoteDocument(RELAY_ID, FOLDER_ID, DOC_ID), MD_PATH, self.doc.text()
        )

        # Made public again: transcript and timings go in the clear.
        self.doc.edit(
            LUC, "human:Luc Brinkman", replace_all(self.doc.text().replace("private: true\n", ""))
        )
        self.change()
        assert self.pm.commit_changes()
        assert SECRET_WORDS in self.head(MD_PATH).decode()
        assert self.head(JSON_PATH) == TIMINGS
