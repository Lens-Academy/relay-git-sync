#!/usr/bin/env python3
"""Private videos: what git sync writes to GitHub in their place.

A video transcript whose frontmatter says ``private: true`` is licensed to Lens
for course participants only, so neither its YouTube link nor its text may
reach GitHub, where the content repos are public. Git sync writes it *sealed*
instead: a frontmatter naming it (title, channel, ``private: true``,
``sealed: v1``), then the whole file encrypted with ``PRIVATE_VIDEO_KEY``. The
word timings beside it (``<name>.timestamps.json``) carry the same words and are
sealed with it. This goes by content, in any folder, as the platform does: a
transcript moved out of ``video_transcripts/`` is still a private video there.

It errs towards sealing. A Markdown file with anything that may read as a
``private`` key is written in the clear only when the platform will certainly
read it as public (``_certainly_public``), and timings only beside such a
transcript: not beside a private one, a missing one, or one being rewritten.

The Lens platform holds the same key and opens sealed files (lens-platform
``core/content/sealed.py`` and ``content_processor/src/engine/sealed.ts``, which
read this format); the Relay keeps the originals. Without the key a private
file is written as its frontmatter alone, never in the clear.

Encryption is AES-256-GCM with the nonce derived from the plaintext (an HMAC),
so a file always seals to the same bytes and an unchanged file never makes a
commit. That reveals only whether two sealed files are equal.
"""

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import re
from typing import Iterable, Optional

import yaml
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

logger = logging.getLogger(__name__)

KEY_ENV = "PRIVATE_VIDEO_KEY"
VERSION = "v1"
MARKER = "lens-sealed:v1:"
SIDECAR = ".timestamps.json"

_AAD = b"lens-sealed-v1"
_WRAP = 76  # ciphertext line length, so a diff of a sealed file stays readable

# A frontmatter block, wherever the platform may find one. Without a closing
# fence it runs to the end of the file, so a broken file errs towards sealed.
_FRONTMATTER = re.compile(r"\A﻿?---[ \t]*\r?\n(.*?)(?:\r?\n---[ \t]*(?:\r?\n|\Z)|\Z)", re.S)
# A frontmatter that is all there: the closing fence too. A sealed file says
# `private: true` before its fence, so a half-written one that has the fence
# already says private.
_CLOSED = re.compile(r"\A\ufeff?---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
# Anything that may read as a `private` key: any case, quoted or not, anywhere
# on a line (a flow mapping, after a comment).
_PRIVATE_KEY = re.compile(r"""["']?private["']?[ \t]*:""", re.I)
_PUBLIC_LINE = re.compile(r"^private:[ \t]*(?:false|False|FALSE)[ \t]*(?:#.*)?$", re.M)
# Pending changes and comments (CriticMarkup) and Obsidian comments, as
# (pattern, rejected, accepted): the platform publishes the rejected reading.
_MARKUP = [
    (re.compile(r"\{\+\+(.*?)\+\+\}", re.S), "", r"\1"),
    (re.compile(r"\{--(.*?)--\}", re.S), r"\1", ""),
    (re.compile(r"\{~~(.*?)~>(.*?)~~\}", re.S), r"\1", r"\2"),
    (re.compile(r"\{==(.*?)==\}", re.S), r"\1", r"\1"),
    (re.compile(r"\{>>.*?<<\}", re.S), "", ""),
    (re.compile(r"%%.*?%%", re.S), "", ""),
]
_MARKUP_SIGNS = ("{++", "{--", "{~~", "{==", "{>>", "%%")

_warned_no_key = False


def load_key() -> Optional[bytes]:
    """The 32-byte key from ``PRIVATE_VIDEO_KEY`` (standard base64), or None."""
    global _warned_no_key
    raw = os.environ.get(KEY_ENV, "").strip()
    try:
        key = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        key = b""
    if len(key) == 32:
        return key
    if not _warned_no_key:
        _warned_no_key = True
        logger.error(
            f"{KEY_ENV} is {'not set' if not raw else 'not a base64 32-byte key'}: private video "
            "transcripts go to GitHub as their frontmatter only, and the platform cannot show them"
        )
    return None


def _frontmatter(text: str) -> Optional[str]:
    match = _FRONTMATTER.match(text)
    return match.group(1) if match else None


class _UniqueKeys(yaml.SafeLoader):
    """YAML that refuses a repeated key, as the platform's parser does."""

    def construct_mapping(self, node, deep=False):
        keys = [repr(self.construct_object(k, deep=deep)) for k, _ in node.value]
        if len(keys) != len(set(keys)):
            raise yaml.constructor.ConstructorError(None, None, "repeated key", node.start_mark)
        return super().construct_mapping(node, deep=deep)


def _certainly_public(text: str) -> bool:
    """One plain top-level ``private: false`` in a frontmatter the platform
    reads as written: first line exactly ``---``, LF line ends, no pending
    changes or comments, YAML that parses with unique keys."""
    if not text.startswith("---\n"):
        return False
    block = text[4:].partition("\n---")[0]
    if (
        "\r" in block
        or any(sign in block for sign in _MARKUP_SIGNS)
        or len(_PRIVATE_KEY.findall(block)) != 1
        or not _PUBLIC_LINE.search(block)
    ):
        return False
    try:
        fields = yaml.load(block, Loader=_UniqueKeys)
    except yaml.YAMLError:
        return False
    return isinstance(fields, dict) and fields.get("private") is False


def is_private_markdown(text: str) -> bool:
    """Whether the platform may read this file as a private video's transcript:
    its frontmatter has anything that may be a ``private`` key, as written, with
    every pending change rejected (as the platform reads it) or accepted, unless
    it is certainly ``private: false``. Errs towards yes."""
    block = _frontmatter(text)
    if block is None:
        return False
    rejected, accepted = block, block
    for pattern, reject, accept in _MARKUP:
        rejected = pattern.sub(reject, rejected)
        accepted = pattern.sub(accept, accepted)
    if not any(_PRIVATE_KEY.search(view) for view in (block, rejected, accepted)):
        return False
    return not _certainly_public(text)


def _sealed_token(text: str) -> Optional[str]:
    """The ciphertext of a sealed file ("" for one sealed without it), or None
    when the file is not sealed. It follows the closing fence, on its own line
    after a line that says MARKER, so no title can be taken for it."""
    if not text.startswith("---\n"):
        return None
    header, fence, rest = text[4:].partition("\n---\n")
    if not fence or "sealed: v1" not in header.split("\n"):
        return None
    body = rest.lstrip("\n")
    return body[len(MARKER) + 1 :] if body.startswith(MARKER + "\n") else ""


def is_sealed_markdown(text: str) -> bool:
    return _sealed_token(text) is not None


def is_sealed_sidecar(data: bytes) -> bool:
    if not data.startswith(b'{"sealed"'):
        return False
    try:
        value = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(value, dict) and value.get("sealed") == VERSION


def _keys(key: bytes):
    derive = lambda label: hmac.new(key, label, hashlib.sha256).digest()  # noqa: E731
    return derive(b"lens-sealed-v1 encrypt"), derive(b"lens-sealed-v1 nonce")


def seal_bytes(data: bytes, key: bytes) -> str:
    encrypt_key, nonce_key = _keys(key)
    nonce = hmac.new(nonce_key, data, hashlib.sha256).digest()[:12]
    return base64.b64encode(nonce + AESGCM(encrypt_key).encrypt(nonce, data, _AAD)).decode("ascii")


def open_bytes(token: str, key: bytes) -> bytes:
    """The plaintext of ``seal_bytes``; raises on a wrong key or a damaged token."""
    raw = base64.b64decode("".join(token.split()), validate=True)
    encrypt_key, _ = _keys(key)
    return AESGCM(encrypt_key).decrypt(raw[:12], raw[12:], _AAD)


def _names(text: str) -> dict:
    """Title and channel, when the frontmatter parses and they are plain text."""
    try:
        fields = yaml.safe_load(_frontmatter(text) or "")
    except yaml.YAMLError:
        return {}
    if not isinstance(fields, dict):
        return {}
    return {k: fields[k] for k in ("title", "channel") if isinstance(fields.get(k), str)}


def seal_markdown(text: str, key: Optional[bytes]) -> str:
    header = {**_names(text), "private": True, "sealed": VERSION}
    out = "---\n" + yaml.safe_dump(header, sort_keys=False, allow_unicode=True, width=1 << 20)
    out += "---\n"
    if key is None:
        return out
    token = seal_bytes(text.encode("utf-8"), key)
    lines = [token[i : i + _WRAP] for i in range(0, len(token), _WRAP)]
    return out + "\n" + MARKER + "\n" + "\n".join(lines) + "\n"


def open_markdown(text: str, key: Optional[bytes]) -> Optional[str]:
    """The original of a sealed transcript, or None when the file is not
    sealed, holds no ciphertext, or the key does not open it."""
    token = _sealed_token(text)
    if not token or key is None:
        return None
    try:
        return open_bytes(token, key).decode("utf-8")
    except Exception:
        return None


def seal_sidecar(data: bytes, key: Optional[bytes]) -> bytes:
    sealed = {"sealed": VERSION}
    if key is not None:
        sealed["data"] = seal_bytes(data, key)
    return (json.dumps(sealed) + "\n").encode("utf-8")


def open_sidecar(data: bytes, key: Optional[bytes]) -> Optional[bytes]:
    """The original timings of a sealed timings file, or None."""
    if key is None or not data.startswith(b'{"sealed"'):
        return None
    try:
        value = json.loads(data)
        return open_bytes(value["data"], key) if value.get("sealed") == VERSION else None
    except Exception:
        return None


def _sidecar_sealed(full_path: str) -> bool:
    """Whether the timings at ``full_path`` must be sealed: unless the
    transcript beside them is there, its frontmatter whole, and not private.
    An empty or half-written transcript (a rewrite in progress) counts as
    private."""
    try:
        with open(full_path[: -len(SIDECAR)] + ".md", encoding="utf-8", newline="") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError):
        return True
    return not _CLOSED.match(text) or is_private_markdown(text)


def text_for_git(full_path: str, text: str) -> str:
    """What git sync writes at ``full_path`` for the Relay's text ``text``."""
    if full_path.endswith(SIDECAR):  # timings are blobs; never in the clear by mistake
        return bytes_for_git(full_path, text.encode("utf-8")).decode("utf-8")
    if full_path.endswith(".md") and is_private_markdown(text):
        return seal_markdown(text, load_key())
    return text


def bytes_for_git(full_path: str, data: bytes) -> bytes:
    """What git sync writes at ``full_path`` for the Relay's file ``data``."""
    if full_path.endswith(SIDECAR) and _sidecar_sealed(full_path):
        return seal_sidecar(data, load_key())
    return data


def plain(full_path: str, data: bytes) -> bytes:
    """The Relay's bytes behind what git sync wrote at ``full_path``, as far as
    the key opens them: what a hash check compares with the Relay."""
    if full_path.endswith(SIDECAR):
        opened = open_sidecar(data, load_key())
        return data if opened is None else opened
    if full_path.endswith(".md") and data.startswith(b"---\n"):
        try:
            opened = open_markdown(data.decode("utf-8"), load_key())
        except UnicodeDecodeError:
            return data
        return data if opened is None else opened.encode("utf-8")
    return data


def _all_files(repo_dir: str):
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in files:
            yield os.path.relpath(os.path.join(root, name), repo_dir)


def seal_tree(repo_dir: str, paths: Optional[Iterable[str]] = None) -> int:
    """Make the files on disk what git sync may commit. Seals each private
    transcript among ``paths`` (repo-relative; every file when None) that is in
    the clear (moved in from elsewhere, or written before git sync sealed), and
    seals or opens the timings beside each transcript among them to match it:
    a transcript and its timings reach the folder in either order. Returns how
    many files it rewrote."""
    rewritten = 0
    sidecars = set()
    for path in _all_files(repo_dir) if paths is None else paths:
        if path.endswith(SIDECAR):
            sidecars.add(path)
        elif path.endswith(".md"):
            sidecars.add(path[: -len(".md")] + SIDECAR)
            full_path = os.path.join(repo_dir, path)
            try:
                with open(full_path, encoding="utf-8", newline="") as f:
                    text = f.read()
            except (OSError, UnicodeDecodeError):
                continue
            if is_private_markdown(text) and not is_sealed_markdown(text):
                with open(full_path, "w", encoding="utf-8", newline="") as f:
                    f.write(seal_markdown(text, load_key()))
                rewritten += 1
    for path in sorted(sidecars):
        full_path = os.path.join(repo_dir, path)
        try:
            with open(full_path, "rb") as f:
                on_disk = f.read()
        except OSError:
            continue  # no timings beside this transcript
        original = plain(full_path, on_disk)
        if is_sealed_sidecar(original):
            continue  # sealed, and the key cannot open it: leave it sealed
        wanted = bytes_for_git(full_path, original)
        if wanted != on_disk:
            with open(full_path, "wb") as f:
                f.write(wanted)
            rewritten += 1
    return rewritten
