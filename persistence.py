#!/usr/bin/env python3

import atexit
import difflib
import glob
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

import git

import private_content
from authorship import (
    MAX_AUTHORS,
    AuthorTracker,
    PendingFile,
    _clean,
    actor_email,
    actor_label,
    format_authors_body,
)
from git_config import GitConnectorConfig
from log_redaction import redact
from models import effective_resource_type, get_s3rn_resource_category
from s3rn import (
    S3RN,
    ResourceInterface,
    S3RemoteCanvas,
    S3RemoteDocument,
    S3RemoteFile,
    S3RemoteFolder,
    S3RNType,
)

logger = logging.getLogger(__name__)


def _partial_text(plan: dict, allowed: set):
    """The file with only the changed lines of ``allowed`` owners applied to
    the HEAD version, hunk by hunk: a hunk keeps its old lines until one of
    its new lines is allowed, then shows exactly its allowed new lines in
    final order. With every owner allowed this is the final text, except
    for lines nobody owns, which arrive with the closing bot commit.
    Returns None while the file is still unchanged from HEAD."""
    old = plan["old_lines"]
    new = plan["new_lines"]
    owners = plan["owners"]
    out = []
    changed = False
    for tag, i1, i2, j1, j2 in plan["opcodes"]:
        if tag == "equal":
            out.extend(old[i1:i2])
            continue
        mine = [new[j] for j in range(j1, j2) if owners[j] in allowed]
        if mine:
            out.extend(mine)
            changed = True
        else:
            out.extend(old[i1:i2])
    return "".join(out) if changed else None


def _read_blob(git_repo: git.Repo, rev_path: str) -> str:
    raw = git_repo.git.cat_file(
        "blob", rev_path, stdout_as_string=False, strip_newline_in_stdout=False
    )
    return raw.decode("utf-8")


def _lines_body(line_ranges: Dict[str, List[int]], max_files: int = 50) -> str:
    """Per file "- path: L3-L5, L9", in final-file line numbers."""
    out = []
    for path in sorted(line_ranges)[:max_files]:
        nums = line_ranges[path]
        spans = []
        start = prev = nums[0]
        for n in nums[1:] + [None]:
            if n is not None and n == prev + 1:
                prev = n
                continue
            spans.append(f"L{start}" if start == prev else f"L{start}-L{prev}")
            if n is not None:
                start = prev = n
        out.append(f"- {_clean(path)}: {', '.join(spans)}")
    if len(line_ranges) > max_files:
        out.append(f"- ... and {len(line_ranges) - max_files} more files")
    return "Lines written since the last sync:\n" + "\n".join(out)


class SSHKeyManager:
    """Manage SSH keys for git authentication using key files"""

    def __init__(
        self,
        data_dir: str = ".",
        ssh_key_env_var: str = "SSH_PRIVATE_KEY",
    ):
        self.data_dir = data_dir
        self.ssh_key_env_var = ssh_key_env_var
        self.ssh_dir = os.path.join(data_dir, "ssh")
        self.private_key_path = os.path.join(self.ssh_dir, "git_sync_key")
        self.public_key_path = os.path.join(self.ssh_dir, "git_sync_key.pub")

        self._setup_ssh_keys()

    def _setup_ssh_keys(self):
        """Set up SSH keys from environment variable or existing key files"""
        # Production keeps SSH keys on the mounted data volume.
        if os.path.exists(self.private_key_path):
            logger.info(f"SSH key already exists at {self.private_key_path}, skipping env var write")
            return

        ssh_key = os.environ.get(self.ssh_key_env_var)
        if not ssh_key:
            raise ValueError(
                f"Environment variable {self.ssh_key_env_var} not found and no existing key at {self.private_key_path}"
            )

        try:
            # Create SSH directory
            os.makedirs(self.ssh_dir, mode=0o700, exist_ok=True)

            # Write private key to file
            with open(self.private_key_path, "w") as f:
                f.write(ssh_key)
            os.chmod(self.private_key_path, 0o600)  # Read-only for owner

            # Generate and write public key
            public_key = self._extract_public_key(ssh_key)
            with open(self.public_key_path, "w") as f:
                f.write(public_key + "\n")
            os.chmod(self.public_key_path, 0o644)  # Read for owner and group

            logger.info(f"SSH keys written to {self.ssh_dir}")
            logger.info(f"Public key: {public_key[:50]}...")

        except Exception as e:
            raise RuntimeError(f"Failed to setup SSH keys: {e}")

    def _extract_public_key(self, private_key_pem: str) -> str:
        """Extract public key from private key"""
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives import serialization

        try:
            # Load private key
            private_key = serialization.load_pem_private_key(
                private_key_pem.encode("utf-8"), password=None, backend=default_backend()
            )

            # Extract public key
            public_key = private_key.public_key()
            public_ssh = public_key.public_bytes(
                encoding=serialization.Encoding.OpenSSH,
                format=serialization.PublicFormat.OpenSSH,
            )

            return public_ssh.decode("utf-8").strip()
        except Exception as e:
            # Try to parse as OpenSSH private key format
            try:
                from cryptography.hazmat.primitives.serialization import load_ssh_private_key

                private_key = load_ssh_private_key(
                    private_key_pem.encode("utf-8"), password=None, backend=default_backend()
                )

                # Extract public key
                public_key = private_key.public_key()
                public_ssh = public_key.public_bytes(
                    encoding=serialization.Encoding.OpenSSH,
                    format=serialization.PublicFormat.OpenSSH,
                )

                return public_ssh.decode("utf-8").strip()
            except Exception:
                raise ValueError(f"Invalid private key format: {str(e)}")

    def get_public_key(self) -> str:
        """Get public key from file"""
        try:
            with open(self.public_key_path, "r") as f:
                return f.read().strip()
        except Exception as e:
            raise ValueError(f"Could not read public key file: {e}")


class SyncHealth:
    """What is stuck in each repo, and since when. Only records what the sync
    saw; reading it runs no git, so /health answers while a repo hangs."""

    STUCK_AFTER = 15 * 60
    STEPS = ("pull", "commit", "push")

    def __init__(self):
        self.clock = time.monotonic
        self._lock = threading.Lock()
        self._since: Dict[str, Dict[str, float]] = {}  # repo_key -> step -> first seen
        self._visited: Dict[str, float] = {}  # repo_key -> last start or end of a commit tick
        self._running: Optional[str] = None

    def started(self, repo_key: str):
        with self._lock:
            self._running = repo_key
            self._visited[repo_key] = self.clock()

    def finished(self, repo_key: str):
        with self._lock:
            self._running = None
            self._visited[repo_key] = self.clock()

    def failed(self, repo_key: str, step: str):
        with self._lock:
            self._since.setdefault(repo_key, {}).setdefault(step, self.clock())

    def ok(self, repo_key: str, step: str):
        with self._lock:
            self._since.get(repo_key, {}).pop(step, None)

    def pending(self, repo_key: str, step: str) -> bool:
        with self._lock:
            return step in self._since.get(repo_key, {})

    def stuck(self) -> List[tuple]:
        """(repo_key, step, seconds) for everything older than STUCK_AFTER."""
        with self._lock:
            now = self.clock()
            found = []
            for repo_key in sorted(set(self._since) | set(self._visited)):
                since = self._since.get(repo_key, {})
                found += [
                    (repo_key, step, now - since[step])
                    for step in self.STEPS
                    if step in since and now - since[step] > self.STUCK_AFTER
                ]
                # The commit timer has not got round to this repo: it, or a
                # repo before it, is hanging in a git call.
                idle = now - self._visited.get(repo_key, now)
                if idle > self.STUCK_AFTER:
                    step = "sync running" if repo_key == self._running else "not checked"
                    found.append((repo_key, step, idle))
            return found


class PersistenceManager:
    """Manage file-based state and git repository operations"""

    HASHES_FILE = "document_hashes.json"
    FILEMETA_FILE = "shared_folders.json"
    MIRROR_BASE_DIR = "repos"
    LOCAL_STATE_FILE = "local_state.json"

    def __init__(self, data_dir: str = ".", git_config_file: Optional[str] = None):
        self.data_dir = data_dir
        self.git_repos: Dict[str, git.Repo] = {}  # Now keyed by "relay_id/folder_id"
        self.git_lock = threading.Lock()  # Prevent concurrent git operations
        # Backoff for retrying pushes of clean-but-ahead repos, keyed by
        # repo_key: (consecutive_failures, earliest_next_retry_timestamp)
        self._push_retry_backoff: Dict[str, tuple] = {}
        # Repos whose private videos were sealed on disk this run (private_content.py)
        self._sealed_repos: set = set()
        self.health = SyncHealth()

        # Initialize git connector configuration first to get known hosts
        config_path = git_config_file or os.path.join(self.data_dir, "git_connectors.toml")
        self.git_config = GitConnectorConfig(config_path)

        # Initialize SSH key manager only if SSH_PRIVATE_KEY is set
        self.ssh_key_manager = None
        ssh_private_key = os.getenv("SSH_PRIVATE_KEY")
        if ssh_private_key:
            print(f"SSH_PRIVATE_KEY found, length: {len(ssh_private_key)} chars")
            try:
                self.ssh_key_manager = SSHKeyManager(self.data_dir, "SSH_PRIVATE_KEY")
                print("SSH key manager initialized successfully")
                # Set up SSH environment globally for all Git operations
                self._setup_global_ssh_environment()
            except Exception as e:
                logger.error(f"Failed to initialize SSH key manager: {e}")
                logger.error("Git operations requiring SSH authentication will fail")
                print(f"SSH key manager initialization failed: {e}")
        else:
            print("SSH_PRIVATE_KEY environment variable not found")
            logger.warning("SSH_PRIVATE_KEY not set - SSH Git operations will fail")

        # In-memory storage for state (these will be loaded/saved per relay)
        self.document_hashes: Dict[str, Dict[str, str]] = {}  # keyed by relay_id then doc_id
        self.filemeta_folders: Dict[str, Dict[str, Dict]] = (
            {}
        )  # keyed by relay_id then folder doc_id
        self.local_file_state: Dict[str, Dict[str, Dict]] = (
            {}
        )  # keyed by relay_id then folder_id then path

        # Who changed which file since the last commit (see authorship.py)
        self.authorship = AuthorTracker()

        # In-memory resource index (built from existing data sources)
        self.resource_index: Dict[str, Dict[str, Dict]] = {}  # keyed by relay_id then resource_id
        self.resource_index_lock = threading.RLock()  # Thread safety for resource index

        # Setup graceful shutdown
        self._setup_signal_handlers()
        # Clean up any stale git lock files from previous crashes
        self._cleanup_git_lock_files()

        # Initialize Git repositories for all existing folders
        self._initialize_all_git_repos()

    def get_state_dir(self, relay_id: str) -> str:
        """Get state directory for a specific relay"""
        return os.path.join(self.data_dir, "state", relay_id)

    def get_hashes_file_path(self, relay_id: str) -> str:
        return os.path.join(self.get_state_dir(relay_id), self.HASHES_FILE)

    def get_filemeta_file_path(self, relay_id: str) -> str:
        return os.path.join(self.get_state_dir(relay_id), self.FILEMETA_FILE)

    def get_repo_dir(self, resource_or_relay_id) -> str:
        """Get repository directory from S3RN resource or relay_id string"""
        if isinstance(resource_or_relay_id, str):
            # Legacy string relay_id
            relay_id = resource_or_relay_id
        else:
            # S3RN resource
            relay_id = S3RN.get_relay_id(resource_or_relay_id)

        return os.path.join(self.data_dir, self.MIRROR_BASE_DIR, relay_id)

    def get_local_state_file_path(self, relay_id: str) -> str:
        return os.path.join(self.get_state_dir(relay_id), self.LOCAL_STATE_FILE)

    def _setup_signal_handlers(self):
        """Setup graceful shutdown handlers"""

        def shutdown_handler(signum, frame):
            logger.info(f"Received signal {signum}, cleaning up...")
            self._cleanup_git_lock_files()
            exit(0)

        # Register signal handlers
        signal.signal(signal.SIGTERM, shutdown_handler)
        signal.signal(signal.SIGINT, shutdown_handler)
        # Register atexit handler as well
        atexit.register(self._cleanup_git_lock_files)

    def _cleanup_git_lock_files(self):
        """Clean up stale git lock files from all repositories"""
        try:
            repos_dir = os.path.join(self.data_dir, self.MIRROR_BASE_DIR)
            if not os.path.exists(repos_dir):
                return

            logger.info("Cleaning up stale git lock files...")
            cleaned_count = 0

            # Find all git lock files recursively
            lock_patterns = [
                "**/.git/index.lock",
                "**/.git/config.lock",
                "**/.git/refs/heads/*.lock",
                "**/.git/refs/remotes/*/*.lock",
                "**/.git/HEAD.lock",
            ]

            for pattern in lock_patterns:
                lock_files = glob.glob(os.path.join(repos_dir, pattern), recursive=True)
                for lock_file in lock_files:
                    try:
                        if os.path.exists(lock_file):
                            os.remove(lock_file)
                            cleaned_count += 1
                            logger.info(f"Removed stale git lock file: {lock_file}")
                    except Exception as e:
                        logger.warning(f"Could not remove lock file {lock_file}: {e}")

            if cleaned_count > 0:
                logger.info(f"Cleaned up {cleaned_count} stale git lock files")
            else:
                logger.debug("No stale git lock files found")

        except Exception as e:
            logger.error(f"Error during git lock file cleanup: {e}")

    def _initialize_all_git_repos(self):
        """Initialize Git repositories for all folders (existing + TOML configured)"""
        try:
            logger.info("Initializing Git repositories...")
            initialized_count = 0

            # First: Initialize repos for existing folders with state
            state_base_dir = os.path.join(self.data_dir, "state")
            if os.path.exists(state_base_dir):
                # Scan all relay state directories
                for relay_id in os.listdir(state_base_dir):
                    relay_state_dir = os.path.join(state_base_dir, relay_id)
                    if not os.path.isdir(relay_state_dir):
                        continue

                    # Load persistent data to get folder information
                    self.load_persistent_data(relay_id)

                    # Initialize Git repos for all folders in this relay
                    filemeta_folders = self.filemeta_folders.get(relay_id, {})
                    for folder_id in filemeta_folders.keys():
                        try:
                            self.init_git_repo(relay_id, folder_id)
                            # Auto-configure git remote if connector exists
                            self._auto_configure_git_remote(relay_id, folder_id)
                            initialized_count += 1
                        except Exception as e:
                            logger.error(
                                f"Failed to initialize Git repo for folder {folder_id} in relay {relay_id}: {e}"
                            )

            # Second: Initialize repos from TOML configuration (even without prior state)
            toml_initialized_count = self._initialize_git_repos_from_toml()
            initialized_count += toml_initialized_count

            if initialized_count > 0:
                logger.info(f"Initialized {initialized_count} Git repositories total")
            else:
                logger.debug("No folders found to initialize")

        except Exception as e:
            logger.error(f"Error during Git repository initialization: {e}")

    def _initialize_git_repos_from_toml(self) -> int:
        """Initialize Git repositories from TOML configuration, creating minimal state as needed"""
        try:
            if not self.git_config.connectors:
                logger.debug("No git connectors configured in TOML")
                return 0

            logger.info("Initializing Git repositories from TOML configuration...")
            initialized_count = 0

            for connector in self.git_config.connectors:
                try:
                    relay_id = connector.relay_id
                    folder_id = connector.shared_folder_id

                    # Check if this repo already exists
                    repo_key = f"{relay_id}/{folder_id}"
                    if repo_key in self.git_repos:
                        logger.debug(f"Git repo already exists for {repo_key}, skipping")
                        continue

                    # Ensure relay data is loaded (creates empty state if needed)
                    self.load_persistent_data(relay_id)

                    # Create minimal folder state if it doesn't exist
                    if folder_id not in self.filemeta_folders[relay_id]:
                        logger.info(
                            f"Creating minimal folder state for {relay_id}/{folder_id} from TOML config"
                        )
                        self.filemeta_folders[relay_id][folder_id] = {}

                        # Save the minimal state
                        self.save_persistent_data(relay_id)

                    # Initialize Git repository
                    self.init_git_repo(relay_id, folder_id)

                    # Configure git remote from TOML
                    success = self.configure_git_remote(
                        relay_id, folder_id, connector.url, connector.remote_name
                    )

                    if success:
                        logger.info(
                            f"Created Git repository from TOML config: {relay_id}/{folder_id} -> {connector.url}"
                        )
                        initialized_count += 1
                    else:
                        logger.warning(
                            f"Created Git repository but failed to configure remote for {relay_id}/{folder_id}"
                        )
                        initialized_count += 1

                except Exception as e:
                    logger.error(
                        f"Failed to initialize Git repo from TOML for {connector.relay_id}/{connector.shared_folder_id}: {e}"
                    )

            return initialized_count

        except Exception as e:
            logger.error(f"Error initializing Git repositories from TOML: {e}")
            return 0

    def _setup_global_ssh_environment(self):
        """Set up SSH environment variables globally for all Git operations"""
        if not self.ssh_key_manager:
            return

        # Use the SSH key files created by SSHKeyManager
        private_key_path = self.ssh_key_manager.private_key_path

        # Set up SSH command to use the key file
        # Let run.sh handle known_hosts with ssh-keyscan
        ssh_command = "ssh -o LogLevel=ERROR -o PasswordAuthentication=no -o PreferredAuthentications=publickey -o ConnectTimeout=10 -F /data/ssh/config"
        os.environ["GIT_SSH_COMMAND"] = ssh_command

        logger.info(f"Global SSH setup - Using SSH command: {ssh_command}")
        logger.info(f"Global SSH setup - Private key: {private_key_path}")
        logger.info("Global SSH setup - Known hosts handled by run.sh")

    def _safe_git_operation(self, func, *args, **kwargs):
        """Execute git operation with locking and error recovery"""
        with self.git_lock:
            try:
                return func(*args, **kwargs)
            except git.exc.GitCommandError as e:
                # If git operation fails due to lock files, try cleaning up and retrying once
                if "index.lock" in str(e) or "File exists" in str(e):
                    logger.warning(
                        f"Git operation failed due to lock file, attempting cleanup: {e}"
                    )
                    self._cleanup_git_lock_files()
                    time.sleep(1)  # Brief pause before retry
                    return func(*args, **kwargs)
                else:
                    raise

    def _safe_git_fetch_with_debug(self, origin, repo_key: str):
        """Execute git fetch with enhanced debugging for SSH issues"""
        try:
            # Log SSH environment details
            git_ssh_command = os.environ.get("GIT_SSH_COMMAND")

            logger.info(f"Git fetch debug for {repo_key}:")
            logger.info(f"  GIT_SSH_COMMAND: {git_ssh_command}")
            logger.info(f"  Remote URL: {origin.url}")
            logger.info(f"  SSH key manager available: {self.ssh_key_manager is not None}")

            # Check SSH key files if manager is available
            if self.ssh_key_manager:
                private_key_exists = os.path.exists(self.ssh_key_manager.private_key_path)
                public_key_exists = os.path.exists(self.ssh_key_manager.public_key_path)

                logger.info(
                    f"  Private key file exists: {private_key_exists} ({self.ssh_key_manager.private_key_path})"
                )
                logger.info(
                    f"  Public key file exists: {public_key_exists} ({self.ssh_key_manager.public_key_path})"
                )
                logger.info("  Known hosts handled by run.sh")

            # Perform the fetch
            seen = self._seen_remote_head(origin)
            self._safe_git_operation(lambda: origin.fetch())
            self._log_if_rewritten(repo_key, origin, seen)

        except git.exc.GitCommandError as e:
            logger.error(f"Git fetch failed for {repo_key}: {e}")
            logger.error(f"  Command: {e.command}")
            logger.error(f"  Return code: {e.status}")
            logger.error(f"  Stderr: {e.stderr}")

            # Check if it's an SSH authentication error
            if "Could not read from remote repository" in str(e.stderr):
                logger.error("This appears to be an SSH authentication error.")
                logger.error("Possible causes:")
                logger.error("  1. SSH private key not properly loaded into ssh-agent")
                logger.error("  2. SSH public key not added to the Git hosting service")
                logger.error("  3. Repository URL is incorrect")
                logger.error("  4. Network connectivity issues")

                # Try to diagnose SSH key issues
                if self.ssh_key_manager:
                    try:
                        public_key = self.ssh_key_manager.get_public_key()
                        logger.info(f"  SSH public key in use: {public_key[:50]}...")
                    except Exception as pk_error:
                        logger.error(f"  Error getting public key: {pk_error}")
                else:
                    logger.error("  SSH key manager not initialized")

            raise

    @staticmethod
    def _seen_remote_head(origin) -> Optional[tuple]:
        """(tracking ref, sha): where the remote branch was last seen."""
        try:
            branch = origin.repo.active_branch
            ref = branch.tracking_branch() or origin.refs[branch.name]
            return ref.name, ref.commit.hexsha
        except Exception:
            return None  # first fetch, or a detached HEAD

    @staticmethod
    def _log_if_rewritten(repo_key: str, origin, seen: Optional[tuple]):
        """Log once when a fetch finds that the remote's history was rewritten."""
        if not seen:
            return
        name, old = seen
        try:
            new = origin.repo.commit(name).hexsha
            if new != old and not origin.repo.is_ancestor(old, new):
                logger.warning(
                    f"Remote history was rewritten for {repo_key}: {name} moved from "
                    f"{old[:10]} to {new[:10]}, which does not descend from it"
                )
        except Exception as e:
            logger.debug(f"Could not compare remote heads for {repo_key}: {e}")

    def get_folder_path_from_folder_resource(self, folder_resource: S3RemoteFolder) -> str:
        """Get the folder path within relay repository using S3RN resource"""
        relay_id = S3RN.get_relay_id(folder_resource)
        folder_uuid = S3RN.get_folder_id(folder_resource)
        return os.path.join(self.get_repo_dir(relay_id), folder_uuid)

    def get_folder_path(self, relay_id: str, folder_uuid: str) -> str:
        """Get the folder path within relay repository"""
        return os.path.join(self.get_repo_dir(relay_id), folder_uuid)

    def get_folder_path_with_prefix(self, relay_id: str, folder_uuid: str) -> str:
        """Get the folder path within relay repository, including any configured prefix"""
        base_path = self.get_folder_path(relay_id, folder_uuid)

        # Check if there's a prefix configured for this folder
        connector = self.git_config.get_connector_for_folder(relay_id, folder_uuid)
        if connector and connector.prefix:
            # Apply the prefix - it will be sanitized when used with _sanitize_path
            return os.path.join(base_path, connector.prefix)

        return base_path

    def load_persistent_data(self, relay_id: str):
        """Load document hashes, filemeta, and local state for a specific relay"""
        # Ensure relay exists in data structures
        if relay_id not in self.document_hashes:
            self.document_hashes[relay_id] = {}
        if relay_id not in self.filemeta_folders:
            self.filemeta_folders[relay_id] = {}
        if relay_id not in self.local_file_state:
            self.local_file_state[relay_id] = {}
        if relay_id not in self.resource_index:
            self.resource_index[relay_id] = {}

        # Ensure state directory exists
        os.makedirs(self.get_state_dir(relay_id), exist_ok=True)

        # Load document hashes
        hashes_path = self.get_hashes_file_path(relay_id)
        if os.path.exists(hashes_path):
            try:
                with open(hashes_path, "r") as f:
                    self.document_hashes[relay_id] = json.load(f)
            except Exception as e:
                logger.error(f"Error loading document hashes for relay {relay_id}: {e}")
                self.document_hashes[relay_id] = {}

        # Load filemeta
        filemeta_path = self.get_filemeta_file_path(relay_id)
        if os.path.exists(filemeta_path):
            try:
                with open(filemeta_path, "r") as f:
                    self.filemeta_folders[relay_id] = json.load(f)
            except Exception as e:
                logger.error(f"Error loading filemeta for relay {relay_id}: {e}")
                self.filemeta_folders[relay_id] = {}

        # Load local file state
        local_state_path = self.get_local_state_file_path(relay_id)
        if os.path.exists(local_state_path):
            try:
                with open(local_state_path, "r") as f:
                    self.local_file_state[relay_id] = json.load(f)
            except Exception as e:
                logger.error(f"Error loading local state for relay {relay_id}: {e}")
                self.local_file_state[relay_id] = {}

        # Author-tracking baselines (loaded once per relay; see AuthorTracker.load)
        self.authorship.load(relay_id, self.get_state_dir(relay_id))

        # Build resource index from loaded data
        with self.resource_index_lock:
            self._build_resource_index(relay_id)

    def save_persistent_data(self, relay_id: str):
        """Save document hashes, filemeta, and local state for a specific relay"""
        # Ensure state directory exists
        os.makedirs(self.get_state_dir(relay_id), exist_ok=True)

        try:
            with open(self.get_hashes_file_path(relay_id), "w") as f:
                json.dump(self.document_hashes.get(relay_id, {}), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving document hashes for relay {relay_id}: {e}")

        try:
            with open(self.get_filemeta_file_path(relay_id), "w") as f:
                json.dump(self.filemeta_folders.get(relay_id, {}), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving filemeta for relay {relay_id}: {e}")

        try:
            with open(self.get_local_state_file_path(relay_id), "w") as f:
                json.dump(self.local_file_state.get(relay_id, {}), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving local state for relay {relay_id}: {e}")

        self.authorship.save(relay_id, self.get_state_dir(relay_id))

        # Rebuild resource index after saving data
        with self.resource_index_lock:
            self._build_resource_index(relay_id)

    def init_git_repo(self, relay_id: str, folder_id: str) -> git.Repo:
        """Initialize git repository for a specific folder within a relay"""
        folder_path = self.get_folder_path(relay_id, folder_id)
        os.makedirs(folder_path, exist_ok=True)

        repo_key = f"{relay_id}/{folder_id}"

        try:
            # Try to open existing repo
            self.git_repos[repo_key] = git.Repo(folder_path)
            print(
                f"Using existing git repository for folder {folder_id} in relay {relay_id} at {folder_path}"
            )

            # If repo exists and has remotes, pull latest changes
            git_repo = self.git_repos[repo_key]
            if git_repo.remotes:
                self._pull_from_remote(repo_key, git_repo)
            self._seal_private_videos(repo_key, git_repo)

        except git.InvalidGitRepositoryError:
            # Repository doesn't exist locally, check if we should clone from remote
            connector = self.git_config.get_connector_for_folder(relay_id, folder_id)
            if connector and connector.url:
                # Clone from remote
                try:
                    # logger, not print: this is a live sync-path message and a
                    # credential may be embedded in connector.url (see
                    # log_redaction.py); print() bypasses the logging filter
                    # that masks it.
                    logger.info(f"Cloning repository from {connector.url} for folder {folder_id}")
                    self.git_repos[repo_key] = git.Repo.clone_from(
                        connector.url, folder_path, branch=connector.branch
                    )
                    print(f"Successfully cloned repository to {folder_path}")
                    self._seal_private_videos(repo_key, self.git_repos[repo_key])
                    return self.git_repos[repo_key]
                except Exception as e:
                    logger.warning(f"Failed to clone repository {connector.url}: {e}")
                    # Fall through to create new repo

            # Create new repo
            self.git_repos[repo_key] = git.Repo.init(folder_path, initial_branch="main")
            print(
                f"Initialized new git repository for folder {folder_id} in relay {relay_id} at {folder_path} with main branch"
            )

            # Create initial commit
            try:
                # Try to get HEAD - if it fails, repo has no commits
                self.git_repos[repo_key].head.commit
                has_commits = True
            except ValueError:
                # No HEAD reference means no commits
                has_commits = False

            if not has_commits:
                # Add .gitignore for content only
                gitignore_path = os.path.join(folder_path, ".gitignore")
                with open(gitignore_path, "w") as f:
                    f.write("# Y-Sweet sync repository - content only\n")

                self.git_repos[repo_key].index.add([".gitignore"])
                self.git_repos[repo_key].index.commit("Initial commit")
                print(f"Created initial git commit for folder {folder_id} in relay {relay_id}")

        return self.git_repos[repo_key]

    def _seal_private_videos(self, repo_key: str, git_repo: git.Repo) -> None:
        """Once a run, when a repo is first opened: seal the private videos
        written in the clear before git sync sealed them; the next commit
        takes them (private_content.py)."""
        if repo_key in self._sealed_repos:
            return
        self._sealed_repos.add(repo_key)
        try:
            sealed = private_content.seal_tree(git_repo.working_tree_dir)
            if sealed:
                logger.info(f"Sealed {sealed} private video file(s) in {git_repo.working_tree_dir}")
        except Exception as e:
            logger.error(f"Could not seal the private videos in {git_repo.working_tree_dir}: {e}")

    def configure_git_remote(
        self, relay_id: str, folder_id: str, remote_url: str, remote_name: str = "origin"
    ):
        """Configure git remote for a folder repository"""
        try:
            repo_key = f"{relay_id}/{folder_id}"
            git_repo = self.git_repos.get(repo_key)
            if not git_repo:
                logger.error(f"No git repository found for folder {folder_id} in relay {relay_id}")
                return False

            # Check if remote already exists
            if remote_name in [r.name for r in git_repo.remotes]:
                # Update existing remote URL
                remote = git_repo.remotes[remote_name]
                remote.set_url(remote_url)
                # logger, not print: remote_url may carry an embedded
                # credential (see log_redaction.py); print() bypasses the
                # logging filter that masks it.
                logger.info(
                    f"Updated remote '{remote_name}' URL for folder {folder_id} in relay {relay_id}: {remote_url}"
                )
            else:
                # Add new remote
                git_repo.create_remote(remote_name, remote_url)
                logger.info(
                    f"Added remote '{remote_name}' for folder {folder_id} in relay {relay_id}: {remote_url}"
                )

            return True

        except Exception as e:
            logger.error(
                f"Error configuring remote for folder {folder_id} in relay {relay_id}: {e}"
            )
            return False

    def _auto_configure_git_remote(self, relay_id: str, folder_id: str):
        """Automatically configure git remote based on TOML configuration"""
        try:
            connector = self.git_config.get_connector_for_folder(relay_id, folder_id)
            if connector:
                success = self.configure_git_remote(
                    relay_id, folder_id, connector.url, connector.remote_name
                )
                if success:
                    logger.info(
                        f"Auto-configured git remote for folder {folder_id} in relay {relay_id}: "
                        f"{connector.remote_name} -> {connector.url}"
                    )
                else:
                    logger.warning(
                        f"Failed to auto-configure git remote for folder {folder_id} in relay {relay_id}"
                    )
            else:
                logger.debug(
                    f"No git connector configured for folder {folder_id} in relay {relay_id}"
                )
        except Exception as e:
            logger.error(f"Error auto-configuring git remote for folder {folder_id}: {e}")

    def push_to_remote(self, relay_id: str, folder_id: str) -> bool:
        """Manually push a specific folder repository to its remote"""
        try:
            repo_key = f"{relay_id}/{folder_id}"
            git_repo = self.git_repos.get(repo_key)
            if not git_repo:
                logger.error(f"No git repository found for folder {folder_id} in relay {relay_id}")
                return False

            self._push_to_remote(repo_key, git_repo)
            return True

        except Exception as e:
            logger.error(f"Error pushing folder {folder_id} in relay {relay_id}: {e}")
            return False

    def push_all_repos(self) -> int:
        """Push all folder repositories that have remotes configured

        Returns:
            int: Number of repositories successfully pushed
        """
        pushed_count = 0
        for repo_key, git_repo in self.git_repos.items():
            if git_repo.remotes:
                try:
                    self._push_to_remote(repo_key, git_repo)
                    pushed_count += 1
                except Exception as e:
                    logger.error(f"Failed to push repository {repo_key}: {e}")

        return pushed_count

    def commit_changes(self) -> bool:
        """Commit changes to git repositories if there are any, and push to remote if configured

        Returns:
            bool: True if any commits were made, False otherwise
        """
        committed_any = False
        # Check each folder repository for changes; one repo's failure must not
        # block the others, so errors are handled per repo. Iterate over a
        # snapshot because the worker thread can register new repos meanwhile.
        for repo_key, git_repo in list(self.git_repos.items()):
            self.health.started(repo_key)
            dirty = None  # unknown until git status answers
            try:
                dirty = bool(git_repo.is_dirty() or git_repo.untracked_files)
                if dirty:
                    self.health.failed(repo_key, "commit")  # until the commit below is made
                    # Pull latest changes before committing if remote is configured
                    if git_repo.remotes:
                        self._pull_from_remote(repo_key, git_repo)

                    # Add all changes using safe git operation, private videos
                    # sealed first (private_content.py)
                    self._safe_git_operation(lambda: self._seal_and_stage(git_repo))

                    # Create commit message, naming who changed the staged files
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    commit_msg = f"Auto-sync: {timestamp}"
                    entries = self._take_commit_authors(repo_key, git_repo)
                    authors_body = format_authors_body(
                        {path: e.actors for path, e in entries.items()}
                    )
                    if authors_body:
                        commit_msg = f"{commit_msg}\n\n{authors_body}"

                    # Commit changes using safe git operation: one commit per
                    # author holding that author's lines, so git blame shows
                    # who wrote each line; the plain single commit otherwise.
                    try:
                        if not self._safe_git_operation(
                            lambda: self._write_author_commits(
                                repo_key, git_repo, entries, timestamp, commit_msg
                            )
                        ):
                            self._safe_git_operation(lambda: git_repo.index.commit(commit_msg))
                    except Exception:
                        self.authorship.restore(repo_key, entries)
                        raise
                    self.health.ok(repo_key, "commit")
                    self.authorship.committed(entries.values())
                    # Persist the moved baselines now, so a redeploy right
                    # after this commit cannot re-credit these writers.
                    relay_id = repo_key.split("/", 1)[0]
                    self.authorship.save(relay_id, self.get_state_dir(relay_id), force=True)
                    print(f"Git commit for repository {repo_key}: {commit_msg}")
                    committed_any = True

                    # Push to remote if configured
                    self._push_to_remote(repo_key, git_repo)
                    self._update_push_backoff(repo_key, git_repo)
                elif self._has_unpushed_commits(repo_key, git_repo):
                    # A push that failed earlier (network blip, remote outage)
                    # leaves the repo clean but ahead of its remote; without
                    # this retry nothing would push it until the next edit.
                    _, next_retry_at = self._push_retry_backoff.get(repo_key, (0, 0.0))
                    if time.time() < next_retry_at:
                        continue
                    logger.warning(
                        f"Repository {repo_key} is ahead of its remote with no new changes - retrying push"
                    )
                    self._push_to_remote(repo_key, git_repo)
                    self._update_push_backoff(repo_key, git_repo)

            except Exception as e:
                logger.error(f"Error committing repository {repo_key}: {e}")
                logger.error(f"Git commit traceback: {traceback.format_exc()}")
                if dirty is None:
                    self.health.failed(repo_key, "commit")
            finally:
                self._record_health(repo_key, git_repo, dirty)

        return committed_any

    def _record_health(self, repo_key: str, git_repo: git.Repo, dirty: Optional[bool]):
        """Note how a commit tick left the repo. Changes nothing in it."""
        try:
            if dirty is False:
                self.health.ok(repo_key, "commit")
            if not git_repo.remotes:
                self.health.ok(repo_key, "pull")
                self.health.ok(repo_key, "push")
                return
            # A detached HEAD is a rebase left half done: nothing can be pushed,
            # and _has_unpushed_commits cannot tell.
            if git_repo.head.is_detached or self._has_unpushed_commits(repo_key, git_repo):
                self.health.failed(repo_key, "push")
                return
            self.health.ok(repo_key, "push")
            # Nothing is waiting to go out, so an earlier failed pull holds nothing up
            if not self.health.pending(repo_key, "commit"):
                self.health.ok(repo_key, "pull")
        except Exception as e:
            logger.warning(f"Could not check the sync state of {repo_key}: {e}")
            self.health.failed(repo_key, "push")
        finally:
            self.health.finished(repo_key)

    def sync_problems(self) -> List[Dict[str, Any]]:
        """Stuck repos for /health: repository name, step and minutes only."""
        problems = []
        for repo_key, step, seconds in self.health.stuck():
            relay_id, folder_id = repo_key.split("/", 1)
            name = folder_id
            connector = self.git_config.get_connector_for_folder(relay_id, folder_id)
            if connector and connector.url:
                # Only the last path segment: never the host or credentials
                last = re.split(r"[/:]", connector.url.rstrip("/"))[-1].removesuffix(".git")
                if re.fullmatch(r"[A-Za-z0-9._-]+", last):
                    name = redact(last)
            problems.append({"repo": name, "step": step, "minutes": int(seconds // 60)})
        return problems

    @staticmethod
    def _seal_and_stage(git_repo: git.Repo) -> None:
        """Stage everything, after sealing what changed since the last commit
        that is private and in the clear: a transcript moved in, the timings
        beside a transcript (private_content.seal_tree). Must run under
        git_lock."""
        try:
            diff = git_repo.git.diff("HEAD", "--name-only", "--no-renames", "-z")
            changed = [p for p in diff.split("\0") if p] + git_repo.untracked_files
        except git.exc.GitCommandError:
            changed = None  # no HEAD yet: look at every file
        private_content.seal_tree(git_repo.working_tree_dir, changed)
        git_repo.git.add(A=True)

    def _write_author_commits(
        self,
        repo_key: str,
        git_repo: git.Repo,
        entries: Dict[str, PendingFile],
        timestamp: str,
        final_msg: str,
    ) -> bool:
        """Commit the staged index as a chain: one commit per author holding
        only that author's lines, then (if anything is left) the bot commit
        with the full index. The chain always ends at exactly the staged tree.

        Returns False, leaving HEAD untouched, when no line is attributable
        or anything goes wrong; the caller then makes the plain commit.
        Must run under git_lock.
        """
        try:
            plans = self._line_plans(git_repo, entries)
            if not plans:
                return False
            authors = sorted(
                {o for plan in plans.values() for o in plan["changed_owners"]},
                key=lambda a: (actor_label(a).lower(), a),
            )
            if not authors or len(authors) > MAX_AUTHORS:
                return False  # bounds the chain (and git_lock time) per tick
            head = git_repo.head.commit.hexsha
            final_tree = git_repo.git.write_tree()
            parent = head
            parent_tree = git_repo.head.commit.tree.hexsha
            index_file = os.path.join(git_repo.git_dir, "relay-git-sync-author.index")
            env = {"GIT_INDEX_FILE": index_file}
            for leftover in (index_file, index_file + ".lock"):  # from a killed run
                if os.path.exists(leftover):
                    os.remove(leftover)
            # The identities index.commit (the plain path) would use: git's own
            # commit-tree is stricter and can refuse to guess them.
            config = git_repo.config_reader()
            bot = git.Actor.author(config)
            committer = git.Actor.committer(config)
            ident = {
                "GIT_COMMITTER_NAME": committer.name,
                "GIT_COMMITTER_EMAIL": committer.email,
            }
            try:
                for rank, author in enumerate(authors):
                    allowed = set(authors[: rank + 1])
                    git_repo.git.read_tree(parent_tree, env=env)
                    line_ranges = {}
                    for path, plan in plans.items():
                        text = _partial_text(plan, allowed)
                        mine = [n for n in plan["changed_lines"] if plan["owners"][n - 1] == author]
                        if mine:
                            line_ranges[path] = mine
                        if text is None:
                            continue  # unchanged from HEAD at this stage
                        with tempfile.TemporaryFile() as stdin:
                            stdin.write(text.encode("utf-8"))
                            stdin.seek(0)
                            blob = git_repo.git.hash_object(
                                "-w", "--stdin", "--path", path, istream=stdin
                            )
                        git_repo.git.update_index(
                            "--add", "--cacheinfo", f"{plan['mode']},{blob},{path}", env=env
                        )
                    tree = git_repo.git.write_tree(env=env)
                    if tree == parent_tree:
                        continue
                    label = actor_label(author)
                    msg = f"Auto-sync: {timestamp} ({label})\n\n" + _lines_body(line_ranges)
                    parent = git_repo.git.commit_tree(
                        tree,
                        "-p",
                        parent,
                        "-m",
                        msg,
                        env={
                            **ident,
                            "GIT_AUTHOR_NAME": label,
                            "GIT_AUTHOR_EMAIL": actor_email(label),
                        },
                    )
                    parent_tree = tree
            finally:
                if os.path.exists(index_file):
                    os.remove(index_file)
            if parent == head:
                return False
            if final_tree != parent_tree:
                parent = git_repo.git.commit_tree(
                    final_tree,
                    "-p",
                    parent,
                    "-m",
                    final_msg,
                    env={**ident, "GIT_AUTHOR_NAME": bot.name, "GIT_AUTHOR_EMAIL": bot.email},
                )
            git_repo.git.update_ref("HEAD", parent, head)
            return True
        except Exception as e:
            logger.warning(f"Per-author commits failed for {repo_key}, committing as one: {e}")
            return False

    def _line_plans(self, git_repo: git.Repo, entries: Dict[str, PendingFile]) -> Dict[str, dict]:
        """For each staged file with known line owners whose staged content is
        exactly the export those owners describe: old text, new text, owners."""
        plans = {}
        for path, entry in entries.items():
            if not entry.owners or not any(entry.owners):
                continue
            try:
                # Fails for a path staged as deleted: skip just that file.
                staged = _read_blob(git_repo, f":{path}")
                ls = git_repo.git.ls_tree("HEAD", "--", path)
                mode = ls.split()[0] if ls else "100644"
                old = _read_blob(git_repo, f"HEAD:{path}") if ls else ""
            except (git.exc.GitCommandError, UnicodeDecodeError):
                continue
            if staged != entry.content:
                continue
            if not ls and not entry.is_new:
                # Moved here this tick (or unreadable in HEAD): a line diff
                # against nothing would re-blame the whole file.
                continue
            old_lines = old.splitlines(keepends=True)
            new_lines = staged.splitlines(keepends=True)
            opcodes = difflib.SequenceMatcher(
                None, old_lines, new_lines, autojunk=False
            ).get_opcodes()
            # Line numbers (1-based) this tick actually changes
            changed_lines = [
                j + 1 for tag, _, _, j1, j2 in opcodes if tag != "equal" for j in range(j1, j2)
            ]
            changed_owners = {entry.owners[n - 1] for n in changed_lines} - {None}
            if not changed_owners:
                continue
            plans[path] = {
                "old_lines": old_lines,
                "new_lines": new_lines,
                "opcodes": opcodes,
                "owners": entry.owners,
                "changed_lines": changed_lines,
                "changed_owners": changed_owners,
                "mode": mode,
            }
        return plans

    def _take_commit_authors(self, repo_key: str, git_repo: git.Repo) -> Dict[str, PendingFile]:
        """Authors of the files staged for this commit. Best effort: a git
        error here costs the attribution, never the commit."""
        try:
            # --no-renames: a staged rename must list its old path too.
            # Under git_lock like every other git call: diff may refresh the index.
            staged_out = self._safe_git_operation(
                lambda: git_repo.git.diff("--cached", "--name-only", "--no-renames", "-z")
            )
            dirty_out = self._safe_git_operation(
                lambda: git_repo.git.diff("--name-only", "--no-renames", "-z")
            )
            staged = [p for p in staged_out.split("\0") if p]
            untracked = self._safe_git_operation(lambda: list(git_repo.untracked_files))
            dirty = [p for p in dirty_out.split("\0") if p] + untracked
            return self.authorship.take_for_commit(repo_key, staged, dirty)
        except Exception as e:
            logger.warning(f"Could not collect commit authors for {repo_key}: {e}")
            return {}

    def repo_relative_path(self, relay_id: str, folder_id: str, full_path: str) -> str:
        """Path of an exported file as git names it in its folder repository."""
        rel = os.path.relpath(full_path, self.get_folder_path(relay_id, folder_id))
        return rel.replace(os.sep, "/")

    def _update_push_backoff(self, repo_key: str, git_repo: git.Repo):
        """Track push convergence so failed retries back off instead of
        hammering the remote every commit-timer tick (5s in production)."""
        if self._has_unpushed_commits(repo_key, git_repo):
            failures, _ = self._push_retry_backoff.get(repo_key, (0, 0.0))
            failures += 1
            delay = min(300.0, 5.0 * (2**failures))
            self._push_retry_backoff[repo_key] = (failures, time.time() + delay)
            logger.warning(
                f"Push for {repo_key} did not reach the remote; next retry in {delay:.0f}s"
            )
        else:
            self._push_retry_backoff.pop(repo_key, None)

    def _has_unpushed_commits(self, repo_key: str, git_repo: git.Repo) -> bool:
        """Check whether the current branch has commits its remote lacks"""
        if not git_repo.remotes:
            return False
        try:
            current_branch = git_repo.active_branch
            tracking_branch = current_branch.tracking_branch()
            if tracking_branch is None:
                # Commits exist but no upstream is set: the initial push
                # (which sets the upstream) hasn't succeeded yet.
                return git_repo.head.is_valid()
            ahead = git_repo.git.rev_list(
                "--count", f"{tracking_branch.name}..{current_branch.name}"
            )
            return int(ahead.strip()) > 0
        except Exception as e:
            logger.debug(f"Could not determine unpushed commits for {repo_key}: {e}")
            return False

    def _pull_from_remote(self, repo_key: str, git_repo: git.Repo):
        """Pull latest changes from remote repository using rebase"""
        try:
            # Check if any remotes are configured
            if not git_repo.remotes:
                logger.debug(f"No remotes configured for repository {repo_key}, skipping pull")
                return

            # Get the default remote (usually 'origin')
            origin = (
                git_repo.remotes.origin
                if "origin" in [r.name for r in git_repo.remotes]
                else git_repo.remotes[0]
            )

            # Check if we have any local commits that need to be preserved
            try:
                current_branch = git_repo.active_branch
                tracking_branch = current_branch.tracking_branch()

                if tracking_branch is None:
                    # No tracking branch set up yet, just fetch
                    print(f"Fetching from {origin.name} for repository {repo_key}")
                    self._safe_git_fetch_with_debug(origin, repo_key)
                    self.health.ok(repo_key, "pull")
                    return

                # Refresh remote refs first: behind/ahead below is computed
                # against the tracking ref, which is stale until fetched -
                # without this the pull silently no-ops on a diverged remote.
                self._safe_git_fetch_with_debug(origin, repo_key)

                # Check if local branch is ahead of remote
                ahead_behind = git_repo.git.rev_list(
                    "--left-right", "--count", f"{tracking_branch.name}...{current_branch.name}"
                )
                behind, ahead = ahead_behind.split("\t")

                if int(behind) > 0:
                    if int(ahead) > 0:
                        # Both ahead and behind - need to merge remote changes
                        print(
                            f"Pulling from {origin.name} for repository {repo_key} with conflict resolution"
                        )
                        try:
                            # Try regular rebase first
                            self._safe_git_operation(
                                lambda: git_repo.git.pull(
                                    "--rebase", origin.name, current_branch.name
                                )
                            )
                            print(f"Successfully rebased {repo_key}")
                        except git.exc.GitCommandError as rebase_error:
                            if (
                                "CONFLICT" in str(rebase_error)
                                or "merge conflict" in str(rebase_error).lower()
                            ):
                                logger.info(
                                    f"Merge conflicts detected for {repo_key}, resolving conflicts in our favor for our files..."
                                )

                                # Resolve conflicts by checking each conflicted file
                                self._resolve_conflicts_in_our_favor(git_repo, repo_key)

                                # Continue the rebase
                                try:
                                    git_repo.git.rebase("--continue")
                                    print(f"Resolved conflicts and continued rebase for {repo_key}")
                                except git.exc.GitCommandError:
                                    # If rebase --continue fails, abort and try merge instead
                                    logger.info(
                                        f"Rebase failed, trying merge strategy for {repo_key}"
                                    )
                                    git_repo.git.rebase("--abort")

                                    # Try merge approach
                                    self._safe_git_operation(
                                        lambda: git_repo.git.pull(origin.name, current_branch.name)
                                    )

                                    # Resolve any merge conflicts
                                    if git_repo.git.diff("--name-only", "--diff-filter=U"):
                                        self._resolve_conflicts_in_our_favor(git_repo, repo_key)
                                        git_repo.git.commit("--no-edit")

                                    print(
                                        f"Merged remote changes with conflicts resolved for {repo_key}"
                                    )
                            else:
                                raise rebase_error
                    else:
                        # Only behind - fast-forward pull
                        print(f"Fast-forward pull from {origin.name} for repository {repo_key}")
                        self._safe_git_operation(
                            lambda: git_repo.git.pull(origin.name, current_branch.name)
                        )
                else:
                    # Up to date or only ahead
                    print(f"Repository {repo_key} is up to date with remote")

                self.health.ok(repo_key, "pull")

            except Exception as e:
                self.health.failed(repo_key, "pull")
                logger.warning(f"Error checking branch status for {repo_key}: {e}")
                # Fallback to simple fetch
                print(f"Fetching from {origin.name} for repository {repo_key}")
                self._safe_git_fetch_with_debug(origin, repo_key)

        except Exception as e:
            self.health.failed(repo_key, "pull")
            logger.error(f"Error pulling from remote for repository {repo_key}: {e}")
            logger.error(f"Pull traceback: {traceback.format_exc()}")

    def _resolve_conflicts_in_our_favor(self, git_repo: git.Repo, repo_key: str):
        """Resolve merge conflicts by keeping our version for files within our managed prefix"""
        try:
            # Get list of conflicted files
            conflicted_files = git_repo.git.diff("--name-only", "--diff-filter=U").splitlines()

            if not conflicted_files:
                return

            logger.info(f"Resolving {len(conflicted_files)} conflicted files for {repo_key}")

            # Parse repo_key to get relay_id and folder_id
            relay_id, folder_id = repo_key.split("/", 1)

            # Get our managed prefix if any
            connector = self.git_config.get_connector_for_folder(relay_id, folder_id)
            our_prefix = connector.prefix if connector else ""

            resolved_count = 0
            skipped_count = 0

            for file_path in conflicted_files:
                # Check if this file is within our managed prefix
                is_our_file = False

                if our_prefix:
                    # If we have a prefix, only resolve conflicts for files within it
                    is_our_file = file_path.startswith(our_prefix + "/") or file_path == our_prefix
                else:
                    # If no prefix, we manage all files (but be more conservative)
                    # Only auto-resolve files that look like content files
                    is_our_file = (
                        file_path.endswith((".md", ".txt", ".canvas", ".json"))
                        or not file_path.startswith(".")
                        or file_path  # Skip dotfiles
                        == ".gitignore"  # Except .gitignore which we manage
                    )

                if is_our_file:
                    # Resolve in our favor - use our version
                    try:
                        git_repo.git.checkout("--ours", file_path)
                        git_repo.git.add(file_path)
                        resolved_count += 1
                        logger.debug(f"Resolved conflict for {file_path} in favor of our version")
                    except Exception as e:
                        logger.warning(f"Failed to resolve conflict for {file_path}: {e}")
                else:
                    # Not our file - use their version to preserve external changes
                    try:
                        git_repo.git.checkout("--theirs", file_path)
                        git_repo.git.add(file_path)
                        skipped_count += 1
                        logger.debug(
                            f"Resolved conflict for {file_path} in favor of their version (external file)"
                        )
                    except Exception as e:
                        logger.warning(f"Failed to resolve conflict for {file_path}: {e}")

            logger.info(
                f"Conflict resolution for {repo_key}: {resolved_count} files kept ours, {skipped_count} files kept theirs"
            )

        except Exception as e:
            logger.error(f"Error during conflict resolution for {repo_key}: {e}")
            logger.error(f"Conflict resolution traceback: {traceback.format_exc()}")

    @staticmethod
    def _raise_on_push_error(push_infos):
        """Convert per-ref push failures into the exception callers handle.

        GitPython's Remote.push() does not raise when the remote rejects a
        ref (e.g. non-fast-forward); it returns normally with the ERROR flag
        set on the PushInfo. Without this check a rejection is silently
        ignored and the pull-then-retry recovery path never runs.
        """
        if push_infos is None:
            return
        try:
            failed = [info for info in push_infos if info.flags & git.PushInfo.ERROR]
        except TypeError:
            # Not a PushInfo collection (e.g. mocked in tests) - nothing to check
            return
        if failed:
            summaries = "; ".join(info.summary.strip() for info in failed)
            raise git.exc.GitCommandError(
                ["git", "push"], 1, stderr=f"push rejected: {summaries}"
            )

    def _push_to_remote(self, repo_key: str, git_repo: git.Repo):
        """Push commits to remote repository if configured"""
        try:
            # Check if any remotes are configured
            if not git_repo.remotes:
                logger.debug(f"No remotes configured for repository {repo_key}, skipping push")
                return

            # Get the default remote (usually 'origin')
            origin = (
                git_repo.remotes.origin
                if "origin" in [r.name for r in git_repo.remotes]
                else git_repo.remotes[0]
            )

            # Check if current branch has an upstream
            try:
                current_branch = git_repo.active_branch
                if current_branch.tracking_branch() is None:
                    # Set upstream for first push
                    self._raise_on_push_error(
                        self._safe_git_operation(
                            lambda: origin.push(current_branch.name, set_upstream=True)
                        )
                    )
                    print(
                        f"Git push (set upstream) for repository {repo_key} to {origin.name}/{current_branch.name}"
                    )
                else:
                    # Regular push - don't force to avoid clobbering other commits
                    try:
                        self._raise_on_push_error(
                            self._safe_git_operation(lambda: origin.push())
                        )
                        print(
                            f"Git push for repository {repo_key} to {origin.name}/{current_branch.name}"
                        )
                    except git.exc.GitCommandError as push_error:
                        if "non-fast-forward" in str(push_error) or "rejected" in str(push_error):
                            # Push rejected - this means there are remote commits we haven't seen
                            # Pull first to merge remote changes, then push again
                            logger.info(
                                f"Push rejected for {repo_key}, pulling remote changes first"
                            )
                            self._pull_from_remote(repo_key, git_repo)

                            # Try pushing again after pull
                            try:
                                self._raise_on_push_error(
                                    self._safe_git_operation(lambda: origin.push())
                                )
                                print(f"Git push successful after pull for repository {repo_key}")
                            except git.exc.GitCommandError:
                                # If still failing, there might be an issue - log but don't force
                                logger.warning(
                                    f"Push still failing for {repo_key} after pull, skipping"
                                )
                        else:
                            raise push_error

            except git.exc.GitCommandError as e:
                # Handle common push errors gracefully
                if "non-fast-forward" in str(e):
                    logger.warning(
                        f"Push rejected for repository {repo_key}: non-fast-forward. Manual intervention may be needed."
                    )
                elif "Permission denied" in str(e) or "Authentication failed" in str(e):
                    logger.warning(
                        f"Push failed for repository {repo_key}: authentication error. Check SSH keys or credentials."
                    )
                else:
                    logger.error(f"Push failed for repository {repo_key}: {e}")

        except Exception as e:
            logger.error(f"Error pushing to remote for repository {repo_key}: {e}")
            logger.error(f"Push traceback: {traceback.format_exc()}")

    def get_git_repo(self, relay_id: str, folder_id: str) -> Optional[git.Repo]:
        """Get git repository for a folder within a relay"""
        repo_key = f"{relay_id}/{folder_id}"
        return self.git_repos.get(repo_key)

    def _sanitize_path(self, path: str, base_directory: str) -> str:
        """
        Sanitize a file path to prevent directory traversal attacks.

        Args:
            path: The input path to sanitize
            base_directory: The base directory that the path must stay within

        Returns:
            str: A safe path guaranteed to be within base_directory

        Raises:
            ValueError: If the path attempts to escape the base directory
        """
        if not path:
            raise ValueError("Empty path provided")

        # Remove leading slashes
        clean_path = path.lstrip("/")

        # Reject paths containing .. path components, but allow ".." in filenames.
        if any(part == ".." for part in clean_path.split("/")):
            raise ValueError(f"Path '{path}' contains directory traversal sequences")

        # Build the full path
        full_path = os.path.join(base_directory, clean_path)

        # Normalize and make absolute
        normalized_path = os.path.abspath(full_path)
        base_absolute = os.path.abspath(base_directory)

        # Ensure the path is within the base directory but not the base directory itself
        if normalized_path == base_absolute:
            raise ValueError(f"Path '{path}' attempts to escape base directory")
        if not normalized_path.startswith(base_absolute + os.sep):
            raise ValueError(f"Path '{path}' attempts to escape base directory")

        return normalized_path

    def ensure_parent_directory(self, full_path: str):
        """Create parent directories if they don't exist"""
        parent_dir = os.path.dirname(full_path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

    def update_local_file_state(
        self, document_resource: ResourceInterface, path: str, file_hash: Optional[str] = None
    ):
        """Update local file state tracking using S3RN resource"""
        # Extract IDs from S3RN resource
        relay_id = S3RN.get_relay_id(document_resource)
        folder_uuid = S3RN.get_folder_id(document_resource)
        doc_id = document_resource.get_resource_id()

        # Use folder_uuid for state tracking
        folder_uuid = S3RN.get_folder_id(document_resource)

        if relay_id not in self.local_file_state:
            self.local_file_state[relay_id] = {}
        if folder_uuid not in self.local_file_state[relay_id]:
            self.local_file_state[relay_id][folder_uuid] = {}

        # Determine type from S3RN resource using instance method
        resource_type = document_resource.get_resource_type()

        self.local_file_state[relay_id][folder_uuid][path] = {
            "doc_id": doc_id,
            "hash": file_hash,
            "type": resource_type,
            "modified": time.time(),
        }

    def remove_local_file_state(self, relay_id: str, folder_id: str, path: str):
        """Remove local file state tracking"""
        if relay_id in self.local_file_state:
            if folder_id in self.local_file_state[relay_id]:
                self.local_file_state[relay_id][folder_id].pop(path, None)

    def find_local_file_by_doc_id(
        self, relay_id: str, folder_id: str, doc_id: str
    ) -> Optional[str]:
        """Find local file path by document ID within a specific folder"""
        relay_state = self.local_file_state.get(relay_id, {})
        folder_state = relay_state.get(folder_id, {})
        for path, state in folder_state.items():
            if state.get("doc_id") == doc_id:
                return path
        return None

    def write_file_content(
        self, document_resource: S3RNType, path: str, content: str, file_hash: Optional[str] = None
    ):
        """Write content to a file and update local state"""
        # Extract IDs from S3RN document resource
        relay_id = S3RN.get_relay_id(document_resource)
        folder_uuid = S3RN.get_folder_id(document_resource)

        # Build full path within folder subdirectory, including any configured prefix
        folder_path = self.get_folder_path_with_prefix(relay_id, folder_uuid)
        full_path = self._sanitize_path(path, folder_path)

        # Create parent directories if needed
        self.ensure_parent_directory(full_path)

        # Check if the target path is a directory
        if os.path.exists(full_path) and os.path.isdir(full_path):
            logger.warning(f"Cannot write file to {full_path}: path exists as directory")
            raise ValueError(f"Cannot write file: {full_path} exists as directory")

        # Write content to file; a private video's transcript sealed
        # (private_content.py)
        content = private_content.text_for_git(full_path, content or "")
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)

        # Update local state using S3RN resource
        self.update_local_file_state(document_resource, path, file_hash)

        return full_path

    def write_binary_file_content(
        self,
        document_resource: S3RNType,
        path: str,
        content: bytes,
        file_hash: Optional[str] = None,
    ):
        """Write binary content to a file and update local state"""
        # Extract IDs from S3RN document resource
        relay_id = S3RN.get_relay_id(document_resource)
        folder_uuid = S3RN.get_folder_id(document_resource)

        # Build full path within folder subdirectory, including any configured prefix
        folder_path = self.get_folder_path_with_prefix(relay_id, folder_uuid)
        full_path = self._sanitize_path(path, folder_path)

        # Create parent directories if needed
        self.ensure_parent_directory(full_path)

        # Check if the target path is a directory
        if os.path.exists(full_path) and os.path.isdir(full_path):
            logger.warning(f"Cannot write file to {full_path}: path exists as directory")
            raise ValueError(f"Cannot write file: {full_path} exists as directory")

        # Write binary content to file; a private video's word timings sealed
        # (private_content.py)
        content = private_content.bytes_for_git(full_path, content or b"")
        with open(full_path, "wb") as f:
            f.write(content)

        # Update local state using S3RN resource
        self.update_local_file_state(document_resource, path, file_hash)

        return full_path

    def create_directory(self, folder_resource: S3RemoteFolder, path: str) -> str:
        """Create directory structure for folder-type items"""
        # Extract IDs from S3RN folder resource
        relay_id = S3RN.get_relay_id(folder_resource)
        folder_uuid = S3RN.get_folder_id(folder_resource)

        # Build full path within folder subdirectory
        folder_path = self.get_folder_path_with_prefix(relay_id, folder_uuid)
        full_path = self._sanitize_path(path, folder_path)

        # Create directory structure
        os.makedirs(full_path, exist_ok=True)

        return full_path

    def move_file(
        self, document_resource: S3RNType, from_path: str, to_path: str
    ) -> tuple[str, str]:
        """Move a file from one path to another and update local state"""
        # Extract IDs from S3RN document resource
        relay_id = S3RN.get_relay_id(document_resource)
        folder_uuid = S3RN.get_folder_id(document_resource)

        # Build full paths within folder subdirectory, including any configured prefix
        folder_path = self.get_folder_path_with_prefix(relay_id, folder_uuid)
        old_full_path = self._sanitize_path(from_path, folder_path)
        new_full_path = self._sanitize_path(to_path, folder_path)

        if os.path.exists(old_full_path):
            # Create parent directories if needed
            self.ensure_parent_directory(new_full_path)

            # Move the file
            shutil.move(old_full_path, new_full_path)

            # Authors of edits not committed yet follow the file
            repo_dir = self.get_folder_path(relay_id, folder_uuid)
            self.authorship.rename(
                f"{relay_id}/{folder_uuid}",
                os.path.relpath(old_full_path, repo_dir).replace(os.sep, "/"),
                os.path.relpath(new_full_path, repo_dir).replace(os.sep, "/"),
            )

            # Update local state using folder_uuid for state tracking
            if relay_id in self.local_file_state and folder_uuid in self.local_file_state[relay_id]:
                folder_state = self.local_file_state[relay_id][folder_uuid]
                old_state = folder_state.pop(from_path, {})
                folder_state[to_path] = old_state
                folder_state[to_path]["modified"] = time.time()

        return old_full_path, new_full_path

    def delete_file(self, folder_resource: S3RemoteFolder, path: str) -> str:
        """Delete a file and update local state"""
        # Extract IDs from S3RN resource
        relay_id = S3RN.get_relay_id(folder_resource)
        folder_uuid = S3RN.get_folder_id(folder_resource)

        # Build full path within folder subdirectory, including any configured prefix
        folder_path = self.get_folder_path_with_prefix(relay_id, folder_uuid)
        full_path = self._sanitize_path(path, folder_path)

        if os.path.exists(full_path):
            os.remove(full_path)

            # Remove from local state using folder_uuid for state tracking
            self.remove_local_file_state(relay_id, folder_uuid, path)

        return full_path

    def _build_resource_index(self, relay_id: str):
        """Build in-memory resource index from existing data sources"""
        with self.resource_index_lock:
            if relay_id not in self.resource_index:
                self.resource_index[relay_id] = {}

            relay_index = self.resource_index[relay_id]
            relay_index.clear()  # Rebuild from scratch

            # Index folders from filemeta_folders
            for folder_id in self.filemeta_folders.get(relay_id, {}).keys():
                relay_index[folder_id] = {
                    "type": "folder",
                    "folder_id": folder_id,
                    "path": None,  # Folders don't have paths, they contain files
                    "metadata": {},
                }

            # Index documents from local_file_state (the authoritative source)
            for folder_id, folder_state in self.local_file_state.get(relay_id, {}).items():
                for path, file_info in folder_state.items():
                    if isinstance(file_info, dict) and "doc_id" in file_info:
                        resource_id = file_info["doc_id"]

                        # Skip compound IDs - they're legacy and should be ignored
                        if "-" in resource_id and len(resource_id.split("-")) > 5:
                            logger.debug(f"Skipping legacy compound ID: {resource_id}")
                            continue

                        # Use stored type, with fallback to extension-based inference for legacy data
                        resource_type = file_info.get("type")
                        if not resource_type:
                            # Fallback for legacy local_file_state entries without type
                            if path.lower().endswith(".canvas"):
                                resource_type = "canvas"
                            elif path.lower().endswith((".md", ".txt", ".json")):
                                resource_type = "document"
                            else:
                                resource_type = "file"

                        relay_index[resource_id] = {
                            "type": resource_type,
                            "folder_id": folder_id,
                            "path": path,
                            "metadata": {"id": resource_id, "type": resource_type},
                        }

            # Index documents from filemeta_folders (includes documents not yet synced to disk)
            for folder_id, filemeta in self.filemeta_folders.get(relay_id, {}).items():
                for path, metadata in filemeta.items():
                    if isinstance(metadata, dict) and "id" in metadata:
                        resource_id = metadata["id"]

                        # Skip compound IDs - they're legacy and should be ignored
                        if "-" in resource_id and len(resource_id.split("-")) > 5:
                            logger.debug(f"Skipping legacy compound ID in filemeta: {resource_id}")
                            continue

                        # Skip folders - they're already indexed above
                        if metadata.get("type") == "folder":
                            continue

                        # Only add if not already in index (local_file_state takes precedence)
                        if resource_id not in relay_index:
                            resource_type = effective_resource_type(metadata) or "document"
                            relay_index[resource_id] = {
                                "type": resource_type,
                                "folder_id": folder_id,
                                "path": path,
                                "metadata": metadata,
                            }

            # Index documents from document_hashes (may include standalone documents)
            for doc_id in self.document_hashes.get(relay_id, {}).keys():
                # Skip compound IDs - they're legacy and should be ignored
                if "-" in doc_id and len(doc_id.split("-")) > 5:
                    logger.debug(f"Skipping legacy compound ID in document_hashes: {doc_id}")
                    continue

                if doc_id not in relay_index:
                    # This is a standalone document not in any folder
                    relay_index[doc_id] = {
                        "type": "standalone_document",
                        "folder_id": None,
                        "path": None,
                        "metadata": {},
                    }

    def rebuild_resource_index(self, relay_id: str):
        """Rebuild the derived in-memory resource index after state changes."""
        self._build_resource_index(relay_id)

    def lookup_resource(self, relay_id: str, resource_id: str) -> Optional[S3RNType]:
        """Look up resource by resource_id and return S3RN object"""
        with self.resource_index_lock:
            if relay_id not in self.resource_index:
                return None

            resource_info = self.resource_index[relay_id].get(resource_id)
            if not resource_info:
                return None

            return self._create_s3rn_from_index(relay_id, resource_id, resource_info)

    def get_resource_path(self, relay_id: str, resource_id: str) -> Optional[str]:
        """Get the path of a resource within its folder (since this isn't directly available from S3RN)"""
        with self.resource_index_lock:
            if relay_id not in self.resource_index:
                return None
            resource_info = self.resource_index[relay_id].get(resource_id)
            if resource_info:
                return resource_info.get("path")
            return None

    def update_resource_index_for_document(
        self, relay_id: str, resource_id: str, folder_id: str, path: str, metadata: Dict
    ):
        """Update resource index when a document is added/updated"""
        with self.resource_index_lock:
            if relay_id not in self.resource_index:
                self.resource_index[relay_id] = {}

            # Use metadata type directly, no extension-based inference
            resource_type = effective_resource_type(metadata) or "unknown"

            self.resource_index[relay_id][resource_id] = {
                "type": resource_type,
                "folder_id": folder_id,
                "path": path,
                "metadata": metadata,
            }

    def remove_resource_from_index(self, relay_id: str, resource_id: str):
        """Remove a resource from the index when it's deleted"""
        with self.resource_index_lock:
            if relay_id in self.resource_index:
                self.resource_index[relay_id].pop(resource_id, None)

    def _create_s3rn_from_index(
        self, relay_id: str, resource_id: str, resource_info: Dict
    ) -> Optional[S3RNType]:
        """Create S3RN object from resource index information"""

        resource_type = resource_info.get("type", "unknown")
        folder_id = resource_info.get("folder_id")

        # Handle special case for standalone documents
        if resource_type == "standalone_document":
            logger.warning(
                f"Standalone document {resource_id} cannot be represented as proper S3RN resource"
            )
            return None

        # Map to S3RN resource category
        s3rn_category = get_s3rn_resource_category(resource_type)

        if s3rn_category == "folder":
            return S3RemoteFolder(relay_id, resource_id)
        elif s3rn_category == "document":
            if folder_id:
                return S3RemoteDocument(relay_id, folder_id, resource_id)
        elif s3rn_category == "canvas":
            if folder_id:
                return S3RemoteCanvas(relay_id, folder_id, resource_id)
        elif s3rn_category == "file":
            if folder_id:
                return S3RemoteFile(relay_id, folder_id, resource_id)

        # If we can't determine the type or missing required data, return None
        logger.warning(
            f"Cannot create S3RN resource for type '{resource_type}' (category '{s3rn_category}') with folder_id '{folder_id}' - missing folder or unsupported type"
        )
        return None
