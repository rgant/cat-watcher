"""Integration tests for the cat-watcher web app skeleton.

Exercises the FastAPI factory + auth middleware + ``/health`` route end-to-end via the shared
``web_test_client`` fixture (which materializes the SQLite schema and runs the app lifespan).
"""

import base64
import logging
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import pytest

from cat_watcher.db import AgentStart, Heartbeat, create_engine, get_session
from cat_watcher.web.app import build_app
from cat_watcher.web.app import main as web_main

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from fastapi.templating import Jinja2Templates
    from fastapi.testclient import TestClient

    from cat_watcher.config import Config

# Shape of every JSON response in this file: a top-level object with string keys. Casting to this at
# the ``response.json()`` boundary buys typed subscripts inside the test body without sprinkling
# pyright suppressions across each individual field access.
_JsonObj = dict[str, object]


def _basic_auth_header(username: str, password: str) -> str:
    raw = f"{username}:{password}".encode()
    return f"Basic {base64.b64encode(raw).decode()}"


def test_health_returns_200_without_credentials(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """``/health`` is auth-bypassed so external uptime checks can poll without sharing the password."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    with web_test_client(config) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = cast("_JsonObj", response.json())
    assert body["status"] == "ok"
    # ``now`` is always set; ``heartbeat`` may be set (background task may have run) or None
    # (the test ran fast enough to beat the first iteration). Both shapes are valid.
    assert "now" in body
    assert "heartbeat" in body


def test_health_response_includes_heartbeat_after_background_task_runs(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """The lifespan's heartbeat loop writes the row immediately on startup, before the first sleep.

    Pinning this contract keeps ``/health`` from returning ``heartbeat=null`` indefinitely on a
    just-started agent — the alerts agent's ``WEB_DOWN`` watchdog reads a stale heartbeat as the
    operational signal, but a missing heartbeat row is a different (and worse) condition.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    with web_test_client(config) as client:
        # The lifespan started the heartbeat loop and ran the first iteration before yielding, so by
        # the time TestClient.__enter__ returns, the heartbeats('web') row exists.
        response = client.get("/health")
    assert response.status_code == 200
    body = cast("_JsonObj", response.json())
    assert body["heartbeat"] is not None


def test_protected_route_returns_401_with_www_authenticate_header_when_missing_credentials(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """A request to any non-``/health`` path without credentials gets ``401 Basic`` (browser prompt)."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    with web_test_client(config) as client:
        response = client.get("/clips")
    assert response.status_code == 401
    assert "WWW-Authenticate" in response.headers
    assert response.headers["WWW-Authenticate"].startswith("Basic ")


def test_protected_route_with_valid_credentials_passes_auth(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    alembic_web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """Assert valid credentials let the request through; the middleware should not return ``401``.

    Anything but ``401`` proves the middleware passed the request through. The exact downstream
    status (``200``, ``404``, ``500``) is the route's contract, not the middleware's, so this test
    only pins ``!= 401``.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    headers = {"Authorization": _basic_auth_header("admin", "pw")}
    with alembic_web_test_client(config) as client:
        response = client.get("/clips", headers=headers)
    assert response.status_code != 401


def test_protected_route_with_invalid_credentials_returns_401(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """Wrong password yields ``401`` (not ``403``); browser re-prompts the operator."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    headers = {"Authorization": _basic_auth_header("admin", "wrong-password")}
    with web_test_client(config) as client:
        response = client.get("/clips", headers=headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Basic ")


def test_protected_route_with_wrong_username_returns_401(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """Wrong username (correct password) is also 401 — pairs with the wrong-password test.

    The middleware runs ``compare_digest`` on username AND password (no short-circuit) so an
    attacker can't distinguish "wrong user" from "wrong password" by response timing or content.
    Behaviorally the response is identical to the wrong-password case; this test pins the design
    intent that both halves of the credential go through equivalent comparison paths.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    headers = {"Authorization": _basic_auth_header("not-admin", "pw")}
    with web_test_client(config) as client:
        response = client.get("/clips", headers=headers)
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Basic ")


@pytest.mark.parametrize(
    "auth_header",
    [
        "Bearer abc.def.ghi",  # wrong scheme — Bearer instead of Basic
        "Basic ",  # empty payload after the prefix
        "Basic !!!not-base64!!!",  # invalid base64 (caught by ``binascii.Error``)
        "Basic dXNlcm5hbWU=",  # valid base64 of "username" — no colon to split on
        "Basic w6k6eA==",  # "é:x": compare_digest raises on a non-ASCII str
        "Basic /zp4",  # b"\xff:x": not UTF-8
    ],
    ids=["wrong-scheme", "empty-payload", "invalid-base64", "no-colon-after-decode", "non-ascii-username", "non-utf8-bytes"],
)
def test_protected_route_rejects_malformed_authorization_header(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
    auth_header: str,
) -> None:
    """Each early-return branch of ``_is_authenticated`` produces ``401`` rather than crashing.

    Without these cases, a regression that — for example — dropped ``validate=True`` from
    ``b64decode`` (so non-base64 input silently produces garbage bytes that then fail to decode as
    UTF-8 in unexpected ways) could change the failure mode from a clean 401 to a 500.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    with web_test_client(config) as client:
        response = client.get("/clips", headers={"Authorization": auth_header})
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Basic ")


def test_lifespan_writes_agent_starts_row_on_startup(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """Each app start records an ``agent_starts(agent_name='web', ...)`` row.

    Feeds the alerts agent's ``WEB_FLAPPING`` rule (≥N restarts in a window). A regression that
    dropped the insert would silently disable the flap detector.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    with web_test_client(config):
        pass

    engine = create_engine(f"sqlite:///{config.internal_root / 'cat_watcher.sqlite'}")
    try:
        with get_session(engine) as session:
            starts = session.query(AgentStart).filter(AgentStart.agent_name == "web").all()
    finally:
        engine.dispose()
    assert len(starts) == 1


def test_lifespan_heartbeat_task_is_cancelled_on_shutdown(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    web_test_client: Callable[[Config], AbstractContextManager[TestClient]],
) -> None:
    """Assert the heartbeat task is cancelled cleanly when the lifespan context exits.

    Exiting the ``with web_test_client(config)`` context cleanly proves the heartbeat task didn't
    hang on the ``asyncio.sleep`` window after cancellation. A regression that swallowed
    ``CancelledError`` somewhere in the loop would deadlock shutdown until pytest's timeout fired.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    with web_test_client(config):
        pass

    engine = create_engine(f"sqlite:///{config.internal_root / 'cat_watcher.sqlite'}")
    try:
        with get_session(engine) as session:
            hb = session.get(Heartbeat, "web")
    finally:
        engine.dispose()
    assert hb is not None


# --- main() smoke test ---------------------------------------------------------------------------


def test_main_wires_log_level_from_config(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    restore_root_logger: logging.Logger,
) -> None:
    """``main()`` reads ``config.log_level`` and passes it through to the root logger."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    with (
        patch("cat_watcher.web.app.load_config", return_value=config),
        patch("cat_watcher.web.app.uvicorn.run"),
    ):
        rc = web_main([])

    assert rc == 0
    assert restore_root_logger.level == logging.INFO


def test_main_reload_mode_invokes_factory_uvicorn_run(
    tmp_path: Path,
    make_config: Callable[[Path, Path], Config],
    restore_root_logger: logging.Logger,
) -> None:
    """``--reload`` hands uvicorn an import string + factory=True so it can re-import on changes.

    The production path passes a pre-built app object; passing an import string in reload mode
    enables uvicorn's worker-per-change re-import cycle. A regression that passed the live app
    object would silently disable hot-reload without any runtime error.
    """
    _ = restore_root_logger
    internal_root = tmp_path / "internal"
    storage_root = tmp_path / "storage"
    internal_root.mkdir()
    storage_root.mkdir()
    config = make_config(internal_root, storage_root)

    with (
        patch("cat_watcher.web.app.load_config", return_value=config),
        patch("cat_watcher.web.app.uvicorn.run") as mock_run,
    ):
        rc = web_main(["--reload"])

    assert rc == 0
    mock_run.assert_called_once()
    # The first positional arg must be an import string (not a live app object) so uvicorn can
    # re-import on each reload cycle. ``factory=True`` and ``reload=True`` enable the reload path.
    call = mock_run.call_args
    assert call.args[0] == "cat_watcher.web.app:reload_app"
    assert call.kwargs["factory"] is True
    assert call.kwargs["reload"] is True


def test_templates_autoescape_is_enabled(make_config: Callable[..., Config], storage_dirs: tuple[Path, Path]) -> None:
    """Autoescape must be on for every template, regardless of filename.

    ``Jinja2Templates(directory=...)`` configures ``select_autoescape()``, which keys off the final
    extension and therefore does NOT enable escaping for this project's ``*.html.jinja`` names.
    ``build_app`` passes its own Environment to force it on; without that, every ``{{ value }}`` in
    the UI renders attacker-controlled text unescaped.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    app = build_app(config)
    templates = cast("Jinja2Templates", app.state.templates)

    assert templates.env.autoescape is True
    assert templates.env.from_string("{{ v }}").render(v="<script>x</script>") == "&lt;script&gt;x&lt;/script&gt;"
