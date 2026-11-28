"""End-to-end poller tick.

Wires the real ``run_tick`` against a real DB (file-backed SQLite) + real ``storage_root``
(``tmp_path``) + real ffmpeg (for thumbnails) + a mocked Amcrest API (respx) + a mocked Detector.
Verifies the file-before-row ordering invariant: the ``clips`` row only commits after the .mp4
and .jpg files exist on disk.
"""

import contextlib
import logging
import os
from collections.abc import Callable  # noqa: TC003  # runtime: respx.mock evaluates fixture annotations at decoration time
from datetime import UTC, datetime, timedelta
from pathlib import Path  # noqa: TC003  # runtime: respx.mock evaluates fixture annotations at decoration time
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import httpx  # respx returns httpx types; the httpx2_alias plugin aliases httpx to httpx2 at runtime.
import numpy as np
import pytest  # noqa: TC002  # runtime: respx.mock evaluates pytest.MonkeyPatch annotations at decoration time
import respx
from alembic import command
from alembic.config import Config as AlembicConfig
from db_helpers import scored_frames_with_boxes
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from tz_helpers import frozen_clock

from cat_watcher.config import CameraConfig, Config
from cat_watcher.db import AgentStart, AlertSent, AlertType, Camera, Clip, Heartbeat, PollStatus, Subject, create_engine, get_session
from cat_watcher.detector import DetectionResult, Detector, DetectorError, ScoredFrame
from cat_watcher.poller import PollerArgs, PollerError, PollerLockedError, run_tick
from cat_watcher.poller import main as poller_main
from cat_watcher.predictions import FrameCounts, LiveClassifier

if TYPE_CHECKING:
    from collections.abc import Generator

    from cat_watcher.classifier.benchmark import PredictFn


def _apply_schema(db_path: Path) -> None:
    """Apply the full schema (including the ``clip_label_summary`` view) via Alembic migrations.

    Temporarily overrides ``CAT_WATCHER_DB_URL`` so ``migrations/env.py`` targets the given
    ``tmp_path`` file rather than the real development database.
    """
    prior = os.environ.get("CAT_WATCHER_DB_URL")
    os.environ["CAT_WATCHER_DB_URL"] = f"sqlite:///{db_path}"
    try:
        alembic_cfg = AlembicConfig("alembic.ini")
        alembic_cfg.set_main_option("script_location", "migrations")
        command.upgrade(alembic_cfg, "head")
    finally:
        if prior is None:
            del os.environ["CAT_WATCHER_DB_URL"]
        else:
            os.environ["CAT_WATCHER_DB_URL"] = prior


_BASE_URL = "http://cam.example.com:80"
_FIND_URL = f"{_BASE_URL}/cgi-bin/mediaFileFind.cgi"
_FIND_HANDLE = "99"
_DOWNLOAD_PATH = "/mnt/sd/2026-05-01/001/dav/06/06.47.04-06.48.58[M][0@0][0].mp4"
_DOWNLOAD_URL = f"{_BASE_URL}/cgi-bin/RPC_Loadfile{_DOWNLOAD_PATH}"
_NOW = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)


def _seed_amcrest_mocks(payload: bytes) -> None:
    """Seed the default one-clip Amcrest mock at 2026-05-01 06:47:04 with a 1m54s duration.

    Existing tests assert on those hardcoded values. New tests should pass ``start_ts`` to
    :func:`_seed_amcrest_mocks_for_clip` instead of this convenience wrapper.
    """
    _seed_amcrest_mocks_for_clip(
        start_ts=datetime(2026, 5, 1, 6, 47, 4, tzinfo=UTC),
        end_ts=datetime(2026, 5, 1, 6, 48, 58, tzinfo=UTC),
        file_path=_DOWNLOAD_PATH,
        payload=payload,
    )


def _seed_clock_mocks(base_url: str = _BASE_URL, *, unreachable: bool = False) -> None:
    """Answer the poller's clock read with a camera clock equal to ``_NOW``.

    Test cameras are configured ``timezone="UTC"``, so the camera's local wall clock is ``_NOW``
    verbatim. Reporting zero drift keeps the clock step from correcting and widening the query
    window that these tests assert on. ``unreachable=True`` fails the read instead, for the tests
    whose camera is meant to be entirely dead.
    """
    route = respx.get(f"{base_url}/cgi-bin/global.cgi", params={"action": "getCurrentTime"})
    if unreachable:
        _ = route.mock(side_effect=httpx.ConnectError("dead"))
        return
    _ = route.mock(return_value=httpx.Response(200, text=f"result={_NOW.strftime('%Y-%m-%d %H:%M:%S')}\r\n"))


def _make_detector(
    *,
    has_cat: bool,
    scored_frames: tuple[ScoredFrame, ...] = (),
) -> MagicMock:
    """Build a Detector mock; pass ``scored_frames`` to populate ``DetectionResult.scored_frames``.

    Tests that exercise the success-path per-frame thumbnail pipeline need frames to encode.
    """
    mock_detector = MagicMock(spec=Detector)
    mock_detector.version = "yolo11n.pt@deadbeef"
    mock_detector.detect.return_value = DetectionResult(
        has_cat=has_cat,
        max_score=0.92 if has_cat else 0.0,
        frames_sampled=5,
        frames_with_cat=5 if has_cat else 0,
        best_box_xyxy=(10.0, 20.0, 30.0, 40.0) if has_cat else None,
        detector_version="yolo11n.pt@deadbeef",
        scored_frames=scored_frames,
    )
    return mock_detector


def _stub_scored_frames(scores: tuple[float, ...]) -> tuple[ScoredFrame, ...]:
    stub_frame = np.zeros((180, 320, 3), dtype=np.uint8)
    return tuple(ScoredFrame(ordinal=i, t_offset_seconds=float(i + 1), score=score, frame=stub_frame) for i, score in enumerate(scores))


@respx.mock
def test_full_tick_ingests_clip_to_canonical_layout(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """One end-to-end tick: discover one Recording, download, thumbnail, detect, insert.

    Verifies file-before-row ordering: both files exist on disk and the Clip row points at them with
    matching paths. The downloaded "video bytes" are the synthetic test clip, so ffmpeg's thumbnail
    step succeeds against real H.264.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    payload = synthetic_clip_path.read_bytes()
    _seed_amcrest_mocks(payload)
    detector = _make_detector(has_cat=True)

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    expected_clip = storage_root / "clips/pantry/2026-05-01/064704Z.mp4"
    expected_thumb = storage_root / "thumbs/pantry/2026-05-01/064704Z.jpg"
    assert expected_clip.is_file()
    assert expected_thumb.is_file()
    assert expected_clip.read_bytes() == payload

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert clip.source_filename == "06.47.04-06.48.58[M][0@0][0].mp4"
            assert clip.file_path == "clips/pantry/2026-05-01/064704Z.mp4"
            assert clip.thumb_path == "thumbs/pantry/2026-05-01/064704Z.jpg"
            assert clip.has_cat is True
            assert clip.max_score == 0.92
            assert clip.detector_version == "yolo11n.pt@deadbeef"
            assert clip.analysis_error is None

            cam = session.query(Camera).filter_by(name="pantry").one()
            assert cam.poll_status == PollStatus.OK
            # ``--since`` makes this a scoped query that cannot prove it covered the full default
            # window; ``last_polled_at`` therefore stays unset (the resume cursor only advances on
            # a default-window tick). Observation fields below still update.
            assert cam.last_polled_at is None
            assert cam.last_clip_at == datetime(2026, 5, 1, 6, 47, 4, tzinfo=UTC)
            assert cam.last_cat_seen_at == datetime(2026, 5, 1, 6, 47, 4, tzinfo=UTC)
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_with_no_detect_skips_inference_and_marks_clip(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """``--no-detect`` (passed as ``detector=None``): clip is ingested with the skip marker."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC), no_detect=True)
    try:
        run_tick(config=config, args=args, engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert clip.analysis_error == "skipped: --no-detect"
            assert clip.has_cat is False
            assert clip.detector_version == "skipped"
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_list_only_is_strict_dry_run(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """``--list-only`` writes nothing persisted.

    Contract under test:

    - No ``Clip`` rows or clip / thumb files on disk.
    - ``cameras.last_polled_at`` / ``last_clip_at`` / ``poll_status`` are not mutated.
    - No ``agent_starts`` row inserted.
    - No ``heartbeats`` row written, no retention sweep run.

    ``ensure_db_camera`` is the one allowed write: creating the row on first run is benign init that
    ``_resolve_window`` needs to read ``last_polled_at`` from. The flag's reason for existing is
    repeatable testing — any state mutation would invalidate the next run's ``since`` window.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC), list_only=True)
    try:
        run_tick(config=config, args=args, engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    assert not any((storage_root / "clips").rglob("*.mp4")) if (storage_root / "clips").exists() else True
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            assert session.query(Clip).count() == 0
            # Camera row created by ensure_db_camera, but its state is untouched.
            cameras = session.query(Camera).all()
            assert len(cameras) == 1
            assert cameras[0].last_polled_at is None, "list-only must not advance last_polled_at"
            assert cameras[0].last_clip_at is None
            assert cameras[0].poll_status == PollStatus.OK
            # No agent_starts row: list-only is not "the poller ran".
            assert session.query(AgentStart).count() == 0
            # No heartbeat: list-only doesn't liveness-signal.
            assert session.query(Heartbeat).count() == 0
    finally:
        engine.dispose()


@respx.mock
def test_list_only_emits_per_clip_lines_and_count_to_stdout(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--list-only`` must print every clip in the window to stdout, regardless of log level.

    The listing IS the command's output, not diagnostic detail. It must bypass the Python logging
    module (and the WARNING / INFO level threshold) entirely so that ``cat-watcher-poller
    --list-only`` is useful as a manifest preview without any ``--verbose`` incantation.
    """
    # Pin the root logger at WARNING (the default) to prove per-clip stdout output is not log-gated.
    saved_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.WARNING)
    try:
        internal_root, storage_root = storage_dirs
        config = make_config(internal_root, storage_root)

        _apply_schema(internal_root / "test.sqlite")
        engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

        _seed_amcrest_mocks(synthetic_clip_path.read_bytes())

        args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC), list_only=True)
        try:
            run_tick(config=config, args=args, engine=engine, detector=None, clock=frozen_clock(_NOW))
        finally:
            engine.dispose()

        captured = capsys.readouterr()
        # Per-clip line — indented two spaces, ISO timestamp, source filename
        assert "06.47.04-06.48.58[M][0@0][0].mp4" in captured.out, f"expected per-clip line in stdout, got:\n{captured.out}"
        # Summary line — count appears in stdout
        assert "would ingest 1 clip(s)" in captured.out, f"expected count in summary line, got:\n{captured.out}"
    finally:
        logging.getLogger().setLevel(saved_level)


@respx.mock
def test_full_tick_default_window_advances_last_polled_at(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """A default-window tick (no ``--since`` / ``--until`` / ``--limit``) advances the cursor with overlap.

    Complement to ``test_full_tick_ingests_clip_to_canonical_layout`` which uses ``--since``.
    Together they pin the contract: ``last_polled_at`` advances only when the run can prove it
    covered the full ``[last_polled_at, now]`` window. The cursor lands at ``now - overlap_minutes``
    so the next tick's ``[last_polled_at, now2]`` window reaches back into already-covered ground
    by ``overlap_minutes``, tolerating ``findFile`` index lag up to that bound.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    overlap_minutes = config.poller.overlap_minutes

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    detector = _make_detector(has_cat=False)

    args = PollerArgs()  # default retention-derived window
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            cam = session.query(Camera).filter_by(name="pantry").one()
            # Tightened: cursor lands at now - overlap, not at now. The next tick's window
            # therefore overlaps this tick's by overlap_minutes.
            assert cam.last_polled_at == _NOW - timedelta(minutes=overlap_minutes)
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_with_limit_does_not_advance_cursor(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """``--limit`` truncates the result set, so the cursor must stay where it was.

    Without this guard, a manual ``--limit 1`` run that ingests the first clip and stops would
    advance ``last_polled_at`` past the unprocessed clips, silently dropping them on the next
    default tick. Observation fields (``last_clip_at``, ``poll_status``) still update.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())

    args = PollerArgs(limit=1, no_detect=True)
    try:
        run_tick(config=config, args=args, engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            cam = session.query(Camera).filter_by(name="pantry").one()
            assert cam.last_polled_at is None  # NOT advanced — scoped (--limit) tick
            assert cam.last_clip_at == datetime(2026, 5, 1, 6, 47, 4, tzinfo=UTC)
            assert cam.poll_status == PollStatus.OK  # observation: camera reachable
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_idempotent_on_second_invocation(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """Running the same tick twice ingests the recording exactly once (UNIQUE constraint guard)."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    detector = _make_detector(has_cat=False)

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            assert session.query(Clip).count() == 1
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_camera_unreachable_records_status(
    storage_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """A connection failure surfaces as ``PollStatus.UNREACHABLE`` on the Camera row."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    # Skip the 10-second inter-attempt sleep so the test runs in milliseconds rather than 30s.
    def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("cat_watcher.amcrest_client.time.sleep", no_sleep)
    # Every factory.create attempt raises ConnectError; AmcrestClient retries 3x then surfaces
    # CameraUnreachableError.
    _seed_clock_mocks(unreachable=True)
    _ = respx.get(_FIND_URL, params={"action": "factory.create"}).mock(side_effect=httpx.ConnectError("dead"))

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    detector = _make_detector(has_cat=False)
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            cam = session.query(Camera).filter_by(name="pantry").one()
            assert cam.poll_status == PollStatus.UNREACHABLE
            assert cam.poll_status_since == _NOW
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_isolates_per_camera_failures(  # pylint: disable=too-many-locals  # multi-camera setup needs them
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., Config],
) -> None:
    """Two cameras: A is unreachable, B succeeds. As state -> UNREACHABLE, Bs clip lands."""
    internal_root, storage_root = storage_dirs
    cameras = [
        CameraConfig(name="cam_a", display_name="A", host="cam-a.example.com", port=80, timezone="UTC"),
        CameraConfig(name="cam_b", display_name="B", host="cam.example.com", port=80, timezone="UTC"),
    ]
    config = make_config(internal_root, storage_root, cameras=cameras)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("cat_watcher.amcrest_client.time.sleep", no_sleep)
    # Camera A: every factory.create raises ConnectError -> CameraUnreachableError after retries.
    _ = respx.post("http://cam-a.example.com:80/cgi-bin/mediaFileFind.cgi", params={"action": "factory.create"}).mock(
        side_effect=httpx.ConnectError("dead"),
    )
    _ = respx.get("http://cam-a.example.com:80/cgi-bin/mediaFileFind.cgi", params={"action": "factory.create"}).mock(
        side_effect=httpx.ConnectError("dead"),
    )
    _seed_clock_mocks("http://cam-a.example.com:80", unreachable=True)
    # Camera B: normal happy path against the standard cam.example.com mocks.
    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    detector = _make_detector(has_cat=True)

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            cam_a = session.query(Camera).filter_by(name="cam_a").one()
            cam_b = session.query(Camera).filter_by(name="cam_b").one()
            assert cam_a.poll_status == PollStatus.UNREACHABLE
            assert cam_b.poll_status == PollStatus.OK
            # Cam B`s clip is the only one ingested.
            clips = session.query(Clip).all()
            assert len(clips) == 1
            assert clips[0].camera_id == cam_b.id
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_records_analysis_error_when_detector_fails(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[..., Config],
) -> None:
    """A DetectorError during detect() is captured into clips.analysis_error; the clip still inserts."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    detector = MagicMock(spec=Detector)
    detector.version = "yolo11n.pt@deadbeef"
    detector.detect.side_effect = DetectorError("ffprobe died")

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert clip.has_cat is False
            assert clip.analysis_error is not None
            assert "ffprobe died" in clip.analysis_error
            assert clip.detector_version == "yolo11n.pt@deadbeef"
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_respects_limit_cap(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[..., Config],
) -> None:
    """``--limit 1`` ingests at most one recording even when the camera reports several."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    payload = synthetic_clip_path.read_bytes()
    second_path = "/mnt/sd/2026-05-01/001/dav/07/07.10.00-07.11.00[M][0@0][0].mp4"
    page = (
        "found=2\r\n"
        f"items[0].FilePath={_DOWNLOAD_PATH}\r\n"
        "items[0].StartTime=2026-05-01 06:47:04\r\n"
        "items[0].EndTime=2026-05-01 06:48:58\r\n"
        f"items[0].Length={len(payload)}\r\n"
        f"items[1].FilePath={second_path}\r\n"
        "items[1].StartTime=2026-05-01 07:10:00\r\n"
        "items[1].EndTime=2026-05-01 07:11:00\r\n"
        f"items[1].Length={len(payload)}\r\n"
    )
    _seed_clock_mocks()
    _ = respx.get(_FIND_URL, params={"action": "factory.create"}).mock(return_value=httpx.Response(200, text=f"result={_FIND_HANDLE}\r\n"))
    _ = respx.get(_FIND_URL, params__contains={"action": "findFile", "object": _FIND_HANDLE}).mock(
        return_value=httpx.Response(200, text="OK\r\n"),
    )
    _ = respx.get(_FIND_URL, params={"action": "findNextFile", "object": _FIND_HANDLE, "count": "100"}).mock(
        return_value=httpx.Response(200, text=page),
    )
    _ = respx.get(_FIND_URL, params={"action": "close", "object": _FIND_HANDLE}).mock(return_value=httpx.Response(200, text="OK\r\n"))
    _ = respx.get(_FIND_URL, params={"action": "destroy", "object": _FIND_HANDLE}).mock(return_value=httpx.Response(200, text="OK\r\n"))
    # Only the first recording's URL is mocked because --limit=1 stops after the first download.
    _ = respx.get(_DOWNLOAD_URL).mock(return_value=httpx.Response(200, content=payload))

    detector = _make_detector(has_cat=False)
    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC), limit=1)
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clips = session.query(Clip).all()
            assert len(clips) == 1
            assert clips[0].source_filename == "06.47.04-06.48.58[M][0@0][0].mp4"
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_file_before_row_ordering_leaves_only_orphan_file_on_db_failure(  # pylint: disable=too-many-locals  # crash-simulation test needs the setup
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., Config],
) -> None:
    """Simulate a crash AFTER files land but BEFORE the Clip row commits.

    Per spec §4.4 step 4 (strict file-before-row ordering): a DB failure during the per-clip insert
    must leave the .mp4 + .jpg on disk (so retention pass 2 can sweep them later) and NOT leave a
    Clip row pointing at a partial file.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    detector = _make_detector(has_cat=False)

    real_add = Session.add

    def failing_add(self: Session, instance: object, _warn: bool = True) -> None:  # noqa: FBT001, FBT002
        if isinstance(instance, Clip):
            msg = "simulated DB failure during clip insert"
            raise RuntimeError(msg)  # noqa: TRY004  # not a type check; targeted simulated crash to exercise file-before-row ordering
        real_add(self, instance, _warn=_warn)

    monkeypatch.setattr(Session, "add", failing_add)

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    # The download + thumbnail landed on disk before the (failing) DB insert.
    expected_clip = storage_root / "clips/pantry/2026-05-01/064704Z.mp4"
    expected_thumb = storage_root / "thumbs/pantry/2026-05-01/064704Z.jpg"
    assert expected_clip.is_file(), "the clip file should have been written before the DB insert"
    assert expected_thumb.is_file(), "the thumbnail should have been written before the DB insert"

    # No Clip row — the orphan files will be cleaned up by retention pass 2.
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            assert session.query(Clip).count() == 0
            cam = session.query(Camera).filter_by(name="pantry").one()
            # The unexpected exception flips the camera into ERROR per ``run_tick``'s catch-all.
            assert cam.poll_status == PollStatus.ERROR
    finally:
        engine.dispose()


@respx.mock
def test_full_tick_writes_heartbeat_and_agent_starts_row(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """A successful tick records its start (``agent_starts``) and end (``heartbeats``) liveness rows.

    These rows feed the alerts agent's ``POLLER_STUCK`` watchdog (heartbeat staleness) and the
    ``WEB_FLAPPING``-style retention/flap detection on ``agent_starts``. A regression that dropped
    either insertion would silently break those checks; ``test_full_tick_list_only_is_strict_dry_run``
    pins the absent-on-list-only contract — this is the present-on-real-tick complement.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC), no_detect=True)
    try:
        run_tick(config=config, args=args, engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            starts = session.query(AgentStart).filter(AgentStart.agent_name == "poller").all()
            heartbeat = session.get(Heartbeat, "poller")
        assert len(starts) == 1
        assert starts[0].started_at == _NOW
        assert heartbeat is not None
        assert heartbeat.last_seen_at == _NOW
    finally:
        engine.dispose()


def _seed_aged_camera_and_clip(engine: Engine, storage_root: Path) -> tuple[Path, Path]:
    """Seed a Camera + Clip + matching files dated 60 days back for the retention-sweep test.

    The age is outside the default 30-day retention window so the sweep test can assert on
    post-sweep absence.
    """
    aged_ts = _NOW - timedelta(days=60)
    clip_rel = "clips/pantry/2026-03-02/100000.mp4"
    thumb_rel = "thumbs/pantry/2026-03-02/100000.jpg"
    aged_clip = storage_root / clip_rel
    aged_thumb = storage_root / thumb_rel
    aged_clip.parent.mkdir(parents=True, exist_ok=True)
    aged_thumb.parent.mkdir(parents=True, exist_ok=True)
    _ = aged_clip.write_bytes(b"old clip bytes")
    _ = aged_thumb.write_bytes(b"old thumb bytes")
    with get_session(engine) as session:
        cam = Camera(name="pantry", display_name="Pantry", host="cam.example.com")
        session.add(cam)
        session.flush()
        session.add(
            Clip(
                camera_id=cam.id,
                source_filename="aged.mp4",
                start_ts=aged_ts,
                end_ts=aged_ts + timedelta(seconds=10),
                duration_seconds=10.0,
                file_path=clip_rel,
                thumb_path=thumb_rel,
                file_size_bytes=14,
                ingested_at=aged_ts,
                detector_version="legacy",
            ),
        )
    return aged_clip, aged_thumb


@respx.mock
def test_full_tick_invokes_retention_sweep_to_prune_aged_clips(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """Spec §4.4 step 7: a normal tick fires :func:`cat_watcher.retention.sweep` at end of tick.

    Seeds a Clip row + matching files dated outside ``[retention].clip_days`` (default 30); after
    the tick, the row is gone and the files unlinked. Pins the ``run_tick`` → ``retention.sweep``
    call site at the integration level — the unit ``test_retention.py`` proves the sweep itself
    works, but only this test catches a regression that drops the call entirely.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    aged_clip_path, aged_thumb_path = _seed_aged_camera_and_clip(engine, storage_root)
    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())

    args = PollerArgs(no_detect=True)  # default-window tick
    try:
        run_tick(config=config, args=args, engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    assert not aged_clip_path.exists(), "retention sweep should have unlinked the aged clip file"
    assert not aged_thumb_path.exists(), "retention sweep should have unlinked the aged thumbnail"
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            aged_rows = session.query(Clip).filter(Clip.source_filename == "aged.mp4").all()
        assert aged_rows == []
    finally:
        engine.dispose()


@respx.mock
def test_poller_writes_per_frame_thumbs_and_clip_frames(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """Success path: one JPEG per scored frame, one ``ClipFrame`` row per scored frame.

    ``Clip.thumb_path`` points at the highest-scoring frame's relpath (ordinal 1, score 0.85).
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    scored = _stub_scored_frames((0.1, 0.85, 0.3, 0.6))
    detector = _make_detector(has_cat=True, scored_frames=scored)

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    per_clip_dir = storage_root / "thumbs/pantry/2026-05-01/064704Z"
    for ordinal in range(4):
        assert (per_clip_dir / f"{ordinal:02d}.jpg").is_file()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert clip.thumb_path.endswith("/01.jpg")
            assert clip.thumb_path == "thumbs/pantry/2026-05-01/064704Z/01.jpg"
            assert len(clip.frames) == 4
            assert clip.frames[0].score == 0.1
            assert clip.frames[1].score == 0.85
            assert clip.frames[2].score == 0.3
            assert clip.frames[3].score == 0.6
            assert clip.frames[1].thumb_path == clip.thumb_path
            assert clip.frames[0].ordinal == 0
            assert clip.frames[0].t_offset_seconds == 1.0
    finally:
        engine.dispose()


@respx.mock
def test_poller_writes_bbox_xyxy_on_frames_with_detections(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """Full-pipeline assertion: ``ClipFrame.bbox_xyxy`` is populated when the detector returns a box.

    Frames with a cat hit carry ``[x1, y1, x2, y2]``; frames without a hit carry ``NULL``.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    stub_frame = np.zeros((180, 320, 3), dtype=np.uint8)
    scored = scored_frames_with_boxes(stub_frame)
    detector = _make_detector(has_cat=True, scored_frames=scored)

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert len(clip.frames) == 3
            assert clip.frames[0].bbox_xyxy == [10.0, 20.0, 30.0, 40.0]
            assert clip.frames[1].bbox_xyxy is None
            assert clip.frames[2].bbox_xyxy == [5.0, 6.0, 7.0, 8.0]
    finally:
        engine.dispose()


@respx.mock
def test_poller_no_detect_falls_back_to_single_thumb(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """``--no-detect`` path: legacy single-frame thumb at ``<HHMMSS>.jpg`` and no ``ClipFrame`` rows."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC), no_detect=True)
    try:
        run_tick(config=config, args=args, engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    legacy_thumb = storage_root / "thumbs/pantry/2026-05-01/064704Z.jpg"
    assert legacy_thumb.is_file()
    assert not (storage_root / "thumbs/pantry/2026-05-01/064704Z").is_dir()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert clip.thumb_path == "thumbs/pantry/2026-05-01/064704Z.jpg"
            assert len(clip.frames) == 0
    finally:
        engine.dispose()


def _seed_amcrest_mocks_for_clip(
    *,
    start_ts: datetime,
    payload: bytes,
    end_ts: datetime | None = None,
    file_path: str | None = None,
) -> None:
    """Mock the Amcrest API to return one clip starting at ``start_ts``.

    Defaults: ``end_ts = start_ts + 90s``, and ``file_path`` is synthesized from ``start_ts`` in the
    camera-side ``HH.MM.SS-HH.MM.SS[M][0@0][0].mp4`` shape. The default ``pantry`` camera's
    timezone is UTC (per :data:`tests.conftest._DEFAULT_CAMERAS`) so ``start_ts`` doubles as the
    camera-local clock the API surfaces. Explicit overrides are for tests pinned to specific
    legacy values.
    """
    if end_ts is None:
        end_ts = start_ts + timedelta(seconds=90)
    if file_path is None:
        fname = f"{start_ts:%H.%M.%S}-{end_ts:%H.%M.%S}[M][0@0][0].mp4"
        file_path = f"/mnt/sd/{start_ts:%Y-%m-%d}/001/dav/{start_ts:%H}/{fname}"
    download_url = f"{_BASE_URL}/cgi-bin/RPC_Loadfile{file_path}"
    _seed_clock_mocks()
    _ = respx.get(_FIND_URL, params={"action": "factory.create"}).mock(
        return_value=httpx.Response(200, text=f"result={_FIND_HANDLE}\r\n"),
    )
    _ = respx.get(_FIND_URL, params__contains={"action": "findFile", "object": _FIND_HANDLE}).mock(
        return_value=httpx.Response(200, text="OK\r\n"),
    )
    page = (
        "found=1\r\n"
        f"items[0].FilePath={file_path}\r\n"
        f"items[0].StartTime={start_ts:%Y-%m-%d %H:%M:%S}\r\n"
        f"items[0].EndTime={end_ts:%Y-%m-%d %H:%M:%S}\r\n"
        f"items[0].Length={len(payload)}\r\n"
    )
    _ = respx.get(_FIND_URL, params={"action": "findNextFile", "object": _FIND_HANDLE, "count": "100"}).mock(
        return_value=httpx.Response(200, text=page),
    )
    _ = respx.get(_FIND_URL, params={"action": "close", "object": _FIND_HANDLE}).mock(return_value=httpx.Response(200, text="OK\r\n"))
    _ = respx.get(_FIND_URL, params={"action": "destroy", "object": _FIND_HANDLE}).mock(return_value=httpx.Response(200, text="OK\r\n"))
    _ = respx.get(download_url).mock(return_value=httpx.Response(200, content=payload))


def _seed_empty_amcrest_mocks() -> None:
    """Wire respx so ``findFile`` returns ``found=0`` (zero rows)."""
    _seed_clock_mocks()
    _ = respx.get(_FIND_URL, params={"action": "factory.create"}).mock(
        return_value=httpx.Response(200, text=f"result={_FIND_HANDLE}\r\n"),
    )
    _ = respx.get(_FIND_URL, params__contains={"action": "findFile", "object": _FIND_HANDLE}).mock(
        return_value=httpx.Response(200, text="OK\r\n"),
    )
    _ = respx.get(_FIND_URL, params={"action": "findNextFile", "object": _FIND_HANDLE, "count": "100"}).mock(
        return_value=httpx.Response(200, text="found=0\r\n"),
    )
    _ = respx.get(_FIND_URL, params={"action": "close", "object": _FIND_HANDLE}).mock(return_value=httpx.Response(200, text="OK\r\n"))
    _ = respx.get(_FIND_URL, params={"action": "destroy", "object": _FIND_HANDLE}).mock(return_value=httpx.Response(200, text="OK\r\n"))


@respx.mock
def test_safety_net_fires_poller_empty_after_quiet_when_amcrest_returns_zero_rows(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[..., Config],
    disable_alert_channels: Callable[[Config], Config],
    seed_camera: Callable[..., int],
) -> None:
    """End-to-end test of the empty-after-quiet alert.

    A camera quiet beyond ``safety_net_hours`` whose ``findFile`` returns zero rows writes exactly
    one ``POLLER_EMPTY_AFTER_QUIET`` row to ``alerts_sent``.
    """
    internal_root, storage_root = storage_dirs
    config = disable_alert_channels(make_config(internal_root, storage_root))

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    last_clip_at = _NOW - timedelta(hours=config.poller.safety_net_hours + 1)
    cam_id = seed_camera(engine, last_clip_at=last_clip_at)
    _seed_empty_amcrest_mocks()

    try:
        run_tick(config=config, args=PollerArgs(), engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            rows = session.query(AlertSent).filter(AlertSent.alert_type == AlertType.POLLER_EMPTY_AFTER_QUIET).all()
        assert len(rows) == 1
        assert rows[0].camera_id == cam_id
    finally:
        engine.dispose()


@respx.mock
def test_overlap_zone_clip_is_ingested_via_extended_query_window(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[..., Config],
    seed_camera: Callable[..., int],
) -> None:
    """Test steady-state recovery of a clip whose ``start_ts`` falls in the trailing overlap zone.

    The clip is ingested by the next tick despite the prior tick's wall-clock having advanced past
    it. Setup represents the post-prior-tick cursor state: with ``cadence_seconds=300`` and
    ``overlap_minutes=15``, a prior tick at ``now - 5min`` would have set the cursor to
    ``(now - 5min) - 15min = now - 20min``. A clip with ``start_ts = now - 7min`` is outside the
    cadence-only window ``[now - 5min, now]`` (the pre-fix bug path that lost clips) but inside
    the overlap-extended window ``[now - 20min, now]``.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    cursor_after_prior_tick = _NOW - timedelta(minutes=20)
    _ = seed_camera(
        engine,
        last_polled_at=cursor_after_prior_tick,
        last_clip_at=_NOW - timedelta(hours=1),  # < safety_net_hours, so no widening
    )

    clip_start_ts = _NOW - timedelta(minutes=7)
    _seed_amcrest_mocks_for_clip(start_ts=clip_start_ts, payload=synthetic_clip_path.read_bytes())

    try:
        run_tick(config=config, args=PollerArgs(), engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clips = session.query(Clip).all()
            assert len(clips) == 1
            assert clips[0].start_ts == clip_start_ts
            cam = session.query(Camera).filter_by(name="pantry").one()
            # Next tick's cursor lands at ``now - overlap_minutes`` (prior cursor was further back).
            assert cam.last_polled_at == _NOW - timedelta(minutes=config.poller.overlap_minutes)
            assert cam.last_clip_at == clip_start_ts
    finally:
        engine.dispose()


@respx.mock
def test_safety_net_widening_recovers_clip_and_suppresses_alert(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[..., Config],
    disable_alert_channels: Callable[[Config], Config],
    seed_camera: Callable[..., int],
) -> None:
    """Test the safety-net happy path: a widened ``findFile`` recovers a clip and suppresses the alert.

    A camera quiet beyond ``safety_net_hours`` whose widened ``findFile`` query returns a clip
    ingests that clip, advances ``last_clip_at``, and does NOT fire ``POLLER_EMPTY_AFTER_QUIET``
    (alert suppression is row-count-keyed, not ingest-count-keyed).
    """
    internal_root, storage_root = storage_dirs
    config = disable_alert_channels(make_config(internal_root, storage_root))
    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    cam_id = seed_camera(engine, last_clip_at=_NOW - timedelta(hours=config.poller.safety_net_hours + 1))
    # Clip arrives in the safety-net-widened window (2h ago, well after the stale last_clip_at).
    clip_start_ts = _NOW - timedelta(hours=2)
    _seed_amcrest_mocks_for_clip(start_ts=clip_start_ts, payload=synthetic_clip_path.read_bytes())

    try:
        run_tick(config=config, args=PollerArgs(), engine=engine, detector=None, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clips = session.query(Clip).all()
            assert len(clips) == 1
            assert clips[0].start_ts == clip_start_ts
            cam = session.get(Camera, cam_id)
            assert cam is not None
            assert cam.last_clip_at == clip_start_ts
            alerts = session.query(AlertSent).filter(AlertSent.alert_type == AlertType.POLLER_EMPTY_AFTER_QUIET).all()
            assert alerts == []
    finally:
        engine.dispose()


@respx.mock
def test_poller_detection_error_falls_back_to_single_thumb(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """A ``DetectorError`` during detection routes the clip through the legacy fallback thumb path."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    _apply_schema(internal_root / "test.sqlite")
    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")

    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    detector = MagicMock(spec=Detector)
    detector.version = "yolo11n.pt@deadbeef"
    detector.detect.side_effect = DetectorError("test failure")

    args = PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC))
    try:
        run_tick(config=config, args=args, engine=engine, detector=detector, clock=frozen_clock(_NOW))
    finally:
        engine.dispose()

    legacy_thumb = storage_root / "thumbs/pantry/2026-05-01/064704Z.jpg"
    assert legacy_thumb.is_file()
    assert not (storage_root / "thumbs/pantry/2026-05-01/064704Z").is_dir()

    engine = create_engine(f"sqlite:///{internal_root / 'test.sqlite'}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert clip.thumb_path == "thumbs/pantry/2026-05-01/064704Z.jpg"
            assert len(clip.frames) == 0
            assert clip.analysis_error is not None
            assert clip.analysis_error.startswith("detect failed")
    finally:
        engine.dispose()


# --- main() smoke test ---------------------------------------------------------------------------


@contextlib.contextmanager
def _noop_pid_lock(_path: Path) -> Generator[None]:
    yield


def test_main_wires_log_level_from_config(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    restore_root_logger: logging.Logger,
) -> None:
    """``main()`` reads ``config.log_level`` and passes it through to the root logger."""
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    with (
        patch("cat_watcher.poller.load_config", return_value=config),
        patch("cat_watcher.poller.ensure_storage_layout"),
        patch("cat_watcher.poller.pid_lock", _noop_pid_lock),
        patch("cat_watcher.poller.wait_for_storage"),
        patch("cat_watcher.poller.engine_for", return_value=MagicMock(spec=Engine)),
        patch("cat_watcher.poller.run_tick"),
    ):
        rc = poller_main(["--no-detect"])

    assert rc == 0
    assert restore_root_logger.level == logging.INFO


def test_main_returns_zero_when_poller_lock_held(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    restore_root_logger: logging.Logger,
) -> None:
    """A held PID lock triggers ``PollerLockedError`` which ``main()`` maps to exit code 0.

    ``PollerLockedError`` is a subclass of ``PollerError`` but is mapped to exit 0 (not 1) because
    a concurrent poller is a normal operating condition, not a failure.
    """
    _ = restore_root_logger
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)
    # ``ensure_storage_layout`` runs before the pid_lock context, so the error path below still
    # needs a real config object for that call.
    with (
        patch("cat_watcher.poller.load_config", return_value=config),
        patch("cat_watcher.poller.ensure_storage_layout"),
        patch("cat_watcher.poller.pid_lock", side_effect=PollerLockedError("lock held")),
        patch("cat_watcher.poller.wait_for_storage"),
        patch("cat_watcher.poller.engine_for", return_value=MagicMock(spec=Engine)),
    ):
        rc = poller_main(["--no-detect"])

    assert rc == 0


def test_main_returns_one_on_generic_poller_error(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    restore_root_logger: logging.Logger,
) -> None:
    """A ``PollerError`` (other than the lock variant) causes ``main()`` to return exit code 1."""
    _ = restore_root_logger
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root)

    with (
        patch("cat_watcher.poller.load_config", return_value=config),
        patch("cat_watcher.poller.ensure_storage_layout"),
        patch("cat_watcher.poller.pid_lock", _noop_pid_lock),
        patch("cat_watcher.poller.wait_for_storage"),
        patch("cat_watcher.poller.engine_for", return_value=MagicMock(spec=Engine)),
        patch("cat_watcher.poller.run_tick", side_effect=PollerError("kaboom")),
    ):
        rc = poller_main(["--no-detect"])

    assert rc == 1


def test_main_passes_verbose_to_setup_agent_logging(
    storage_dirs: tuple[Path, Path],
    make_config: Callable[[Path, Path], Config],
    restore_root_logger: logging.Logger,
) -> None:
    """``--verbose`` flows through ``main()`` into ``setup_agent_logging`` and raises WARNING to INFO.

    A regression that hardcodes ``verbose=False`` inside ``main()`` would leave the root logger at
    WARNING rather than INFO, caught by the level assertion.
    """
    internal_root, storage_root = storage_dirs
    config = make_config(internal_root, storage_root).model_copy(update={"log_level": "WARNING"})

    with (
        patch("cat_watcher.poller.load_config", return_value=config),
        patch("cat_watcher.poller.ensure_storage_layout"),
        patch("cat_watcher.poller.pid_lock", _noop_pid_lock),
        patch("cat_watcher.poller.wait_for_storage"),
        patch("cat_watcher.poller.engine_for", return_value=MagicMock(spec=Engine)),
        patch("cat_watcher.poller.run_tick"),
    ):
        rc = poller_main(["--no-detect", "--verbose"])

    assert rc == 0
    assert restore_root_logger.level == logging.INFO


_CLASSIFIER_VERSION = "cat-classifier@cafe"


_LOAD_SECONDS = 0.25


def _live_classifier(engine: Engine, predict: PredictFn) -> tuple[LiveClassifier, int]:
    """Seed one cat subject and build a ``LiveClassifier`` around ``predict``. Returns it with the subject id."""
    with get_session(engine) as session:
        subject = Subject(slug="marcel", display_name="Marcel", kind="cat", display_order=1)
        session.add(subject)
        session.flush()
        subject_id = subject.id
    classifier = LiveClassifier(
        predict=predict,
        version=_CLASSIFIER_VERSION,
        subject_id_by_slug={"marcel": subject_id},
        totals=FrameCounts(),
        load_seconds=_LOAD_SECONDS,
    )
    return classifier, subject_id


def _fixed_predict(image_path: Path) -> tuple[str, float]:
    _ = image_path
    return "marcel", 0.91


def _raising_predict(image_path: Path) -> tuple[str, float]:
    _ = image_path
    msg = "model exploded"
    raise RuntimeError(msg)


def _tick_with_classifier(
    *,
    config: Config,
    synthetic_clip_path: Path,
    scored: tuple[ScoredFrame, ...],
    predict: PredictFn | None,
    caplog: pytest.LogCaptureFixture | None = None,
) -> tuple[Path, int | None, LiveClassifier | None]:
    """Run one tick over the default clip. Returns the DB path, the seeded subject id, and the classifier.

    Alembic's ``fileConfig`` disables existing loggers and drops the root handlers. Pass ``caplog`` to
    restore its capture after the schema step.
    """
    db_path = config.internal_root / "test.sqlite"
    _apply_schema(db_path)
    # Alembic's fileConfig in ``_apply_schema`` disables existing loggers.
    logging.getLogger("cat_watcher.poller").disabled = False
    if caplog is not None:
        logging.getLogger().addHandler(caplog.handler)
    engine = create_engine(f"sqlite:///{db_path}")
    _seed_amcrest_mocks(synthetic_clip_path.read_bytes())
    detector = _make_detector(has_cat=True, scored_frames=scored)
    classifier, subject_id = _live_classifier(engine, predict) if predict is not None else (None, None)
    try:
        run_tick(
            config=config,
            args=PollerArgs(since=datetime(2026, 4, 30, tzinfo=UTC)),
            engine=engine,
            detector=detector,
            clock=frozen_clock(_NOW),
            classifier=classifier,
        )
    finally:
        engine.dispose()
    return db_path, subject_id, classifier


@respx.mock
def test_poller_with_classifier_stores_predictions_with_the_clip(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """A frame with a box gets all three columns. A frame without a box gets the version only."""
    scored = scored_frames_with_boxes(np.zeros((180, 320, 3), dtype=np.uint8))
    db_path, subject_id, _ = _tick_with_classifier(
        config=make_config(*storage_dirs),
        synthetic_clip_path=synthetic_clip_path,
        scored=scored,
        predict=_fixed_predict,
    )

    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with get_session(engine) as session:
            frames = session.query(Clip).one().frames
            assert [f.predicted_subject_id for f in frames] == [subject_id, None, subject_id]
            assert [f.prediction_confidence for f in frames] == [0.91, None, 0.91]
            assert [f.classifier_version for f in frames] == [_CLASSIFIER_VERSION] * 3
    finally:
        engine.dispose()


@respx.mock
def test_poller_without_classifier_stores_null_prediction_columns(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """With no classifier the three prediction columns stay ``NULL``."""
    scored = scored_frames_with_boxes(np.zeros((180, 320, 3), dtype=np.uint8))
    db_path, _, _ = _tick_with_classifier(
        config=make_config(*storage_dirs),
        synthetic_clip_path=synthetic_clip_path,
        scored=scored,
        predict=None,
    )

    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with get_session(engine) as session:
            frames = session.query(Clip).one().frames
            assert len(frames) == 3
            assert all(f.predicted_subject_id is None for f in frames)
            assert all(f.prediction_confidence is None for f in frames)
            assert all(f.classifier_version is None for f in frames)
    finally:
        engine.dispose()


@respx.mock
def test_poller_ingests_clip_when_predict_raises(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """A failing model fails neither the clip nor the camera tick. Boxed frames get no prediction."""
    scored = scored_frames_with_boxes(np.zeros((180, 320, 3), dtype=np.uint8))
    db_path, _, classifier = _tick_with_classifier(
        config=make_config(*storage_dirs),
        synthetic_clip_path=synthetic_clip_path,
        scored=scored,
        predict=_raising_predict,
    )

    assert classifier is not None
    assert classifier.totals.errored == 2
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with get_session(engine) as session:
            clip = session.query(Clip).one()
            assert [f.classifier_version for f in clip.frames] == [_CLASSIFIER_VERSION] * 3
            assert [f.predicted_subject_id for f in clip.frames] == [None] * 3
            camera = session.query(Camera).one()
            assert camera.poll_status == PollStatus.OK
    finally:
        engine.dispose()


@respx.mock
def test_poller_clip_without_any_box_stores_no_box_state_on_each_frame(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
) -> None:
    """No frame has a box, so each frame stores the version and no subject (the "no cat box found" state)."""
    stub_frame = np.zeros((180, 320, 3), dtype=np.uint8)
    scored = tuple(ScoredFrame(ordinal=i, t_offset_seconds=float(i + 1), score=0.0, frame=stub_frame, box=None) for i in range(3))
    db_path, _, classifier = _tick_with_classifier(
        config=make_config(*storage_dirs),
        synthetic_clip_path=synthetic_clip_path,
        scored=scored,
        predict=_fixed_predict,
    )

    assert classifier is not None
    assert classifier.totals.no_box == 3
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with get_session(engine) as session:
            frames = session.query(Clip).one().frames
            assert [f.classifier_version for f in frames] == [_CLASSIFIER_VERSION] * 3
            assert all(f.predicted_subject_id is None for f in frames)
            assert all(f.prediction_confidence is None for f in frames)
    finally:
        engine.dispose()


@respx.mock
def test_poller_logs_classifier_tick_with_totals(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One INFO ``classifier_tick`` record carries the totals of the tick."""
    scored = scored_frames_with_boxes(np.zeros((180, 320, 3), dtype=np.uint8))
    with caplog.at_level(logging.INFO, logger="cat_watcher.poller"):
        _ = _tick_with_classifier(
            config=make_config(*storage_dirs),
            synthetic_clip_path=synthetic_clip_path,
            scored=scored,
            predict=_fixed_predict,
            caplog=caplog,
        )

    records = [r for r in caplog.records if r.message == "classifier_tick"]
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.INFO
    assert record.__dict__["classified"] == 2
    assert record.__dict__["no_box"] == 1
    assert record.__dict__["errored"] == 0
    assert record.__dict__["elapsed_seconds"] >= 0.0
    assert record.__dict__["load_seconds"] == _LOAD_SECONDS


@respx.mock
def test_poller_logs_no_classifier_tick_without_classifier(
    storage_dirs: tuple[Path, Path],
    synthetic_clip_path: Path,
    make_config: Callable[[Path, Path], Config],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no classifier the tick logs no ``classifier_tick`` record."""
    scored = scored_frames_with_boxes(np.zeros((180, 320, 3), dtype=np.uint8))
    with caplog.at_level(logging.INFO, logger="cat_watcher.poller"):
        _ = _tick_with_classifier(
            config=make_config(*storage_dirs),
            synthetic_clip_path=synthetic_clip_path,
            scored=scored,
            predict=None,
            caplog=caplog,
        )

    assert not [r for r in caplog.records if r.message == "classifier_tick"]
