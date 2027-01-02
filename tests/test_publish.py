from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx
import pytest

from aircheck import db, publish
from aircheck.publish import (
    AudioStreamInfo,
    MediaInfo,
    R2Client,
    R2Error,
    build_ffmpeg_cmd,
    check_mp4_faststart,
    export_catalog,
    list_mp4_boxes,
    plan_copy,
    sign_s3_request,
    verify_output,
)


def _media(
    *,
    video_codec: str = "h264",
    pix_fmt: str = "yuv420p",
    field_order: str | None = "progressive",
    width: int = 1920,
    height: int = 1080,
    video_bitrate: int | None = None,
    total_bitrate: int = 1_500_000,
    duration_s: float = 5400.0,
    size_bytes: int = 1_000_000_000,
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2",
    audio: list[AudioStreamInfo] | None = None,
) -> MediaInfo:
    if audio is None:
        audio = [AudioStreamInfo(1, 0, "aac", "alb", 2, 128_000)]
    return MediaInfo(
        duration_s=duration_s,
        width=width,
        height=height,
        video_codec=video_codec,
        pix_fmt=pix_fmt,
        field_order=field_order,
        video_bitrate=video_bitrate,
        total_bitrate=total_bitrate,
        size_bytes=size_bytes,
        format_name=format_name,
        audio=audio,
    )


def _copy_row(
    tmp_path: Path,
    *,
    copy_id: int = 10,
    title_id: int = 1,
    health: str = "ok",
    needs_trim: int = 0,
    create_file: bool = True,
) -> dict:
    p = tmp_path / f"copy_{copy_id}.mkv"
    if create_file:
        p.write_bytes(b"fake-media-bytes")
    return {
        "id": copy_id,
        "title_id": title_id,
        "path": str(p),
        "health": health,
        "needs_trim": needs_trim,
    }


def _mp4_box(box_type: bytes, payload: bytes, *, extended: bool = False) -> bytes:
    if extended:
        size = 16 + len(payload)
        return struct.pack(">I4sQ", 1, box_type, size) + payload
    size = 8 + len(payload)
    return struct.pack(">I4s", size, box_type) + payload


# ---- plan_copy tests ------------------------------------------------------------


def test_plan_copy_remux_strategy_c(tmp_path):
    row = _copy_row(tmp_path)
    m = _media(total_bitrate=1_800_000, height=1080)
    plan = plan_copy(row, strategy="c", media=m)
    assert plan.action == "remux"
    assert plan.deinterlace is False
    cmd = build_ffmpeg_cmd(plan, Path(row["path"]), tmp_path / "out.mp4")
    assert "-c" in cmd and "copy" in cmd
    assert "-movflags" in cmd and "+faststart" in cmd


def test_plan_copy_audio_transcode_opus(tmp_path):
    row = _copy_row(tmp_path)
    m = _media(
        total_bitrate=1_750_000,
        video_bitrate=1_600_000,
        audio=[AudioStreamInfo(1, 0, "opus", "sq", 2, 128_000)],
    )
    plan = plan_copy(row, strategy="c", media=m)
    assert plan.action == "audio_transcode"
    cmd = build_ffmpeg_cmd(plan, Path(row["path"]), tmp_path / "out.mp4")
    assert cmd[cmd.index("-c:v") + 1] == "copy"
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-b:a") + 1] == "128k"
    assert cmd[cmd.index("-ac") + 1] == "2"
    assert "+faststart" in cmd


@pytest.mark.parametrize("field_order", ["tt", "bb", "tb", "bt"])
def test_plan_copy_interlaced_broadcast(tmp_path, field_order):
    row = _copy_row(tmp_path)
    m = _media(field_order=field_order, height=576, total_bitrate=1_400_000)
    plan = plan_copy(row, strategy="c", media=m)
    assert plan.action == "reencode"
    assert plan.deinterlace is True
    assert plan.video_bitrate_k == 800
    assert plan.maxrate_k == 1200
    assert plan.bufsize_k == 1600
    cmd = build_ffmpeg_cmd(plan, Path(row["path"]), tmp_path / "out.mp4")
    assert cmd[cmd.index("-vf") + 1] == "bwdif=mode=0:parity=-1:deint=1"
    assert cmd[cmd.index("-c:v") + 1] == "libx264"
    assert cmd[cmd.index("-preset") + 1] == "medium"
    assert cmd[cmd.index("-tune") + 1] == "animation"


def test_plan_copy_oversized_1080p(tmp_path):
    row = _copy_row(tmp_path)
    m = _media(height=1080, total_bitrate=3_200_000)
    plan = plan_copy(row, strategy="c", media=m)
    assert plan.action == "reencode"
    assert plan.deinterlace is False
    assert plan.video_bitrate_k == 1600
    assert plan.maxrate_k == 2400
    assert plan.bufsize_k == 3200
    cmd = build_ffmpeg_cmd(plan, Path(row["path"]), tmp_path / "out.mp4")
    assert "-vf" not in cmd
    assert cmd[cmd.index("-b:v") + 1] == "1600k"
    assert cmd[cmd.index("-maxrate") + 1] == "2400k"
    assert cmd[cmd.index("-bufsize") + 1] == "3200k"


@pytest.mark.parametrize(
    ("codec", "pix_fmt"),
    [
        ("mpeg2video", "yuv420p"),
        ("hevc", "yuv420p"),
        ("vp9", "yuv420p"),
        ("h264", "yuv420p10le"),
    ],
)
def test_plan_copy_non_compliant_codecs_and_10bit(tmp_path, codec, pix_fmt):
    row = _copy_row(tmp_path)
    m = _media(video_codec=codec, pix_fmt=pix_fmt, height=720, total_bitrate=1_100_000)
    plan = plan_copy(row, strategy="c", media=m)
    assert plan.action == "reencode"
    assert plan.video_bitrate_k == 1200
    assert plan.maxrate_k == 1800
    assert plan.bufsize_k == 2400


def test_gpu_decodes_too_and_full_range_colours_are_converted(tmp_path):
    row = _copy_row(tmp_path)
    src, dst = Path(row["path"]), tmp_path / "out.mp4"
    plan = plan_copy(row, media=_media(total_bitrate=5_000_000))
    cmd = build_ffmpeg_cmd(plan, src, dst, use_vaapi=True, hw_decode=True)
    assert cmd.index("-hwaccel") < cmd.index("-i")
    assert cmd[cmd.index("-vf") + 1] == "format=nv12|vaapi,hwupload"
    cmd = build_ffmpeg_cmd(plan, src, dst, use_vaapi=True)
    assert "-hwaccel" not in cmd and cmd[cmd.index("-vf") + 1] == "format=nv12,hwupload"

    plan = plan_copy(row, media=_media(pix_fmt="yuvj420p"))
    assert plan.action == "reencode" and not plan.media.plays_as_is
    cmd = build_ffmpeg_cmd(plan, src, dst)
    assert cmd[cmd.index("-vf") + 1] == "scale=in_range=pc:out_range=tv"


FASTSTART = (
    _mp4_box(b"ftyp", b"isom") + _mp4_box(b"moov", b"xxxx") + _mp4_box(b"mdat", b"yyyy" * 100)
)


def _fake_encoder(monkeypatch, *, vaapi=False, fail=lambda cmd: False, size=0):
    """Stands in for ffmpeg; an encode comes out `size` bytes, a copy as FASTSTART."""
    cmds = []

    def run(cmd, **kwargs):
        cmds.append(cmd)
        if fail(cmd):
            return 1, "no"
        encoded = "copy" not in cmd
        Path(cmd[-1]).write_bytes(FASTSTART + b"\0" * (size if encoded else 0))
        return 0, ""

    monkeypatch.setattr(publish, "_run_ffmpeg", run)
    monkeypatch.setattr(publish, "vaapi_available", lambda: vaapi)
    return cmds


@pytest.mark.parametrize(("size", "kept"), [(50_000, False), (95_000, True)])
def test_a_reencode_that_saves_nothing_is_dropped(settings, tmp_path, monkeypatch, size, kept):
    row = _copy_row(tmp_path)
    Path(row["path"]).write_bytes(b"x" * 100_000)
    cmds = _fake_encoder(monkeypatch, size=size)
    out = publish.prepare_copy(
        None, settings, row, prober=lambda _: _media(total_bitrate=5_000_000)
    )
    assert out.plan.action == ("remux" if kept else "reencode")
    assert out.output_size == (len(FASTSTART) if kept else len(FASTSTART) + size)
    assert len(cmds) == (2 if kept else 1)


def test_encoding_falls_back_one_step_at_a_time(settings, tmp_path, monkeypatch):
    row = _copy_row(tmp_path)
    Path(row["path"]).write_bytes(b"x" * 100_000)
    cmds = _fake_encoder(monkeypatch, vaapi=True, fail=lambda c: "h264_vaapi" in c)
    out = publish.prepare_copy(
        None, settings, row, prober=lambda _: _media(total_bitrate=5_000_000)
    )
    assert out is not None
    assert [("-hwaccel" in c, "h264_vaapi" in c) for c in cmds] == [
        (True, True), (False, True), (False, False)
    ]  # fmt: skip


def test_a_picture_that_stops_early_is_rejected_for_good(settings, tmp_path, monkeypatch):
    row = _copy_row(tmp_path)
    _fake_encoder(monkeypatch)
    sound = [AudioStreamInfo(1, 0, "aac", "alb", 2, 128_000, duration_s=4983.0)]
    media = replace(_media(audio=sound), video_duration_s=1230.0)
    with pytest.raises(publish.OutputRejected, match="picture lasts 1230s") as e:
        publish.prepare_copy(None, settings, row, prober=lambda _: media)
    assert e.value.final  # jobs.run_one doesn't encode the film four more times
    assert not list(settings.publish_tmp_dir.glob("*"))


def test_ffmpeg_that_prints_a_lot_of_errors_does_not_hang():
    noisy = "import sys; sys.stderr.write('x' * 300_000 + 'the end'); sys.exit(3)"
    rc, err = publish._run_ffmpeg([sys.executable, "-c", noisy], check_paused=lambda: None)
    assert rc == 3 and err.endswith("the end") and len(err) == 4096


def test_a_faulty_copy_waits_for_a_person(settings, tmp_path):
    conn = db.connect(settings.db_path)
    db.migrate(conn)
    tid, cid = _seed_movie_copy(conn, tmp_path, 1)
    assert [r["id"] for r in publish.select_copies(conn)] == [cid]
    with conn:
        conn.execute("UPDATE copies SET health = 'suspect' WHERE id = ?", (cid,))
    assert publish.select_copies(conn) == []
    assert [r["id"] for r in publish.select_copies(conn, title_id=tid)] == [cid]
    conn.close()


def test_failed_upload_keeps_the_encode_and_leftovers_are_swept(settings, tmp_path):
    from aircheck import jobs

    conn = db.connect(settings.db_path)
    db.migrate(conn)
    folder = settings.publish_tmp_dir
    folder.mkdir(parents=True, exist_ok=True)
    names = ("copy-1-a.mp4", "copy-2-b.mp4", "copy-3-c.mp4")
    mine, old, fresh = (folder / n for n in names)
    for f in (mine, old, fresh):
        f.write_bytes(b"film")
        os.utime(f, (1_000_000, 1_000_000))
    os.utime(fresh)  # being written right now
    prepared = publish.PreparedCopy(
        copy_id=1, title_id=1, title_label="x", year=None, studio="s", strategy="c",
        tmp_path=mine, source_size=1, source_mtime_ns=1, output_sha256="0" * 64,
        r2_key="v/x.mp4", output_size=4, output_width=1, output_height=1, output_duration_s=1.0,
    )  # fmt: skip

    class Down:
        def upload_file(self, *a, **k):
            raise R2Error("connection refused")

    assert publish.upload_prepared(conn, settings, prepared, r2=Down()).status == "failed"
    assert mine.is_file()
    jobs.enqueue(conn, "publish_upload", prepared.to_payload())
    assert publish.sweep_tmp(conn, settings) == 1
    assert mine.is_file() and fresh.is_file() and not old.exists()
    conn.close()


def test_plan_copy_strategy_c_vs_e(tmp_path):
    row = _copy_row(tmp_path)

    # 1080p at 1.8 Mbps: Strategy C remuxes (<= 3.0M), Strategy E re-encodes to 1500k
    m_1080 = _media(height=1080, total_bitrate=1_800_000)
    assert plan_copy(row, strategy="c", media=m_1080).action == "remux"
    plan_e_1080 = plan_copy(row, strategy="e", media=m_1080)
    assert plan_e_1080.action == "reencode"
    assert plan_e_1080.video_bitrate_k == 1500
    assert plan_e_1080.maxrate_k == 2250
    assert plan_e_1080.bufsize_k == 3000

    # 720p at 1.5 Mbps: Strategy C remuxes, Strategy E re-encodes to 1000k
    m_720 = _media(height=720, total_bitrate=1_500_000)
    assert plan_copy(row, strategy="c", media=m_720).action == "remux"
    plan_e_720 = plan_copy(row, strategy="e", media=m_720)
    assert plan_e_720.action == "reencode"
    assert plan_e_720.video_bitrate_k == 1000
    assert plan_e_720.maxrate_k == 1500
    assert plan_e_720.bufsize_k == 2000

    # SD oversized: Strategy C -> 800k, Strategy E -> 700k
    m_sd = _media(height=576, total_bitrate=3_500_000)
    assert plan_copy(row, strategy="c", media=m_sd).video_bitrate_k == 800
    assert plan_copy(row, strategy="e", media=m_sd).video_bitrate_k == 700


def test_plan_copy_skips_bad_untrimmed_missing_empty(tmp_path):
    bad = _copy_row(tmp_path, copy_id=1, health="bad")
    assert plan_copy(bad, media=_media()).action == "skip"

    untrimmed = _copy_row(tmp_path, copy_id=2, needs_trim=1)
    assert plan_copy(untrimmed, media=_media()).action == "skip"

    missing = _copy_row(tmp_path, copy_id=3, create_file=False)
    assert plan_copy(missing).action == "skip"

    empty = _copy_row(tmp_path, copy_id=4, create_file=False)
    Path(empty["path"]).write_bytes(b"")
    assert plan_copy(empty).action == "skip"


def test_plan_copy_multi_audio_picks_albanian_and_warns(tmp_path, caplog):
    row = _copy_row(tmp_path)
    m = _media(
        total_bitrate=1_500_000,
        audio=[
            AudioStreamInfo(1, 0, "aac", "eng", 2, 128_000),
            AudioStreamInfo(2, 1, "aac", "alb", 2, 128_000),
        ],
    )
    with caplog.at_level(logging.WARNING):
        plan = plan_copy(row, strategy="c", media=m)
    assert plan.audio_stream_pos == 1
    assert len(plan.warnings) == 1
    assert "multi-audio" in caplog.text
    cmd = build_ffmpeg_cmd(plan, Path(row["path"]), tmp_path / "out.mp4")
    assert "0:a:1" in cmd

    # Fallback to stream 0 when no Albanian tag is present
    m_no_sq = _media(
        total_bitrate=1_500_000,
        audio=[
            AudioStreamInfo(1, 0, "aac", "und", 2, 128_000),
            AudioStreamInfo(2, 1, "aac", "eng", 2, 128_000),
        ],
    )
    plan2 = plan_copy(row, strategy="c", media=m_no_sq)
    assert plan2.audio_stream_pos == 0
    assert len(plan2.warnings) == 1


# ---- MP4 faststart & verify_output tests ----------------------------------------


def test_mp4_faststart_box_order(tmp_path):
    fast = tmp_path / "fast.mp4"
    fast.write_bytes(
        _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00")
        + _mp4_box(b"moov", b"\x00" * 16)
        + _mp4_box(b"mdat", b"\x00" * 64, extended=True)
    )
    assert list_mp4_boxes(fast) == ["ftyp", "moov", "mdat"]
    assert check_mp4_faststart(fast) is True

    slow = tmp_path / "slow.mp4"
    slow.write_bytes(
        _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00")
        + _mp4_box(b"mdat", b"\x00" * 64)
        + _mp4_box(b"moov", b"\x00" * 16)
    )
    assert list_mp4_boxes(slow) == ["ftyp", "mdat", "moov"]
    assert check_mp4_faststart(slow) is False

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not-an-mp4")
    assert check_mp4_faststart(corrupt) is False


def test_verify_output_valid_and_invalid(tmp_path):
    fast = tmp_path / "good.mp4"
    fast.write_bytes(
        _mp4_box(b"ftyp", b"isom") + _mp4_box(b"moov", b"xxxx") + _mp4_box(b"mdat", b"yyyy")
    )
    ok = verify_output(fast, 5400.0, prober=lambda _: _media(duration_s=5395.0))
    assert ok.ok is True
    assert ok.errors == []
    assert ok.faststart is True

    # Multiple failure conditions at once
    slow = tmp_path / "bad.mp4"
    slow.write_bytes(
        _mp4_box(b"ftyp", b"isom") + _mp4_box(b"mdat", b"yyyy") + _mp4_box(b"moov", b"xxxx")
    )
    bad_media = _media(
        format_name="matroska,webm",
        video_codec="hevc",
        pix_fmt="yuv420p10le",
        field_order="tt",
        duration_s=4000.0,
        audio=[
            AudioStreamInfo(1, 0, "opus", "alb", 2, 128_000),
            AudioStreamInfo(2, 1, "aac", "eng", 2, 128_000),
        ],
    )
    res = verify_output(slow, 5400.0, prober=lambda _: bad_media)
    assert res.ok is False
    assert res.faststart is False
    joined = " | ".join(res.errors)
    assert "format is not mp4" in joined
    assert "video codec" in joined
    assert "pix_fmt" in joined
    assert "interlaced" in joined
    assert "expected exactly 1 audio stream" in joined
    assert "duration mismatch" in joined
    assert "faststart" in joined


# ---- SigV4 & R2Client multipart upload tests ------------------------------------


def test_sigv4_signing_deterministic():
    ts = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
    url, headers = sign_s3_request(
        method="POST",
        host="acct123.r2.cloudflarestorage.com",
        bucket="media-bucket",
        key="v/abcdef012345.mp4",
        access_key_id="AKIAEXAMPLE",
        secret_access_key="SECRETEXAMPLE",
        query={"uploads": ""},
        headers={"Content-Type": "video/mp4"},
        payload=b"",
        now=ts,
    )
    assert url == "https://acct123.r2.cloudflarestorage.com/media-bucket/v/abcdef012345.mp4?uploads="
    assert headers["x-amz-date"] == "20261221T120000Z"
    assert headers["x-amz-content-sha256"] == hashlib.sha256(b"").hexdigest()
    auth = headers["authorization"]
    assert auth.startswith(
        "AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE/20261221/auto/s3/aws4_request, "
        "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, Signature="
    )
    sig_hex = auth.rsplit("Signature=", 1)[1]
    assert len(sig_hex) == 64

    # Identical inputs produce identical signature
    _, headers2 = sign_s3_request(
        method="POST",
        host="acct123.r2.cloudflarestorage.com",
        bucket="media-bucket",
        key="v/abcdef012345.mp4",
        access_key_id="AKIAEXAMPLE",
        secret_access_key="SECRETEXAMPLE",
        query={"uploads": ""},
        headers={"Content-Type": "video/mp4"},
        payload=b"",
        now=ts,
    )
    assert headers["authorization"] == headers2["authorization"]


TEST_ACCOUNT_ID = "0123456789abcdef0123456789abcdef"


def test_r2_head_and_skip_existing(tmp_path):
    f = tmp_path / "video.mp4"
    f.write_bytes(b"0123456789")
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        assert "authorization" in request.headers
        assert request.headers["authorization"].startswith("AWS4-HMAC-SHA256 ")
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": "10"})
        raise AssertionError(f"unexpected {request.method}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    r2 = R2Client(
        account_id=TEST_ACCOUNT_ID,
        access_key_id="key1",
        secret_access_key="sec1",
        bucket="bucket1",
        client=client,
        retry_delay_s=0.0,
    )
    assert r2.head_object("v/1234567890ab.mp4") == 10
    uploaded = r2.upload_file("v/1234567890ab.mp4", f)
    assert uploaded is False
    assert all(m == "HEAD" for m, _ in seen)


def test_r2_multipart_upload_with_retry_and_complete(tmp_path):
    payload = b"A" * 16 + b"B" * 16 + b"C" * 5
    f = tmp_path / "large.mp4"
    f.write_bytes(payload)

    calls: list[tuple[str, str]] = []
    part2_attempts = 0
    completed_parts: list[tuple[int, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal part2_attempts
        q = str(request.url.query.decode("ascii"))
        calls.append((request.method, q))
        assert request.headers["authorization"].startswith("AWS4-HMAC-SHA256 ")

        if request.method == "HEAD":
            return httpx.Response(404)
        if request.method == "POST" and q == "uploads=":
            return httpx.Response(
                200,
                text=(
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<InitiateMultipartUploadResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    "<UploadId>up-42</UploadId>"
                    "</InitiateMultipartUploadResult>"
                ),
            )
        if request.method == "PUT":
            params = dict(request.url.params)
            assert params["uploadId"] == "up-42"
            pnum = int(params["partNumber"])
            if pnum == 2 and part2_attempts == 0:
                part2_attempts += 1
                return httpx.Response(503, text="try again")
            expected = [b"A" * 16, b"B" * 16, b"C" * 5][pnum - 1]
            assert request.content == expected
            return httpx.Response(200, headers={"etag": f'"etag-{pnum}"'})
        if request.method == "POST" and q == "uploadId=up-42":
            root = ET.fromstring(request.content)
            for part_el in root.findall("Part"):
                completed_parts.append(
                    (int(part_el.findtext("PartNumber") or 0), part_el.findtext("ETag") or "")
                )
            return httpx.Response(200, text="<CompleteMultipartUploadResult/>")
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    r2 = R2Client(
        account_id=TEST_ACCOUNT_ID,
        access_key_id="key1",
        secret_access_key="sec1",
        bucket="bucket1",
        part_size=16,
        max_retries=3,
        retry_delay_s=0.0,
        client=client,
    )
    assert r2.upload_file("v/abcdef012345.mp4", f) is True
    assert part2_attempts == 1
    assert completed_parts == [(1, '"etag-1"'), (2, '"etag-2"'), (3, '"etag-3"')]
    assert calls[0] == ("HEAD", "")
    assert calls[1] == ("POST", "uploads=")
    assert calls[-1] == ("POST", "uploadId=up-42")


def test_r2_multipart_aborts_on_failure(tmp_path):
    f = tmp_path / "fail.mp4"
    f.write_bytes(b"X" * 40)
    aborted = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal aborted
        q = str(request.url.query.decode("ascii"))
        if request.method == "HEAD":
            return httpx.Response(404)
        if request.method == "POST" and q == "uploads=":
            return httpx.Response(
                200,
                text="<InitiateMultipartUploadResult><UploadId>up-err</UploadId></InitiateMultipartUploadResult>",
            )
        if request.method == "PUT":
            return httpx.Response(403, text="denied")
        if request.method == "DELETE" and q == "uploadId=up-err":
            aborted = True
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    r2 = R2Client(
        account_id=TEST_ACCOUNT_ID,
        access_key_id="key1",
        secret_access_key="sec1",
        bucket="bucket1",
        part_size=16,
        max_retries=2,
        retry_delay_s=0.0,
        client=client,
    )
    with pytest.raises(R2Error):
        r2.upload_file("v/deadbeef0000.mp4", f)
    assert aborted is True


# ---- Migration & Catalog Exporter tests -----------------------------------------


def test_export_catalog_schema_allowlist_and_published_filter(settings, tmp_path):
    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        with conn:
            t1 = conn.execute(
                """INSERT INTO titles
                       (kind, tmdb_id, title_sq, title_en, original_title, year, animated,
                        poster_url, overview, created_at)
                   VALUES ('movie', 62177, 'Rebelja', 'Brave', 'Brave', 2012, 1,
                           'https://image.tmdb.org/t/p/w500/brave.jpg',
                           'A brave story', 1700000000)"""
            ).lastrowid
            secret_path = str(tmp_path / "private_media_dir" / "Brave (2012) - Studio A.mkv")
            c1 = conn.execute(
                """INSERT INTO copies
                       (title_id, dub_label, audio_lang, path, width, height, duration_s,
                        size_bytes, source_kind, source_ref, health, needs_trim, added_at)
                   VALUES (?, 'Studio Alpha', 'sq', ?, 1280, 720, 5632.4,
                           744175772, 'site', 'private-provider:998877', 'ok', 0, 1794164786)""",
                (t1, secret_path),
            ).lastrowid
            c2 = conn.execute(
                """INSERT INTO copies
                       (title_id, dub_label, audio_lang, path, width, height, duration_s,
                        size_bytes, source_kind, source_ref, health, needs_trim, added_at)
                   VALUES (?, 'Studio Beta', 'sq', ?, 1920, 1080, 5617.0,
                           1728392768, 'iptv', 'secret-stream-ref:123', 'ok', 0, 1794174113)""",
                (t1, str(tmp_path / "private_media_dir" / "Brave (2012) - Studio B.mkv")),
            ).lastrowid
            # Only c1 is published
            conn.execute(
                """INSERT INTO published_copies
                       (copy_id, r2_key, source_size, source_mtime_ns, strategy,
                        output_sha256, output_size, output_width, output_height, output_duration_s)
                   VALUES (?, 'v/d1309841ae0b.mp4', 744175772, 123456789, 'c',
                           'd1309841ae0b0000000000000000000000000000000000000000000000000000',
                           700000000, 1280, 720, 5632.4)""",
                (c1,),
            )
            rt = conn.execute(
                """INSERT INTO ref_titles
                       (source, page, kind, animated, title_sq, genres, title_id)
                   VALUES
                       ('catalog-ref', 'brave', 'movie', 1, 'Rebelja', 'Adventure, Fantasy', ?)""",
                (t1,),
            ).lastrowid
            rd = conn.execute(
                """INSERT INTO ref_dubs (ref_title_id, position, studio)
                   VALUES (?, 0, 'Studio Alpha')""",
                (rt,),
            ).lastrowid
            conn.execute(
                """INSERT INTO ref_credits (dub_id, position, kind, name, role)
                   VALUES (?, 0, 'cast', 'Actor One', 'Hero'),
                          (?, 1, 'cast', 'Actor Two', NULL),
                          (?, 2, 'crew', 'Director Name', 'Director')""",
                (rd, rd, rd),
            )

        out_dir = tmp_path / "site_out"
        fixed_now = datetime(2026, 12, 21, 13, 57, 23, tzinfo=UTC)
        cat = export_catalog(conn, settings, out_dir=out_dir, now=fixed_now)

        # Written atomically to disk
        written = json.loads((out_dir / "catalog.json").read_text(encoding="utf-8"))
        assert written == cat
        raw_text = (out_dir / "catalog.json").read_text(encoding="utf-8")

        # Strict allowlist: no local paths, no source_kind, no source_ref
        assert "private_media_dir" not in raw_text
        assert "private-provider" not in raw_text
        assert "secret-stream-ref" not in raw_text
        assert "source_kind" not in raw_text
        assert "source_ref" not in raw_text

        assert set(cat.keys()) == {"version", "generatedAt", "siteUrl", "streamBaseUrl", "movies"}
        assert cat["version"] == 1
        assert cat["generatedAt"] == "2026-12-21T13:57:23Z"
        assert cat["siteUrl"] == "https://example.com"
        assert cat["streamBaseUrl"] == "https://stream.example.com"

        assert len(cat["movies"]) == 1
        movie = cat["movies"][0]
        assert set(movie.keys()) == {
            "id",
            "slug",
            "tmdbId",
            "titleSq",
            "titleEn",
            "originalTitle",
            "year",
            "animated",
            "overview",
            "genres",
            "poster",
            "addedAt",
            "dubs",
        }
        assert movie["slug"] == "rebelja-2012"
        assert movie["genres"] == ["Adventure", "Fantasy"]
        assert movie["poster"] == "https://image.tmdb.org/t/p/w500/brave.jpg"

        # Only published copy c1 is present by default
        assert len(movie["dubs"]) == 1
        dub = movie["dubs"][0]
        assert set(dub.keys()) == {
            "id",
            "studio",
            "key",
            "durationS",
            "width",
            "height",
            "sizeBytes",
            "cast",
        }
        assert dub["id"] == c1
        assert dub["studio"] == "Studio Alpha"
        assert dub["key"] == "v/d1309841ae0b.mp4"
        assert dub["durationS"] == 5632
        assert dub["sizeBytes"] == 700000000
        assert dub["cast"] == [
            {"name": "Actor One", "role": "Hero"},
            {"name": "Actor Two", "role": ""},
        ]

        # With include_unpublished=True, both c1 and c2 appear
        preview = export_catalog(conn, settings, include_unpublished=True, now=fixed_now)
        assert [d["id"] for d in preview["movies"][0]["dubs"]] == [c1, c2]
        assert not any("default" in d for d in preview["movies"][0]["dubs"])

        # The dub chosen for a film is marked, and only that one
        label = conn.execute("SELECT dub_label FROM copies WHERE id = ?", (c2,)).fetchone()[0]
        with conn:
            conn.execute("UPDATE titles SET default_dub = ? WHERE id = ?", (label, t1))
        preview = export_catalog(conn, settings, include_unpublished=True, now=fixed_now)
        assert [d.get("default") for d in preview["movies"][0]["dubs"]] == [None, True]

        # Cascade delete works on published_copies
        with conn:
            conn.execute("DELETE FROM copies WHERE id = ?", (c1,))
        assert conn.execute("SELECT count(*) FROM published_copies").fetchone()[0] == 0
    finally:
        conn.close()


def test_select_copies_respects_limit_and_published_state(settings, tmp_path):
    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        with conn:
            tids = []
            for idx in range(3):
                tid = conn.execute(
                    "INSERT INTO titles (kind, title_en, year) VALUES ('movie', ?, ?)",
                    (f"Movie {idx}", 2005 + idx),
                ).lastrowid
                tids.append(tid)
                f = tmp_path / f"m{idx}.mkv"
                f.write_bytes(b"data" * (idx + 1))
                cid = conn.execute(
                    """INSERT INTO copies
                           (title_id, dub_label, path, source_kind, health, needs_trim)
                       VALUES (?, 'Studio A', ?, 'manual', 'ok', 0)""",
                    (tid, str(f)),
                ).lastrowid
                if idx == 0:
                    st = f.stat()
                    conn.execute(
                        """INSERT INTO published_copies
                               (copy_id, r2_key, source_size, source_mtime_ns, strategy,
                                output_sha256, output_size)
                           VALUES (?, 'v/111111111111.mp4', ?, ?, 'c', '1111', 100)""",
                        (cid, st.st_size, st.st_mtime_ns),
                    )

        # Movie 0 is already published & unchanged under strategy c, so only movies 1 & 2 remain
        rows = publish.select_copies(conn, strategy="c")
        assert [r["title_id"] for r in rows] == [tids[1], tids[2]]

        # --limit 1 returns only 1 unpublished movie
        limited = publish.select_copies(conn, strategy="c", limit=1)
        assert [r["title_id"] for r in limited] == [tids[1]]

        # Switching to strategy e makes movie 0 eligible again
        rows_e = publish.select_copies(conn, strategy="e")
        assert [r["title_id"] for r in rows_e] == tids
    finally:
        conn.close()


# ---- Runtime state, pause/resume, cap, and overnight auto-publish tests ---------


def _seed_movie_copy(conn, tmp_path: Path, idx: int, *, size: int = 1000) -> tuple[int, int]:
    with conn:
        tid = conn.execute(
            """INSERT INTO titles (kind, title_sq, title_en, year, animated)
               VALUES ('movie', ?, ?, ?, 1)""",
            (f"Filmi {idx}", f"Movie {idx}", 2000 + idx),
        ).lastrowid
        f = tmp_path / f"movie_{idx}.mkv"
        f.write_bytes(b"x" * size)
        cid = conn.execute(
            """INSERT INTO copies
                   (title_id, dub_label, path, width, height, size_bytes,
                    source_kind, health, needs_trim)
               VALUES (?, 'Studio A', ?, 1920, 1080, ?, 'manual', 'ok', 0)""",
            (tid, str(f), size),
        ).lastrowid
    return tid, cid


def test_r2_multipart_upload_progress_and_mid_upload_pause(tmp_path):
    from aircheck import jobs

    payload = b"A" * 16 + b"B" * 16 + b"C" * 5
    f = tmp_path / "pausable.mp4"
    f.write_bytes(payload)

    aborted = False
    uploaded_parts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal aborted, uploaded_parts
        q = str(request.url.query.decode("ascii"))
        if request.method == "HEAD":
            return httpx.Response(404)
        if request.method == "POST" and q == "uploads=":
            return httpx.Response(
                200,
                text="<InitiateMultipartUploadResult><UploadId>up-pause</UploadId></InitiateMultipartUploadResult>",
            )
        if request.method == "PUT":
            uploaded_parts += 1
            return httpx.Response(200, headers={"etag": f'"etag-{uploaded_parts}"'})
        if request.method == "DELETE" and q == "uploadId=up-pause":
            aborted = True
            return httpx.Response(204)
        raise AssertionError(f"unexpected {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    r2 = R2Client(
        account_id=TEST_ACCOUNT_ID,
        access_key_id="key1",
        secret_access_key="sec1",
        bucket="bucket1",
        part_size=16,
        retry_delay_s=0.0,
        client=client,
    )

    progress_events: list[tuple[int, int]] = []

    def check_paused() -> None:
        if uploaded_parts >= 1:
            raise jobs.Defer(9999999999, "publishing paused")

    with pytest.raises(jobs.Defer, match="publishing paused"):
        r2.upload_file(
            "v/pause1234567.mp4",
            f,
            progress_cb=lambda done, total: progress_events.append((done, total)),
            check_paused=check_paused,
        )

    assert uploaded_parts == 1
    assert aborted is True
    assert progress_events == [(0, len(payload)), (16, len(payload))]


def test_publish_pause_resume_wakes_deferred_jobs(settings, tmp_path, monkeypatch):
    from aircheck import jobs, services

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        _, cid = _seed_movie_copy(conn, tmp_path, 1)
        out_dir = tmp_path / "static_out"
        settings.publish_out_dir = out_dir

        prepared_ran: list[int] = []
        uploaded_ran: list[int] = []

        def fake_prepare_copy(conn_, settings_, row, **kwargs):
            prepared_ran.append(int(row["id"]))
            tmp_mp4 = tmp_path / f"prepared_{row['id']}.mp4"
            tmp_mp4.write_bytes(b"mp4-bytes")
            st = Path(row["path"]).stat()
            return publish.PreparedCopy(
                copy_id=int(row["id"]),
                title_id=int(row["title_id"]),
                title_label="Filmi 1",
                year=2001,
                studio="Studio A",
                strategy=kwargs.get("strategy", "c"),
                tmp_path=tmp_mp4,
                source_size=st.st_size,
                source_mtime_ns=st.st_mtime_ns,
                output_sha256="aaaa",
                r2_key="v/aaaaaaaaaaaa.mp4",
                output_size=500,
                output_width=1920,
                output_height=1080,
                output_duration_s=100.0,
            )

        def fake_upload_prepared(conn_, settings_, prepared, **kwargs):
            uploaded_ran.append(prepared.copy_id)
            if kwargs.get("progress_cb"):
                kwargs["progress_cb"]({"stage": "uploading", "pct": 50})
            with conn_:
                conn_.execute(
                    """INSERT INTO published_copies
                           (copy_id, r2_key, source_size, source_mtime_ns, strategy,
                            output_sha256, output_size, output_width, output_height,
                            output_duration_s)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        prepared.copy_id,
                        prepared.r2_key,
                        prepared.source_size,
                        prepared.source_mtime_ns,
                        prepared.strategy,
                        prepared.output_sha256,
                        prepared.output_size,
                        prepared.output_width,
                        prepared.output_height,
                        prepared.output_duration_s,
                    ),
                )
            prepared.tmp_path.unlink(missing_ok=True)
            return publish.PublishResult(
                plan=prepared.plan,
                title_label=prepared.title_label,
                year=prepared.year,
                studio=prepared.studio,
                status="published",
                r2_key=prepared.r2_key,
                output_size=prepared.output_size,
            )

        monkeypatch.setattr(publish, "prepare_copy", fake_prepare_copy)
        monkeypatch.setattr(publish, "upload_prepared", fake_upload_prepared)

        assert not publish.is_paused(conn)
        jid = publish.queue_copy(conn, cid, now=True)
        assert jid is not None

        publish.pause(conn)
        assert publish.is_paused(conn)

        handlers = services.job_handlers(settings)(conn)
        assert jobs.run_one(conn, handlers) is True
        j = conn.execute(
            "SELECT status, attempts, run_after - unixepoch() AS wait FROM jobs WHERE id = ?",
            (jid,),
        ).fetchone()
        assert not prepared_ran
        assert j["status"] == "queued" and j["attempts"] == 0 and j["wait"] > 3600
        assert jobs.run_one(conn, handlers) is False

        woken = publish.resume(conn)
        assert woken == 1
        assert not publish.is_paused(conn)
        # Stage 1: publish (encode/prepare) enqueues publish_upload
        assert jobs.run_one(conn, handlers) is True
        assert prepared_ran == [cid]
        assert conn.execute("SELECT status FROM jobs WHERE id = ?", (jid,)).fetchone()[0] == "done"
        # Stage 2: publish_upload uploads and exports catalog.json
        assert jobs.run_one(conn, handlers) is True
        assert uploaded_ran == [cid]
        assert (out_dir / "catalog.json").is_file()
        exported = json.loads((out_dir / "catalog.json").read_text(encoding="utf-8"))
        assert len(exported["movies"]) == 1
    finally:
        conn.close()


def test_storage_cap_blocks_new_uploads(settings, tmp_path, monkeypatch):
    from aircheck import jobs, services

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        _, cid1 = _seed_movie_copy(conn, tmp_path, 1, size=2000)
        _, cid2 = _seed_movie_copy(conn, tmp_path, 2, size=2000)
        with conn:
            conn.execute(
                """INSERT INTO published_copies
                       (copy_id, r2_key, source_size, source_mtime_ns, strategy,
                        output_sha256, output_size)
                   VALUES (?, 'v/111111111111.mp4', 2000, 1, 'c', '1111', 5000000000)""",
                (cid1,),
            )

        assert publish.total_published_bytes(conn) == 5_000_000_000
        assert publish.get_max_gb(conn) == 750.0
        assert not publish.over_storage_cap(conn)

        # Lower cap to 5.0 GB -> already at/over cap
        publish.set_max_gb(conn, 5.0)
        assert publish.over_storage_cap(conn)

        called = []
        monkeypatch.setattr(publish, "prepare_copy", lambda *a, **kw: called.append(1))

        jid = publish.queue_copy(conn, cid2, now=True)
        handlers = services.job_handlers(settings)(conn)
        assert jobs.run_one(conn, handlers) is True
        assert not called
        row = conn.execute(
            """SELECT status, attempts, progress, run_after - unixepoch() AS wait
               FROM jobs WHERE id = ?""",
            (jid,),
        ).fetchone()
        assert row["status"] == "queued" and row["attempts"] == 0 and row["wait"] > 3600
        prog = json.loads(row["progress"])
        assert prog["stage"] == "capped"
        assert "storage cap" in prog["reason"]
    finally:
        conn.close()


def test_overnight_auto_publish_conditions(settings, tmp_path):
    from zoneinfo import ZoneInfo

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        _, cid1 = _seed_movie_copy(conn, tmp_path, 1)
        _, cid2 = _seed_movie_copy(conn, tmp_path, 2)

        tz = ZoneInfo(settings.tz)
        inside_window = datetime(2026, 12, 21, 3, 30, tzinfo=tz)
        outside_window = datetime(2026, 12, 21, 14, 0, tzinfo=tz)

        # Disabled by default
        assert not publish.is_auto(conn)
        assert publish.maybe_enqueue_auto(conn, settings, now=inside_window) is None

        # Enable auto-publish: outside window does not enqueue
        publish.set_auto(conn, True)
        assert publish.maybe_enqueue_auto(conn, settings, now=outside_window) is None

        # Paused: does not enqueue even inside window
        publish.pause(conn)
        assert publish.maybe_enqueue_auto(conn, settings, now=inside_window) is None
        publish.resume(conn)

        # Over cap: does not enqueue
        publish.set_max_gb(conn, 0.0)
        assert publish.maybe_enqueue_auto(conn, settings, now=inside_window) is None
        publish.set_max_gb(conn, 750.0)

        # All conditions met: enqueues exactly one copy with now=False
        jid = publish.maybe_enqueue_auto(conn, settings, now=inside_window)
        assert jid is not None
        job_row = conn.execute("SELECT type, payload FROM jobs WHERE id = ?", (jid,)).fetchone()
        assert job_row["type"] == "publish"
        assert json.loads(job_row["payload"]) == {"copy_id": cid1, "strategy": "c", "now": False}

        # While a publish job is pending/running, does not enqueue a second one
        assert publish.maybe_enqueue_auto(conn, settings, now=inside_window) is None

        # Mark cid1 failed -> auto-publish skips cid1 and queues cid2
        with conn:
            conn.execute("UPDATE jobs SET status = 'failed' WHERE id = ?", (jid,))
        jid2 = publish.maybe_enqueue_auto(conn, settings, now=inside_window)
        assert jid2 is not None
        payload2 = json.loads(
            conn.execute("SELECT payload FROM jobs WHERE id = ?", (jid2,)).fetchone()[0]
        )
        assert payload2["copy_id"] == cid2
        assert payload2["now"] is False
    finally:
        conn.close()


def test_publish_window_is_separate_from_downloads(settings):
    from zoneinfo import ZoneInfo

    from aircheck.services import next_publish_start, next_window_start

    tz = ZoneInfo(settings.tz)

    def at(day, hour, minute=0):
        return datetime(2026, 12, day, hour, minute, tzinfo=tz)

    assert next_publish_start(settings, at(21, 2, 59)) == int(at(21, 3).timestamp())
    assert next_publish_start(settings, at(21, 3)) is None
    assert next_publish_start(settings, at(21, 9, 59)) is None
    assert next_publish_start(settings, at(21, 10)) == int(at(22, 3).timestamp())
    assert next_window_start(settings, at(21, 2)) is None  # downloads keep 01:00-07:00


def test_publish_job_defers_outside_window_and_auto_job_repeats(settings, tmp_path, monkeypatch):
    from aircheck import jobs, services

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        _, cid = _seed_movie_copy(conn, tmp_path, 1)

        # Force outside the window
        monkeypatch.setattr(services, "next_window_start", lambda *a, **kw: 2_000_000_000)
        called = []
        monkeypatch.setattr(publish, "prepare_copy", lambda *a, **kw: called.append(1))

        jid = publish.queue_copy(conn, cid, now=False)
        handlers = services.job_handlers(settings)(conn)
        assert jobs.run_one(conn, handlers) is True
        assert not called
        row = conn.execute(
            "SELECT status, attempts, run_after FROM jobs WHERE id = ?", (jid,)
        ).fetchone()
        assert row["status"] == "queued"
        assert row["attempts"] == 0
        assert row["run_after"] == 2_000_000_000

        # publish_auto repeating job re-enqueues its next periodic check
        auto_jid = jobs.enqueue(conn, "publish_auto", {"repeat": True})
        assert jobs.run_one(conn, handlers) is True
        assert (
            conn.execute("SELECT status FROM jobs WHERE id = ?", (auto_jid,)).fetchone()[0]
            == "done"
        )
        assert jobs.pending(conn, "publish_auto", "repeat", True)
    finally:
        conn.close()


# ---- Security hardening tests ---------------------------------------------------


def test_find_local_poster_rejects_path_traversal_and_absolute(settings, tmp_path):
    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        archive_root = tmp_path / "archive"
        archive_root.mkdir()
        outside = tmp_path / "secret.jpg"
        outside.write_bytes(b"outside-secret-bytes")
        inside_dir = archive_root / "posters"
        inside_dir.mkdir()
        valid_poster = inside_dir / "good.jpg"
        valid_poster.write_bytes(b"valid-poster-bytes")
        symlink_escape = inside_dir / "escape.jpg"
        symlink_escape.symlink_to(outside)

        with conn:
            t_abs = conn.execute(
                "INSERT INTO titles (kind, title_en, year) VALUES ('movie', 'Abs', 2001)"
            ).lastrowid
            conn.execute(
                """INSERT INTO ref_titles (source, page, kind, animated, title_sq, poster, title_id)
                   VALUES ('ref', 'p1', 'movie', 1, 'Abs', ?, ?)""",
                (str(outside.resolve()), t_abs),
            )

            t_trav = conn.execute(
                "INSERT INTO titles (kind, title_en, year) VALUES ('movie', 'Trav', 2002)"
            ).lastrowid
            conn.execute(
                """INSERT INTO ref_titles (source, page, kind, animated, title_sq, poster, title_id)
                   VALUES ('ref', 'p2', 'movie', 1, 'Trav', '../secret.jpg', ?)""",
                (t_trav,),
            )

            t_sym = conn.execute(
                "INSERT INTO titles (kind, title_en, year) VALUES ('movie', 'Sym', 2003)"
            ).lastrowid
            conn.execute(
                """INSERT INTO ref_titles (source, page, kind, animated, title_sq, poster, title_id)
                   VALUES ('ref', 'p3', 'movie', 1, 'Sym', 'posters/escape.jpg', ?)""",
                (t_sym,),
            )

            t_ok = conn.execute(
                "INSERT INTO titles (kind, title_en, year) VALUES ('movie', 'Ok', 2004)"
            ).lastrowid
            conn.execute(
                """INSERT INTO ref_titles (source, page, kind, animated, title_sq, poster, title_id)
                   VALUES ('ref', 'p4', 'movie', 1, 'Ok', 'posters/good.jpg', ?)""",
                (t_ok,),
            )

        assert publish._find_local_poster(conn, t_abs, [], archive_root) is None
        assert publish._find_local_poster(conn, t_trav, [], archive_root) is None
        assert publish._find_local_poster(conn, t_sym, [], archive_root) is None
        assert publish._find_local_poster(conn, t_ok, [], archive_root) == valid_poster.resolve()
    finally:
        conn.close()


@pytest.mark.parametrize(
    "bad_id",
    [
        "acct1",
        "A" * 32,
        "0" * 31,
        "0" * 33,
        "g" * 32,
        f"{'a' * 32}\n",
        "evil.example.com#",
    ],
)
def test_r2_account_id_validation(bad_id):
    with pytest.raises(ValueError, match="account_id"):
        R2Client(
            account_id=bad_id,
            access_key_id="key1",
            secret_access_key="sec1",
            bucket="bucket1",
        )


def test_r2_from_settings_unwraps_secret_str(settings):
    from pydantic import SecretStr

    settings.r2_account_id = TEST_ACCOUNT_ID
    settings.r2_access_key_id = "ak-test"
    settings.r2_bucket = "bucket-test"

    settings.r2_secret_access_key = None
    with pytest.raises(ValueError, match="credentials incomplete"):
        R2Client.from_settings(settings)

    settings.r2_secret_access_key = SecretStr("super-secret-value")
    assert "super-secret-value" not in repr(settings.r2_secret_access_key)
    r2 = R2Client.from_settings(settings)
    try:
        assert r2.secret_access_key == "super-secret-value"
        assert r2.host == f"{TEST_ACCOUNT_ID}.r2.cloudflarestorage.com"
    finally:
        r2.close()


@pytest.mark.parametrize(
    ("raw_poster", "expected"),
    [
        ("https://image.tmdb.org/t/p/w500/abc.jpg", "https://image.tmdb.org/t/p/w500/abc.jpg"),
        ("/posters/42.webp", "/posters/42.webp"),
        ("javascript:alert(1)", ""),
        ("http://image.tmdb.org/t/p/w500/abc.jpg", ""),
        ("https://image.tmdb.org.evil.example/a.jpg", ""),
        ("https://evil.example/poster.jpg", ""),
        ("/posters/../secret.webp", ""),
    ],
)
def test_export_catalog_poster_url_allowlist(settings, tmp_path, raw_poster, expected):
    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        with conn:
            tid = conn.execute(
                """INSERT INTO titles (kind, title_en, year, poster_url)
                   VALUES ('movie', 'Poster Test', 2010, ?)""",
                (raw_poster,),
            ).lastrowid
            f = tmp_path / "m.mkv"
            f.write_bytes(b"data")
            conn.execute(
                """INSERT INTO copies
                       (title_id, dub_label, path, source_kind, health, needs_trim)
                   VALUES (?, 'Studio A', ?, 'manual', 'ok', 0)""",
                (tid, str(f)),
            )

        cat = export_catalog(
            conn, settings, include_unpublished=True, generate_posters=False
        )
        assert cat["movies"][0]["poster"] == expected
    finally:
        conn.close()


def test_build_ffmpeg_cmd_hardens_protocol_and_paths(tmp_path):
    row = _copy_row(tmp_path)
    src = Path(row["path"])
    dst = tmp_path / "-leading-dash.mp4"
    plan = plan_copy(row, strategy="c", media=_media(total_bitrate=1_500_000))
    cmd = build_ffmpeg_cmd(plan, src, dst)

    wl_idx = cmd.index("-protocol_whitelist")
    i_idx = cmd.index("-i")
    assert cmd[wl_idx + 1] == "file"
    assert wl_idx < i_idx
    assert cmd[i_idx + 1] == f"file:{src.resolve()}"
    assert cmd[-1] == str(dst.resolve())
    assert not cmd[-1].startswith("-")


# ---- Two-stage 1-ahead pipeline tests -------------------------------------------


def test_prepare_copy_and_upload_prepared_roundtrip(settings, tmp_path, monkeypatch):
    from aircheck import jobs

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        _, cid = _seed_movie_copy(conn, tmp_path, 1, size=512)
        row = conn.execute(
            """SELECT c.*, t.title_sq, t.title_en, t.original_title, t.year
               FROM copies c JOIN titles t ON t.id = c.title_id
               WHERE c.id = ?""",
            (cid,),
        ).fetchone()

        faststart_bytes = (
            _mp4_box(b"ftyp", b"isom") + _mp4_box(b"moov", b"xxxx") + _mp4_box(b"mdat", b"yyyy")
        )

        def fake_run_ffmpeg(cmd, **kwargs):
            dst = Path(cmd[-1])
            dst.write_bytes(faststart_bytes)
            return 0, ""

        monkeypatch.setattr(publish, "_run_ffmpeg", fake_run_ffmpeg)

        prepared = publish.prepare_copy(
            conn,
            settings,
            row,
            strategy="c",
            prober=lambda _: _media(total_bitrate=1_500_000, duration_s=100.0),
        )
        assert prepared is not None
        assert prepared.tmp_path.is_file()
        assert prepared.output_size == len(faststart_bytes)
        expected_sha = hashlib.sha256(faststart_bytes).hexdigest()
        assert prepared.output_sha256 == expected_sha
        assert prepared.r2_key == f"v/{expected_sha[:12]}.mp4"

        # Payload round-trip preserves all fields
        rt = publish.PreparedCopy.from_payload(prepared.to_payload(now=True))
        assert rt.copy_id == prepared.copy_id
        assert rt.tmp_path == prepared.tmp_path
        assert rt.r2_key == prepared.r2_key
        assert rt.output_sha256 == prepared.output_sha256

        # If upload_prepared is paused/deferred, tmp_path is preserved for resume
        def defer_now():
            raise jobs.Defer(9999999999, "publishing paused")

        with pytest.raises(jobs.Defer):
            publish.upload_prepared(conn, settings, rt, check_paused=defer_now)
        assert rt.tmp_path.is_file()

        # Successful upload records published_copies and cleans up tmp_path
        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "HEAD":
                return httpx.Response(404)
            if request.method == "PUT":
                assert request.content == faststart_bytes
                return httpx.Response(200, headers={"etag": '"etag-1"'})
            raise AssertionError(f"unexpected {request.method}")

        r2 = R2Client(
            account_id=TEST_ACCOUNT_ID,
            access_key_id="k",
            secret_access_key="s",
            bucket="b",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            retry_delay_s=0.0,
        )
        res = publish.upload_prepared(conn, settings, rt, r2=r2)
        assert res.status == "published"
        assert res.r2_key == prepared.r2_key
        assert not rt.tmp_path.exists()
        pub_row = conn.execute(
            "SELECT r2_key, output_size FROM published_copies WHERE copy_id = ?", (cid,)
        ).fetchone()
        assert pub_row is not None
        assert pub_row["r2_key"] == prepared.r2_key
        assert pub_row["output_size"] == len(faststart_bytes)
    finally:
        conn.close()


def test_publish_encode_backpressure_defers_when_upload_queued(settings, tmp_path, monkeypatch):
    from aircheck import jobs, services

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        _, cid1 = _seed_movie_copy(conn, tmp_path, 1)
        _, cid2 = _seed_movie_copy(conn, tmp_path, 2)
        _, cid3 = _seed_movie_copy(conn, tmp_path, 3)

        encode_calls: list[int] = []

        def fake_prepare(conn_, settings_, row, **kwargs):
            encode_calls.append(int(row["id"]))
            f = tmp_path / f"prep_{row['id']}.mp4"
            f.write_bytes(b"mp4")
            return publish.PreparedCopy(
                copy_id=int(row["id"]),
                title_id=int(row["title_id"]),
                title_label=f"Filmi {row['id']}",
                year=2001,
                studio="Studio A",
                strategy="c",
                tmp_path=f,
                source_size=100,
                source_mtime_ns=1,
                output_sha256=f"{row['id']:064x}",
                r2_key=f"v/{row['id']:012x}.mp4",
                output_size=3,
                output_width=1920,
                output_height=1080,
                output_duration_s=100.0,
            )

        monkeypatch.setattr(publish, "prepare_copy", fake_prepare)
        encode_handlers = services.job_handlers(settings, only=("publish", "publish_auto"))(conn)

        # Simulate cid1 currently uploading (running), 0 queued publish_upload -> cid2 encodes ahead
        up1 = jobs.enqueue(
            conn,
            "publish_upload",
            {
                "copy_id": cid1,
                "strategy": "c",
                "tmp_path": str(tmp_path / "u1.mp4"),
                "source_size": 100,
                "source_mtime_ns": 1,
                "output_sha256": "1" * 64,
                "r2_key": "v/111111111111.mp4",
                "output_size": 3,
                "now": True,
            },
        )
        with conn:
            conn.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (up1,))

        j2 = publish.queue_copy(conn, cid2, now=True)
        j3 = publish.queue_copy(conn, cid3, now=True)
        assert j2 is not None and j3 is not None

        # cid2 encodes and enqueues a queued publish_upload
        assert jobs.run_one(conn, encode_handlers) is True
        assert encode_calls == [cid2]
        assert conn.execute("SELECT status FROM jobs WHERE id = ?", (j2,)).fetchone()[0] == "done"

        # Now 1 publish_upload is queued (cid2) -> cid3 must defer by ~15s instead of encoding
        assert jobs.run_one(conn, encode_handlers) is True
        assert encode_calls == [cid2]
        row3 = conn.execute(
            """SELECT status, attempts, progress, run_after - unixepoch() AS wait
               FROM jobs WHERE id = ?""",
            (j3,),
        ).fetchone()
        assert row3["status"] == "queued"
        assert row3["attempts"] == 0
        assert 1 <= row3["wait"] <= 20
        assert "waiting for upload slot" in (row3["progress"] or "")
    finally:
        conn.close()


def test_publish_upload_requeues_publish_when_tmp_missing(settings, tmp_path):
    from aircheck import jobs, services

    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        _, cid = _seed_movie_copy(conn, tmp_path, 1)
        missing_tmp = tmp_path / "gone_after_restart.mp4"
        assert not missing_tmp.exists()

        up_jid = jobs.enqueue(
            conn,
            "publish_upload",
            {
                "copy_id": cid,
                "title_id": 1,
                "title_label": "Filmi 1",
                "year": 2001,
                "studio": "Studio A",
                "strategy": "e",
                "tmp_path": str(missing_tmp),
                "source_size": 1000,
                "source_mtime_ns": 1,
                "output_sha256": "a" * 64,
                "r2_key": "v/aaaaaaaaaaaa.mp4",
                "output_size": 500,
                "output_width": 1920,
                "output_height": 1080,
                "output_duration_s": 100.0,
                "now": True,
            },
        )
        upload_handlers = services.job_handlers(settings, only=("publish_upload",))(conn)
        assert jobs.run_one(conn, upload_handlers) is True

        # The stale upload job finishes cleanly (not failed) and re-enqueues publish
        up_row = conn.execute(
            "SELECT status, progress FROM jobs WHERE id = ?", (up_jid,)
        ).fetchone()
        assert up_row["status"] == "done"
        assert json.loads(up_row["progress"])["stage"] == "requeued"

        requeued = conn.execute(
            "SELECT payload FROM jobs WHERE type = 'publish' AND status = 'queued'"
        ).fetchone()
        assert requeued is not None
        p = json.loads(requeued["payload"])
        assert p == {"copy_id": cid, "strategy": "e", "now": True}
    finally:
        conn.close()


def test_hidden_title_is_not_exported_or_queued(settings, tmp_path):
    conn = db.connect(settings.db_path)
    try:
        db.migrate(conn)
        tid, _ = _seed_movie_copy(conn, tmp_path, 1)
        publish.set_hidden_titles(conn, {tid})

        cat = export_catalog(conn, settings, include_unpublished=True, generate_posters=False)

        assert cat["movies"] == []
        assert publish.select_copies(conn) == []
    finally:
        conn.close()
