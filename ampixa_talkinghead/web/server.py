"""Dependency-free local HTTP server for the talking-head demo."""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import tempfile
import threading
import time
import uuid
import webbrowser
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
STATIC_DIR = PACKAGE_DIR / "static"
EXAMPLE_DIR = PACKAGE_DIR / "examples"

MAX_REQUEST_BYTES = 36 * 1024 * 1024
MAX_FACE_BYTES = 10 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024
FACE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac", ".webm", ".mp4"}
MIME_SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/webm": ".webm",
    "video/webm": ".webm",
}
EXAMPLES = {
    "faces": [
        {"id": "face08", "label": "White-bearded man", "file": "face08.jpg"},
        {"id": "face15", "label": "Curly-haired man", "file": "face15.jpg"},
    ],
    "audio": [
        {"id": "english_female_2", "label": "English · female · 8.6 s", "file": "english_female_2.wav"},
        {"id": "english_male_2", "label": "English · male · 9.1 s", "file": "english_male_2.wav"},
    ],
}


class RequestError(ValueError):
    """A client error safe to display in the browser."""


class BusyError(RequestError):
    """The single render slot is already occupied."""


class JobManager:
    """Serialize renders and expose a snapshot suitable for polling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state: dict[str, Any] = {"status": "idle"}
        self._result: bytes | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self._state)

    def result(self) -> tuple[bytes, str] | None:
        with self._state_lock:
            if self._state.get("status") != "complete" or self._result is None:
                return None
            return self._result, str(self._state["download_name"])

    def _reserve(self) -> str:
        if not self._lock.acquire(blocking=False):
            raise BusyError("A render is already running. Wait for it to finish before starting another.")

        job_id = uuid.uuid4().hex
        with self._state_lock:
            self._result = None
            self._state = {
                "id": job_id,
                "status": "queued",
                "stage": "Queued",
                "progress": 5,
                "started_at": time.time(),
            }

        return job_id

    def render(self, inputs: dict[str, Any]) -> bytes:
        """Render in the request thread and return that request's MP4."""
        result = self._run(self._reserve(), inputs, propagate=True)
        assert result is not None
        return result

    def start(self, inputs: dict[str, Any]) -> str:
        job_id = self._reserve()
        thread = threading.Thread(
            target=self._run,
            args=(job_id, inputs),
            name=f"talkinghead-job-{job_id[:8]}",
            daemon=False,
        )
        try:
            thread.start()
        except Exception as exc:
            self._update(
                job_id,
                status="error",
                stage="Failed to start",
                progress=100,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._lock.release()
            raise
        return job_id

    def _update(self, job_id: str, **values: Any) -> None:
        with self._state_lock:
            if self._state.get("id") == job_id:
                self._state.update(values)

    def _run(self, job_id: str, inputs: dict[str, Any], *, propagate: bool = False) -> bytes | None:
        wall_start = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="ampixa-talkinghead-web-") as temp_name:
                temp_dir = Path(temp_name)
                face_path = self._materialize_input(temp_dir, "face", inputs["face"])
                audio_path = self._materialize_input(temp_dir, "audio", inputs["audio"])
                output_path = temp_dir / "talking-head.mp4"

                self._update(job_id, status="running", stage="Preparing face", progress=18)
                from ampixa_talkinghead import Avatar

                setup_start = time.perf_counter()
                avatar = Avatar(face_path)
                setup_s = time.perf_counter() - setup_start

                self._update(job_id, stage="Rendering video", progress=45)
                avatar.speak(
                    audio_path,
                    output_path,
                    emotion=inputs.get("emotion") or None,
                    head_motion=inputs.get("head_motion"),
                    gestures="auto" if inputs.get("gestures") else None,
                )
                stats = dict(avatar.last_stats)
                result = output_path.read_bytes()
                if not result:
                    raise RuntimeError("The renderer produced an empty MP4 file.")

            wall_s = time.perf_counter() - wall_start
            render_s = float(stats["render_s"])
            frames = int(stats["frames"])
            render_fps = round(frames / render_s, 2) if render_s > 0 else 0.0
            public_stats = {
                **stats,
                "setup_s": round(setup_s, 2),
                "total_s": round(wall_s, 2),
                "render_fps": render_fps,
                "output_mb": round(len(result) / (1024 * 1024), 2),
            }
            with self._state_lock:
                self._result = result
                self._state.update(
                    status="complete",
                    stage="Ready",
                    progress=100,
                    stats=public_stats,
                    download_name="ampixa-talking-head.mp4",
                )
            log.info(
                "job %s complete: %.2f s total, %.2f s render, %.2f fps, %s backend",
                job_id,
                wall_s,
                render_s,
                render_fps,
                stats.get("backend", "unknown"),
            )
            return result
        except Exception as exc:
            log.exception("job %s failed", job_id)
            self._update(
                job_id,
                status="error",
                stage="Failed",
                progress=100,
                error=f"{type(exc).__name__}: {exc}",
            )
            if propagate:
                raise
            return None
        finally:
            self._lock.release()

    @staticmethod
    def _materialize_input(temp_dir: Path, stem: str, value: dict[str, Any]) -> Path:
        suffix = value["suffix"]
        destination = temp_dir / f"{stem}{suffix}"
        if "path" in value:
            source = Path(value["path"])
            if not source.is_file():
                raise RuntimeError(f"Bundled input is missing: {source.name}")
            destination.write_bytes(source.read_bytes())
        else:
            destination.write_bytes(value["data"])
        return destination


class DemoServer(ThreadingHTTPServer):
    """HTTP server carrying the shared render manager."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], manager: JobManager, allow_origin: str | None = None):
        self.allow_origin = allow_origin
        self.manager = manager
        super().__init__(address, DemoHandler)


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoServer

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
        elif path == "/api/health":
            self._send_json({"status": "ok", "busy": self.server.manager.snapshot().get("status") in {"queued", "running"}})
        elif path == "/api/examples":
            payload = {
                kind: [{**item, "url": f"/examples/{item['file']}"} for item in items]
                for kind, items in EXAMPLES.items()
            }
            self._send_json(payload)
        elif path == "/api/jobs/current":
            self._send_json(self.server.manager.snapshot())
        elif path == "/api/result":
            result = self.server.manager.result()
            if result is None:
                self._send_json({"error": "No completed render is available."}, HTTPStatus.NOT_FOUND)
            else:
                data, name = result
                self._send_bytes(data, "video/mp4", {"Content-Disposition": f'attachment; filename="{name}"'})
        elif path.startswith("/examples/"):
            name = path.removeprefix("/examples/")
            allowed = {item["file"] for items in EXAMPLES.values() for item in items}
            if name not in allowed:
                self._send_json({"error": "Example not found."}, HTTPStatus.NOT_FOUND)
                return
            content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
            self._send_file(EXAMPLE_DIR / name, content_type)
        else:
            self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/render" and self.headers.get("Origin") not in (None, self.server.allow_origin):
            self._send_json({"error": "Origin does not match --allow-origin."}, HTTPStatus.FORBIDDEN)
            return
        if path not in {"/api/jobs", "/api/render"}:
            self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            fields = self._parse_multipart()
            inputs = self._validate_job(fields)
            if path == "/api/render":
                self._send_bytes(self.server.manager.render(inputs), "video/mp4")
                return
            job_id = self.server.manager.start(inputs)
            self._send_json({"id": job_id, "status": "queued"}, HTTPStatus.ACCEPTED)
        except BusyError as exc:
            log.warning("request rejected: %s", exc)
            self._send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except RequestError as exc:
            log.warning("request rejected: %s", exc)
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            log.exception("unexpected render request failure")
            self._send_json({"error": f"Internal server error: {type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _parse_multipart(self) -> dict[str, dict[str, Any]]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestError("Content-Length is required.")
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise RequestError("Content-Length must be an integer.") from exc
        if content_length <= 0:
            raise RequestError("The request body is empty.")
        if content_length > MAX_REQUEST_BYTES:
            raise RequestError("Upload is too large. The combined limit is 36 MB.")
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("multipart/form-data;"):
            raise RequestError("Content-Type must be multipart/form-data.")

        body = self.rfile.read(content_length)
        if len(body) != content_length:
            raise RequestError("The upload ended before Content-Length bytes were received.")
        message = BytesParser(policy=email_policy).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
        )
        if not message.is_multipart():
            raise RequestError("Malformed multipart upload.")

        fields: dict[str, dict[str, Any]] = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                raise RequestError(f"Form field {name!r} has no decodable content.")
            fields[name] = {
                "data": payload,
                "filename": part.get_filename(),
                "content_type": part.get_content_type(),
            }
        return fields

    def _validate_job(self, fields: dict[str, dict[str, Any]]) -> dict[str, Any]:
        face = self._input_or_example(fields, "face", "face_example", "faces", MAX_FACE_BYTES, FACE_SUFFIXES)
        audio = self._input_or_example(fields, "audio", "audio_example", "audio", MAX_AUDIO_BYTES, AUDIO_SUFFIXES)
        emotion = self._text(fields, "emotion")
        allowed_emotions = {"", "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt"}
        if emotion not in allowed_emotions:
            raise RequestError("Unknown emotion selection.")
        head_motion_text = self._text(fields, "head_motion")
        try:
            head_motion = float(head_motion_text) if head_motion_text else None
        except ValueError as exc:
            raise RequestError("Head motion must be a number.") from exc
        if head_motion is not None and not 0 <= head_motion <= 2:
            raise RequestError("Head motion must be between 0 and 2.")
        return {
            "face": face,
            "audio": audio,
            "emotion": emotion,
            "head_motion": head_motion,
            "gestures": self._text(fields, "gestures") == "auto",
        }

    def _input_or_example(
        self,
        fields: dict[str, dict[str, Any]],
        upload_name: str,
        example_name: str,
        example_kind: str,
        limit: int,
        allowed_suffixes: set[str],
    ) -> dict[str, Any]:
        upload = fields.get(upload_name)
        if upload and upload["data"] and upload.get("filename"):
            if len(upload["data"]) > limit:
                raise RequestError(f"{upload_name.title()} exceeds the {limit // (1024 * 1024)} MB limit.")
            suffix = Path(upload["filename"]).suffix.lower()
            if not suffix:
                suffix = MIME_SUFFIXES.get(upload["content_type"], "")
            if suffix not in allowed_suffixes:
                allowed = ", ".join(sorted(allowed_suffixes))
                raise RequestError(f"Unsupported {upload_name} format. Allowed extensions: {allowed}.")
            return {"data": upload["data"], "suffix": suffix}

        example_id = self._text(fields, example_name)
        match = next((item for item in EXAMPLES[example_kind] if item["id"] == example_id), None)
        if match is None:
            raise RequestError(f"Choose or upload a {upload_name}.")
        path = EXAMPLE_DIR / match["file"]
        return {"path": path, "suffix": path.suffix.lower()}

    @staticmethod
    def _text(fields: dict[str, dict[str, Any]], name: str) -> str:
        value = fields.get(name, {}).get("data", b"")
        try:
            return value.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise RequestError(f"Form field {name!r} is not valid UTF-8.") from exc

    def _send_file(self, path: Path, content_type: str) -> None:
        try:
            data = path.read_bytes()
        except OSError as exc:
            log.exception("failed to read web asset %s", path)
            self._send_json({"error": f"Web asset is unavailable: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._send_bytes(data, content_type)

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status=status)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        headers: dict[str, str] | None = None,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if urlsplit(self.path).path in {"/api/render", "/api/health"}:
            self.send_header("Vary", "Origin")
            if self.server.allow_origin and self.headers.get("Origin") == self.server.allow_origin:
                self.send_header("Access-Control-Allow-Origin", self.server.allow_origin)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        try:
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
            self.close_connection = True
            log.info("client disconnected before response delivery on %s: %s", urlsplit(self.path).path, exc)

    def log_message(self, format: str, *args: object) -> None:
        log.info("%s - %s", self.address_string(), format % args)


def create_server(host: str = "127.0.0.1", port: int = 8000, *, allow_origin: str | None = None) -> DemoServer:
    """Create, but do not start, a demo HTTP server."""
    return DemoServer((host, port), JobManager(), allow_origin)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local ampixa-talkinghead web demo.")
    parser.add_argument("--host", default="127.0.0.1", help="Address to bind (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--allow-origin", help="Exact browser origin allowed to read health and submit multipart renders")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the demo in the default browser")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        server = create_server(args.host, args.port, allow_origin=args.allow_origin)
    except OSError as exc:
        raise SystemExit(f"Could not bind to {args.host}:{args.port}: {exc}") from exc
    actual_host, actual_port = server.server_address[:2]
    browser_host = "127.0.0.1" if actual_host in {"0.0.0.0", "::"} else actual_host
    url = f"http://{browser_host}:{actual_port}/"
    log.info("web demo listening at %s", url)
    if not args.no_browser:
        try:
            opened = webbrowser.open(url)
        except webbrowser.Error as exc:
            log.warning("could not open a browser automatically: %s", exc)
        else:
            if not opened:
                log.warning("the browser did not confirm opening; visit %s", url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
