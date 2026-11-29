"""Smoke tests for the dependency-free web server."""

import json
import threading
from urllib.request import urlopen

from ampixa_talkinghead.web import create_server


def test_health_endpoint():
    server = create_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        with urlopen(f"http://{host}:{port}/api/health", timeout=3) as response:
            assert response.status == 200
            assert json.load(response) == {"status": "ok", "busy": False}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


def test_render_http_contract(monkeypatch):
    from http.client import HTTPConnection
    from ampixa_talkinghead.web.server import BusyError

    origin = "http://127.0.0.1:8000"
    server = create_server(port=0, allow_origin=origin)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    conn = HTTPConnection(*server.server_address, timeout=3)
    body = b"".join(
        b"--demo\r\nContent-Disposition: form-data; name=\"" + name + b"\"; filename=\"" +
        filename + b"\"\r\n\r\n" + value + b"\r\n"
        for name, filename, value in [(b"face", b"face.jpg", b"photo"), (b"audio", b"tts.wav", b"sound")]
    ) + b"--demo--\r\n"
    headers = {"Content-Type": "multipart/form-data; boundary=demo", "Origin": origin}

    def render(inputs):
        assert inputs["face"]["data"] == b"photo"
        assert inputs["audio"]["data"] == b"sound"
        return b"video from this request"

    def busy(inputs):
        raise BusyError("Already rendering")

    try:
        monkeypatch.setattr(server.manager, "render", render)
        conn.request("POST", "/api/render", body, headers)
        res = conn.getresponse()
        assert (res.status, res.getheader("Content-Type"), res.getheader("Access-Control-Allow-Origin")) == (
            200, "video/mp4", origin)
        assert res.read() == b"video from this request"
        monkeypatch.setattr(server.manager, "render", busy)
        for status, sent_headers, payload in [
            (409, headers, body), (400, headers, b"bad"), (403, {**headers, "Origin": "http://elsewhere"}, body)
        ]:
            conn.request("POST", "/api/render", payload, sent_headers)
            res = conn.getresponse()
            assert res.status == status
            assert json.load(res)["error"]
            if status == 403:
                assert res.getheader("Access-Control-Allow-Origin") is None
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_disconnected_client_receives_no_second_response(caplog):
    import logging
    from unittest.mock import Mock
    from ampixa_talkinghead.web.server import DemoHandler

    handler = Mock(path="/api/render")
    handler.wfile.write.side_effect = BrokenPipeError("client stopped playback")
    with caplog.at_level(logging.INFO):
        DemoHandler._send_bytes(handler, b"clip", "video/mp4")
    assert handler.close_connection is True
    handler.send_response.assert_called_once()
    assert "client disconnected before response delivery" in caplog.text
