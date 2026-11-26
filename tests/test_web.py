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
