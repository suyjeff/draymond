"""Downloads: is a file only kept when all of it came?"""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import fetch


class Server(BaseHTTPRequestHandler):
    sent = []                                                               # how many of the 3,000,000 bytes each answer holds

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "3000000")
        self.end_headers()
        self.wfile.write(b"x" * self.sent.pop(0))

    def log_message(self, *a):
        pass


@pytest.fixture
def url(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/box.csv"
    server.shutdown()


def test_a_download_that_was_cut_short_is_tried_again(url, tmp_path):
    Server.sent = [1_500_000, 3_000_000]
    fetch.get(url, tmp_path / "box.csv")
    assert (tmp_path / "box.csv").stat().st_size == 3_000_000 and not Server.sent


def test_one_that_never_comes_whole_leaves_the_old_file(url, tmp_path):
    (tmp_path / "box.csv").write_text("old")
    Server.sent = [1_500_000] * 4
    with pytest.raises(OSError, match="cut short"):
        fetch.again(url, tmp_path / "box.csv")
    assert (tmp_path / "box.csv").read_text() == "old"
