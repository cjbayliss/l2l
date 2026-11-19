# SPDX-License-Identifier: CC0-1.0

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self, final, override

type HttpResponder = Callable[
    [bytes, dict[str, str]], tuple[int, tuple[tuple[str, str], ...], bytes]
]
type JsonReply = tuple[int, tuple[tuple[str, str], ...], bytes]


@final
@dataclass(frozen=True, slots=True)
class ReceivedRequest:
    path: str
    body: bytes
    headers: Mapping[str, str]

    def payload(self) -> dict[str, object]:
        return dict(json.loads(self.body))


def json_reply(payload: object, status: int = 200) -> JsonReply:
    return (status, (), json.dumps(payload).encode("utf-8"))


def raw_reply(status: int, body: bytes) -> JsonReply:
    return (status, (), body)


@final
class LocalEndpoint:
    def __init__(self, responder: HttpResponder) -> None:
        endpoint = self

        # BaseHTTPRequestHandler is http.server's mandated extension point:
        # serving a local endpoint requires subclassing it, and the subclass
        # only adapts the raw request into the responder protocol.
        @final
        class RecordingHandler(BaseHTTPRequestHandler):
            @override
            def log_message(self, format: str, *args: object) -> None:
                return None

            def do_POST(self) -> None:
                match self.headers.get("Content-Length"):
                    case str() as raw_length if raw_length.isdecimal():
                        body = self.rfile.read(int(raw_length))
                    case _:
                        # A missing or malformed Content-Length is corruption
                        # from the code under test, not an empty request:
                        # reject it instead of silently reading zero bytes.
                        self.send_error(HTTPStatus.LENGTH_REQUIRED)
                        return
                headers = dict(self.headers.items())
                endpoint.requests.append(ReceivedRequest(self.path, body, headers))
                status, reply_headers, payload = responder(body, headers)
                self.send_response(status)
                for name, value in reply_headers:
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.requests: list[ReceivedRequest] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), RecordingHandler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}/v1"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def local_endpoint(responder: HttpResponder) -> LocalEndpoint:
    return LocalEndpoint(responder)
