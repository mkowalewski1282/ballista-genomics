"""Flight receivers for the tests of result mode stream (`bench_client --stream-to`).

`bench_client --result-mode stream-* --stream-to URL --stream-token HEX` sends the query with an
external receiver: every task of the last stage opens one `do_put` to URL with the descriptor path
`[token as 16 hex digits, stream id]` (the stream id names the task attempt and the partition
within the task) and ends a complete stream with a message that carries only `STREAM_END_MARKER`
as its `app_metadata` (src/flight_stream.rs of genomics-interval-kernels).

A pyarrow Flight server serves from its construction; `shutdown()` stops it.
"""

from __future__ import annotations

import os
import sys
import threading

import pyarrow.flight as flight

STREAM_END_MARKER = b"ballista-genomics:end-of-stream"


class CountingReceiver(flight.FlightServerBase):
    """Accepts the streams of one token and counts their rows; a stream with another token, a
    second stream with the same id and a stream without its end marker are refused and recorded."""

    def __init__(self, token: int):
        super().__init__("grpc://127.0.0.1:0")
        self.token = token
        self.rows = 0
        self.streams: set[str] = set()
        self.errors: list[str] = []
        self._lock = threading.Lock()

    @property
    def url(self) -> str:
        return f"grpc://127.0.0.1:{self.port}"

    def _refuse(self, message: str) -> None:
        with self._lock:
            self.errors.append(message)
        raise flight.FlightServerError(message)

    def do_put(self, context, descriptor, reader, writer):
        token, stream = (part.decode() for part in descriptor.path)
        if int(token, 16) != self.token:
            self._refuse(f"foreign token {token}")
        with self._lock:
            duplicate = stream in self.streams
            self.streams.add(stream)
        if duplicate:
            self._refuse(f"duplicate stream {stream}")
        rows, ended = 0, False
        for chunk in reader:
            if chunk.data is not None:
                rows += chunk.data.num_rows
            elif chunk.app_metadata is not None and chunk.app_metadata.to_pybytes() == STREAM_END_MARKER:
                ended = True
        if not ended:
            self._refuse(f"stream {stream} ended without its end marker")
        with self._lock:
            self.rows += rows


class FailingReceiver(flight.FlightServerBase):
    """Breaks every stream after its first message."""

    def __init__(self):
        super().__init__("grpc://127.0.0.1:0")

    @property
    def url(self) -> str:
        return f"grpc://127.0.0.1:{self.port}"

    def do_put(self, context, descriptor, reader, writer):
        try:
            reader.read_chunk()
        finally:
            raise flight.FlightServerError("the receiver closed the stream")


class DyingReceiver(flight.FlightServerBase):
    """Kills its own process after the first message of a stream: the connection breaks without
    a gRPC error, as when the runner is killed."""

    def __init__(self):
        super().__init__("grpc://127.0.0.1:0")

    def do_put(self, context, descriptor, reader, writer):
        reader.read_chunk()
        os._exit(9)


if __name__ == "__main__":
    # `python -m tests.support.flight_receivers dying`: prints the port, serves until it dies.
    if sys.argv[1:] != ["dying"]:
        sys.exit("usage: python -m tests.support.flight_receivers dying")
    server = DyingReceiver()
    print(server.port, flush=True)
    server.serve()
