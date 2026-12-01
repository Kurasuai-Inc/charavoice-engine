from __future__ import annotations

import socket
import threading
from typing import Any, cast

from charavoice_engine.nlp.japanese.pyopenjtalk_worker.worker_common import (
    WORKER_HOST,
    RequestType,
    receive_data,
    send_data,
)


class WorkerClient:
    """pyopenjtalk worker client"""

    def __init__(self, port: int, host: str = WORKER_HOST) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # timeout: 60 seconds
        sock.settimeout(60)
        sock.connect((host, port))
        self.sock = sock
        self._lock = threading.Lock()

    def __enter__(self) -> WorkerClient:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        self.sock.close()

    def dispatch_pyopenjtalk(self, func: str, *args: Any, **kwargs: Any) -> Any:
        data = {
            "request-type": RequestType.PYOPENJTALK,
            "func": func,
            "args": args,
            "kwargs": kwargs,
        }
        with self._lock:
            send_data(self.sock, data)
            response = receive_data(self.sock)
        if not response.get("success"):
            raise RuntimeError("g2p_worker_failed")
        return response.get("return")

    def status(self) -> int:
        data = {"request-type": RequestType.STATUS}
        send_data(self.sock, data)
        response = receive_data(self.sock)
        return cast(int, response.get("client-count"))

    def quit_server(self) -> None:
        data = {"request-type": RequestType.QUIT_SERVER}
        send_data(self.sock, data)
        receive_data(self.sock)
