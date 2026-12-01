from __future__ import annotations

import functools
import logging
import select
import socket
import time
from typing import Any, cast

import pyopenjtalk

from charavoice_engine.nlp.japanese.pyopenjtalk_worker.worker_common import (
    WORKER_HOST,
    ConnectionClosedException,
    RequestType,
    receive_data,
    send_data,
)

logger = logging.getLogger(__name__)


# To make it as fast as possible
# Probably faster than calling getattr every time
PYOPENJTALK_FUNC_DICT = {
    "run_frontend": functools.partial(pyopenjtalk.run_frontend, use_vanilla=True),
    "make_label": pyopenjtalk.make_label,
}


class WorkerServer:
    """pyopenjtalk worker server"""

    def __init__(self) -> None:
        self.client_count: int = 0
        self.quit: bool = False

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        request_type = None
        try:
            request_type = RequestType(cast(int, request.get("request-type")))
        except Exception:
            return {
                "success": False,
                "reason": "request-type is invalid",
            }

        response: dict[str, Any] = {}
        if request_type:
            if request_type == RequestType.STATUS:
                response = {
                    "success": True,
                    "client-count": self.client_count,
                }
            elif request_type == RequestType.QUIT_SERVER:
                self.quit = True
                response = {"success": True}
            elif request_type == RequestType.PYOPENJTALK:
                try:
                    func_name = request.get("func")
                    assert isinstance(func_name, str)
                    func = PYOPENJTALK_FUNC_DICT[func_name]
                    args = request.get("args")
                    kwargs = request.get("kwargs")
                    assert isinstance(args, list)
                    assert isinstance(kwargs, dict)
                    ret = func(*args, **kwargs)
                except Exception:
                    logger.warning("stage=openjtalk code=g2p_worker_failed")
                else:
                    return {"success": True, "return": ret}
                # Terminate the worker so the existing connection recovery retries once.
                raise RuntimeError("g2p_worker_failed")
            else:
                # NOT REACHED
                response = request

        return response

    def start_server(self, port: int, host: str = WORKER_HOST, no_client_timeout: int = 120) -> None:
        logger.info("start pyopenjtalk worker server")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((host, port))
            server_socket.listen()
            sockets = [server_socket]
            no_client_since = time.time()
            while True:
                if self.client_count == 0:
                    if no_client_since is None:
                        no_client_since = time.time()
                    elif (time.time() - no_client_since) > no_client_timeout:
                        logger.info("quit because there is no client")
                        return
                else:
                    no_client_since = None

                ready_sockets, _, _ = select.select(sockets, [], [], 0.1)
                for sock in ready_sockets:
                    if sock is server_socket:
                        logger.info("new client connected")
                        client_socket, _ = server_socket.accept()
                        sockets.append(client_socket)
                        self.client_count += 1
                    else:
                        # client
                        try:
                            request = receive_data(sock)
                        except Exception as e:
                            sock.close()
                            sockets.remove(sock)
                            self.client_count -= 1
                            # unexpected disconnections
                            if not isinstance(e, ConnectionClosedException):
                                logger.error("stage=openjtalk code=g2p_worker_receive_failed")

                            logger.info("close connection")
                            continue

                        response = self.handle_request(request)
                        try:
                            send_data(sock, response)
                            logger.debug("server sent response successfully")
                        except Exception:
                            logger.warning("stage=openjtalk code=g2p_worker_send_failed")
                        if self.quit:
                            logger.info("quit pyopenjtalk worker server")
                            return
