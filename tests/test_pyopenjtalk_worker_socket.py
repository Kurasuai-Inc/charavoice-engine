import logging
import traceback
from unittest.mock import Mock

import pytest

from charavoice_engine.nlp.japanese import pyopenjtalk_worker
from charavoice_engine.nlp.japanese.pyopenjtalk_worker import worker_client, worker_server
from charavoice_engine.nlp.japanese.pyopenjtalk_worker.worker_client import WorkerClient
from charavoice_engine.nlp.japanese.pyopenjtalk_worker.worker_common import ConnectionClosedException, RequestType
from charavoice_engine.nlp.japanese.pyopenjtalk_worker.worker_server import WorkerServer

_MARKER = "作業子秘匿試験・梅三七四"


def test_worker_client_defaults_to_loopback(monkeypatch) -> None:
    addresses = []

    class FakeSocket:
        def settimeout(self, timeout):
            pass

        def connect(self, address):
            addresses.append(address)
            raise OSError("stop before real network access")

    monkeypatch.setattr(worker_client.socket, "socket", lambda *_args, **_kwargs: FakeSocket())

    with pytest.raises(OSError):
        WorkerClient(12345)

    assert addresses == [("127.0.0.1", 12345)]


def test_worker_processing_error_exits_before_sending_a_response(monkeypatch, caplog):
    listener = Mock()
    client = Mock()
    listener.accept.return_value = (client, None)
    monkeypatch.setattr(worker_server.socket, "socket", lambda *_: listener)
    listener.__enter__ = Mock(return_value=listener)
    listener.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(worker_server.select, "select", Mock(side_effect=[([listener], [], []), ([client], [], [])]))
    request = {"request-type": RequestType.PYOPENJTALK, "func": "run_frontend", "args": [_MARKER], "kwargs": {}}
    monkeypatch.setattr(worker_server, "receive_data", Mock(return_value=request))
    send = Mock()
    monkeypatch.setattr(worker_server, "send_data", send)
    monkeypatch.setitem(worker_server.PYOPENJTALK_FUNC_DICT, "run_frontend", Mock(side_effect=ValueError(_MARKER)))

    with pytest.raises(RuntimeError, match=r"^g2p_worker_failed$") as caught:
        WorkerServer().start_server(12345)

    send.assert_not_called()
    assert caught.value.__context__ is None
    assert _MARKER not in "".join(traceback.format_exception(caught.value))
    assert _MARKER not in caplog.text
    assert "stage=openjtalk code=g2p_worker_failed" in caplog.text


def test_worker_client_failed_response_does_not_expose_either_payload(monkeypatch, caplog):
    monkeypatch.setattr(worker_client.socket, "socket", Mock())
    monkeypatch.setattr(worker_client, "send_data", Mock())
    monkeypatch.setattr(worker_client, "receive_data", Mock(return_value={"success": False, "reason": _MARKER}))
    caplog.set_level(logging.DEBUG)
    with WorkerClient(12345) as client, pytest.raises(RuntimeError, match=r"^g2p_worker_failed$") as caught:
        client.dispatch_pyopenjtalk("run_frontend", _MARKER)
    assert _MARKER not in "".join(traceback.format_exception(caught.value))
    assert _MARKER not in caplog.text


@pytest.mark.parametrize("retry_fails", [False, True])
def test_worker_disconnection_restarts_once_and_retries(monkeypatch, caplog, retry_fails):
    original = Mock()
    original.dispatch_pyopenjtalk.side_effect = ConnectionClosedException(_MARKER)
    original.status.side_effect = ConnectionClosedException(_MARKER)
    replacement = Mock()
    replacement.dispatch_pyopenjtalk.return_value = []
    if retry_fails:
        replacement.dispatch_pyopenjtalk.side_effect = ConnectionClosedException()

    def initialize():
        assert pyopenjtalk_worker.WORKER_CLIENT is None
        pyopenjtalk_worker.WORKER_CLIENT = replacement

    restart = Mock(side_effect=initialize)
    monkeypatch.setattr(pyopenjtalk_worker, "WORKER_CLIENT", original)
    monkeypatch.setattr(pyopenjtalk_worker, "initialize_worker", restart)
    caplog.set_level(logging.DEBUG)
    if retry_fails:
        with pytest.raises(ConnectionClosedException):
            pyopenjtalk_worker.run_frontend(_MARKER)
    else:
        assert pyopenjtalk_worker.run_frontend(_MARKER) == []
    original.close.assert_called_once_with()
    restart.assert_called_once_with()
    original.dispatch_pyopenjtalk.assert_called_once_with("run_frontend", _MARKER)
    replacement.dispatch_pyopenjtalk.assert_called_once_with("run_frontend", _MARKER)
    assert "stage=openjtalk code=g2p_worker_connection_failed" in caplog.text
    assert "stage=openjtalk code=g2p_worker_shutdown_failed" in caplog.text
    assert _MARKER not in caplog.text


def test_worker_server_defaults_to_loopback_bind(monkeypatch) -> None:
    addresses = []

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            pass

        def setsockopt(self, *_args):
            pass

        def bind(self, address):
            addresses.append(address)

        def listen(self):
            raise RuntimeError("stop before real network access")

    monkeypatch.setattr(worker_server.socket, "socket", lambda *_args, **_kwargs: FakeSocket())

    with pytest.raises(RuntimeError, match="stop before real network access"):
        WorkerServer().start_server(port=12345)

    assert addresses == [("127.0.0.1", 12345)]
