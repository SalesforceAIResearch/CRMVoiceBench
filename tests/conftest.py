"""The public test suite is offline; fixtures may only mock provider traffic."""

import socket

import pytest


@pytest.fixture(autouse=True)
def disable_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Public offline tests must not call external services")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
