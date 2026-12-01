"""Use Linux abstract Unix sockets for tensor IPC on the CPFS workspace."""

from __future__ import annotations

import multiprocessing.connection as connection
import multiprocessing.util as util
import os
import sys
import uuid

stdlib_arbitrary_address = connection.arbitrary_address


def abstract_socket_address(family: str):
    if family == "AF_UNIX":
        return f"\0fast-jepa-{os.getpid()}-{uuid.uuid4().hex}".encode("ascii")
    return stdlib_arbitrary_address(family)


def configure_linux_abstract_sockets() -> None:
    if (
        sys.platform != "linux"
        or sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 10)
    ):
        raise RuntimeError("Forklift tensor IPC requires Linux Python 3.10")
    if not util.abstract_sockets_supported:
        raise RuntimeError("Linux abstract Unix sockets are required for CPFS tensor IPC")
    current = connection.arbitrary_address
    if current is abstract_socket_address:
        return
    if current is not stdlib_arbitrary_address:
        raise RuntimeError("multiprocessing arbitrary_address was already replaced")
    if current.__module__ != "multiprocessing.connection":
        raise RuntimeError("Expected the standard Python multiprocessing address factory")
    connection.arbitrary_address = abstract_socket_address
