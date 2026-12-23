"""A refusal sent before the request's body was read."""
import os
import socket


def finish_early_reply(connection: socket.socket) -> None:
    """Let the client read a reply that closes the connection while its body is still arriving. Winsock can reset such a
    connection and lose the reply: send EOF first, then discard at most one buffer without parsing it."""
    if os.name != "nt":
        return
    try:
        connection.shutdown(socket.SHUT_WR)
        connection.settimeout(0.05)
        connection.recv(65536)
    except OSError:
        pass
