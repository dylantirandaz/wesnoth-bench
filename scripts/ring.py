"""Ring the spectators' doorbell: publish the spectator branch's newest commit to an MQTT topic.

  python scripts/ring.py mqtt://broker.hivemq.com:1883/wesnoth-bench/TOPIC COMMIT_SHA

The message is retained, so a viewer that opens later gets the newest commit as soon as it subscribes.
MQTT 3.1.1 by hand (connect, publish, disconnect) so CI needs nothing installed. The topic is public:
it only ever carries a commit hash, and the viewer only fetches that commit from this repository.
"""
import os, re, socket, ssl, sys, urllib.parse


def string(s: str) -> bytes:
    b = s.encode()
    return len(b).to_bytes(2, "big") + b


def packet(kind: int, body: bytes) -> bytes:
    n, size = len(body), bytearray()
    while True:
        digit, n = n % 128, n // 128
        size.append(digit | (0x80 if n else 0))
        if not n:
            return bytes([kind]) + bytes(size) + body


def ring(url: str, sha: str, timeout: float = 5.0):
    u = urllib.parse.urlparse(url)
    topic = u.path.lstrip("/")
    if u.scheme not in ("mqtt", "mqtts") or not topic or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("usage: ring.py mqtt[s]://host[:port]/topic <40-hex commit>")
    sock = socket.create_connection((u.hostname, u.port or (8883 if u.scheme == "mqtts" else 1883)), timeout=timeout)
    if u.scheme == "mqtts":
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=u.hostname)
    with sock:
        client = "wb-ring-" + os.urandom(4).hex()
        sock.sendall(packet(0x10, string("MQTT") + bytes([4, 0x02, 0, 30]) + string(client)))   # CONNECT, clean
        ack = sock.recv(4)
        if len(ack) < 4 or ack[0] != 0x20 or ack[3] != 0:
            raise ConnectionError(f"broker refused the connection: {ack!r}")
        sock.sendall(packet(0x31, string(topic) + sha.encode()))     # PUBLISH, QoS 0, retained
        sock.sendall(bytes([0xE0, 0]))                                # DISCONNECT


if __name__ == "__main__":
    ring(sys.argv[1], sys.argv[2])
