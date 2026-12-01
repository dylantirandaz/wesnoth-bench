"""Check the spectators' doorbell end to end against a real broker, the way the viewer uses it.

  python scripts/bell_check.py wss://broker.hivemq.com:8884/mqtt mqtt://broker.hivemq.com:1883 TOPIC

Subscribes over secure WebSockets (as browsers do), rings over plain MQTT (as CI does), and checks the ring
arrives, and that a viewer arriving later gets the retained commit at once. Needs `pip install websockets`.
"""
import asyncio, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import websockets
from ring import packet, ring, string


async def listen(url, topic, want, timeout=10.0):
    async with websockets.connect(url, subprotocols=["mqtt"]) as ws:
        await ws.send(packet(0x10, string("MQTT") + bytes([4, 0x02, 0, 60]) + string("wb-check-" + os.urandom(4).hex())))
        await ws.send(packet(0x82, bytes([0, 1]) + string(topic) + bytes([0])))
        buf, end = b"", time.time() + timeout
        while time.time() < end:
            try:
                buf += await asyncio.wait_for(ws.recv(), end - time.time())
            except asyncio.TimeoutError:
                break
            while len(buf) >= 2:
                n, mul, i = 0, 1, 1
                while i < len(buf) and i < 5:
                    n += (buf[i] & 127) * mul; mul *= 128
                    if not buf[i] & 128:
                        break
                    i += 1
                if len(buf) < i + 1 + n:
                    break
                kind, body, buf = buf[0], buf[i + 1:i + 1 + n], buf[i + 1 + n:]
                if kind & 0xF0 == 0x30:
                    at = 2 + int.from_bytes(body[:2], "big") + (2 if kind & 0x06 else 0)
                    msg = body[at:].decode()
                    if msg == want:
                        return True
        return False


async def main(wss, mqtt, topic):
    sha = os.urandom(20).hex()
    waiting = asyncio.create_task(listen(wss, topic, sha))
    await asyncio.sleep(2)
    t = time.time(); ring(f"{mqtt}/{topic}", sha)
    live = await waiting
    print(f"live ring over {wss}: {'arrived' if live else 'MISSING'} ({time.time() - t:.2f}s)")
    late = await listen(wss, topic, sha, timeout=5)
    print(f"retained ring for a viewer arriving later: {'arrived' if late else 'MISSING'}")
    return live and late


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(main(*sys.argv[1:4])) else 1)
