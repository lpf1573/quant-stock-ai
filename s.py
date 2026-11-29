import struct

MAGIC = 0xB001

def encode_message(msg_type: int, text: str) -> bytes:
    payload = text.encode("utf-8")
    header = struct.pack("!HBBH", MAGIC, 1, msg_type, len(payload))
    return header + payload

def decode_message(data: bytes):
    magic, version, msg_type, length = struct.unpack("!HBBH", data[:6])
    payload = data[6:6+length]
    return {
        "magic": hex(magic),
        "version": version,
        "type": msg_type,
        "payload": payload.decode("utf-8")
    }

packet = encode_message(2, "hello")
print(packet.hex(" "))
print(decode_message(packet))