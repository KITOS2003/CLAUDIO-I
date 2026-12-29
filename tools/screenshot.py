"""Converts a capture with the interface to PNG: screenshot.py CAPTURE IMAGE.png. Used by screenshot.sh."""
import struct, sys, zlib
with open(sys.argv[1], "rb") as file:
    width, height, *_, format = map(int, file.readline().split())
    pixels = file.read()
rgb = bytearray(width * height * 3)
is_bgr = format in (44, 50)
for channel in range(3): rgb[channel::3] = pixels[2 - channel if is_bgr else channel::4]
rows = b"".join(b"\0" + rgb[y * width * 3:(y + 1) * width * 3] for y in range(height))
chunk = lambda name, data: struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
with open(sys.argv[2], "wb") as file:
    file.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
