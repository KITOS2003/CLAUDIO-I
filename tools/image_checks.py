"""Decodes a PNG with zlib and checks it, optionally against its pixels (width * height * 4 bytes, RGB and padding):
image_checks.py IMAGE.png [PIXELS]. Used by editor_checks.sh and image_checks.sh."""
import struct, sys, zlib
data = open(sys.argv[1], "rb").read()
assert data[:8] == b"\x89PNG\r\n\x1a\n"
position, chunks = 8, {}
while position < len(data):
    size, name = struct.unpack(">I4s", data[position:position + 8])
    content = data[position + 8:position + 8 + size]
    assert struct.unpack(">I", data[position + 8 + size:position + 12 + size])[0] == zlib.crc32(name + content), "wrong checksum"
    chunks[name] = content
    position += 12 + size
width, height, bits, color = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
assert (bits, color) == (8, 2) and b"IEND" in chunks
rows = zlib.decompress(chunks[b"IDAT"])
assert len(rows) == height * (3 * width + 1), "wrong size"
above, pixels = bytes(3 * width), bytearray()
for y in range(height):
    filter, *row = rows[y * (3 * width + 1):(y + 1) * (3 * width + 1)]
    for i in range(3 * width):
        row[i] = (row[i] + (0 if filter == 0 else (row[i - 3] if i >= 3 else 0) if filter == 1 else above[i])) & 255
    above = bytes(row)
    pixels += above
if len(sys.argv) > 2:
    expected = open(sys.argv[2], "rb").read()
    assert all(pixels[c::3] == expected[c::4] for c in range(3)), "different pixels"
else:
    assert len(set(zip(*[iter(pixels)] * 3))) > 50, "the image is empty"
print(f"ok     {width} x {height} image, {len(data)} bytes, {100 * len(data) / len(rows):.0f}% of its size")
