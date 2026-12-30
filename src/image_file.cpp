#include "image_file.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct BitWriter {
    uint8_t* bytes;
    size_t byte_count;
    uint64_t bits;
    int bit_count;
};

static void writeBits(BitWriter* writer, uint32_t value, int count) {
    writer->bits |= (uint64_t)value << writer->bit_count;
    writer->bit_count += count;
    while (writer->bit_count >= 8) {
        writer->bytes[writer->byte_count++] = (uint8_t)writer->bits;
        writer->bits >>= 8;
        writer->bit_count -= 8;
    }
}

// Letters and lengths of the fixed Huffman code of deflate. Codes are written from their highest bit.
static void writeSymbol(BitWriter* writer, int symbol) {
    int code, count;
    if (symbol < 144) code = 0x30 + symbol, count = 8;
    else if (symbol < 256) code = 0x190 + symbol - 144, count = 9;
    else if (symbol < 280) code = symbol - 256, count = 7;
    else code = 0xc0 + symbol - 280, count = 8;
    uint32_t reversed = 0;
    for (int i = 0; i < count; i++) reversed |= (uint32_t)(code >> i & 1) << (count - 1 - i);
    writeBits(writer, reversed, count);
}

bool imageFileSave(const char* path, const uint8_t* pixels, int bytes_per_row, int width, int height, bool is_bgr, MemoryArena* scratch) {
    const size_t scratch_start = scratch->used;
    const size_t row_size = 3 * (size_t)width + 1, data_size = row_size * height;

    // Each row starts with the number of its filter, the one that leaves the smallest differences:
    // none, with the pixel at the left or with the one above
    uint8_t* data = memoryArenaPushArrayUncleared<uint8_t>(scratch, data_size);
    {
        uint8_t* rows = memoryArenaPushArray<uint8_t>(scratch, 2 * (3 * (size_t)width + 3)); // with an empty pixel at the left
        uint8_t* row = rows + 3;
        uint8_t* above = rows + 3 * (size_t)width + 6;
        for (int y = 0; y < height; y++) {
            const uint8_t* source = pixels + (size_t)y * bytes_per_row;
            for (int x = 0; x < width; x++) {
                row[3 * x] = source[4 * x + (is_bgr ? 2 : 0)];
                row[3 * x + 1] = source[4 * x + 1];
                row[3 * x + 2] = source[4 * x + (is_bgr ? 0 : 2)];
            }
            int64_t sums[3] = {};
            for (int i = 0; i < 3 * width; i++) {
                sums[0] += abs((int8_t)row[i]);
                sums[1] += abs((int8_t)(row[i] - row[i - 3]));
                sums[2] += abs((int8_t)(row[i] - above[i]));
            }
            const int filter = sums[1] < sums[0] ? (sums[2] < sums[1] ? 2 : 1) : (sums[2] < sums[0] ? 2 : 0);
            uint8_t* result = data + y * row_size;
            *result++ = (uint8_t)filter;
            for (int i = 0; i < 3 * width; i++) result[i] = (uint8_t)(row[i] - (filter == 1 ? row[i - 3] : filter == 2 ? above[i] : 0));
            uint8_t* swapped = row;
            row = above;
            above = swapped;
        }
    }

    // Deflate in a single block. A repeated piece is found with the last position of its first 4 bytes
    BitWriter writer = {memoryArenaPushArrayUncleared<uint8_t>(scratch, data_size + data_size / 4 + 1024), 0, 0, 0};
    {
        writeBits(&writer, 0x0178, 16); // zlib header, for a window of 32 KB
        writeBits(&writer, 1, 1);
        writeBits(&writer, 1, 2);
        const int hash_bits = 15;
        size_t* last_positions = memoryArenaPushArray<size_t>(scratch, (size_t)1 << hash_bits); // plus 1
        size_t position = 0;
        while (position < data_size) {
            size_t length = 0, distance = 0;
            if (position + 4 <= data_size) {
                uint32_t start;
                memcpy(&start, data + position, 4);
                size_t* last = &last_positions[start * 2654435761u >> (32 - hash_bits)];
                if (*last > 0 && position - (*last - 1) <= 32768) {
                    const uint8_t* previous = data + *last - 1;
                    distance = position - (*last - 1);
                    while (length < 258 && position + length < data_size && previous[length] == data[position + length]) length++;
                }
                *last = position + 1;
            }
            if (length < 4) {
                writeSymbol(&writer, data[position++]);
                continue;
            }
            position += length;
            // Both have a symbol for each interval, whose size is a power of two, and the position in it
            if (length == 258) {
                writeSymbol(&writer, 285);
            } else {
                int extra_bits = 0;
                while (((length - 3) >> extra_bits) >= 8) extra_bits++;
                writeSymbol(&writer, 257 + 4 * extra_bits + (int)((length - 3) >> extra_bits));
                writeBits(&writer, (uint32_t)(length - 3) & ((1u << extra_bits) - 1), extra_bits);
            }
            int extra_bits = 0;
            while (((distance - 1) >> extra_bits) >= 4) extra_bits++;
            const int code = 2 * extra_bits + (int)((distance - 1) >> extra_bits);
            uint32_t reversed = 0;
            for (int i = 0; i < 5; i++) reversed |= (uint32_t)(code >> i & 1) << (4 - i);
            writeBits(&writer, reversed, 5);
            writeBits(&writer, (uint32_t)(distance - 1) & ((1u << extra_bits) - 1), extra_bits);
        }
        writeSymbol(&writer, 256);
        writeBits(&writer, 0, (8 - writer.bit_count) & 7);
        uint32_t low = 1, high = 0;
        for (size_t i = 0; i < data_size; i++) {
            low = (low + data[i]) % 65521;
            high = (high + low) % 65521;
        }
        const uint32_t checksum = high << 16 | low;
        for (int i = 3; i >= 0; i--) writeBits(&writer, checksum >> (8 * i) & 255, 8);
    }

    FILE* file = fopen(path, "wb");
    if (!file) {
        scratch->used = scratch_start;
        return false;
    }
    fwrite("\x89PNG\r\n\x1a\n", 1, 8, file);
    uint32_t crc_table[256];
    for (uint32_t i = 0; i < 256; i++) {
        crc_table[i] = i;
        for (int j = 0; j < 8; j++) crc_table[i] = crc_table[i] >> 1 ^ (crc_table[i] & 1 ? 0xedb88320u : 0);
    }
    uint8_t header[13] = {};
    for (int i = 0; i < 4; i++) {
        header[i] = (uint8_t)(width >> (24 - 8 * i));
        header[4 + i] = (uint8_t)(height >> (24 - 8 * i));
    }
    header[8] = 8; // bits in each channel
    header[9] = 2; // red, green and blue
    const char* const names[3] = {"IHDR", "IDAT", "IEND"};
    const uint8_t* const contents[3] = {header, writer.bytes, header};
    const size_t sizes[3] = {sizeof(header), writer.byte_count, 0};
    for (int i = 0; i < 3; i++) {
        uint32_t crc = 0xffffffffu;
        for (int j = 0; j < 4; j++) crc = crc_table[(crc ^ (uint8_t)names[i][j]) & 255] ^ crc >> 8;
        for (size_t j = 0; j < sizes[i]; j++) crc = crc_table[(crc ^ contents[i][j]) & 255] ^ crc >> 8;
        crc = ~crc;
        const uint8_t size_bytes[4] = {(uint8_t)(sizes[i] >> 24), (uint8_t)(sizes[i] >> 16), (uint8_t)(sizes[i] >> 8), (uint8_t)sizes[i]};
        const uint8_t crc_bytes[4] = {(uint8_t)(crc >> 24), (uint8_t)(crc >> 16), (uint8_t)(crc >> 8), (uint8_t)crc};
        fwrite(size_bytes, 1, 4, file);
        fwrite(names[i], 1, 4, file);
        fwrite(contents[i], 1, sizes[i], file);
        fwrite(crc_bytes, 1, 4, file);
    }
    const bool is_written = !ferror(file);
    scratch->used = scratch_start;
    return fclose(file) == 0 && is_written;
}
