// Writes images of several kinds and their pixels, for image_checks.sh.
#include "../src/base.cpp"
#include "../src/image_file.cpp"
#include "../src/memory_arena.cpp"

#include <math.h>

int main(int, char** arguments) {
    MemoryArena arena = memoryArenaCreateFromSystem(64 * 1024 * 1024);
    const int sizes[][2] = {{1, 1}, {3, 2}, {301, 200}, {301, 200}, {301, 200}, {640, 400}};
    uint32_t random = 1;
    for (int test = 0; test < 6; test++) {
        const int width = sizes[test][0], height = sizes[test][1];
        const size_t start = arena.used;
        uint8_t* pixels = memoryArenaPushArray<uint8_t>(&arena, 4 * (size_t)width * height);
        for (int i = 0; i < 4 * width * height; i++) {
            random ^= random << 13; random ^= random >> 17; random ^= random << 5;
            const int x = i / 4 % width, y = i / 4 / width;
            // Noise, a single color, noise that repeats far away, and something smooth
            pixels[i] = (uint8_t)(test < 3 ? random >> 8 : test == 3 ? 77 : test == 4 ? (x * 7919 + (y % 27) * 104729) >> 3 : (int)(127 + 120 * sin(0.03 * x + 0.02 * y * (i % 4))));
        }
        char path[4096];
        snprintf(path, sizeof(path), "%s/image_%d.raw", arguments[1], test);
        FILE* file = fopen(path, "wb");
        fwrite(pixels, 4, (size_t)width * height, file);
        fclose(file);
        snprintf(path, sizeof(path), "%s/image_%d.png", arguments[1], test);
        if (!imageFileSave(path, pixels, 4 * width, width, height, false, &arena)) return 1;
        arena.used = start;
    }
    return 0;
}
