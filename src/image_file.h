#pragma once

#include "memory_arena.h"

#include <stdint.h>

// Writes a PNG. pixels has 4 bytes for each one, the last is ignored. Returns false if the file
// can't be written. scratch is restored.
bool imageFileSave(const char* path, const uint8_t* pixels, int bytes_per_row, int width, int height, bool is_bgr, MemoryArena* scratch);
