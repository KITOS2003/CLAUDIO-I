#include "memory_arena.h"
#include "base.h"

#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

MemoryArena memoryArenaCreateFromSystem(size_t capacity) {
    MemoryArena arena = {};
    arena.base = (uint8_t*)malloc(capacity);
    arena.capacity = capacity;
    if (!arena.base) fatalError("could not allocate %zu bytes", capacity);
    // With pages of 2 MB the processor finds the addresses of big grids faster, steps take up to 15% less. Many
    // systems only give them to who asks. If this one doesn't have them nothing changes, so errors are ignored
    const uintptr_t page_size = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t start = ((uintptr_t)arena.base + page_size - 1) & ~(page_size - 1), end = ((uintptr_t)arena.base + capacity) & ~(page_size - 1);
    if (end > start) madvise((void*)start, end - start, MADV_HUGEPAGE);
    return arena;
}

MemoryArena memoryArenaSplit(MemoryArena* parent, size_t capacity) {
    MemoryArena arena = {};
    memoryArenaPush(parent, 0, 64);
    if (capacity > memoryArenaAvailable(parent)) fatalError("can't split %zu bytes from a memory arena", capacity);
    arena.base = parent->base + parent->used;
    arena.capacity = capacity;
    parent->used += capacity;
    return arena;
}

size_t memoryArenaAvailable(const MemoryArena* arena) {
    return arena->capacity - arena->used;
}

void* memoryArenaPushUncleared(MemoryArena* arena, size_t size, size_t alignment) {
    uintptr_t address = (uintptr_t)arena->base + arena->used;
    size_t padding = (size_t)(-address & (alignment - 1));
    size_t available = arena->capacity - arena->used;
    if (padding > available || size > available - padding) {
        fatalError("memory arena is full (%zu of %zu bytes used, %zu requested)", arena->used, arena->capacity, size);
    }
    void* result = arena->base + arena->used + padding;
    arena->used += padding + size;
    return result;
}

void* memoryArenaPush(MemoryArena* arena, size_t size, size_t alignment) {
    void* result = memoryArenaPushUncleared(arena, size, alignment);
    memset(result, 0, size);
    return result;
}
