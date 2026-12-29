#pragma once

#include <stddef.h>
#include <stdint.h>

// Bump allocator. To free, save `used` and restore it later. An arena must only
// be used by one thread: give each thread its own with memoryArenaSplit.
struct MemoryArena {
    uint8_t* base;
    size_t capacity;
    size_t used;
};

// The only call to malloc in the program. Must be called once, at the start.
MemoryArena memoryArenaCreateFromSystem(size_t capacity);
// The memory of the new arena is not touched until it is used.
MemoryArena memoryArenaSplit(MemoryArena* parent, size_t capacity);

size_t memoryArenaAvailable(const MemoryArena* arena);

// The returned memory is zeroed. Running out of memory is a fatal error.
void* memoryArenaPush(MemoryArena* arena, size_t size, size_t alignment);

// For big arrays that several threads fill. The memory contains anything.
void* memoryArenaPushUncleared(MemoryArena* arena, size_t size, size_t alignment);

template <typename Type>
Type* memoryArenaPushArrayUncleared(MemoryArena* arena, size_t count) {
    return (Type*)memoryArenaPushUncleared(arena, count * sizeof(Type), alignof(Type));
}

template <typename Type>
Type* memoryArenaPushArray(MemoryArena* arena, size_t count) {
    return (Type*)memoryArenaPush(arena, count * sizeof(Type), alignof(Type));
}
