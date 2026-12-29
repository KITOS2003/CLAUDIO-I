#pragma once

#include "memory_arena.h"

// General purpose allocator inside of a fixed region, for libraries that need to
// free in any order. Sizes are rounded up to powers of two, with a list of free
// blocks for each.
struct BlockAllocator {
    MemoryArena region;
    void* free_blocks[48];
};

void blockAllocatorInitialize(BlockAllocator* allocator, MemoryArena* parent, size_t capacity);
void* blockAllocate(BlockAllocator* allocator, size_t size); // 16 byte alignment, not zeroed
void blockFree(BlockAllocator* allocator, void* block);      // block can be null
