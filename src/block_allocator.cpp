#include "block_allocator.h"
#include "base.h"

static const size_t BLOCK_HEADER_SIZE = 16; // stores the size class, keeps the alignment

void blockAllocatorInitialize(BlockAllocator* allocator, MemoryArena* parent, size_t capacity) {
    *allocator = {};
    allocator->region = memoryArenaSplit(parent, capacity);
}

void* blockAllocate(BlockAllocator* allocator, size_t size) {
    size_t size_class = 5;
    while (((size_t)1 << size_class) < size + BLOCK_HEADER_SIZE) size_class++;
    if (size_class >= ARRAY_COUNT(allocator->free_blocks)) fatalError("block of %zu bytes is too big", size);

    void* block = allocator->free_blocks[size_class];
    if (block) {
        allocator->free_blocks[size_class] = *(void**)block; // free blocks point to the next one
        return block;
    }
    uint8_t* header = (uint8_t*)memoryArenaPush(&allocator->region, (size_t)1 << size_class, 16);
    *(size_t*)header = size_class;
    return header + BLOCK_HEADER_SIZE;
}

void blockFree(BlockAllocator* allocator, void* block) {
    if (!block) return;
    size_t size_class = *(size_t*)((uint8_t*)block - BLOCK_HEADER_SIZE);
    *(void**)block = allocator->free_blocks[size_class];
    allocator->free_blocks[size_class] = block;
}
