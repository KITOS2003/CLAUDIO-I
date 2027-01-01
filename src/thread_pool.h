#pragma once

#include "memory_arena.h"

#include <pthread.h>
#include <sched.h>

const int MAX_THREADS = 64;

struct ThreadPool;

// Called once by every thread that takes part, with index from 0 to count - 1.
// The calling thread is always number 0.
typedef void ThreadTask(ThreadPool* pool, int thread_index, int thread_count, void* data);

struct ThreadPool {
    int thread_count; // including the one that uses the pool

    // Keep each thread in its own physical core while it runs a task. Otherwise the
    // system often puts two in the same core, and all wait for them. It is worse if
    // other programs need those cores. Can be changed between tasks.
    bool pins_threads;
    cpu_set_t available_cpus;
    cpu_set_t cores[MAX_THREADS]; // hardware threads of every physical core
    int core_count;
    size_t cache_size; // of the last level, for each physical core. 0 if it is not known

    pthread_mutex_t mutex;
    pthread_cond_t task_available;
    unsigned task_number; // increased with every task
    ThreadTask* task;
    void* task_data;
    int task_thread_count;

    // Barrier, in its own cache lines because threads wait reading it
    alignas(64) int waiting_count;
    alignas(64) unsigned barrier_number;
};

// Cores available for the program, without counting twice the ones that run two threads.
int physicalCoreCount();
// Hardware threads available for the program, up to MAX_THREADS.
int logicalCoreCount();
// Bytes of last level cache that the available cores have, all together. 0 if unknown.
size_t lastLevelCacheSize();

// Threads live, sleeping, until the end of the program. Their stacks are in arena.
void threadPoolInitialize(ThreadPool* pool, MemoryArena* arena, int thread_count);
// Runs the task in the first thread_count threads and waits for all of them.
void threadPoolRun(ThreadPool* pool, int thread_count, ThreadTask* task, void* data);
// Inside of a task: waits until all of its threads get here.
void threadPoolBarrier(ThreadPool* pool);

// To share out work inside of a task: gives the next items in groups, until there
// are none left and it returns false. next_item must start at 0 and is shared.
bool threadPoolNextItems(int* next_item, int item_count, int group_size, int* first, int* last);
