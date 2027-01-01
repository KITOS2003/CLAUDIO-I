#include "thread_pool.h"
#include "base.h"

#include <sched.h>
#include <stdio.h>
#include <string.h>

struct ThreadStart {
    ThreadPool* pool;
    int thread_index;
};

int logicalCoreCount() {
    cpu_set_t available;
    if (sched_getaffinity(0, sizeof(available), &available) != 0) return 1;
    int count = CPU_COUNT(&available);
    return count < MAX_THREADS ? count : MAX_THREADS;
}

// Returns the number of physical cores, and the available hardware threads of each.
static int findPhysicalCores(cpu_set_t* available, cpu_set_t cores[MAX_THREADS]) {
    CPU_ZERO(available);
    if (sched_getaffinity(0, sizeof(*available), available) != 0) return 0;
    int first_threads[MAX_THREADS];
    int count = 0;
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (!CPU_ISSET(i, available)) continue;
        // The list of the threads of a core starts with its lowest number
        char path[96];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", i);
        int first = i;
        FILE* file = fopen(path, "r");
        if (file) {
            if (fscanf(file, "%d", &first) != 1) first = i;
            fclose(file);
        }
        int core = 0;
        while (core < count && first_threads[core] != first) core++;
        if (core == MAX_THREADS) continue;
        if (core == count) {
            first_threads[core] = first;
            CPU_ZERO(&cores[core]);
            count++;
        }
        CPU_SET(i, &cores[core]);
    }
    return count;
}

int physicalCoreCount() {
    cpu_set_t available, cores[MAX_THREADS];
    int count = findPhysicalCores(&available, cores);
    return count > 0 ? count : 1;
}

size_t lastLevelCacheSize() {
    cpu_set_t available, counted;
    if (sched_getaffinity(0, sizeof(available), &available) != 0) return 0;
    CPU_ZERO(&counted);
    size_t total = 0;
    for (int i = 0; i < CPU_SETSIZE; i++) {
        if (!CPU_ISSET(i, &available)) continue;
        // Caches are identified by the first of the processors that share them
        int first = -1;
        size_t kilobytes = 0;
        for (int level = 3; level >= 2 && kilobytes == 0; level--) {
            char path[96];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list", i, level);
            FILE* file = fopen(path, "r");
            if (!file) continue;
            if (fscanf(file, "%d", &first) != 1 || first < 0 || first >= CPU_SETSIZE) first = -1;
            fclose(file);
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index%d/size", i, level);
            file = fopen(path, "r");
            if (!file) continue;
            if (fscanf(file, "%zuK", &kilobytes) != 1) kilobytes = 0;
            fclose(file);
        }
        if (first < 0 || CPU_ISSET(first, &counted)) continue;
        CPU_SET(first, &counted);
        total += kilobytes * 1024;
    }
    return total;
}

static void* threadMain(void* data) {
    ThreadPool* pool = ((ThreadStart*)data)->pool;
    const int thread_index = ((ThreadStart*)data)->thread_index;
    unsigned last_task_number = 0;
    bool is_pinned = false;
    while (true) {
        pthread_mutex_lock(&pool->mutex);
        while (pool->task_number == last_task_number) pthread_cond_wait(&pool->task_available, &pool->mutex);
        last_task_number = pool->task_number;
        ThreadTask* task = pool->task;
        void* task_data = pool->task_data;
        int task_thread_count = pool->task_thread_count;
        pthread_mutex_unlock(&pool->mutex);

        if (thread_index >= task_thread_count) continue;
        const bool should_pin = pool->pins_threads && pool->core_count > 0;
        if (should_pin != is_pinned) {
            // If it fails, the program is only slower
            sched_setaffinity(0, sizeof(cpu_set_t), should_pin ? &pool->cores[thread_index % pool->core_count] : &pool->available_cpus);
            is_pinned = should_pin;
        }
        task(pool, thread_index, task_thread_count, task_data);
        threadPoolBarrier(pool);
    }
    return nullptr;
}

void threadPoolInitialize(ThreadPool* pool, MemoryArena* arena, int thread_count) {
    if (thread_count < 1 || thread_count > MAX_THREADS) fatalError("the number of threads must be between 1 and %d", MAX_THREADS);
    *pool = {};
    pool->thread_count = thread_count;
    pool->pins_threads = true;
    pool->core_count = findPhysicalCores(&pool->available_cpus, pool->cores);
    pool->cache_size = lastLevelCacheSize() / (pool->core_count > 0 ? pool->core_count : 1);
    pthread_mutex_init(&pool->mutex, nullptr);
    pthread_cond_init(&pool->task_available, nullptr);

    ThreadStart* starts = memoryArenaPushArray<ThreadStart>(arena, thread_count);
    const size_t stack_size = 256 * 1024;
    for (int i = 1; i < thread_count; i++) {
        starts[i] = {pool, i};
        pthread_attr_t attributes;
        pthread_t thread;
        pthread_attr_init(&attributes);
        pthread_attr_setstack(&attributes, memoryArenaPush(arena, stack_size, 4096), stack_size);
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
        int error = pthread_create(&thread, &attributes, threadMain, &starts[i]);
        if (error) fatalError("could not create a thread: %s", strerror(error));
        pthread_attr_destroy(&attributes);
    }
}

void threadPoolRun(ThreadPool* pool, int thread_count, ThreadTask* task, void* data) {
    if (thread_count > pool->thread_count) thread_count = pool->thread_count;
    if (thread_count < 1) thread_count = 1;
    pthread_mutex_lock(&pool->mutex);
    pool->task = task;
    pool->task_data = data;
    pool->task_thread_count = thread_count;
    if (thread_count > 1) {
        pool->task_number++;
        pthread_cond_broadcast(&pool->task_available);
    }
    pthread_mutex_unlock(&pool->mutex);

    // Only during the task: threads created later by this one, like the ones of the
    // graphics driver, would also be in this core
    const bool should_pin = pool->pins_threads && pool->core_count > 0 && thread_count > 1;
    if (should_pin) sched_setaffinity(0, sizeof(cpu_set_t), &pool->cores[0]);
    task(pool, 0, thread_count, data);
    threadPoolBarrier(pool);
    if (should_pin) sched_setaffinity(0, sizeof(cpu_set_t), &pool->available_cpus);
}

void threadPoolBarrier(ThreadPool* pool) {
    // The mutex of threadPoolRun already made task_thread_count visible, and it
    // can't change until all the threads leave the last barrier of the task.
    const int thread_count = pool->task_thread_count;
    if (thread_count == 1) return;
    unsigned barrier_number = __atomic_load_n(&pool->barrier_number, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&pool->waiting_count, 1, __ATOMIC_ACQ_REL) == thread_count) {
        __atomic_store_n(&pool->waiting_count, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&pool->barrier_number, barrier_number + 1, __ATOMIC_RELEASE);
        return;
    }
    // Waits are usually much shorter than what the system needs to stop and wake
    // up a thread. If they are not, let others use the core.
    for (int spin_count = 0; __atomic_load_n(&pool->barrier_number, __ATOMIC_ACQUIRE) == barrier_number; spin_count++) {
        if (spin_count < 4000) __builtin_ia32_pause();
        else sched_yield();
    }
}

bool threadPoolNextItems(int* next_item, int item_count, int group_size, int* first, int* last) {
    *first = __atomic_fetch_add(next_item, group_size, __ATOMIC_RELAXED);
    *last = *first + group_size < item_count ? *first + group_size : item_count; // not included
    return *first < item_count;
}
