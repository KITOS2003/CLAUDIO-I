#include "cut_cells.h"
#include "base.h"

#include <math.h>
#include <string.h>

// Everything is computed by intersecting the boundary with horizontal and
// vertical lines. In a line the union of any number of overlapping shapes is
// only a matter of counting, so no polygon clipping is ever needed. Curves are
// flattened first, with an error much smaller than the one of the simulation.

struct FlatEdge {
    double start[2], end[2]; // in cells, the domain goes from 0 to cells_per_side
    int contour; // every copy of a shape is a different one
    int boundary_condition;
    bool is_container;
};

struct LineTransition {
    double position;
    int boundary_condition;
    bool enters_solid;
};

struct EdgeBuckets {
    const FlatEdge* edges;
    int cells_per_side;
    int contour_count;
    bool has_containers;
    int* bucket_start[2]; // edges touching each column [0] or row [1] of cells
    int* bucket_edges[2];
};

const int MAX_LINE_TRANSITIONS = 1024;

// Intersects the boundary with the line where coordinate fixed_axis is equal to
// fixed_position. The line starts, at minus infinity, in *starts_solid. Returns
// the number of transitions, or -1 if there are too many.
static int intersectLine(const EdgeBuckets* buckets, int fixed_axis, double fixed_position, LineTransition* transitions, bool* starts_solid) {
    struct LineCrossing {
        double position;
        int contour, boundary_condition, winding;
        bool is_container;
    };
    LineCrossing crossings[MAX_LINE_TRANSITIONS];
    int crossing_count = 0;
    int moving_axis = 1 - fixed_axis;

    int bucket = (int)fixed_position;
    if (bucket >= buckets->cells_per_side) bucket = buckets->cells_per_side - 1;
    for (int i = buckets->bucket_start[fixed_axis][bucket]; i < buckets->bucket_start[fixed_axis][bucket + 1]; i++) {
        const FlatEdge* edge = &buckets->edges[buckets->bucket_edges[fixed_axis][i]];
        double start = edge->start[fixed_axis], end = edge->end[fixed_axis];
        if ((start <= fixed_position) == (end <= fixed_position)) continue;
        if (crossing_count == MAX_LINE_TRANSITIONS) return -1;
        double t = (fixed_position - start) / (end - start);
        LineCrossing crossing;
        crossing.position = edge->start[moving_axis] + t * (edge->end[moving_axis] - edge->start[moving_axis]);
        crossing.contour = edge->contour;
        crossing.is_container = edge->is_container;
        crossing.boundary_condition = edge->boundary_condition;
        crossing.winding = end > start ? 1 : -1;
        int j = crossing_count++;
        for (; j > 0 && crossings[j - 1].position > crossing.position; j--) crossings[j] = crossings[j - 1];
        crossings[j] = crossing;
    }

    int windings[MAX_SHAPES * MAX_COPIES];
    memset(windings, 0, buckets->contour_count * sizeof(int));
    // The fluid is inside of any container, if there are, and outside of every obstacle
    int obstacles_inside = 0, containers_inside = 0;
    const bool has_containers = buckets->has_containers;
    bool is_solid = has_containers;
    *starts_solid = is_solid;

    int transition_count = 0;
    for (int i = 0; i < crossing_count; i++) {
        const LineCrossing* crossing = &crossings[i];
        int* inside_count = crossing->is_container ? &containers_inside : &obstacles_inside;
        *inside_count -= windings[crossing->contour] != 0;
        windings[crossing->contour] += crossing->winding;
        *inside_count += windings[crossing->contour] != 0;
        bool was_solid = is_solid;
        is_solid = obstacles_inside > 0 || (has_containers && containers_inside == 0);
        if (was_solid == is_solid) continue;
        transitions[transition_count++] = {crossing->position, crossing->boundary_condition, is_solid};
    }
    return transition_count;
}

// Adds weight * (fluid fraction) of every cell along a line to values.
static void addLineCoverage(const LineTransition* transitions, int transition_count, bool starts_solid, int cells_per_side,
                            double weight, double* values, int value_stride) {
    double fluid_start = 0.0;
    bool is_solid = starts_solid;
    for (int i = 0; i <= transition_count; i++) {
        double position = i < transition_count ? transitions[i].position : (double)cells_per_side;
        if (position < 0.0) position = 0.0;
        if (position > cells_per_side) position = cells_per_side;
        if (!is_solid && position > fluid_start) {
            int first = (int)fluid_start, last = (int)position;
            for (int j = first; j <= last && j < cells_per_side; j++) {
                double low = fluid_start > j ? fluid_start : j;
                double high = position < j + 1 ? position : j + 1;
                values[(ptrdiff_t)j * value_stride] += weight * (high - low);
            }
        }
        fluid_start = position;
        if (i < transition_count) is_solid = transitions[i].enters_solid;
    }
}

struct TraceTask {
    CutCells* cells;
    const EdgeBuckets* buckets;
    double* line_volumes; // cells_per_side for each thread
    int max_fragment_count;
    int next_row, next_line[2];
    bool has_failed;
};

// Threads can't stop when something fails, because the others would wait for them
// in the next barrier. They go on without that line, and finish sooner.
static int failTrace(TraceTask* task) {
    __atomic_store_n(&task->has_failed, true, __ATOMIC_RELAXED);
    return 0;
}

// Traces the lines. With fixed axis 1 lines are horizontal, with 0 vertical. Lines
// in the same direction never write in the same cells.
static void traceTask(ThreadPool* pool, int thread_index, int, void* data) {
    TraceTask* task = (TraceTask*)data;
    CutCells* cells = task->cells;
    const EdgeBuckets* buckets = task->buckets;
    const int n = cells->cells_per_side;
    const int stride = cells->stride;
    double* line_volumes = task->line_volumes + (size_t)thread_index * n;

    {
        int first_row, last_row;
        while (threadPoolNextItems(&task->next_row, stride, 16, &first_row, &last_row)) {
            const size_t first = (size_t)first_row * stride, count = (size_t)(last_row - first_row) * stride;
            memset(cells->volume + first, 0, count * sizeof(double));
            memset(cells->center_is_solid + first, 0, count);
            for (int axis = 0; axis < 2; axis++) {
                memset(cells->aperture[axis] + first, 0, count * sizeof(double));
                for (size_t i = first; i < first + count; i++) cells->crossing[axis][i] = {-1.0f, -1.0f, -1, -1};
            }
            for (size_t i = first; i < first + count; i++) cells->first_fragment[i] = -1;
        }
    }

    LineTransition transitions[MAX_LINE_TRANSITIONS];
    bool starts_solid;
    for (int fixed_axis = 0; fixed_axis < 2; fixed_axis++) {
        threadPoolBarrier(pool);
        const int moving_axis = 1 - fixed_axis;
        const int moving_stride = moving_axis == 0 ? 1 : stride;
        const int fixed_stride = moving_axis == 0 ? stride : 1;

        // In groups of whole cache lines, for the vertical ones
        int first_line, last_line;
        while (!__atomic_load_n(&task->has_failed, __ATOMIC_RELAXED) && threadPoolNextItems(&task->next_line[fixed_axis], n + 1, 16, &first_line, &last_line)) {
            for (int line = first_line; line < last_line; line++) {
                int line_start = (line + 1) * fixed_stride + moving_stride; // first cell of the line

                // Faces
                int count = intersectLine(buckets, fixed_axis, line, transitions, &starts_solid);
                if (count < 0) count = failTrace(task);
                addLineCoverage(transitions, count, starts_solid, n, 1.0, cells->aperture[fixed_axis] + line_start, moving_stride);
                if (line == n) break;

                // Centers
                {
                    count = intersectLine(buckets, fixed_axis, line + 0.5, transitions, &starts_solid);
                    if (count < 0) count = failTrace(task);
                    int next = 0;
                    bool is_solid = starts_solid;
                    for (int i = 0; i < n; i++) {
                        int cell = line_start + i * moving_stride;
                        CenterCrossing* crossing = &cells->crossing[moving_axis][cell];
                        for (; next < count && transitions[next].position <= i + 0.5; next++) {
                            is_solid = transitions[next].enters_solid;
                            float position = (float)(transitions[next].position - (i - 0.5));
                            if (position < 0.0f) continue;
                            if (crossing->first < 0.0f) {
                                crossing->first = position;
                                crossing->first_condition = (int16_t)transitions[next].boundary_condition;
                            }
                            crossing->last = position;
                            crossing->last_condition = (int16_t)transitions[next].boundary_condition;
                        }
                        if (moving_axis == 0) cells->center_is_solid[cell] = is_solid;
                    }
                }

                // Volumes and boundary fragments. The volumes are copied because the
                // cells of vertical lines are far from each other in memory.
                const int sample_count = 32;
                for (int i = 0; i < n; i++) line_volumes[i] = cells->volume[line_start + i * moving_stride];
                for (int sample = 0; sample < sample_count; sample++) {
                    double fixed_offset = (sample + 0.5) / sample_count;
                    count = intersectLine(buckets, fixed_axis, line + fixed_offset, transitions, &starts_solid);
                    if (count < 0) count = failTrace(task);
                    addLineCoverage(transitions, count, starts_solid, n, 0.5 / sample_count, line_volumes, 1);

                    for (int i = 0; i < count; i++) {
                        // A boundary that matches a face belongs to the cell with fluid
                        double side = transitions[i].enters_solid ? -1e-9 : 1e-9;
                        double position = transitions[i].position + side;
                        if (position < 0.0 || position >= n) continue;
                        int cell_position = (int)position;
                        int cell = line_start + cell_position * moving_stride;

                        int fragment_index = cells->first_fragment[cell];
                        while (fragment_index >= 0 && cells->fragments[fragment_index].boundary_condition != transitions[i].boundary_condition) {
                            fragment_index = cells->fragments[fragment_index].next;
                        }
                        if (fragment_index < 0) {
                            fragment_index = __atomic_fetch_add(&cells->fragment_count, 1, __ATOMIC_RELAXED);
                            if (fragment_index >= task->max_fragment_count) {
                                failTrace(task);
                                continue;
                            }
                            cells->fragments[fragment_index] = {};
                            cells->fragments[fragment_index].boundary_condition = transitions[i].boundary_condition;
                            cells->fragments[fragment_index].next = cells->first_fragment[cell];
                            cells->first_fragment[cell] = fragment_index;
                        }

                        BoundaryFragment* fragment = &cells->fragments[fragment_index];
                        double moving_offset = transitions[i].position - cell_position - 0.5;
                        double normal = (transitions[i].enters_solid ? 1.0 : -1.0) / sample_count;
                        if (moving_axis == 0) {
                            fragment->normal.x += normal;
                            fragment->position_sum.x += moving_offset;
                            fragment->position_sum.y += fixed_offset - 0.5;
                        } else {
                            fragment->normal.y += normal;
                            fragment->position_sum.x += fixed_offset - 0.5;
                            fragment->position_sum.y += moving_offset;
                        }
                        fragment->weight_sum += 1.0;
                    }
                }
                for (int i = 0; i < n; i++) cells->volume[line_start + i * moving_stride] = line_volumes[i];
            }
        }
    }
}

bool cutCellsCompute(CutCells* cells, MemoryArena* arena, ThreadPool* pool, int thread_count, const Scene* scene, int cells_per_side) {
    const int n = cells_per_side;
    const int stride = n + 2;
    const size_t cell_count = (size_t)stride * stride;
    *cells = {};
    cells->cells_per_side = n;
    cells->stride = stride;
    // Filled by the threads
    cells->volume = memoryArenaPushArrayUncleared<double>(arena, cell_count);
    cells->center_is_solid = memoryArenaPushArrayUncleared<uint8_t>(arena, cell_count);
    cells->first_fragment = memoryArenaPushArrayUncleared<int>(arena, cell_count);
    for (int axis = 0; axis < 2; axis++) {
        cells->aperture[axis] = memoryArenaPushArrayUncleared<double>(arena, cell_count);
        cells->crossing[axis] = memoryArenaPushArrayUncleared<CenterCrossing>(arena, cell_count);
    }

    EdgeBuckets buckets = {};
    buckets.cells_per_side = n;

    // Flatten the curves
    FlatEdge* edges = memoryArenaPushArray<FlatEdge>(arena, 0);
    int edge_count = 0;
    for (int shape_index = 0; shape_index < scene->shape_count; shape_index++) {
        const Shape* shape = &scene->shapes[shape_index];
        buckets.has_containers = buckets.has_containers || shape->type == SHAPE_CONTAINER;
        const int first_edge = edge_count;
        const double tolerance = 1e-4; // in cells
        const double scale = n * 0.5;
        const Curve* first_curve = &scene->curves[shape->first_curve];
        Vector2 contour_start = curveEvaluate(first_curve, first_curve->t_start);
        Vector2 previous = contour_start;
        for (int curve_index = 0; curve_index < shape->curve_count; curve_index++) {
            const Curve* curve = first_curve + curve_index;
            Vector2 curve_end = curveEvaluate(curve, curve->t_end);
            bool is_last = curve_index == shape->curve_count - 1;

            // Bisect until the curve is flat enough. The first levels are always
            // bisected, so that symmetric curves don't look flat by accident.
            const int min_depth = 4, max_depth = 20;
            struct Interval {
                double t_end;
                Vector2 end;
                int depth;
            };
            Interval stack[max_depth + 1];
            int stack_count = 0;
            stack[stack_count++] = {curve->t_end, is_last ? contour_start : curve_end, 0};
            double t = curve->t_start;
            while (stack_count > 0) {
                Interval* interval = &stack[stack_count - 1];
                double t_middle = 0.5 * (t + interval->t_end);
                Vector2 middle = curveEvaluate(curve, t_middle);
                bool is_flat = interval->depth >= min_depth;
                if (is_flat && interval->depth < max_depth) {
                    Vector2 chord = {interval->end.x - previous.x, interval->end.y - previous.y};
                    double chord_length = hypot(chord.x, chord.y);
                    for (int i = 1; i <= 3; i++) {
                        Vector2 point = i == 2 ? middle : curveEvaluate(curve, t + (interval->t_end - t) * 0.25 * i);
                        Vector2 offset = {point.x - previous.x, point.y - previous.y};
                        double deviation = chord_length > 0.0 ? fabs(chord.x * offset.y - chord.y * offset.x) / chord_length
                                                              : hypot(offset.x, offset.y);
                        if (deviation * scale > tolerance) is_flat = false;
                    }
                }
                if (!is_flat) {
                    int depth = ++interval->depth;
                    stack[stack_count++] = {t_middle, middle, depth};
                    continue;
                }
                if (memoryArenaAvailable(arena) < sizeof(FlatEdge)) return false;
                FlatEdge* edge = memoryArenaPushArray<FlatEdge>(arena, 1); // contiguous with the previous one
                edge->start[0] = (previous.x + 1.0) * scale;
                edge->start[1] = (previous.y + 1.0) * scale;
                edge->end[0] = (interval->end.x + 1.0) * scale;
                edge->end[1] = (interval->end.y + 1.0) * scale;
                edge->contour = buckets.contour_count;
                edge->is_container = shape->type == SHAPE_CONTAINER;
                edge->boundary_condition = curve->boundary_condition;
                edge_count++;
                previous = interval->end;
                t = interval->t_end;
                stack_count--;
            }
        }

        // The other copies
        const int contour_edge_count = edge_count - first_edge, copy_count = (int)shape->repeater.count;
        if (copy_count > 1 && memoryArenaAvailable(arena) < (size_t)contour_edge_count * (copy_count - 1) * sizeof(FlatEdge)) return false;
        for (int copy = 1; copy < copy_count; copy++) {
            FlatEdge* copied = memoryArenaPushArray<FlatEdge>(arena, contour_edge_count);
            for (int i = 0; i < contour_edge_count; i++) {
                copied[i] = edges[first_edge + i];
                copied[i].contour += copy;
                const double offset[2] = {copy * shape->repeater.step.x * scale, copy * shape->repeater.step.y * scale};
                for (int axis = 0; axis < 2; axis++) {
                    copied[i].start[axis] += offset[axis];
                    copied[i].end[axis] += offset[axis];
                }
            }
            edge_count += contour_edge_count;
        }
        buckets.contour_count += copy_count;
    }
    buckets.edges = edges;

    // Distribute the edges in buckets: count, accumulate, fill
    for (int axis = 0; axis < 2; axis++) {
        if (memoryArenaAvailable(arena) < (size_t)(n + 2) * sizeof(int) + 64) return false;
        int* bucket_start = memoryArenaPushArray<int>(arena, n + 2);
        int* bucket_edges = nullptr;
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < edge_count; i++) {
                double low = fmin(edges[i].start[axis], edges[i].end[axis]) - 1e-6;
                double high = fmax(edges[i].start[axis], edges[i].end[axis]) + 1e-6;
                if (high < 0.0 || low >= n) continue;
                int first = low < 0.0 ? 0 : (int)low;
                int last = high >= n ? n - 1 : (int)high;
                for (int j = first; j <= last; j++) {
                    if (pass == 0) bucket_start[j + 2]++;
                    else bucket_edges[bucket_start[j + 1]++] = i;
                }
            }
            if (pass == 1) break;
            for (int j = 0; j < n; j++) bucket_start[j + 2] += bucket_start[j + 1];
            if (memoryArenaAvailable(arena) < (size_t)bucket_start[n + 1] * sizeof(int) + 64) return false;
            bucket_edges = memoryArenaPushArray<int>(arena, bucket_start[n + 1]);
        }
        buckets.bucket_start[axis] = bucket_start;
        buckets.bucket_edges[axis] = bucket_edges;
    }

    if (memoryArenaAvailable(arena) < (size_t)thread_count * n * sizeof(double) + 128) return false;
    TraceTask task = {};
    task.cells = cells;
    task.buckets = &buckets;
    task.line_volumes = memoryArenaPushArray<double>(arena, (size_t)thread_count * n);

    // It is not known how many fragments there will be: use the rest of the arena
    // and return what is left
    memoryArenaPush(arena, 0, alignof(BoundaryFragment));
    cells->fragments = (BoundaryFragment*)(arena->base + arena->used);
    const size_t capacity = memoryArenaAvailable(arena) / sizeof(BoundaryFragment);
    task.max_fragment_count = capacity < 0x40000000 ? (int)capacity : 0x40000000;
    threadPoolRun(pool, thread_count, traceTask, &task);
    if (task.has_failed) return false;
    arena->used += (size_t)cells->fragment_count * sizeof(BoundaryFragment);
    return true;
}
