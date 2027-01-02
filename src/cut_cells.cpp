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
    int surface;
    ShapeType shape_type;
};

struct LineTransition {
    double position;
    int surface;
    bool enters_solid;
};

// 0 where there is no fluid, 1 outside of the lenses. The square of the wave speed,
// relative to the one outside, is stiffness / density.
struct Material {
    double density, stiffness;
    int medium; // in CutCells.media
    int shape;  // one more than its index
};

struct MaterialChange { // it is this one from the position on
    double position;
    Material material;
};

struct EdgeBuckets {
    // First the ones that don't move. The moving ones are placed again each time
    FlatEdge* edges;
    int fixed_edge_count, edge_count;
    const FlatEdge* moving_edges; // where they were drawn
    int cells_per_side;
    int contour_count;
    bool has_containers;
    Material* lens_materials; // of each contour, zeros if it is not a lens. Null without lenses
    // Edges touching each column [0] or row [1] of cells, first the fixed ones [0] and then the moving ones [1]
    int* bucket_start[2][2];
    int* bucket_edges[2][2];
};

const int MAX_LINE_TRANSITIONS = 1024;
const int MAX_MATERIAL_CHANGES = MAX_LINE_TRANSITIONS + 1; // and the start of the line

// Intersects the boundary with the line where coordinate fixed_axis is equal to
// fixed_position. The line starts, at minus infinity, in *starts_solid. Returns
// the number of transitions, or -1 if there are too many. windings has space for every contour. Lenses are not in the
// transitions, only in the changes of material. Those are not written if they are null.
static int intersectLine(const EdgeBuckets* buckets, int* windings, int fixed_axis, double fixed_position, LineTransition* transitions, bool* starts_solid,
                         MaterialChange* material_changes = nullptr, int* material_change_count = nullptr) {
    struct LineCrossing {
        double position;
        int contour, surface, winding;
        ShapeType shape_type;
    };
    LineCrossing crossings[MAX_LINE_TRANSITIONS];
    int crossing_count = 0;
    int moving_axis = 1 - fixed_axis;

    int bucket = (int)fixed_position;
    if (bucket >= buckets->cells_per_side) bucket = buckets->cells_per_side - 1;
    for (int group = 0; group < 2 && buckets->bucket_start[group][fixed_axis]; group++) {
        const int *bucket_start = buckets->bucket_start[group][fixed_axis], *bucket_edges = buckets->bucket_edges[group][fixed_axis];
        for (int i = bucket_start[bucket]; i < bucket_start[bucket + 1]; i++) {
            const FlatEdge* edge = &buckets->edges[bucket_edges[i]];
            double start = edge->start[fixed_axis], end = edge->end[fixed_axis];
            if ((start <= fixed_position) == (end <= fixed_position)) continue;
            if (edge->shape_type == SHAPE_LENS && (!material_changes || surfaceMovingShape(edge->surface) >= 0)) continue; // see blendMovingLenses
            if (crossing_count == MAX_LINE_TRANSITIONS) return -1;
            double t = (fixed_position - start) / (end - start);
            LineCrossing crossing;
            crossing.position = edge->start[moving_axis] + t * (edge->end[moving_axis] - edge->start[moving_axis]);
            crossing.contour = edge->contour;
            crossing.shape_type = edge->shape_type;
            crossing.surface = edge->surface;
            crossing.winding = end > start ? 1 : -1;
            int j = crossing_count++;
            for (; j > 0 && crossings[j - 1].position > crossing.position; j--) crossings[j] = crossings[j - 1];
            crossings[j] = crossing;
        }
    }

    for (int i = 0; i < crossing_count; i++) windings[crossings[i].contour] = 0;
    // The fluid is inside of any container, if there are, and outside of every obstacle
    int obstacles_inside = 0, containers_inside = 0;
    const bool has_containers = buckets->has_containers;
    bool is_solid = has_containers;
    *starts_solid = is_solid;

    int lens = -1; // contour of the last one that contains the position
    const Material outside = {1.0, 1.0, 0};
    if (material_changes) {
        material_changes[0] = {-INFINITY, is_solid ? Material{} : outside};
        *material_change_count = 1;
    }

    int transition_count = 0;
    for (int i = 0; i < crossing_count; i++) {
        const LineCrossing* crossing = &crossings[i];
        if (crossing->shape_type == SHAPE_LENS) {
            windings[crossing->contour] += crossing->winding;
            if (windings[crossing->contour] != 0) {
                lens = crossing->contour > lens ? crossing->contour : lens;
            } else if (crossing->contour == lens) {
                // The next one that contains the position, that has already been crossed
                lens = -1;
                for (int j = 0; j < i; j++) {
                    if (crossings[j].shape_type == SHAPE_LENS && windings[crossings[j].contour] != 0 && crossings[j].contour > lens) lens = crossings[j].contour;
                }
            }
            if (!is_solid) material_changes[(*material_change_count)++] = {crossing->position, lens >= 0 ? buckets->lens_materials[lens] : outside};
            continue;
        }
        int* inside_count = crossing->shape_type == SHAPE_CONTAINER ? &containers_inside : &obstacles_inside;
        *inside_count -= windings[crossing->contour] != 0;
        windings[crossing->contour] += crossing->winding;
        *inside_count += windings[crossing->contour] != 0;
        bool was_solid = is_solid;
        is_solid = obstacles_inside > 0 || (has_containers && containers_inside == 0);
        if (was_solid == is_solid) continue;
        transitions[transition_count++] = {crossing->position, crossing->surface, is_solid};
        if (material_changes) material_changes[(*material_change_count)++] = {crossing->position, is_solid ? Material{} : lens >= 0 ? buckets->lens_materials[lens] : outside};
    }
    return transition_count;
}

// Adds weight * (fluid fraction) of some cells along a line to values, that start at the first one of the line.
// If full_changes is not null, the cells that are completely in the fluid are not in values: full_changes has
// how much what has to be added changes in each cell. Adding many lines is much faster like that.
static void addLineCoverage(const LineTransition* transitions, int transition_count, bool starts_solid, int first_cell, int last_cell,
                            double weight, double* values, int value_stride, double* full_changes = nullptr) {
    double fluid_start = first_cell;
    bool is_solid = starts_solid;
    for (int i = 0; i <= transition_count; i++) {
        double position = i < transition_count ? transitions[i].position : (double)last_cell;
        if (position < first_cell) position = first_cell;
        if (position > last_cell) position = last_cell;
        if (!is_solid && position > fluid_start) {
            int first = (int)fluid_start, last = (int)position;
            if (full_changes && last - first > 1) {
                values[(ptrdiff_t)first * value_stride] += weight * (first + 1 - fluid_start);
                full_changes[first + 1] += weight;
                full_changes[last] -= weight;
                first = last;
                fluid_start = last;
            }
            for (int j = first; j <= last && j < last_cell; j++) {
                double low = fluid_start > j ? fluid_start : j;
                double high = position < j + 1 ? position : j + 1;
                values[(ptrdiff_t)j * value_stride] += weight * (high - low);
            }
        }
        fluid_start = position;
        if (i < transition_count) is_solid = transitions[i].enters_solid;
    }
}

// Adds weight * (integral of the density) of some cells along a line to masses, and the
// same with the stiffness if stiffnesses is not null.
static void addLineMaterials(const MaterialChange* changes, int change_count, int first_cell, int last_cell, double weight, double* masses, double* stiffnesses) {
    for (int i = 0; i < change_count; i++) {
        const double start = fmax(changes[i].position, first_cell), end = i + 1 < change_count ? fmin(changes[i + 1].position, last_cell) : last_cell;
        if (changes[i].material.density == 0.0 || start >= end) continue;
        // All the cells between the first and the last are complete, and most of them are there
        const int first = (int)start, last = (int)end;
        const double mass = weight * changes[i].material.density, stiffness = weight * changes[i].material.stiffness;
        const double first_length = fmin(end, first + 1) - start;
        masses[first] += mass * first_length;
        for (int j = first + 1; j < last; j++) masses[j] += mass;
        if (last > first && last < last_cell) masses[last] += mass * (end - last);
        if (!stiffnesses) continue;
        stiffnesses[first] += stiffness * first_length;
        for (int j = first + 1; j < last; j++) stiffnesses[j] += stiffness;
        if (last > first && last < last_cell) stiffnesses[last] += stiffness * (end - last);
    }
}

struct TraceTask {
    CutCells* cells;
    const EdgeBuckets* buckets;
    int* windings;        // contour_count for each thread
    double* line_volumes; // cells_per_side + 1 for each thread
    double* line_changes; // the same, zero between lines
    double* line_masses;  // the same, null without lenses
    double* line_stiffnesses; // null if the slope is continuous
    float* lens_distances;    // TILE_CELLS rows for each thread, null without moving lenses
    int* lens_windings;       // the same, with one more in each row
    int next_blended[2];
    int max_fragment_count;
    int* free_fragments; // of touched cells, to use them again. Null the first time
    int free_fragment_count;
    const uint8_t* touched_tiles; // null if all the cells have to be computed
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
    const int sample_count = 32; // lines in each cell and direction
    const EdgeBuckets* buckets = task->buckets;
    const int n = cells->cells_per_side;
    const int stride = cells->stride;
    int* windings = task->windings + (size_t)thread_index * buckets->contour_count;
    double* line_volumes = task->line_volumes + (size_t)thread_index * (n + 1);
    double* line_changes = task->line_changes + (size_t)thread_index * (n + 1);
    double* line_masses = task->line_masses ? task->line_masses + (size_t)thread_index * n : nullptr;
    double* line_stiffnesses = task->line_stiffnesses ? task->line_stiffnesses + (size_t)thread_index * n : nullptr;

    if (!task->touched_tiles) {
        int first_row, last_row;
        while (threadPoolNextItems(&task->next_row, stride, 16, &first_row, &last_row)) {
            const size_t first = (size_t)first_row * stride, count = (size_t)(last_row - first_row) * stride;
            memset(cells->volume + first, 0, count * sizeof(double));
            if (line_masses) memset(cells->mass + first, 0, count * sizeof(double));
            if (line_stiffnesses) memset(cells->stiffness + first, 0, count * sizeof(double));
            memset(cells->center_is_solid + first, 0, count);
            for (int axis = 0; axis < 2; axis++) {
                memset(cells->aperture[axis] + first, 0, count * sizeof(double));
                for (size_t i = first; i < first + count; i++) cells->crossing[axis][i] = {-1.0f, -1.0f, -1, -1};
            }
            for (size_t i = first; i < first + count; i++) cells->first_fragment[i] = -1;
        }
    } else {
        const int tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
        int first_tile, last_tile;
        while (threadPoolNextItems(&task->next_row, tiles_per_side * tiles_per_side, tiles_per_side, &first_tile, &last_tile)) {
            for (int tile = first_tile; tile < last_tile; tile++) {
                if (!task->touched_tiles[tile]) continue;
                const int column = tile % tiles_per_side * TILE_CELLS, first_row = tile / tiles_per_side * TILE_CELLS;
                // The first cells out of the domain have the faces after the last ones
                const int last_column = column + TILE_CELLS >= n ? n : column + TILE_CELLS - 1, last_row = first_row + TILE_CELLS >= n ? n : first_row + TILE_CELLS - 1;
                for (int row = first_row; row <= last_row; row++) {
                    const size_t first = (size_t)(row + 1) * stride + column + 1, count = last_column + 1 - column;
                    // Most of them have the usual size, and with a constant one no function is called
                    #define CLEAR_CELLS(count)                                                          \
                        {                                                                               \
                            memset(cells->volume + first, 0, (count) * sizeof(double));                 \
                            memset(cells->aperture[0] + first, 0, (count) * sizeof(double));            \
                            memset(cells->aperture[1] + first, 0, (count) * sizeof(double));            \
                            memset(cells->center_is_solid + first, 0, (count));                         \
                            for (int axis = 0; axis < 2; axis++) {                                      \
                                for (size_t i = first; i < first + (count); i++) cells->crossing[axis][i] = {-1.0f, -1.0f, -1, -1}; \
                            }                                                                           \
                        }
                    if (count == TILE_CELLS) CLEAR_CELLS(TILE_CELLS) else CLEAR_CELLS(count)
                    #undef CLEAR_CELLS
                    if (line_masses) memset(cells->mass + first, 0, count * sizeof(double));
                    if (line_stiffnesses) memset(cells->stiffness + first, 0, count * sizeof(double));
                    for (size_t i = first; i < first + count; i++) {
                        for (int j = cells->first_fragment[i]; j >= 0; j = cells->fragments[j].next) task->free_fragments[__atomic_fetch_add(&task->free_fragment_count, 1, __ATOMIC_RELAXED)] = j;
                        cells->first_fragment[i] = -1;
                    }
                }
            }
        }
    }

    const uint8_t* touched_tiles = task->touched_tiles;
    const int tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    LineTransition transitions[MAX_LINE_TRANSITIONS];
    MaterialChange material_changes[MAX_MATERIAL_CHANGES];
    int material_change_count = 0;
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
                const int line_start = (line + 1) * fixed_stride + moving_stride; // first cell of the line
                // Intervals of cells to compute, the same ones in all the lines of a tile
                const int line_tile = (line < n ? line : n - 1) / TILE_CELLS;
                const uint8_t* line_tiles = touched_tiles ? touched_tiles + line_tile * (moving_axis == 0 ? tiles_per_side : 1) : nullptr;
                const int tile_stride = moving_axis == 0 ? 1 : tiles_per_side;
                int first, last;
                {
                    int tile = 0;
                    if (!nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last)) continue;
                }

                // Faces
                int count = intersectLine(buckets, windings, fixed_axis, line, transitions, &starts_solid);
                if (count < 0) count = failTrace(task);
                for (int tile = 0; nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last);) addLineCoverage(transitions, count, starts_solid, first, last, 1.0, cells->aperture[fixed_axis] + line_start, moving_stride);
                if (line == n) break;

                // Centers
                {
                    count = intersectLine(buckets, windings, fixed_axis, line + 0.5, transitions, &starts_solid, line_stiffnesses ? material_changes : nullptr, &material_change_count);
                    if (count < 0) count = material_change_count = failTrace(task);
                    // Each one is between two centers, and the cell of the upper one keeps it
                    int filled = 0; // cells whose center is already known
                    for (int i = 0; i <= count; i++) {
                        const double position = i < count ? transitions[i].position : INFINITY;
                        const int upper = position <= -0.5 ? 0 : position > n - 0.5 ? n : (int)ceil(position - 0.5);
                        const bool is_solid = i == 0 ? starts_solid : transitions[i - 1].enters_solid;
                        for (int tile = 0; is_solid && moving_axis == 0 && nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last);) {
                            const int start = first > filled ? first : filled, end = last < upper ? last : upper;
                            if (start < end) memset(cells->center_is_solid + line_start + start, 1, end - start);
                        }
                        filled = upper;
                        const float distance = (float)(position - (upper - 0.5));
                        if (upper == n || distance < 0.0f || (line_tiles && !line_tiles[upper / TILE_CELLS * tile_stride])) continue;
                        CenterCrossing* crossing = &cells->crossing[moving_axis][line_start + upper * moving_stride];
                        if (crossing->first < 0.0f) {
                            crossing->first = distance;
                            crossing->first_surface = (int16_t)transitions[i].surface;
                        }
                        crossing->last = distance;
                        crossing->last_surface = (int16_t)transitions[i].surface;
                    }
                }

                // Stiffness between the centers. The first and last segments are the same one,
                // from the last center to the first through a periodic edge
                for (int tile = 0; line_stiffnesses && nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last);) for (int i = first, first_change = 0; i <= (last == n ? n : last - 1); i++) {
                    const bool is_wrapped = i == 0 || i == n;
                    const double starts[2] = {is_wrapped ? n - 0.5 : i - 0.5, 0.0}, ends[2] = {is_wrapped ? (double)n : i + 0.5, 0.5};
                    SegmentStiffness segment = {};
                    double fluid_length = 0.0;
                    for (int part = 0; part < (is_wrapped ? 2 : 1); part++) {
                        if (is_wrapped) first_change = 0;
                        while (first_change + 1 < material_change_count && material_changes[first_change + 1].position <= starts[part]) first_change++;
                        for (int j = first_change; j < material_change_count && material_changes[j].position < ends[part]; j++) {
                            const double start = fmax(material_changes[j].position, starts[part]);
                            const double end = j + 1 < material_change_count ? fmin(material_changes[j + 1].position, ends[part]) : ends[part];
                            const double stiffness = material_changes[j].material.stiffness, length = end - start;
                            if (stiffness == 0.0 || length <= 0.0) continue;
                            segment.upper_share += stiffness * length * segment.inverse_mean + 0.5 * length * length;
                            segment.inverse_mean += length / stiffness;
                            segment.mean += stiffness * length;
                            fluid_length += length;
                        }
                        if (is_wrapped) first_change = 0;
                    }
                    if (fluid_length > 0.0) {
                        segment.upper_share /= segment.inverse_mean;
                        segment.inverse_mean /= fluid_length;
                        segment.mean /= fluid_length;
                    }
                    cells->segment_stiffness[moving_axis][line_start + i * moving_stride] = segment;
                }

                // The same for lenses that conduct
                for (int tile = 0; cells->segment_media[0] && nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last);) for (int i = first, first_change = 0; i <= (last == n ? n : last - 1); i++) {
                    const bool is_wrapped = i == 0 || i == n;
                    const double starts[2] = {is_wrapped ? n - 0.5 : i - 0.5, 0.0}, ends[2] = {is_wrapped ? (double)n : i + 0.5, 0.5};
                    SegmentMedia segment = {};
                    double fluid_length = 0.0, lower_length = 0.0, conductivity = 0.0, push = 0.0, switch_conductivity = 0.0, switch_push = 0.0;
                    int media_count = 0;
                    for (int part = 0; part < (is_wrapped ? 2 : 1); part++) {
                        if (is_wrapped) first_change = 0;
                        while (first_change + 1 < material_change_count && material_changes[first_change + 1].position <= starts[part]) first_change++;
                        for (int j = first_change; j < material_change_count && material_changes[j].position < ends[part]; j++) {
                            const double start = fmax(material_changes[j].position, starts[part]);
                            const double length = (j + 1 < material_change_count ? fmin(material_changes[j + 1].position, ends[part]) : ends[part]) - start;
                            const Material* material = &material_changes[j].material;
                            if (material->stiffness == 0.0 || length <= 0.0) continue;
                            if (media_count == 0) segment.lower = (uint8_t)material->medium, segment.lower_shape = (uint8_t)material->shape;
                            if (media_count == 0 || segment.upper != material->medium) media_count++;
                            segment.upper = (uint8_t)material->medium;
                            segment.upper_shape = (uint8_t)material->shape;
                            if (media_count == 1) lower_length += length;
                            const Medium* medium = &cells->media[material->medium];
                            conductivity += medium->conductivity * length;
                            const double own_push = medium->conductivity * (moving_axis == 0 ? medium->push.x : medium->push.y) * length;
                            if (own_push != 0.0) {
                                if (push != 0.0 && mediaChangeTogether(medium, &cells->media[segment.push_medium])) {
                                    push += own_push;
                                    if (medium->switch_shape == 0) segment.push_medium = (uint8_t)material->medium; // this one is always there
                                }
                                else if (fabs(own_push) > fabs(push)) push = own_push, segment.push_medium = (uint8_t)material->medium;
                            }
                            if (medium->switch_shape != 0) {
                                if (segment.switch_medium != material->medium && medium->conductivity * length > switch_conductivity) segment.switch_medium = (uint8_t)material->medium, switch_conductivity = switch_push = 0.0;
                                if (segment.switch_medium == material->medium) switch_conductivity += medium->conductivity * length, switch_push += own_push;
                            }
                            fluid_length += length;
                        }
                        if (is_wrapped) first_change = 0;
                    }
                    if (switch_push != 0.0 && !mediaChangeTogether(&cells->media[segment.switch_medium], &cells->media[segment.push_medium])) switch_push = 0.0; // it isn't in push
                    segment.switch_conductivity = fluid_length > 0.0 ? (float)(switch_conductivity / fluid_length) : 0.0f;
                    segment.switch_push = fluid_length > 0.0 ? (float)(switch_push / fluid_length) : 0.0f;
                    segment.lower_part = media_count > 2 ? -1.0f : media_count < 2 ? 1.0f : (float)(lower_length / fluid_length);
                    segment.conductivity = fluid_length > 0.0 ? (float)(conductivity / fluid_length) : 0.0f;
                    segment.push = fluid_length > 0.0 ? (float)(push / fluid_length) : 0.0f;
                    cells->segment_media[moving_axis][line_start + i * moving_stride] = segment;
                }

                // Volumes and boundary fragments. The volumes are copied because the
                // cells of vertical lines are far from each other in memory.
                for (int tile = 0; nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last);) {
                    for (int i = first; i < last; i++) line_volumes[i] = cells->volume[line_start + i * moving_stride];
                    for (int i = first; i < last && line_masses; i++) line_masses[i] = cells->mass[line_start + i * moving_stride];
                    for (int i = first; i < last && line_stiffnesses; i++) line_stiffnesses[i] = cells->stiffness[line_start + i * moving_stride];
                }
                for (int sample = 0; sample < sample_count; sample++) {
                    double fixed_offset = (sample + 0.5) / sample_count;
                    count = intersectLine(buckets, windings, fixed_axis, line + fixed_offset, transitions, &starts_solid, line_masses ? material_changes : nullptr, &material_change_count);
                    if (count < 0) count = material_change_count = failTrace(task);
                    for (int tile = 0; nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last);) {
                        if (line_masses) addLineMaterials(material_changes, material_change_count, first, last, 0.5 / sample_count, line_masses, line_stiffnesses);
                        addLineCoverage(transitions, count, starts_solid, first, last, 0.5 / sample_count, line_volumes, 1, line_changes);
                    }

                    for (int i = 0; i < count; i++) {
                        // A boundary that matches a face belongs to the cell with fluid
                        double side = transitions[i].enters_solid ? -1e-9 : 1e-9;
                        double position = transitions[i].position + side;
                        if (position < 0.0 || position >= n) continue;
                        int cell_position = (int)position;
                        if (line_tiles && !line_tiles[cell_position / TILE_CELLS * tile_stride]) continue;
                        int cell = line_start + cell_position * moving_stride;

                        int fragment_index = cells->first_fragment[cell];
                        while (fragment_index >= 0 && cells->fragments[fragment_index].surface != transitions[i].surface) {
                            fragment_index = cells->fragments[fragment_index].next;
                        }
                        if (fragment_index < 0) {
                            const int free_index = task->free_fragments ? __atomic_sub_fetch(&task->free_fragment_count, 1, __ATOMIC_RELAXED) : -1;
                            fragment_index = free_index >= 0 ? task->free_fragments[free_index] : __atomic_fetch_add(&cells->fragment_count, 1, __ATOMIC_RELAXED);
                            if (fragment_index >= task->max_fragment_count) {
                                failTrace(task);
                                continue;
                            }
                            cells->fragments[fragment_index] = {};
                            cells->fragments[fragment_index].surface = transitions[i].surface;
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
                for (int tile = 0; nextTouchedCells(line_tiles, tile_stride, n, &tile, &first, &last);) {
                    double full = 0.0;
                    for (int i = first; i < last; i++) {
                        full += line_changes[i];
                        line_changes[i] = 0.0;
                        cells->volume[line_start + i * moving_stride] = line_volumes[i] + full;
                    }
                    line_changes[last] = 0.0;
                    for (int i = first; i < last && line_masses; i++) cells->mass[line_start + i * moving_stride] = line_masses[i];
                    for (int i = first; i < last && line_stiffnesses; i++) cells->stiffness[line_start + i * moving_stride] = line_stiffnesses[i];
                }
            }
        }
    }
}

// Puts the lenses that can move over the materials of the rest, see moving_lens
static void blendMovingLensesTask(ThreadPool* pool, int thread_index, int, void* data) {
    TraceTask* task = (TraceTask*)data;
    CutCells* cells = task->cells;
    const EdgeBuckets* buckets = task->buckets;
    const int n = cells->cells_per_side, stride = cells->stride, tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    float* distances = task->lens_distances + (size_t)thread_index * TILE_CELLS * (n + 1); // squares, in cells
    int* windings = task->lens_windings + (size_t)thread_index * TILE_CELLS * (n + 1);
    const double reach = 0.5 * LENS_SURFACE_CELLS;
    int first_row, last_row, first, last;
    while (threadPoolNextItems(&task->next_blended[0], n, TILE_CELLS, &first_row, &last_row)) {
        const uint8_t* row_tiles = task->touched_tiles ? task->touched_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) for (int row = first_row; row < last_row; row++) {
            memset(cells->moving_lens + (size_t)(row + 1) * stride + first + 1, 0, last - first);
            memset(cells->drag_density + (size_t)(row + 1) * stride + first + 1, 0, (last - first) * sizeof(float));
        }
        // The edges of each shape are together
        for (int edge_index = buckets->fixed_edge_count; edge_index < buckets->edge_count;) {
            const int shape_index = surfaceMovingShape(buckets->edges[edge_index].surface), first_edge = edge_index;
            const bool is_lens = buckets->edges[edge_index].shape_type == SHAPE_LENS;
            const Material material = is_lens ? buckets->lens_materials[buckets->edges[edge_index].contour] : Material{};
            if (is_lens) {
                for (int i = 0; i < TILE_CELLS * (n + 1); i++) distances[i] = INFINITY;
                memset(windings, 0, TILE_CELLS * (n + 1) * sizeof(int));
            }
            bool is_near = false;
            for (; edge_index < buckets->edge_count && surfaceMovingShape(buckets->edges[edge_index].surface) == shape_index; edge_index++) {
                const FlatEdge* edge = &buckets->edges[edge_index];
                const double x0 = edge->start[0], y0 = edge->start[1], x1 = edge->end[0], y1 = edge->end[1];
                if (!is_lens || fmax(y0, y1) < first_row - reach || fmin(y0, y1) > last_row + reach) continue;
                is_near = true;
                const double square_length = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0);
                for (int row = first_row; row < last_row; row++) {
                    const double y = row + 0.5;
                    if ((y0 <= y) != (y1 <= y)) {
                        const double x = x0 + (x1 - x0) * (y - y0) / (y1 - y0);
                        const int cell = x <= 0.5 ? 0 : x > n - 0.5 ? n : (int)ceil(x - 0.5); // the first one after it
                        windings[(row - first_row) * (n + 1) + cell] += y1 > y0 ? 1 : -1;
                    }
                    if (y < fmin(y0, y1) - reach || y > fmax(y0, y1) + reach) continue;
                    // Only the part of the edge that is near this row
                    double low = fmin(x0, x1), high = fmax(x0, x1);
                    if (fabs(y1 - y0) > 1.0) {
                        const double t0 = fmin(fmax((y - reach - y0) / (y1 - y0), 0.0), 1.0), t1 = fmin(fmax((y + reach - y0) / (y1 - y0), 0.0), 1.0);
                        low = fmin(x0 + t0 * (x1 - x0), x0 + t1 * (x1 - x0));
                        high = fmax(x0 + t0 * (x1 - x0), x0 + t1 * (x1 - x0));
                    }
                    const int start = (int)fmax(ceil(low - reach - 0.5), 0.0), end = (int)fmin(floor(high + reach - 0.5), n - 1.0);
                    for (int column = start; column <= end; column++) {
                        const double dx = column + 0.5 - x0, dy = y - y0;
                        const double t = square_length > 0.0 ? fmin(fmax((dx * (x1 - x0) + dy * (y1 - y0)) / square_length, 0.0), 1.0) : 0.0;
                        const double along = dx - t * (x1 - x0), across = dy - t * (y1 - y0);
                        float* distance = &distances[(row - first_row) * (n + 1) + column];
                        *distance = fminf(*distance, (float)(along * along + across * across));
                    }
                }
            }
            if (first_edge == edge_index) break;
            if (!is_near) continue;
            const double lens_excess = fmax(material.density - material.stiffness, 0.0);
            for (int row = first_row; row < last_row; row++) {
                int winding = 0, column = 0;
                for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) {
                    for (; column < first; column++) winding += windings[(row - first_row) * (n + 1) + column];
                    for (; column < last; column++) {
                        winding += windings[(row - first_row) * (n + 1) + column];
                        const double square = distances[(row - first_row) * (n + 1) + column];
                        const bool is_surface = square < reach * reach;
                        if (!is_surface && winding == 0) continue;
                        const size_t cell = (size_t)(row + 1) * stride + column + 1;
                        const double volume = cells->volume[cell];
                        double share = 1.0;
                        if (is_surface) {
                            const double position = (winding != 0 ? 1.0 : -1.0) * sqrt(square) / LENS_SURFACE_CELLS;
                            share = 0.5 + position + sin(2.0 * M_PI * position) / (2.0 * M_PI);
                        }
                        cells->moving_lens[cell] = (uint8_t)(shape_index + 1);
                        cells->drag_density[cell] = (float)((1.0 - share) * cells->drag_density[cell] + share * volume * lens_excess);
                        cells->mass[cell] = share == 1.0 ? volume * material.density : (1.0 - share) * cells->mass[cell] + share * volume * material.density;
                        if (!cells->stiffness || volume <= 0.0) continue;
                        cells->stiffness[cell] = share == 1.0 ? volume * material.stiffness : volume / ((1.0 - share) * volume / cells->stiffness[cell] + share / material.stiffness);
                    }
                }
            }
        }
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) for (int column = first; column < last; column += TILE_CELLS) {
            bool has_lens = false;
            for (int row = first_row; row < last_row; row++) {
                for (int i = column; i < column + TILE_CELLS && i < n; i++) has_lens = has_lens || cells->moving_lens[(size_t)(row + 1) * stride + i + 1];
            }
            cells->lens_tiles[first_row / TILE_CELLS * tiles_per_side + column / TILE_CELLS] = has_lens;
        }
    }
    threadPoolBarrier(pool);
    // Between the centers it is the mean of 1 / stiffness, also through the edges of the domain
    while (cells->stiffness && threadPoolNextItems(&task->next_blended[1], n, TILE_CELLS, &first_row, &last_row)) {
        const uint8_t* row_tiles = task->touched_tiles ? task->touched_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) {
            for (int row = first_row; row < (last_row == n ? n + 1 : last_row); row++) {
                for (int column = first; column < (last == n ? n + 1 : last); column++) {
                    const size_t cell = (size_t)(row % n + 1) * stride + column % n + 1, segment_cell = (size_t)(row + 1) * stride + column + 1;
                    for (int axis = 0; axis < 2; axis++) {
                        if (axis == 0 ? row == n : column == n) continue;
                        const size_t lower = axis == 0 ? (size_t)(row + 1) * stride + (column + n - 1) % n + 1 : (size_t)((row + n - 1) % n + 1) * stride + column + 1;
                        if (!cells->moving_lens[cell] && !cells->moving_lens[lower]) continue;
                        if (cells->volume[cell] <= 0.0 || cells->volume[lower] <= 0.0) continue;
                        const double inverse_mean = 0.5 * (cells->volume[cell] / cells->stiffness[cell] + cells->volume[lower] / cells->stiffness[lower]);
                        cells->segment_stiffness[axis][segment_cell] = {1.0 / inverse_mean, inverse_mean, -1.0};
                    }
                }
            }
        }
    }
}

// Distributes edges in buckets: count, accumulate, fill. Fixed ones (group 0) need the arena, moving ones have space already
static bool fillBuckets(EdgeBuckets* buckets, int group, MemoryArena* arena) {
    const int n = buckets->cells_per_side;
    const int first_edge = group == 0 ? 0 : buckets->fixed_edge_count, last_edge = group == 0 ? buckets->fixed_edge_count : buckets->edge_count;
    for (int axis = 0; axis < 2; axis++) {
        if (arena) {
            if (memoryArenaAvailable(arena) < (size_t)(n + 2) * sizeof(int) + 64) return false;
            buckets->bucket_start[group][axis] = memoryArenaPushArrayUncleared<int>(arena, n + 2);
        }
        int* bucket_start = buckets->bucket_start[group][axis];
        memset(bucket_start, 0, (n + 2) * sizeof(int));
        for (int pass = 0; pass < 2; pass++) {
            for (int i = first_edge; i < last_edge; i++) {
                const FlatEdge* edge = &buckets->edges[i];
                double low = fmin(edge->start[axis], edge->end[axis]) - 1e-6;
                double high = fmax(edge->start[axis], edge->end[axis]) + 1e-6;
                if (high < 0.0 || low >= n) continue;
                int first = low < 0.0 ? 0 : (int)low;
                int last = high >= n ? n - 1 : (int)high;
                for (int j = first; j <= last; j++) {
                    if (pass == 0) bucket_start[j + 2]++;
                    else buckets->bucket_edges[group][axis][bucket_start[j + 1]++] = i;
                }
            }
            if (pass == 1) break;
            for (int j = 0; j < n; j++) bucket_start[j + 2] += bucket_start[j + 1];
            if (!arena) continue;
            if (memoryArenaAvailable(arena) < (size_t)bucket_start[n + 1] * sizeof(int) + 64) return false;
            buckets->bucket_edges[group][axis] = memoryArenaPushArrayUncleared<int>(arena, bucket_start[n + 1]);
        }
    }
    return true;
}

// Takes the moving edges to where they are at some time, and finds the tiles near them
static void placeMovingEdges(MovingGeometry* moving, EdgeBuckets* buckets, const Scene* scene, double time) {
    const int n = buckets->cells_per_side, tiles_per_side = moving->tiles_per_side;
    const double scale = n * 0.5;
    uint64_t still_shapes = 0; // since the last time. Nothing changes near them
    for (int i = 0; i < scene->shape_count; i++) {
        const Placement previous = moving->placements[i];
        Placement* placement = &moving->placements[i];
        *placement = motionPlacement(&scene->shapes[i].motion, moving->centers[i], time);
        const Vector2 shift = moving->shifts[i], velocity = moving->shift_velocities[i];
        placement->offset = {placement->offset.x + shift.x, placement->offset.y + shift.y};
        placement->velocity = {placement->velocity.x + velocity.x, placement->velocity.y + velocity.y};
        if (memcmp(&previous, placement, sizeof(Placement)) == 0) still_shapes |= (uint64_t)1 << i;
    }
    for (int i = buckets->fixed_edge_count; i < buckets->edge_count; i++) {
        const FlatEdge* drawn = &buckets->moving_edges[i - buckets->fixed_edge_count];
        const Placement* placement = &moving->placements[surfaceMovingShape(drawn->surface)];
        const double center[2] = {(placement->center.x + 1.0) * scale, (placement->center.y + 1.0) * scale};
        const double* sources[2] = {drawn->start, drawn->end};
        double* results[2] = {buckets->edges[i].start, buckets->edges[i].end};
        for (int j = 0; j < 2; j++) {
            const double x = sources[j][0] - center[0], y = sources[j][1] - center[1];
            results[j][0] = center[0] + placement->offset.x * scale + placement->cosine * x - placement->sine * y;
            results[j][1] = center[1] + placement->offset.y * scale + placement->sine * x + placement->cosine * y;
        }
    }
    fillBuckets(buckets, 1, nullptr);

    bool is_periodic[2];
    for (int axis = 0; axis < 2; axis++) is_periodic[axis] = scene->boundary_conditions[scene->edge_conditions[2 * axis]].type == BOUNDARY_PERIODIC;
    for (int set = 0; set < 2; set++) {
        const int margin = set == 0 ? TRACED_MARGIN : TOUCHED_MARGIN;
        uint8_t* near_tiles = moving->near_tiles[set];
        memset(near_tiles, 0, (size_t)tiles_per_side * tiles_per_side);
        int previous[4] = {0, -1, 0, -1}; // curves have many edges in the same tiles
        for (int i = buckets->fixed_edge_count; i < buckets->edge_count; i++) {
            const FlatEdge* edge = &buckets->edges[i];
            if (still_shapes >> surfaceMovingShape(edge->surface) & 1) continue;
            const double low_y = fmin(edge->start[1], edge->end[1]), high_y = fmax(edge->start[1], edge->end[1]);
            const double low_x = fmin(edge->start[0], edge->end[0]), high_x = fmax(edge->start[0], edge->end[0]);
            // Far from the domain they don't change anything
            const double reach = margin + TILE_CELLS;
            if (high_x < -reach || low_x > n + reach || high_y < -reach || low_y > n + reach) continue;
            // floor of a division, also with the positions before 0
            const double limits[4] = {fmax(low_x, -reach) - margin, fmin(high_x, n + reach) + margin, fmax(low_y, -reach) - margin, fmin(high_y, n + reach) + margin};
            int tiles[4];
            for (int j = 0; j < 4; j++) tiles[j] = (int)((limits[j] + 4 * TILE_CELLS) / TILE_CELLS) - 4;
            if (memcmp(tiles, previous, sizeof(tiles)) == 0 && tiles[1] - tiles[0] < 3) continue;
            memcpy(previous, tiles, sizeof(tiles));
            // Through a periodic edge they are near the other side too, where the last tile can have less cells
            const int extra_tiles = n % TILE_CELLS != 0, extra_x = is_periodic[0] ? extra_tiles : 0, extra_y = is_periodic[1] ? extra_tiles : 0;
            for (int tile_y = tiles[2] - extra_y; tile_y <= tiles[3] + extra_y; tile_y++) {
                // Part of the edge that is near this row of tiles
                int first = tiles[0], last = tiles[1];
                if (last - first >= 3 && high_y > low_y && tile_y >= tiles[2] && tile_y <= tiles[3]) {
                    const double slope = (edge->end[0] - edge->start[0]) / (edge->end[1] - edge->start[1]);
                    const double y0 = fmax(low_y, tile_y * TILE_CELLS - margin), y1 = fmin(high_y, (tile_y + 1) * TILE_CELLS + margin);
                    const double x0 = edge->start[0] + slope * (y0 - edge->start[1]), x1 = edge->start[0] + slope * (y1 - edge->start[1]);
                    first = (int)((fmax(fmin(x0, x1), -reach) - margin + 4 * TILE_CELLS) / TILE_CELLS) - 4;
                    last = (int)((fmin(fmax(x0, x1), n + reach) + margin + 4 * TILE_CELLS) / TILE_CELLS) - 4;
                }
                const int row = is_periodic[1] ? (tile_y + tiles_per_side) % tiles_per_side : tile_y;
                for (int x = first - extra_x; x <= last + extra_x; x++) {
                    const int column = is_periodic[0] ? (x + tiles_per_side) % tiles_per_side : x;
                    if (row >= 0 && row < tiles_per_side && column >= 0 && column < tiles_per_side) near_tiles[row * tiles_per_side + column] = 1;
                }
            }
        }
    }
}

bool cutCellsCompute(CutCells* cells, MemoryArena* arena, ThreadPool* pool, int thread_count, const Scene* scene, int cells_per_side, const GeometryStart* start) {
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
    cells->mass = cells->volume;
    {
        bool has_lenses = false, has_slope_jumps = false, has_conductors = false;
        int contour_count = 0;
        for (int i = 0; i < scene->shape_count; i++) {
            has_lenses = has_lenses || scene->shapes[i].type == SHAPE_LENS;
            has_slope_jumps = has_slope_jumps || (scene->shapes[i].type == SHAPE_LENS && scene->shapes[i].slope_ratio != 1.0);
            has_conductors = has_conductors || (scene->shapes[i].type == SHAPE_LENS && scene->shapes[i].conductivity > 0.0);
            contour_count += repeaterPlaceCount(&scene->shapes[i].repeater);
        }
        // The surface of a conductor is also solved in squares
        has_slope_jumps = has_slope_jumps || has_conductors;
        if (has_conductors) {
            for (SegmentMedia*& segments : cells->segment_media) segments = memoryArenaPushArray<SegmentMedia>(arena, cell_count);
        }
        if (has_lenses) {
            cells->mass = memoryArenaPushArrayUncleared<double>(arena, cell_count);
            buckets.lens_materials = memoryArenaPushArray<Material>(arena, contour_count);
        }
        if (has_slope_jumps) {
            cells->stiffness = memoryArenaPushArrayUncleared<double>(arena, cell_count);
            for (SegmentStiffness*& segments : cells->segment_stiffness) segments = memoryArenaPushArrayUncleared<SegmentStiffness>(arena, cell_count);
        }
    }

    cells->media[0] = {1.0, 1.0, 0.0, {}, 0.0, 0.0, 0.0, 0};
    int media[MAX_SHAPES] = {}, medium_count = 1; // of each shape
    for (int i = 0; i < scene->shape_count; i++) {
        if (scene->shapes[i].type != SHAPE_LENS) continue;
        const double stiffness = 1.0 / scene->shapes[i].slope_ratio, density = stiffness * sceneLensDensity(scene, i), conductivity = scene->shapes[i].conductivity;
        const Vector2 electromotive = sceneElectromotiveField(scene, i);
        const Medium medium = {density, stiffness, conductivity, {-electromotive.y, electromotive.x}, scene->shapes[i].electromotive_frequency, scene->shapes[i].electromotive_phase * M_PI / 180.0, scene->shapes[i].electromotive_rise_time, scene->shapes[i].is_switch ? i + 1 : 0};
        for (; media[i] < medium_count; media[i]++) {
            const Medium* other = &cells->media[media[i]];
            if (other->density == density && other->stiffness == stiffness && other->conductivity == conductivity && other->push.x == medium.push.x && other->push.y == medium.push.y && mediaChangeTogether(other, &medium) && other->switch_shape == medium.switch_shape) break;
        }
        if (media[i] == medium_count) cells->media[medium_count++] = medium;
    }
    cells->medium_count = medium_count;

    // Flatten the curves. First the shapes that don't move
    FlatEdge* edges = memoryArenaPushArray<FlatEdge>(arena, 0);
    int edge_count = 0;
    bool has_motion = false, has_moving_lenses = false;
    for (int turn = 0; turn < 2 * scene->shape_count; turn++) {
        const int shape_index = turn % scene->shape_count;
        const Shape* shape = &scene->shapes[shape_index];
        if (turn == scene->shape_count) buckets.fixed_edge_count = edge_count;
        const bool is_moving = !motionIsStill(&shape->motion) || (start && (start->movable_shapes >> shape_index & 1));
        if (is_moving != (turn >= scene->shape_count)) continue;
        has_motion = has_motion || is_moving;
        // Contours are numbered in the order of the shapes, lenses depend on it
        int first_contour = 0;
        for (int i = 0; i < shape_index; i++) first_contour += repeaterPlaceCount(&scene->shapes[i].repeater);
        buckets.has_containers = buckets.has_containers || shape->type == SHAPE_CONTAINER;
        const int first_edge = edge_count;
        const double tolerance = is_moving ? 1e-3 : 1e-4; // in cells
        const double scale = n * 0.5;
        const Curve* first_curve = &scene->curves[shape->first_curve];
        Vector2 contour_start = {}, previous = {};
        bool is_start = true;
        for (int curve_index = 0; curve_index < shape->curve_count; curve_index++) {
            const Curve* curve = first_curve + curve_index;
            Vector2 curve_end = curveEvaluate(curve, curve->t_end);
            // The separate parts of a grating are the same contour, nothing is inside of two
            const int next_index = shapeNextCurve(shape, curve_index);
            const bool is_last = next_index <= curve_index;
            if (is_start) previous = contour_start = curveEvaluate(curve, curve->t_start);
            is_start = is_last;

            // Bisect until the curve is flat enough. The first levels are always
            // bisected, so that symmetric curves don't look flat by accident.
            const int min_depth = is_moving && curve->type == CURVE_LINE ? 0 : 4, max_depth = 20;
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
                edge->contour = first_contour;
                edge->shape_type = shape->type;
                edge->surface = is_moving ? surfaceOf(curve->boundary_condition, shape_index) : curve->boundary_condition;
                edge_count++;
                previous = interval->end;
                t = interval->t_end;
                stack_count--;
            }
        }

        // The other copies
        const int contour_edge_count = edge_count - first_edge, copy_count = repeaterPlaceCount(&shape->repeater);
        if (copy_count > 1 && memoryArenaAvailable(arena) < (size_t)contour_edge_count * (copy_count - 1) * sizeof(FlatEdge)) return false;
        for (int copy = 1; copy < copy_count; copy++) {
            Vector2 copy_offset;
            if (!repeaterOffset(&shape->repeater, copy, &copy_offset)) continue;
            FlatEdge* copied = memoryArenaPushArray<FlatEdge>(arena, contour_edge_count);
            for (int i = 0; i < contour_edge_count; i++) {
                copied[i] = edges[first_edge + i];
                copied[i].contour += copy;
                const double offset[2] = {copy_offset.x * scale, copy_offset.y * scale};
                for (int axis = 0; axis < 2; axis++) {
                    copied[i].start[axis] += offset[axis];
                    copied[i].end[axis] += offset[axis];
                }
            }
            edge_count += contour_edge_count;
        }
        has_moving_lenses = has_moving_lenses || (is_moving && shape->type == SHAPE_LENS);
        for (int copy = 0; copy < copy_count && shape->type == SHAPE_LENS; copy++) {
            const double stiffness = 1.0 / shape->slope_ratio;
            buckets.lens_materials[first_contour + copy] = {stiffness * sceneLensDensity(scene, shape_index), stiffness, media[shape_index], shape_index + 1};
        }
        buckets.contour_count += copy_count;
    }
    buckets.edges = edges;
    buckets.edge_count = edge_count;

    if (!fillBuckets(&buckets, 0, arena)) return false;
    MovingGeometry* moving = nullptr;
    double moving_length = 0.0; // in cells
    if (has_motion) {
        const int moving_count = edge_count - buckets.fixed_edge_count, tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
        const size_t tile_count = (size_t)tiles_per_side * tiles_per_side;
        for (int i = buckets.fixed_edge_count; i < edge_count; i++) moving_length += hypot(edges[i].end[0] - edges[i].start[0], edges[i].end[1] - edges[i].start[1]);
        const size_t bucket_size = (size_t)(moving_length + 3.0 * moving_count) + 1;
        if (memoryArenaAvailable(arena) < sizeof(MovingGeometry) + sizeof(EdgeBuckets) + sizeof(TraceTask) + 4 * tile_count + moving_count * sizeof(FlatEdge) + 2 * (n + 2 + bucket_size) * sizeof(int) + 1024) return false;
        moving = cells->moving = memoryArenaPushArray<MovingGeometry>(arena, 1);
        moving->tiles_per_side = tiles_per_side;
        for (uint8_t*& tiles : moving->tiles) tiles = memoryArenaPushArray<uint8_t>(arena, tile_count);
        for (uint8_t*& tiles : moving->near_tiles) tiles = memoryArenaPushArray<uint8_t>(arena, tile_count);
        FlatEdge* drawn = memoryArenaPushArrayUncleared<FlatEdge>(arena, moving_count);
        memcpy(drawn, edges + buckets.fixed_edge_count, moving_count * sizeof(FlatEdge));
        buckets.moving_edges = drawn;
        for (int i = 0; i < scene->shape_count; i++) moving->centers[i] = sceneShapeCenter(scene, i);
        for (int i = 0; i < moving_count; i++) {
            const int shape_index = surfaceMovingShape(drawn[i].surface);
            const Motion* motion = &scene->shapes[shape_index].motion;
            const Vector2 center = {moving->centers[shape_index].x + motion->center_offset.x, moving->centers[shape_index].y + motion->center_offset.y};
            const double radius = hypot(drawn[i].start[0] / (n * 0.5) - 1.0 - center.x, drawn[i].start[1] / (n * 0.5) - 1.0 - center.y);
            moving->movable_shapes |= (uint64_t)1 << shape_index;
            moving->own_speeds[shape_index] = fmax(moving->own_speeds[shape_index], (motion->free_density > 0.0 ? 0.0 : hypot(motion->velocity.x, motion->velocity.y)) + fabs(motion->angular_velocity) * M_PI / 180.0 * radius);
            moving->max_speed = fmax(moving->max_speed, moving->own_speeds[shape_index]);
        }
        for (int axis = 0; axis < 2; axis++) {
            buckets.bucket_start[1][axis] = memoryArenaPushArrayUncleared<int>(arena, n + 2);
            buckets.bucket_edges[1][axis] = memoryArenaPushArrayUncleared<int>(arena, bucket_size);
        }
        if (start) memcpy(moving->shifts, start->shifts, sizeof(moving->shifts));
        placeMovingEdges(moving, &buckets, scene, start ? start->time : 0.0);
    }

    const int max_thread_count = has_motion ? pool->thread_count : thread_count; // movements can use more than this call
    if (memoryArenaAvailable(arena) < (size_t)max_thread_count * (4 * (n + 1) * sizeof(double) + buckets.contour_count * sizeof(int)) + 320) return false;
    TraceTask first_task = {};
    if (moving) {
        moving->buckets = memoryArenaPushArray<EdgeBuckets>(arena, 1);
        *moving->buckets = buckets;
        moving->task = memoryArenaPushArray<TraceTask>(arena, 1);
    }
    TraceTask& task = moving ? *moving->task : first_task;
    task.cells = cells;
    task.buckets = moving ? moving->buckets : &buckets;
    task.windings = memoryArenaPushArray<int>(arena, (size_t)max_thread_count * buckets.contour_count);
    task.line_volumes = memoryArenaPushArray<double>(arena, (size_t)max_thread_count * (n + 1));
    task.line_changes = memoryArenaPushArray<double>(arena, (size_t)max_thread_count * (n + 1));
    if (buckets.lens_materials) task.line_masses = memoryArenaPushArray<double>(arena, (size_t)max_thread_count * n);
    if (cells->stiffness) task.line_stiffnesses = memoryArenaPushArray<double>(arena, (size_t)max_thread_count * n);

    if (has_moving_lenses) {
        const size_t row_values = (size_t)max_thread_count * TILE_CELLS * (n + 1), tile_count = (size_t)moving->tiles_per_side * moving->tiles_per_side;
        if (memoryArenaAvailable(arena) < cell_count * (sizeof(float) + 1) + row_values * (sizeof(float) + sizeof(int)) + tile_count + 320) return false;
        cells->moving_lens = memoryArenaPushArray<uint8_t>(arena, cell_count);
        cells->drag_density = memoryArenaPushArray<float>(arena, cell_count);
        cells->lens_tiles = memoryArenaPushArray<uint8_t>(arena, tile_count);
        task.lens_distances = memoryArenaPushArrayUncleared<float>(arena, row_values);
        task.lens_windings = memoryArenaPushArrayUncleared<int>(arena, row_values);
    }

    // It is not known how many fragments there will be: use the rest of the arena
    // and return what is left
    memoryArenaPush(arena, 0, alignof(BoundaryFragment));
    cells->fragments = (BoundaryFragment*)(arena->base + arena->used);
    const size_t capacity = memoryArenaAvailable(arena) / sizeof(BoundaryFragment);
    task.max_fragment_count = capacity < 0x40000000 ? (int)capacity : 0x40000000;
    threadPoolRun(pool, thread_count, traceTask, &task);
    if (task.has_failed) return false;
    if (has_moving_lenses) threadPoolRun(pool, thread_count, blendMovingLensesTask, &task);
    if (moving) {
        // In any direction, a line crosses less than sqrt(2) cells for each unit of length
        const size_t max_count = cells->fragment_count + (size_t)(4.0 * moving_length) + 1024;
        if (max_count * (sizeof(BoundaryFragment) + sizeof(int)) + 64 > memoryArenaAvailable(arena)) return false;
        task.max_fragment_count = (int)max_count;
        arena->used += max_count * sizeof(BoundaryFragment);
        moving->free_fragments = memoryArenaPushArrayUncleared<int>(arena, max_count);
        return true;
    }
    arena->used += (size_t)cells->fragment_count * sizeof(BoundaryFragment);
    return true;
}

bool cutCellsMove(CutCells* cells, ThreadPool* pool, int thread_count, const Scene* scene, double time) {
    MovingGeometry* moving = cells->moving;
    TraceTask* task = moving->task;
    // Where they were before too
    const size_t tile_count = (size_t)moving->tiles_per_side * moving->tiles_per_side;
    for (int set = 0; set < 2; set++) memcpy(moving->tiles[set], moving->near_tiles[set], tile_count);
    placeMovingEdges(moving, moving->buckets, scene, time);
    for (int set = 0; set < 2; set++) {
        for (size_t i = 0; i < tile_count; i++) moving->tiles[set][i] |= moving->near_tiles[set][i];
    }
    if (!memchr(moving->tiles[1], 1, tile_count)) return true;
    task->touched_tiles = moving->tiles[0];
    task->free_fragments = moving->free_fragments;
    if (task->free_fragment_count < 0) task->free_fragment_count = 0; // when all of them were used
    task->next_row = task->next_line[0] = task->next_line[1] = task->next_blended[0] = task->next_blended[1] = 0;
    task->has_failed = false;
    threadPoolRun(pool, thread_count, traceTask, task);
    if (cells->moving_lens) threadPoolRun(pool, thread_count, blendMovingLensesTask, task);
    if (cells->fragment_count > task->max_fragment_count) cells->fragment_count = task->max_fragment_count;
    return !task->has_failed;
}
