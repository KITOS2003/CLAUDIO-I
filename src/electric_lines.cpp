#include "electric_lines.h"
#include "base.h"
#include "potential.h"

#include <math.h>
#include <string.h>

static const int MAX_LINE_SECTIONS = 1 << 18;
static const double LINE_CHARGE_REACH = 3.0; // in radii. There it is 1e-4 of the center
static const double MAX_CHARGE_LINES = 1500.0; // of all the charges, unless each one has only one
static const int MAX_LINES_PER_CHARGE = 64;

struct LineSection {
    int first_row;
    double offset; // added to the sums of its column
    bool is_root;  // its offset doesn't come from other ones
    int region;
};

// Sections that the links join. The values of two regions can't be compared, each one has its own origin
struct LineRegion {
    double lowest, highest;
    double wave_sum;
    int sample_count;
};

// Between two cells of a row, the second one in column
struct SectionLink {
    int row, column;
    int sections[2];
    double difference; // between the sums of both columns, without the one of the previous threads
    int thread;
};

// In cells, from the center of the first one. In periodic domains a charge can be several times
struct LineCharge {
    double x, y, radius;
    double strength; // what the stream function changes in a whole turn around it, divided by 2 pi
    int first_row, last_row;
};

void electricLinesInitialize(ElectricLines* lines, MemoryArena* arena, int max_cells_per_side, int max_vertices_per_side, int max_thread_count) {
    *lines = {};
    lines->column_first_section = memoryArenaPushArray<int>(arena, max_cells_per_side + 1);
    lines->sections = memoryArenaPushArrayUncleared<LineSection>(arena, MAX_LINE_SECTIONS);
    lines->links = memoryArenaPushArrayUncleared<SectionLink>(arena, MAX_LINE_SECTIONS);
    lines->regions = memoryArenaPushArrayUncleared<LineRegion>(arena, MAX_LINE_SECTIONS);
    lines->link_order = memoryArenaPushArrayUncleared<int>(arena, MAX_LINE_SECTIONS);
    lines->row_first_link = memoryArenaPushArray<int>(arena, max_cells_per_side + 1);
    lines->charges = memoryArenaPushArrayUncleared<LineCharge>(arena, 4 * MAX_TOTAL_COPIES);
    lines->shown_charges = memoryArenaPushArrayUncleared<StillCharge>(arena, MAX_TOTAL_COPIES);
    lines->row_first_charge = memoryArenaPushArray<int>(arena, max_cells_per_side + 1);
    lines->tiles = memoryArenaPushArray<LineTile>(arena, MAX_LINE_TILES * MAX_LINE_TILES);
    lines->column_sums = memoryArenaPushArray<double>(arena, (size_t)max_thread_count * max_cells_per_side);
    lines->row_slopes = memoryArenaPushArray<float>(arena, (size_t)max_thread_count * 2 * (max_cells_per_side + 2));
    lines->active_charges = memoryArenaPushArrayUncleared<int>(arena, (size_t)max_thread_count * 4 * MAX_TOTAL_COPIES);
    lines->sums = memoryArenaPushArrayUncleared<float>(arena, (size_t)max_vertices_per_side * max_vertices_per_side);
}

static int sectionSetRoot(int* parents, int section) {
    while (parents[section] != section) section = parents[section] = parents[parents[section]];
    return section;
}

void electricLinesStart(ElectricLines* lines, MemoryArena* scratch, const Simulation* simulation) {
    const size_t scratch_start = scratch->used;
    const int n = simulation->cells_per_side;
    lines->cells_per_side = n;
    lines->section_count = lines->link_count = lines->region_count = 0;
    lines->time = simulation->time;
    lines->spacing = 0.0;
    float *left = memoryArenaPushArrayUncleared<float>(scratch, (size_t)n * n), *bottom = memoryArenaPushArrayUncleared<float>(scratch, (size_t)n * n);
    simulationFaceFluxes(simulation, left, bottom);
    int* cell_sections = memoryArenaPushArrayUncleared<int>(scratch, (size_t)n * n); // -1 in the solid
    const uint8_t* conductors = simulation->conductor_cells;
    lines->is_valid = true;
    // First how many there are in each column, and then their places
    int* next_sections = memoryArenaPushArray<int>(scratch, n + 1);
    for (int pass = 0; pass < 2; pass++) {
        for (int row = 0; row < n; row++) {
            const uint8_t* has_fluid = simulation->has_fluid + simulationCell(simulation, 0, row);
            int* row_sections = cell_sections + (size_t)row * n;
            for (int column = 0; column < n; column++) {
                row_sections[column] = -1;
                if (!has_fluid[column]) continue;
                if (row > 0 && bottom[(size_t)row * n + column] > 0.0f && has_fluid[column - simulation->stride] && (!conductors || conductors[(size_t)row * n + column] == conductors[(size_t)(row - 1) * n + column])) {
                    row_sections[column] = row_sections[column - n];
                    continue;
                }
                const int section = next_sections[column]++;
                row_sections[column] = section;
                if (pass == 1) lines->sections[section] = {row, 0.0, false, 0};
            }
        }
        if (pass == 1) break;
        for (int column = 0; column < n; column++) {
            lines->column_first_section[column] = lines->section_count;
            lines->section_count += next_sections[column];
            next_sections[column] = lines->column_first_section[column];
        }
        lines->column_first_section[n] = lines->section_count;
        lines->is_valid = lines->section_count <= MAX_LINE_SECTIONS;
        if (!lines->is_valid) {
            scratch->used = scratch_start;
            return;
        }
    }

    // Each link joins two sets of sections that were separate. In the middle of where they touch, and first the longest ones, that are far from corners
    int* parents = memoryArenaPushArrayUncleared<int>(scratch, lines->section_count);
    SectionLink* links = memoryArenaPushArrayUncleared<SectionLink>(scratch, lines->section_count);
    for (int i = 0; i < lines->section_count; i++) parents[i] = i;
    int* lengths = memoryArenaPushArray<int>(scratch, n); // of what each column and the previous one have touched until now
    for (int min_length = 16; min_length > 0; min_length /= 16) {
        for (int row = 0; row < n; row++) {
            const int *row_sections = cell_sections + (size_t)row * n, *next_row_sections = row_sections + n;
            const float *row_left = left + (size_t)row * n, *next_row_left = row_left + n;
            for (int column = 1; column < n; column++) {
                const int before = row_sections[column - 1], after = row_sections[column];
                if (before < 0 || after < 0 || row_left[column] <= 0.0f || (conductors && conductors[(size_t)row * n + column - 1] != conductors[(size_t)row * n + column])) continue;
                const int length = ++lengths[column];
                if (row + 1 < n && next_row_left[column] > 0.0f && next_row_sections[column - 1] == before && next_row_sections[column] == after) continue;
                lengths[column] = 0;
                if (length < min_length) continue;
                const int first_root = sectionSetRoot(parents, before), second_root = sectionSetRoot(parents, after);
                if (first_root == second_root) continue;
                parents[second_root] = first_root;
                links[lines->link_count++] = {row - length / 2, column, {before, after}, 0.0, 0};
            }
        }
    }
    // Sorted by row
    memset(lines->row_first_link, 0, (n + 1) * sizeof(int));
    for (int i = 0; i < lines->link_count; i++) lines->row_first_link[links[i].row + 1]++;
    for (int row = 0; row < n; row++) lines->row_first_link[row + 1] += lines->row_first_link[row];
    {
        int* next = memoryArenaPushArrayUncleared<int>(scratch, n);
        memcpy(next, lines->row_first_link, n * sizeof(int));
        for (int i = 0; i < lines->link_count; i++) lines->links[next[links[i].row]++] = links[i];
    }
    // And in the order that goes from one section of each set to all the others
    {
        int* first = memoryArenaPushArray<int>(scratch, lines->section_count + 2);
        int* section_links = memoryArenaPushArrayUncleared<int>(scratch, 2 * (size_t)lines->link_count + 1);
        for (int i = 0; i < lines->link_count; i++) for (int section : lines->links[i].sections) first[section + 2]++;
        for (int i = 0; i < lines->section_count; i++) first[i + 2] += first[i + 1];
        for (int i = 0; i < lines->link_count; i++) for (int section : lines->links[i].sections) section_links[first[section + 1]++] = i;
        int* stack = memoryArenaPushArrayUncleared<int>(scratch, lines->section_count);
        uint8_t* is_known = memoryArenaPushArray<uint8_t>(scratch, lines->section_count);
        int order_count = 0;
        for (int i = 0; i < lines->section_count; i++) {
            if (is_known[i]) continue;
            lines->sections[i].is_root = true;
            lines->sections[i].region = lines->region_count++;
            is_known[i] = 1;
            int stack_count = 1;
            stack[0] = i;
            while (stack_count > 0) {
                const int section = stack[--stack_count];
                for (int j = first[section]; j < first[section + 1]; j++) {
                    SectionLink* link = &lines->links[section_links[j]];
                    const int other = link->sections[0] == section ? link->sections[1] : link->sections[0];
                    if (is_known[other]) continue;
                    is_known[other] = 1;
                    lines->sections[other].region = lines->sections[i].region;
                    // The sign of what is stored says which one is known
                    lines->link_order[order_count++] = other == link->sections[1] ? section_links[j] : ~section_links[j];
                    stack[stack_count++] = other;
                }
            }
        }
    }
    scratch->used = scratch_start;
}

// What a charge with all of it in its center has more than the real one, in the difference of the stream function between two points at a distance x across
// the segment between them, that goes from low to high. Divided by the strength of the charge
static inline double pointChargeDifference(double x, double low, double high, double radius) {
    const double square_radius = radius * radius, middle = 0.5 * (low + high), offset = 0.5 * (high - low) / sqrt(3.0), squares[2] = {x * x + (middle - offset) * (middle - offset), x * x + (middle + offset) * (middle + offset)};
    // The angle between both points, and what there is with the charge spread. Far from the center the difference is this, without subtracting similar numbers
    if (fabs(x) > 4.0 || fabs(middle) > 4.0) return 0.5 * (high - low) * x * (exp(-squares[0] / square_radius) / squares[0] + exp(-squares[1] / square_radius) / squares[1]);
    double spread = 0.0;
    for (double square : squares) spread += 0.5 * (high - low) * x * (square > 1e-12 * square_radius ? -expm1(-square / square_radius) / square : 1.0 / square_radius);
    return atan2(x * (high - low), x * x + low * high) - spread;
}

struct ElectricLinesTask {
    ElectricLines* lines;
    const Simulation* simulation;
    int vertices_per_side;
    double spacing;
    uint16_t* phases;
};

// Adds pointChargeDifference to the lower slopes of a row. across is for what depends on the column
static inline __attribute__((always_inline)) void addPointCharge(const LineCharge* charge, int row, int n, float* __restrict across, float* __restrict bottom) {
    const double low = row - 1 - charge->y, high = row - charge->y, radius = LINE_CHARGE_REACH * charge->radius + 1.0, center = 0.5 * (low + high);
    const double reach = sqrt(fmax(radius * radius - center * center, 0.0)); // in this row
    const int start = (int)fmin(fmax(ceil(charge->x - reach), 0.0), n), end = (int)fmin(fmax(floor(charge->x + reach) + 1.0, 0.0), n);
    const int near_start = (int)fmin(fmax(ceil(charge->x - 4.0), start), end), near_end = (int)fmin(fmax(floor(charge->x + 4.0) + 1.0, near_start), end);
    // The same as pointChargeDifference far from the center, with the exponential as a product. What depends on the column is in across
    const float middle = (float)(0.5 * (low + high)), offset = (float)(0.5 / sqrt(3.0)), x0 = (float)charge->x, factor = (float)(-1.0 / (charge->radius * charge->radius));
    const float first_square = (middle - offset) * (middle - offset), second_square = (middle + offset) * (middle + offset);
    const float first_factor = (float)(0.5 * charge->strength) * expf(factor * first_square), second_factor = (float)(0.5 * charge->strength) * expf(factor * second_square);
    for (int column = start; column < end; column++) {
        // The exponential, without calls. The argument is never under -17, and the error is some 1e-5 of the result
        const float x = (float)column - x0, part = factor * x * x * (1.0f / 64.0f);
        float value = 1.0f + part * (1.0f + part * (1.0f / 2.0f) * (1.0f + part * (1.0f / 3.0f) * (1.0f + part * (1.0f / 4.0f))));
        value *= value, value *= value, value *= value, value *= value, value *= value, value *= value;
        across[column] = value;
    }
    const bool is_near = fabs((double)middle) <= 4.0;
    for (int part = 0; part < 2; part++) {
        const int part_start = part == 0 ? start : near_end, part_end = part == 0 ? (is_near ? near_start : near_end) : end;
        #pragma GCC ivdep
        for (int column = part_start; column < part_end; column++) {
            const float x = (float)column - x0, square = x * x;
            bottom[column + 1] += x * across[column] * (first_factor / (square + first_square) + second_factor / (square + second_square));
        }
    }
    for (int column = near_start; column < near_end && is_near; column++) bottom[column + 1] += (float)(charge->strength * pointChargeDifference(column - charge->x, low, high, charge->radius));
}

static void addPointChargeSse2(const LineCharge* charge, int row, int n, float* across, float* bottom) {
    addPointCharge(charge, row, n, across, bottom);
}

__attribute__((target("avx2"))) static void addPointChargeAvx2(const LineCharge* charge, int row, int n, float* across, float* bottom) {
    addPointCharge(charge, row, n, across, bottom);
}

static void sumSlopesTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    ElectricLinesTask* task = (ElectricLinesTask*)data;
    ElectricLines* lines = task->lines;
    const Simulation* simulation = task->simulation;
    const int n = simulation->cells_per_side, vertices_per_side = task->vertices_per_side, cells_per_vertex = n / vertices_per_side;
    const int first_row = vertices_per_side * thread_index / thread_count * cells_per_vertex, last_row = vertices_per_side * (thread_index + 1) / thread_count * cells_per_vertex;
    double* __restrict sums = lines->column_sums + (size_t)thread_index * n;
    float *left = lines->row_slopes + (size_t)thread_index * 2 * (n + 2), *bottom = left + n + 2;
    int* active = lines->active_charges + (size_t)thread_index * 4 * MAX_TOTAL_COPIES;
    int active_count = 0;
    memset(sums, 0, n * sizeof(double));
    for (int i = 0; i < lines->row_first_charge[first_row]; i++) if (lines->charges[i].last_row >= first_row) active[active_count++] = i;
    float across[MAX_CELLS_PER_SIDE];
    for (int row = first_row; row < last_row; row++) {
        simulationReadSlopes(simulation, row + simulation->first_row + 1, left, bottom);
        int kept_count = 0;
        for (int i = 0; i < active_count; i++) if (lines->charges[active[i]].last_row >= row) active[kept_count++] = active[i];
        active_count = kept_count;
        for (int i = lines->row_first_charge[row]; i < lines->row_first_charge[row + 1]; i++) active[active_count++] = i;
        for (int i = 0; i < active_count; i++) {
            if (simulation->uses_avx2) addPointChargeAvx2(&lines->charges[active[i]], row, n, across, bottom);
            else addPointChargeSse2(&lines->charges[active[i]], row, n, across, bottom);
        }
        // The first row has nothing below
        for (int column = 0; column < n && row > 0; column++) sums[column] += (double)bottom[column + 1];
        for (int i = lines->row_first_link[row]; i < lines->row_first_link[row + 1]; i++) {
            SectionLink* link = &lines->links[i];
            double difference = (double)left[link->column + 1];
            for (int j = 0; j < active_count; j++) {
                const LineCharge* charge = &lines->charges[active[j]];
                if (fabs(link->column - 0.5 - charge->x) > LINE_CHARGE_REACH * charge->radius + 1.0) continue;
                difference -= charge->strength * pointChargeDifference(row - charge->y, link->column - 1 - charge->x, link->column - charge->x, charge->radius);
            }
            link->difference = difference + sums[link->column - 1] - sums[link->column];
            link->thread = thread_index;
        }
        if (row % cells_per_vertex != linePhaseCell(0, cells_per_vertex)) continue;
        float* vertices = lines->sums + (size_t)(row / cells_per_vertex) * vertices_per_side;
        for (int i = 0; i < vertices_per_side; i++) vertices[i] = (float)sums[linePhaseCell(i, cells_per_vertex)];
    }
}

void electricLinesUpdate(ElectricLines* lines, ThreadPool* pool, int thread_count, const Simulation* simulation, int vertices_per_side) {
    if (!lines->is_valid) return;
    const int n = simulation->cells_per_side;
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (thread_count > vertices_per_side) thread_count = vertices_per_side;
    // The charges, sorted by row
    {
        memset(lines->row_first_charge, 0, (n + 1) * sizeof(int));
        const int shown_count = simulationShownCharges(simulation, lines->shown_charges);
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < shown_count; i++) {
                const StillCharge* charge = &lines->shown_charges[i];
                const Vector2 position = charge->position;
                if (charge->charge == 0.0) continue;
                double x = (position.x + 1.0) / simulation->cell_size - 0.5, y = (position.y + 1.0) / simulation->cell_size - 0.5;
                if (simulation->is_periodic[0]) x -= n * floor((x + 0.5) / n);
                if (simulation->is_periodic[1]) y -= n * floor((y + 0.5) / n);
                const double radius = charge->radius / simulation->cell_size, reach = LINE_CHARGE_REACH * radius + 1.0;
                const double strength = charge->charge / (2.0 * M_PI * sqrt(simulation->regular_coefficient) * simulation->cell_size);
                for (int j = 0; j < 9; j++) {
                    const double there_x = x + n * (j % 3 - 1), there_y = y + n * (j / 3 - 1);
                    if ((j % 3 != 1 && !simulation->is_periodic[0]) || (j / 3 != 1 && !simulation->is_periodic[1])) continue;
                    if (there_x + reach < 0.0 || there_x - reach > n || there_y + reach < 0.0 || there_y - reach > n) continue;
                    const int first_row = (int)fmin(fmax(there_y - reach, 0.0), n - 1), last_row = (int)fmin(ceil(there_y + reach), n - 1);
                    // First how many there are in each row, and then their places
                    if (pass == 0) lines->row_first_charge[first_row + 1]++;
                    else lines->charges[lines->row_first_charge[first_row]++] = {there_x, there_y, radius, strength, first_row, last_row};
                }
            }
            if (pass == 0) for (int row = 0; row < n; row++) lines->row_first_charge[row + 1] += lines->row_first_charge[row];
            else {
                // Each one has moved to the start of the next
                for (int row = n; row > 0; row--) lines->row_first_charge[row] = lines->row_first_charge[row - 1];
                lines->row_first_charge[0] = 0;
            }
        }
        lines->charge_count = lines->row_first_charge[n];
        lines->shown_charge_count = shown_count;
    }
    lines->vertices_per_side = vertices_per_side;
    lines->thread_count = thread_count;
    ElectricLinesTask task = {lines, simulation, vertices_per_side, 0.0, nullptr};
    threadPoolRun(pool, thread_count, sumSlopesTask, &task);

    // Instead of the sum of each thread, the one of all the previous ones. And then the offsets
    for (int column = 0; column < n; column++) {
        double sum = 0.0;
        for (int thread = 0; thread < thread_count; thread++) {
            const double own = lines->column_sums[(size_t)thread * n + column];
            lines->column_sums[(size_t)thread * n + column] = sum;
            sum += own;
        }
    }
    // At any point without charges the stream function changes like the integral of the magnetic field, and where there are currents it also decays
    const double duration = simulation->time - lines->time;
    lines->time = simulation->time;
    // A battery can keep a magnetic field forever in the region inside of a circuit. Following it the lines would never stop, although the electric field doesn't change.
    // The origin is free, so there they only follow what the field has more than its mean in the region
    if (simulation->has_batteries) {
        for (int i = 0; i < lines->region_count; i++) lines->regions[i].wave_sum = 0.0, lines->regions[i].sample_count = 0;
        const int step = (n + 255) / 256;
        int column_sections[MAX_CELLS_PER_SIDE];
        memcpy(column_sections, lines->column_first_section, n * sizeof(int));
        for (int row = 0; row < n; row += step) {
            for (int column = 0; column < n; column += step) {
                const int cell = simulationCell(simulation, column, row);
                if (!simulation->has_fluid[cell]) continue;
                while (column_sections[column] + 1 < lines->column_first_section[column + 1] && lines->sections[column_sections[column] + 1].first_row <= row) column_sections[column]++;
                LineRegion* region = &lines->regions[lines->sections[column_sections[column]].region];
                region->wave_sum += (double)simulationWave(simulation)[cell];
                region->sample_count++;
            }
        }
    }
    for (int column = 0; column < n; column++) {
        for (int i = lines->column_first_section[column]; i < lines->column_first_section[column + 1]; i++) {
            LineSection* section = &lines->sections[i];
            if (!section->is_root) continue;
            const double exponent = simulation->has_conductors ? duration * simulation->conductor_rates[simulation->conductor_cells[(size_t)section->first_row * n + column]] : 0.0;
            double wave = (double)simulationWave(simulation)[simulationCell(simulation, column, section->first_row)];
            if (simulation->has_batteries && exponent < 1e-12) { // also in an open switch
                const LineRegion* region = &lines->regions[section->region];
                wave = region->sample_count > 0 ? wave - region->wave_sum / region->sample_count : 0.0;
            }
            section->offset = exp(-exponent) * section->offset + (exponent > 1e-9 ? -expm1(-exponent) / exponent : 1.0) * duration * wave;
        }
    }
    for (int i = 0; i < lines->link_count; i++) {
        const bool is_backwards = lines->link_order[i] < 0;
        const SectionLink* link = &lines->links[is_backwards ? ~lines->link_order[i] : lines->link_order[i]];
        const double* sums = lines->column_sums + (size_t)link->thread * n;
        const double difference = link->difference + sums[link->column - 1] - sums[link->column];
        if (is_backwards) lines->sections[link->sections[0]].offset = lines->sections[link->sections[1]].offset - difference;
        else lines->sections[link->sections[1]].offset = lines->sections[link->sections[0]].offset + difference;
    }
}

double electricLinesSpacing(ElectricLines* lines, const Simulation* simulation, double lines_per_charge) {
    if (simulation->charge_count + simulation->still_charge_count == 0) {
        if (!lines->is_valid) return 1.0;
        // From the highest value to the lowest one there are less than around a charge, because in a wave they are in half of its length
        const int vertices_per_side = lines->vertices_per_side, step = (vertices_per_side + 255) / 256;
        for (int i = 0; i < lines->region_count; i++) lines->regions[i].lowest = INFINITY, lines->regions[i].highest = -INFINITY;
        for (int thread = 0; thread < lines->thread_count && lines->is_valid; thread++) {
            const double* column_sums = lines->column_sums + (size_t)thread * simulation->cells_per_side;
            const int first_row = vertices_per_side * thread / lines->thread_count, last_row = vertices_per_side * (thread + 1) / lines->thread_count;
            for (int i = 0; i < vertices_per_side; i += step) {
                const int column = linePhaseCell(i, simulation->cells_per_side / vertices_per_side);
                int section = lines->column_first_section[column];
                for (int row = (first_row + step - 1) / step * step; row < last_row; row += step) {
                    const int cell_row = linePhaseCell(row, simulation->cells_per_side / vertices_per_side);
                    while (section + 1 < lines->column_first_section[column + 1] && lines->sections[section + 1].first_row <= cell_row) section++;
                    if (!simulation->has_fluid[simulationCell(simulation, column, cell_row)]) continue;
                    const double value = (double)lines->sums[(size_t)row * vertices_per_side + i] + column_sums[column] + lines->sections[section].offset;
                    LineRegion* region = &lines->regions[lines->sections[section].region];
                    region->lowest = fmin(region->lowest, value);
                    region->highest = fmax(region->highest, value);
                }
            }
        }
        double range = 0.0;
        for (int i = 0; i < lines->region_count; i++) range = fmax(range, lines->regions[i].highest - lines->regions[i].lowest);
        const double wanted = fmax(range * sqrt(simulation->regular_coefficient) * simulation->cell_size / (0.4 * lines_per_charge), 1e-12);
        if (!(wanted < 1.5 * lines->spacing && wanted > 0.5 * lines->spacing)) lines->spacing = wanted;
        return lines->spacing;
    }
    double strengths[MAX_PULSES], strongest = 0.0, total = 0.0;
    int strength_count = 0;
    for (int i = 0; i < simulation->charge_count + simulation->still_charge_count; i++) {
        const int still = i - simulation->charge_count;
        const double strength = fabs(still < 0 ? simulation->charges[i].charge : simulation->still_charges[still].charge);
        strongest = fmax(strongest, strength);
        total += strength;
        bool is_new = true;
        for (int j = 0; j < strength_count; j++) is_new = is_new && strengths[j] != strength;
        if (is_new && strength_count < MAX_PULSES) strengths[strength_count++] = strength;
    }
    if (strongest == 0.0) return 1.0;
    const int first_count = (int)fmin(fmax(round(fmin(lines_per_charge, MAX_CHARGE_LINES * strongest / total)), 1.0), MAX_LINES_PER_CHARGE);
    int best_count = first_count;
    double least = INFINITY;
    for (int count = first_count; count <= MAX_LINES_PER_CHARGE && least > 0.02; count++) {
        double worst = 0.0;
        for (int i = 0; i < strength_count; i++) {
            const double own = strengths[i] / strongest * count;
            worst = fmax(worst, fabs(own - round(own)));
        }
        if (worst >= least) continue;
        least = worst;
        best_count = count;
    }
    return strongest / best_count;
}

static void writeLinePhasesTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    const ElectricLinesTask* task = (const ElectricLinesTask*)data;
    const ElectricLines* lines = task->lines;
    const Simulation* simulation = task->simulation;
    const int n = simulation->cells_per_side, vertices_per_side = task->vertices_per_side, cells_per_vertex = n / vertices_per_side;
    const int first_row = vertices_per_side * thread_index / thread_count, last_row = vertices_per_side * (thread_index + 1) / thread_count;
    const double* column_sums = lines->column_sums + (size_t)thread_index * n;
    const double lines_per_unit = 1.0 / task->spacing;
    int current[MAX_CELLS_PER_SIDE]; // section of each vertex
    for (int i = 0; i < vertices_per_side; i++) current[i] = lines->column_first_section[linePhaseCell(i, cells_per_vertex)];
    for (int row = first_row; row < last_row; row++) {
        const int cell_row = linePhaseCell(row, cells_per_vertex);
        const uint8_t* has_fluid = simulation->has_fluid + simulationCell(simulation, 0, cell_row);
        const float* sums = lines->sums + (size_t)row * vertices_per_side;
        uint16_t* phases = task->phases + 2 * (size_t)row * vertices_per_side;
        for (int i = 0; i < vertices_per_side; i++) {
            const int column = linePhaseCell(i, cells_per_vertex), end = lines->column_first_section[column + 1];
            while (current[i] + 1 < end && lines->sections[current[i] + 1].first_row <= cell_row) current[i]++;
            const uint8_t* conductors = simulation->conductor_cells;
            // Conductors start at 0 without any field inside, and that can't be a line
            const double shift = conductors && conductors[(size_t)cell_row * n + column] != 0 ? 0.5 * task->spacing : 0.0;
            phases[2 * i] = has_fluid[column] ? linePhase((double)sums[i] + column_sums[column] + lines->sections[current[i]].offset + shift, lines_per_unit) : INVALID_PHASE;
            // At the surface of a conductor the last vertices inside separate the values of both sides
            if (!conductors || conductors[(size_t)cell_row * n + column] == 0) continue;
            for (int j = 0; j < 9; j++) {
                const int x = column + (j % 3 - 1) * cells_per_vertex, y = cell_row + (j / 3 - 1) * cells_per_vertex;
                if (x >= 0 && x < n && y >= 0 && y < n && conductors[(size_t)y * n + x] != conductors[(size_t)cell_row * n + column]) phases[2 * i] = INVALID_PHASE;
            }
        }
    }
}

void electricLinesWritePhases(const ElectricLines* lines, ThreadPool* pool, int thread_count, const Simulation* simulation, double spacing, uint16_t* phases, int vertices_per_side) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (thread_count > vertices_per_side) thread_count = vertices_per_side; // the same rows as in electricLinesUpdate
    if (!lines->is_valid) {
        for (size_t i = 0; i < (size_t)vertices_per_side * vertices_per_side; i++) phases[2 * i] = INVALID_PHASE;
        return;
    }
    // The stream function is D divided by the speed of light
    // Around a charge the phase turns too fast to be interpolated, so the shader adds the turns of the closest ones to what is left. Any charge can be
    // missing in a tile, only the interpolation is worse
    const int n = simulation->cells_per_side, cells_per_vertex = n / vertices_per_side, tiles_per_side = lineTilesPerSide(vertices_per_side), tile_size = vertices_per_side / tiles_per_side;
    LineTile* const tiles = lines->tiles;
    memset(tiles, 0, (size_t)tiles_per_side * tiles_per_side * sizeof(LineTile));
    for (int i = 0; i < lines->shown_charge_count; i++) {
        const StillCharge* charge = &lines->shown_charges[i];
        const double line_count = round(charge->charge / spacing), reach = 2.0 + 1.6 * fabs(line_count); // there a vertex has a tenth of a turn
        if (line_count == 0.0) continue;
        double position[2] = {charge->position.x, charge->position.y};
        for (int axis = 0; axis < 2; axis++) {
            position[axis] = (position[axis] + 1.0) / simulation->cell_size - 0.5;
            if (simulation->is_periodic[axis]) position[axis] -= n * floor((position[axis] + 0.5) / n);
            position[axis] = (position[axis] - linePhaseCell(0, cells_per_vertex)) / cells_per_vertex;
        }
        for (int image = 0; image < 9; image++) {
            if ((image % 3 != 1 && !simulation->is_periodic[0]) || (image / 3 != 1 && !simulation->is_periodic[1])) continue;
            const double x = position[0] + vertices_per_side * (image % 3 - 1), y = position[1] + vertices_per_side * (image / 3 - 1);
            if (x + reach < 0.0 || x - reach > vertices_per_side || y + reach < 0.0 || y - reach > vertices_per_side) continue;
            const int first_column = (int)fmax((x - reach) / tile_size, 0.0), last_column = (int)fmin((x + reach) / tile_size, tiles_per_side - 1);
            const int first_row = (int)fmax((y - reach) / tile_size, 0.0), last_row = (int)fmin((y + reach) / tile_size, tiles_per_side - 1);
            for (int row = first_row; row <= last_row; row++) {
                for (int column = first_column; column <= last_column; column++) {
                    // With too many the ones that change faster stay, and they are the first ones
                    LineTile* tile = &tiles[row * tiles_per_side + column];
                    const double center_x = (column + 0.5) * tile_size, center_y = (row + 0.5) * tile_size;
                    LineTileCharge added = {(float)x, (float)y, (float)line_count};
                    float added_change = (float)(fabs(line_count) / fmax(hypot(x - center_x, y - center_y), 0.5 * tile_size));
                    for (LineTileCharge& other : tile->charges) {
                        const float change = (float)(fabs((double)other.line_count) / fmax(hypot((double)other.x - center_x, (double)other.y - center_y), 0.5 * tile_size));
                        if (other.line_count != 0.0f && change >= added_change) continue;
                        const LineTileCharge previous = other;
                        other = added;
                        added = previous;
                        added_change = change;
                        if (added.line_count == 0.0f) break;
                    }
                }
            }
        }
    }
    memcpy(phases + 2 * (size_t)vertices_per_side * vertices_per_side, tiles, (size_t)tiles_per_side * tiles_per_side * sizeof(LineTile));
    ElectricLinesTask task = {(ElectricLines*)lines, simulation, vertices_per_side, spacing / (sqrt(simulation->regular_coefficient) * simulation->cell_size), phases};
    threadPoolRun(pool, thread_count, writeLinePhasesTask, &task);
}
