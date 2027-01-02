#include "charge_statistics.h"

#include <math.h>
#include <string.h>

void chargeStatisticsInitialize(ChargeStatistics* statistics, MemoryArena* arena) {
    *statistics = {};
    statistics->points = memoryArenaPushArray<ChargePoint>(arena, MAX_TOTAL_COPIES);
    statistics->times = memoryArenaPushArray<float>(arena, MAX_STATISTICS_SAMPLES);
    for (auto& samples : statistics->temperature_samples) {
        for (float*& values : samples) values = memoryArenaPushArray<float>(arena, MAX_STATISTICS_SAMPLES);
    }
    for (float*& values : statistics->energy_samples) values = memoryArenaPushArray<float>(arena, MAX_STATISTICS_SAMPLES);
    for (double*& part : statistics->spectrum) part = memoryArenaPushArray<double>(arena, MAX_SPECTRUM_SIDE * MAX_SPECTRUM_SIDE);
}

void chargeStatisticsStart(ChargeStatistics* statistics, const Simulation* simulation) {
    statistics->is_relativistic = simulation->has_relativistic_charges;
    statistics->wave_speed = sqrt(simulation->regular_coefficient) * simulation->cell_size;
    statistics->species_count = statistics->point_count = 0;
    statistics->sample_count = 0;
    statistics->velocity_range = 0.0;
    statistics->has_energies = false;
    statistics->energies[ENERGY_HEAT] = statistics->energies[ENERGY_BATTERIES] = 0.0;
    statistics->heat_time = NAN;
    for (int& species : statistics->pulse_species) species = -1;

    // The biggest power of two that the grid can be reduced to
    const int cells_per_side = simulation->cells_per_side;
    statistics->spectrum_side = 1;
    while (statistics->spectrum_side < MAX_SPECTRUM_SIDE && cells_per_side % (2 * statistics->spectrum_side) == 0) statistics->spectrum_side *= 2;
    statistics->block_side = cells_per_side / statistics->spectrum_side;
    statistics->mode_count = 0;
    int64_t empty_cell_count = 0;
    for (int row = 1; row <= simulation->rows; row++) {
        for (int i = simulation->row_first_run[row]; i < simulation->row_end_run[row]; i++) {
            const RegularRun* run = &simulation->regular_runs[i];
            if (simulation->mass[run->first_cell] == 1.0 && (double)run->coefficient == (double)(Real)simulation->regular_coefficient) empty_cell_count += run->cell_count;
        }
    }
    statistics->has_plane_waves = simulation->is_periodic[0] && simulation->is_periodic[1] && empty_cell_count == (int64_t)cells_per_side * cells_per_side && statistics->spectrum_side >= 16;

    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        if (charge->motion.free_mass == 0.0 || statistics->pulse_species[charge->pulse] >= 0) continue;
        int index = 0;
        while (index < statistics->species_count && (statistics->species[index].charge != charge->charge || statistics->species[index].mass != charge->motion.free_mass)) index++;
        if (index == statistics->species_count) {
            statistics->species[index] = {};
            statistics->species[index].charge = charge->charge;
            statistics->species[index].mass = charge->motion.free_mass;
            statistics->species_count++;
        }
        statistics->pulse_species[charge->pulse] = index;
    }
}

// The ranges of the plots grow at once, and only shrink when they are much bigger
static double updatedRange(double range, double highest) {
    return highest > range || highest < 0.5 * range ? 1.15 * highest : range;
}

void chargeStatisticsUpdate(ChargeStatistics* statistics, ThreadPool* pool, int thread_count, const Simulation* simulation, bool has_field_energy, bool continues) {
    const double inverse_wave_speed = statistics->is_relativistic ? 1.0 / statistics->wave_speed : 0.0; // 0 makes what follows the formulas without relativity
    for (int i = 0; i < statistics->species_count; i++) {
        statistics->species[i].count = 0;
        statistics->species[i].mean_velocity = {};
    }

    // Where they are, how fast they go, and their energy
    double kinetic_energy = 0.0, highest_velocity = 0.0;
    statistics->point_count = 0;
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        if (charge->motion.free_mass == 0.0) continue;
        Vector2 velocity;
        Vector2 position = simulationChargePosition(simulation, charge, simulation->time, &velocity);
        if (simulation->is_periodic[0]) position.x -= 2.0 * floor(0.5 * (position.x + 1.0));
        if (simulation->is_periodic[1]) position.y -= 2.0 * floor(0.5 * (position.y + 1.0));
        if (!(fabs(position.x) <= 1.0) || !(fabs(position.y) <= 1.0)) continue;
        velocity = simulationProperVelocity(simulation, charge);
        const double square = velocity.x * velocity.x + velocity.y * velocity.y, factor = sqrt(1.0 + square * inverse_wave_speed * inverse_wave_speed);
        const int index = statistics->pulse_species[charge->pulse];
        ChargeSpecies* species = &statistics->species[index];
        statistics->points[statistics->point_count++] = {{(float)position.x, (float)position.y}, {(float)velocity.x, (float)velocity.y}, (uint8_t)index, charge->motion.velocity.x > 0.0};
        species->count++;
        species->mean_velocity = {species->mean_velocity.x + velocity.x / factor, species->mean_velocity.y + velocity.y / factor};
        kinetic_energy += species->mass * square / (1.0 + factor); // (factor - 1) c^2 without subtracting similar numbers
        highest_velocity = fmax(highest_velocity, fmax(fabs(velocity.x), fabs(velocity.y)));
    }
    statistics->velocity_range = updatedRange(statistics->velocity_range, highest_velocity);

    // Relative to the mean velocity of each species. With relativity, seen by someone with that velocity. What is simultaneous in the simulation is not
    // for them, so each charge counts by how its energy changes
    for (int index = 0; index < statistics->species_count; index++) {
        ChargeSpecies* species = &statistics->species[index];
        species->temperatures[0] = species->temperatures[1] = 0.0;
        memset(species->densities, 0, sizeof(species->densities));
        if (species->count == 0) continue;
        species->mean_velocity = {species->mean_velocity.x / species->count, species->mean_velocity.y / species->count};
        const Vector2 mean = {species->mean_velocity.x * inverse_wave_speed, species->mean_velocity.y * inverse_wave_speed};
        const double mean_square = mean.x * mean.x + mean.y * mean.y, mean_factor = 1.0 / sqrt(1.0 - fmin(mean_square, 1.0 - 1e-15));
        species->bin_count = (int)fmin(fmax(2.0 * cbrt(species->count), 8.0), MAX_SPEED_BINS);
        double highest_speed = 0.0, weight_sum = 0.0;
        for (int pass = 0; pass < 2; pass++) {
            // First the temperatures and the range, and then the bins
            for (int i = 0; i < statistics->point_count; i++) {
                const ChargePoint* point = &statistics->points[i];
                if (point->species != index) continue;
                const double x = point->velocity[0], y = point->velocity[1], factor = sqrt(1.0 + (x * x + y * y) * inverse_wave_speed * inverse_wave_speed);
                const double along = x * mean.x + y * mean.y; // by the mean velocity
                // (mean_factor - 1) / mean^2 is mean_factor^2 / (mean_factor + 1)
                const double change = along * mean_factor * mean_factor / (mean_factor + 1.0) * inverse_wave_speed;
                const double relative_x = x + change * species->mean_velocity.x - mean_factor * factor * species->mean_velocity.x, relative_y = y + change * species->mean_velocity.y - mean_factor * factor * species->mean_velocity.y;
                const double relative_factor = mean_factor * (factor - along * inverse_wave_speed), weight = relative_factor / factor, speed = hypot(relative_x, relative_y);
                if (pass == 0) {
                    weight_sum += weight;
                    species->temperatures[0] += weight * species->mass * relative_x * relative_x / relative_factor;
                    species->temperatures[1] += weight * species->mass * relative_y * relative_y / relative_factor;
                    highest_speed = fmax(highest_speed, speed);
                } else if (species->speed_range > 0.0) {
                    const int bin = (int)(speed / species->speed_range * species->bin_count);
                    species->densities[bin < species->bin_count ? bin : species->bin_count - 1] += (float)(weight / weight_sum * species->bin_count / species->speed_range);
                }
            }
            if (pass == 1) break;
            species->speed_range = updatedRange(species->speed_range, highest_speed);
            // The mean velocity comes from the same charges
            const double part = species->count > 1 ? species->count / (species->count - 1.0) / weight_sum : 0.0;
            species->temperatures[0] *= part;
            species->temperatures[1] *= part;
        }
    }

    statistics->energies[ENERGY_KINETIC] = kinetic_energy;
    if (!has_field_energy || !continues) statistics->heat_time = NAN;
    if (has_field_energy) {
        const double heat_power = simulationHeatPower(simulation, pool, thread_count), battery_power = simulationBatteryPower(simulation, pool, thread_count);
        if (!isnan(statistics->heat_time)) {
            const double duration = simulation->time - statistics->heat_time;
            statistics->energies[ENERGY_HEAT] += 0.5 * duration * (statistics->heat_power + heat_power);
            statistics->energies[ENERGY_BATTERIES] -= 0.5 * duration * (statistics->battery_power + battery_power);
        }
        statistics->heat_power = heat_power;
        statistics->battery_power = battery_power;
        statistics->heat_time = simulation->time;
        simulationFieldEnergy(simulation, pool, thread_count, &statistics->energies[ENERGY_ELECTRIC], &statistics->energies[ENERGY_MAGNETIC]);
        statistics->energies[ENERGY_ELECTRIC] += simulationCoreEnergy(simulation, pool, thread_count);
        statistics->energies[ENERGY_TOTAL] = kinetic_energy + statistics->energies[ENERGY_ELECTRIC] + statistics->energies[ENERGY_MAGNETIC] + statistics->energies[ENERGY_HEAT] + statistics->energies[ENERGY_BATTERIES];
        if (!statistics->has_energies) memcpy(statistics->first_energies, statistics->energies, sizeof(statistics->energies));
        statistics->has_energies = true;
    }

    // A sample without anything separates what comes after some time without them. At the same time as the last one it replaces it
    const float time = (float)simulation->time;
    for (int pass = continues || statistics->sample_count == 0 ? 1 : 0; pass < 2; pass++) {
        if (pass == 1 && statistics->sample_count > 0 && statistics->times[(statistics->sample_count - 1) % MAX_STATISTICS_SAMPLES] == time && continues) statistics->sample_count--;
        const int place = (int)(statistics->sample_count++ % MAX_STATISTICS_SAMPLES);
        statistics->times[place] = time;
        for (int i = 0; i < statistics->species_count; i++) {
            for (int axis = 0; axis < 2; axis++) statistics->temperature_samples[i][axis][place] = pass == 1 && statistics->species[i].count > 1 ? (float)statistics->species[i].temperatures[axis] : NAN;
        }
        for (int i = 0; i < ENERGY_COUNT; i++) statistics->energy_samples[i][place] = pass == 1 && has_field_energy ? (float)(statistics->energies[i] - statistics->first_energies[i]) : NAN;
    }
}

// In place. The count is a power of two up to MAX_SPECTRUM_SIDE, and cosines and sines have the ones of each part of a turn
static void fourierTransform(double* real, double* imaginary, int count, const double* cosines, const double* sines) {
    for (int i = 1, j = 0; i < count; i++) {
        int bit = count / 2;
        for (; j & bit; bit /= 2) j ^= bit;
        j ^= bit;
        if (i >= j) continue;
        const double first = real[i], second = imaginary[i];
        real[i] = real[j], imaginary[i] = imaginary[j];
        real[j] = first, imaginary[j] = second;
    }
    for (int half = 1; half < count; half *= 2) {
        for (int start = 0; start < count; start += 2 * half) {
            for (int i = start; i < start + half; i++) {
                const int angle = (i - start) * (count / (2 * half)), j = i + half;
                const double x = real[j] * cosines[angle] + imaginary[j] * sines[angle], y = imaginary[j] * cosines[angle] - real[j] * sines[angle];
                real[j] = real[i] - x, imaginary[j] = imaginary[i] - y;
                real[i] += x, imaginary[i] += y;
            }
        }
    }
}

struct SpectrumTask {
    ChargeStatistics* statistics;
    const Simulation* simulation;
    double cosines[MAX_SPECTRUM_SIDE / 2], sines[MAX_SPECTRUM_SIDE / 2];
};

static void spectrumTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    const SpectrumTask* task = (const SpectrumTask*)data;
    const ChargeStatistics* statistics = task->statistics;
    const Simulation* simulation = task->simulation;
    const int side = statistics->spectrum_side, block_side = statistics->block_side;
    double *real = statistics->spectrum[0], *imaginary = statistics->spectrum[1];
    // The average of each block, and the rows
    for (int row = side * thread_index / thread_count; row < side * (thread_index + 1) / thread_count; row++) {
        double *row_real = real + row * side, *row_imaginary = imaginary + row * side;
        memset(row_real, 0, side * sizeof(double));
        memset(row_imaginary, 0, side * sizeof(double));
        for (int i = 0; i < block_side; i++) {
            const Real* values = simulation->fields.velocity + (size_t)(row * block_side + i + 1 + simulation->first_row) * simulation->stride + simulation->first_column + 1;
            for (int column = 0; column < side; column++) {
                Real sum = 0;
                for (int j = 0; j < block_side; j++) sum += values[column * block_side + j];
                row_real[column] += (double)sum;
            }
        }
        fourierTransform(row_real, row_imaginary, side, task->cosines, task->sines);
    }
    threadPoolBarrier(pool);
    // The columns. The other half has the same, conjugated. The first part has the squares in the end
    const int column_count = side / 2 + 1;
    for (int column = column_count * thread_index / thread_count; column < column_count * (thread_index + 1) / thread_count; column++) {
        double column_real[MAX_SPECTRUM_SIDE], column_imaginary[MAX_SPECTRUM_SIDE];
        for (int row = 0; row < side; row++) column_real[row] = real[row * side + column], column_imaginary[row] = imaginary[row * side + column];
        fourierTransform(column_real, column_imaginary, side, task->cosines, task->sines);
        for (int row = 0; row < side; row++) real[row * side + column] = column_real[row] * column_real[row] + column_imaginary[row] * column_imaginary[row];
    }
}

void chargeStatisticsUpdateSpectrum(ChargeStatistics* statistics, ThreadPool* pool, int thread_count, const Simulation* simulation, double averaging_time, bool continues) {
    if (!statistics->has_plane_waves || statistics->point_count == 0) return;
    if (!continues) statistics->mode_count = 0;
    if (statistics->mode_count > 0 && ++statistics->updates_since_spectrum < SPECTRUM_UPDATE_INTERVAL) return;
    statistics->updates_since_spectrum = 0;
    const int side = statistics->spectrum_side, block_side = statistics->block_side;
    static SpectrumTask task;
    task.statistics = statistics;
    task.simulation = simulation;
    for (int i = 0; i < side / 2; i++) {
        task.cosines[i] = cos(2.0 * M_PI * i / side);
        task.sines[i] = sin(2.0 * M_PI * i / side);
    }
    threadPoolRun(pool, thread_count, spectrumTask, &task);

    // What the averages of the blocks take from each wave, in one direction
    double inverse_responses[MAX_SPECTRUM_SIDE / 2 + 1];
    for (int i = 0; i <= side / 2; i++) {
        const double response = i == 0 ? 1.0 : sin(M_PI * i / side) / (block_side * sin(M_PI * i / (side * block_side)));
        inverse_responses[i] = 1.0 / (response * response);
    }
    double sums[MAX_SPECTRUM_SIDE / 2] = {};
    int counts[MAX_SPECTRUM_SIDE / 2] = {};
    for (int row = 0; row < side; row++) {
        const int y = row <= side / 2 ? row : side - row;
        for (int x = 0; x <= side / 2; x++) {
            const int mode = (int)(sqrt((double)(x * x + y * y)) + 0.5), copies = x == 0 || x == side / 2 ? 1 : 2;
            if (mode >= side / 2) break;
            sums[mode] += copies * statistics->spectrum[0][row * side + x] * inverse_responses[x] * inverse_responses[y];
            counts[mode] += copies;
        }
    }
    // The temperature is twice the magnetic energy, field^2 / 2 in each unit of the area. The transform is the field by the number of cells
    const double cell_count = (double)simulation->cells_per_side * simulation->cells_per_side, factor = 4.0 / (cell_count * cell_count);
    double charge_temperature = 0.0;
    for (int i = 0; i < statistics->species_count; i++) {
        const ChargeSpecies* species = &statistics->species[i];
        charge_temperature += 0.5 * (species->temperatures[0] + species->temperatures[1]) * species->count / statistics->point_count;
    }

    // All the time counts the same until the averages have as much as they remember
    if (statistics->mode_count == 0) {
        statistics->spectrum_start = simulation->time;
        statistics->mode_charge_temperature = 0.0;
        memset(statistics->mode_temperatures, 0, sizeof(statistics->mode_temperatures));
    }
    const double duration = simulation->time - statistics->spectrum_start;
    double weight = 1.0;
    if (statistics->mode_count > 0) weight = duration > 0.0 ? fmin((simulation->time - statistics->spectrum_time) / fmin(duration, averaging_time), 1.0) : 0.0;
    statistics->mode_count = side / 2;
    statistics->spectrum_time = simulation->time;
    for (int i = 0; i < side / 2; i++) statistics->mode_temperatures[i] += weight * (factor * sums[i] / counts[i] - statistics->mode_temperatures[i]);
    statistics->mode_charge_temperature += weight * (charge_temperature - statistics->mode_charge_temperature);
}

double equilibriumSpeedDensity(const ChargeStatistics* statistics, const ChargeSpecies* species, double speed) {
    const double temperature = 0.5 * (species->temperatures[0] + species->temperatures[1]), mass = species->mass;
    if (!(temperature > 0.0)) return 0.0;
    if (!statistics->is_relativistic) return mass * speed / temperature * exp(-0.5 * mass * speed * speed / temperature);
    const double square_wave_speed = statistics->wave_speed * statistics->wave_speed, ratio = mass / temperature, rest = ratio * square_wave_speed;
    const double kinetic = speed * speed / (1.0 + sqrt(1.0 + speed * speed / square_wave_speed)); // divided by the mass
    return ratio * rest / (1.0 + rest) * speed * exp(-ratio * kinetic);
}
