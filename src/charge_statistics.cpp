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
}

void chargeStatisticsStart(ChargeStatistics* statistics, const Simulation* simulation) {
    statistics->is_relativistic = simulation->has_relativistic_charges;
    statistics->wave_speed = sqrt(simulation->regular_coefficient) * simulation->cell_size;
    statistics->species_count = statistics->point_count = 0;
    statistics->sample_count = 0;
    statistics->velocity_range = 0.0;
    statistics->has_energies = false;
    for (int& species : statistics->pulse_species) species = -1;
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
    if (has_field_energy) {
        simulationFieldEnergy(simulation, pool, thread_count, &statistics->energies[ENERGY_ELECTRIC], &statistics->energies[ENERGY_MAGNETIC]);
        statistics->energies[ENERGY_TOTAL] = kinetic_energy + statistics->energies[ENERGY_ELECTRIC] + statistics->energies[ENERGY_MAGNETIC];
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

double equilibriumSpeedDensity(const ChargeStatistics* statistics, const ChargeSpecies* species, double speed) {
    const double temperature = 0.5 * (species->temperatures[0] + species->temperatures[1]), mass = species->mass;
    if (!(temperature > 0.0)) return 0.0;
    if (!statistics->is_relativistic) return mass * speed / temperature * exp(-0.5 * mass * speed * speed / temperature);
    const double square_wave_speed = statistics->wave_speed * statistics->wave_speed, ratio = mass / temperature, rest = ratio * square_wave_speed;
    const double kinetic = speed * speed / (1.0 + sqrt(1.0 + speed * speed / square_wave_speed)); // divided by the mass
    return ratio * rest / (1.0 + rest) * speed * exp(-ratio * kinetic);
}
