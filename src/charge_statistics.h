#pragma once

#include "memory_arena.h"
#include "scene.h"
#include "simulation.h"
#include "thread_pool.h"

#include <stdint.h>

// Statistics of the charges that the fields push. Boltzmann's constant is 1, so temperatures are energies.
//
// A species is all the charges with the same charge and mass, also if they come from different things in the scene: two beams that go through each other are one,
// far from equilibrium. Only the ones inside of the domain count.

const int MAX_SPEED_BINS = 48;
const int MAX_STATISTICS_SAMPLES = 8192;
const int MAX_SPECTRUM_SIDE = 256;        // points of the field that is transformed
const int SPECTRUM_UPDATE_INTERVAL = 8;   // updates between two samples of the spectrum, that are almost the same if they are close

struct ChargeSpecies {
    double charge, mass;
    int count;
    Vector2 mean_velocity;
    // In each direction, from how much the velocities differ from the mean one. In equilibrium both are the same. With relativity it is the average of the
    // momentum by the velocity, seen by who goes with the mean velocity: that is the temperature too
    double temperatures[2];
    // How many there are at each speed relative to the mean velocity, by unit of speed and with a total of 1. With relativity it is the momentum divided by the mass
    float densities[MAX_SPEED_BINS];
    int bin_count;
    double speed_range; // where the last bin ends
};

struct ChargePoint {
    float position[2], velocity[2]; // with relativity the momentum divided by the mass
    uint8_t species;
    bool started_forwards; // towards positive x
};

enum ChargeEnergy {
    ENERGY_KINETIC,
    ENERGY_ELECTRIC,
    ENERGY_MAGNETIC,
    ENERGY_HEAT, // what the lenses that conduct have taken since the energy is measured. It is the sum of what they take in each update, and not exact
    ENERGY_BATTERIES, // the opposite of what they have given since then, the same way
    ENERGY_TOTAL,
    ENERGY_COUNT,
};

struct ChargeStatistics {
    bool is_relativistic;
    double wave_speed;
    ChargeSpecies species[MAX_PULSES];
    int species_count;
    int pulse_species[MAX_PULSES]; // -1 for the ones that are not charges that the fields push
    ChargePoint* points;
    int point_count;
    double velocity_range; // of the points, in both directions. It doesn't follow every small change
    double energies[ENERGY_COUNT], first_energies[ENERGY_COUNT];
    bool has_energies; // the first ones
    double battery_power; // like heat_power
    double heat_power, heat_time; // of the last update with energies. The time is NaN if it was not the previous one

    // In each update, in circular arrays. NaN where there is nothing
    int64_t sample_count; // since the start, only the last ones are kept
    float* times;
    float* temperature_samples[MAX_PULSES][2];
    float* energy_samples[ENERGY_COUNT]; // how much they have changed since the first ones

    // Temperature of the waves of the magnetic field. In equilibrium the magnetic energy of each mode is half of the temperature, also with charges. Only in periodic
    // domains that are empty apart from the charges, there the modes are plane waves. Index i has the ones with some i waves in the domain
    bool has_plane_waves;
    int spectrum_side, block_side; // the second one in cells
    double mode_temperatures[MAX_SPECTRUM_SIDE / 2]; // averages
    double mode_charge_temperature; // average in the same time, of all the charges that the fields push
    int mode_count;                 // of the previous array, 0 until there is a sample
    double spectrum_start, spectrum_time;
    int updates_since_spectrum;
    double* spectrum[2]; // real and imaginary parts
};

void chargeStatisticsInitialize(ChargeStatistics* statistics, MemoryArena* arena);
// When a simulation starts
void chargeStatisticsStart(ChargeStatistics* statistics, const Simulation* simulation);
// Everything at the instant of the wave. The energy of the fields is only computed if it is asked for, it reads the whole grid. continues is false if there
// was some time without updates
void chargeStatisticsUpdate(ChargeStatistics* statistics, ThreadPool* pool, int thread_count, const Simulation* simulation, bool has_field_energy, bool continues);
// After the other one. averaging_time is the simulated time that the averages remember
void chargeStatisticsUpdateSpectrum(ChargeStatistics* statistics, ThreadPool* pool, int thread_count, const Simulation* simulation, double averaging_time, bool continues);
// The density that a species would have at some speed in equilibrium, with the same energy: the distribution of Maxwell, or the one of Jüttner with relativity
double equilibriumSpeedDensity(const ChargeStatistics* statistics, const ChargeSpecies* species, double speed);
