#pragma once

#include "block_allocator.h"
#include "charge_statistics.h"
#include "memory_arena.h"
#include "renderer.h"
#include "scene.h"
#include "scene_file.h"
#include "simulation.h"

struct GLFWwindow;

// User interface: panels, scene editor, camera and scene files. The rest of the
// program only reads what it asks for.

const int MAX_EDIT_HISTORY = 64;
const int MAX_DRAWN_POINTS = 128;

enum EditorTool { // in the order of the toolbar
    TOOL_SELECT,
    TOOL_DRAW, // closed contours of lines, point by point
    // These place something with a click, or with a drag that chooses its size
    TOOL_CIRCLE,
    TOOL_ELLIPSE,
    TOOL_RECTANGLE,
    TOOL_BLOB,
    TOOL_MIRROR,
    TOOL_LENS,
    TOOL_GRATING,
    TOOL_BATTERY,
    TOOL_PULSE,
    TOOL_BEAM,
    TOOL_CHARGE,
};

enum SelectionType {
    SELECTION_NONE,
    SELECTION_SHAPE,
    SELECTION_PULSE,
    SELECTION_GROUP, // two or more things
};

enum DragType {
    DRAG_NONE,
    DRAG_VIEW,
    DRAG_SELECTION,
    DRAG_HANDLE,
    DRAG_ROTATION,
    DRAG_SCALE,
    DRAG_SPACING, // of a repeater
    DRAG_COPY_ROTATION, // of each copy of a repeater in its place
    DRAG_MOTION, // its velocity or the point it turns around
    DRAG_PLACEMENT, // of something new
    DRAG_PROBE,
    DRAG_PROFILE, // one of its ends
    DRAG_METER,   // the same, drag_point is two times the index of the meter, and one more for the second end
    DRAG_AREA, // selects what is inside
    DRAG_SHAPE, // in the simulation, without changing the scene
};

// Things that would lose unsaved changes
enum FileAction {
    FILE_ACTION_NONE,
    FILE_ACTION_NEW,
    FILE_ACTION_OPEN,
    FILE_ACTION_QUIT,
};

// What the next click in the view of the simulation places
enum MeasureTool {
    MEASURE_NONE,
    MEASURE_PROBE,
    MEASURE_PROFILE,
    MEASURE_METER, // the first one of each MeterType, in the same order
    MEASURE_VOLTAGE = MEASURE_METER,
    MEASURE_CURRENT,
    MEASURE_CHARGE,
    MEASURE_FLUX,
};

const int MAX_PROBES = 4;
const int MAX_PROBE_SAMPLES = 8192;

// Amplitude of some points in each frame, in a circular array.
struct ProbeSamples {
    float times[MAX_PROBE_SAMPLES];
    float values[MAX_PROBES][MAX_PROBE_SAMPLES]; // NaN without a probe or in the solid
    int64_t count; // since the start, only the last ones are kept
};

// Between two points: the voltage from the first one to the second one, the current that crosses the line, or the charge or the magnetic flux in the rectangle between them
enum MeterType {
    METER_VOLTAGE,
    METER_CURRENT,
    METER_CHARGE,
    METER_FLUX,
    METER_TYPE_COUNT,
};
struct Meter {
    MeterType type;
    Vector2 ends[2];
};
const int MAX_METERS = 8;

// Like ProbeSamples
struct MeterSamples {
    float times[MAX_PROBE_SAMPLES];
    float values[MAX_METERS][MAX_PROBE_SAMPLES];
    float totals[MAX_METERS][MAX_PROBE_SAMPLES]; // of the currents, with the displacement one
    int64_t count;
};

// Energy that the batteries give and that turns into heat in each unit of time, see simulationElementPowers. Like ProbeSamples
struct PowerSamples {
    float times[MAX_PROBE_SAMPLES];
    float batteries[MAX_PROBE_SAMPLES], heats[MAX_PROBE_SAMPLES]; // of everything
    int64_t count;
    double element_batteries[MAX_SHAPES], element_heats[MAX_SHAPES]; // of the last time
};

struct SimulationStatus {
    bool is_valid;
    char error[512]; // why the current scene can't be simulated
    double time, time_step;
    double speed_ratio; // simulated speed / requested speed
    const char* notice;  // why the graphics device doesn't have the simulation, or null
    bool uses_graphics_device;
    int cells_per_side, irregular_cell_count;
};

// Where the steps are done. In the same order as the names in main.cpp and interface.cpp
enum SimulationDevice {
    SIMULATION_DEVICE_AUTOMATIC, // in the graphics device, unless it is slower or the scene needs the processor
    SIMULATION_DEVICE_PROCESSOR,
    SIMULATION_DEVICE_GRAPHICS,  // also if it is slower
};

// Where the sliders start, and go back to
const double DEFAULT_SIMULATION_SPEED = 0.3, DEFAULT_AVERAGING_TIME = 1.0, DEFAULT_LINES_PER_CHARGE = 16.0;
const float DEFAULT_AMPLITUDE_RANGE = 0.6f, DEFAULT_HEIGHT_SCALE = 0.12f, DEFAULT_SOLID_HEIGHT = 0.05f;
const float DEFAULT_PROBE_TIME = 2.0f, DEFAULT_STATISTICS_TIME = 10.0f, DEFAULT_SPECTRUM_TIME = 5.0f;

// How lenses and conductors are drawn over the waves
enum LensDisplay { LENSES_FILLED_AND_OUTLINED, LENSES_FILLED, LENSES_OUTLINED, LENSES_HIDDEN };

// Of the automatic range. The charge has the rounding of the sums of the slopes, up to 1e-3
static inline float lowestRange(Quantity quantity) { return quantity == QUANTITY_CHARGE ? 0.05f : 1e-4f; }

struct Interface {
    BlockAllocator allocator; // used by imgui

    // For the main program
    RenderSettings settings;
    bool should_quit;
    bool should_restart; // the simulation, with a new scene or not
    bool should_step;
    bool is_paused;
    double simulation_speed; // simulated time per second
    int cells_per_vertex;
    int max_cells_per_side;
    int max_vertices_per_side;
    int thread_count, default_thread_count, max_thread_count;
    bool pins_threads;
    SimulationDevice simulation_device;
    bool can_use_graphics_device;
    SimulationStatus status; // written by the main program
    bool has_waited; // written by the main program, nothing was drawn for some time before this frame
    // To know when the next frame would be the same as this one
    bool has_input;       // of the mouse, the keyboard or the window
    bool window_has_changed; // since the last frame: its size, what is visible of it or that it should close
    bool is_moving;       // something changes without more input
    bool has_text_cursor; // it blinks

    float height_scale;
    bool ambient_occlusion_enabled;
    bool light_enabled;
    float solid_height; // of the obstacles in 3D
    // Of the main program, only read to know the height of the waves
    const Simulation* simulation;
    const float* averages;
    const float* drawn_amplitudes; // of a recent frame, when the graphics card has the simulation, with a cell per vertex. Slow to read
    const float* flows; // see simulationAverageFlow
    bool has_flows; // they are only computed when something uses them
    bool flow_arrows_enabled;
    const float* electric_field; // or the current, see simulationElectricField
    bool has_electric_field, has_current; // like has_flows
    const float* displacement;   // see simulationDisplacement, for the charge of the surfaces that is shown with QUANTITY_CHARGE
    bool has_displacement;
    float max_displacement;
    float surface_range;         // charge for each unit of length with the most intense color
    bool field_arrows_enabled, current_arrows_enabled; // never together, nor with the ones of the flow
    double lines_per_charge;     // of the field lines and the equipotential ones, see electricLinesSpacing
    const char* line_notice;     // written by the main program, why there are no lines. Null if there are
    LensDisplay lens_display;    // the same
    bool charges_are_shown;      // in the simulation. The editor always does
    bool orbit_enabled;
    Quantity quantity; // what is shown
    double averaging_time; // simulated time that the averages remember
    bool should_restart_average;
    // Of the quantities that are not being shown
    float other_ranges[QUANTITY_COUNT];
    bool other_automatic_ranges[QUANTITY_COUNT];
    bool automatic_range; // settings.amplitude_range is the strongest value since the scene was opened, the main program changes it. The same for surface_range
    float weak_wave_boost; // how much stronger than in a linear scale they are shown
    bool color_bar_enabled;
    double orbit_time;

    // Measures
    MeasureTool measure_tool;
    Vector2 probes[MAX_PROBES];
    int probe_count;
    // Shape that is being dragged in the simulation, -1 if there is none, and how far from its place in the scene it has to go
    bool shape_drag_enabled;
    int dragged_shape;
    Vector2 dragged_shift, dragged_shift_start;
    ProbeSamples* probe_samples;
    float shown_probe_time;
    Meter meters[MAX_METERS];
    int meter_count;
    MeterSamples* meter_samples;
    // A new meter or profile, until it has its two ends: with a drag, or with a click for each one. Between both clicks the second end follows the mouse
    bool is_placing_measure, end_follows_mouse;
    int compared_meters[2]; // -1 for the ones that are chosen without asking
    float measures_height; // of its window in the last frame
    bool powers_are_shown;
    PowerSamples* power_samples;
    // Of each shape that conducts, where its name goes. Without cells it can't be seen
    Vector2 element_places[MAX_SHAPES];
    int element_cell_counts[MAX_SHAPES];
    uint64_t toggled_switches; // the main program opens or closes them
    bool has_profile;
    Vector2 profile_ends[2];
    // Of the charges that the fields push. The main program only computes them while they are shown
    bool statistics_are_shown;
    bool energies_are_shown; // also shown, the ones of the fields take longer
    bool spectrum_is_shown;  // the same
    float spectrum_averaging_time;
    const ChargeStatistics* statistics;
    int shown_species;
    float shown_statistics_time;

    // Images of the view, saved by the main program
    int image_countdown; // frames until saving one, so that the menus are closed. 0 for none
    bool is_recording;   // all the frames, always with the same time between them
    int recorded_frame_count;
    char recording_path[MAX_PATH_LENGTH]; // directory
    char saved_message[MAX_PATH_LENGTH + 64]; // the last thing that was saved, or why it failed

    // Scene. The history has every version of it, scene is a copy of one of them
    // except while something is being changed.
    Scene* scene;
    Scene* saved_scene;
    Scene* history;
    int history_count, history_position;
    double damping_override; // negative to use the one of the scene

    // Editor
    bool is_editing;
    bool returns_to_editor; // when the view goes back to 2D with Tab
    bool snap_enabled;
    EditorTool tool;
    SelectionType selection;
    int selected_index, selected_curve, selected_condition;
    double slit_spacing; // of the selected grating, to have the same one after a single slit
    SceneItems group; // only for SELECTION_GROUP
    SceneItems area_items; // that were selected before starting an area
    SelectionType pressed; // what a click in a group selects if it is not dragged
    int pressed_index, pressed_curve;
    Vector2 menu_point; // where the menu was opened
    double menu_curve_position; // like the one of a double click
    Scene* clipboard;
    DragType drag;
    int drag_curve, drag_point;
    int drag_copy; // of a repeater
    bool drag_aligns; // it started with the key of the alignments
    Vector2 drag_start; // position of the mouse in the domain
    Vector2 drag_center; // of the shape that is rotated or scaled
    double drag_orientation; // before rotating it
    // The rotation of a group is the one of its first shape since it was selected
    SceneItems oriented_group;
    double group_orientation;
    // Up to two things that others are aligned with. They are forgotten when
    // aligned_items is not selected anymore or their indices may have changed.
    bool guides_enabled, alignment_turns;
    bool was_rotated; // by hand after choosing the references, then alignment_turns doesn't undo it
    SceneItems references[2], aligned_items;
    int reference_count, aligned_shape_count, aligned_pulse_count;
    Vector2 drawn_points[MAX_DRAWN_POINTS];
    int drawn_point_count;

    // Files
    char path[MAX_PATH_LENGTH]; // empty if the scene has never been saved
    char path_input[MAX_PATH_LENGTH];
    char file_error[512];
    SceneFileList* files;
    char scene_search[64];
    int highlighted_file;  // of files, in the scene browser. Negative without any
    int previewed_file;
    Scene* preview;        // without shapes if it has an error
    char preview_error[512];
    FileAction pending_action;
    char pending_path[MAX_PATH_LENGTH];
};

// Creates the imgui context. Must be called before rendererInitialize.
void interfaceInitialize(Interface* interface, MemoryArena* arena, GLFWwindow* window);
// Returns false, leaving the scene as it was, and sets file_error if it fails.
bool interfaceOpenScene(Interface* interface, const char* path, MemoryArena* scratch);
// Saves the current amplitudes at the probes, call it when the simulation advances.
void interfaceSampleProbes(Interface* interface, ThreadPool* pool);
void interfaceStartMeasures(Interface* interface); // after the simulation starts
// Path of a new file or directory for what is saved, with a number that no other one has.
void interfaceCapturePath(const Interface* interface, const char* suffix, char* path, size_t path_size);
// Builds the whole interface of a frame, call it once per frame.
void interfaceUpdate(Interface* interface, MemoryArena* scratch, GLFWwindow* window);
// Returns when the next frame can be different from the last one: with new input, or
// after a short time if there is a text cursor.
void interfaceWaitForChange(const Interface* interface);
void interfaceShutdown();
