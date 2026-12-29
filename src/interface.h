#pragma once

#include "block_allocator.h"
#include "memory_arena.h"
#include "renderer.h"
#include "scene.h"
#include "scene_file.h"

struct GLFWwindow;

// User interface: panels, scene editor, camera and scene files. The rest of the
// program only reads what it asks for.

const int MAX_EDIT_HISTORY = 64;
const int MAX_DRAWN_POINTS = 128;

enum EditorTool {
    TOOL_SELECT,
    TOOL_DRAW, // closed contours of lines, point by point
};

enum SelectionType {
    SELECTION_NONE,
    SELECTION_SHAPE,
    SELECTION_PULSE,
};

enum DragType {
    DRAG_NONE,
    DRAG_VIEW,
    DRAG_SELECTION,
    DRAG_HANDLE,
    DRAG_ROTATION,
    DRAG_SCALE,
};

// Things that would lose unsaved changes
enum FileAction {
    FILE_ACTION_NONE,
    FILE_ACTION_NEW,
    FILE_ACTION_OPEN,
    FILE_ACTION_QUIT,
};

struct SimulationStatus {
    bool is_valid;
    char error[512]; // why the current scene can't be simulated
    double time, time_step;
    double speed_ratio; // simulated speed / requested speed
    int cells_per_side, irregular_cell_count;
};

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
    int thread_count, max_thread_count;
    bool pins_threads;
    SimulationStatus status; // written by the main program

    float height_scale;
    bool ambient_occlusion_enabled;
    bool orbit_enabled;
    double orbit_time;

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
    DragType drag;
    int drag_curve, drag_point;
    Vector2 drag_start; // position of the mouse in the domain
    Vector2 drag_center; // of the shape that is rotated or scaled
    Vector2 drawn_points[MAX_DRAWN_POINTS];
    int drawn_point_count;

    // Files
    char path[MAX_PATH_LENGTH]; // empty if the scene has never been saved
    char path_input[MAX_PATH_LENGTH];
    char file_error[512];
    SceneFileList* files;
    FileAction pending_action;
    char pending_path[MAX_PATH_LENGTH];
};

// Creates the imgui context. Must be called before rendererInitialize.
void interfaceInitialize(Interface* interface, MemoryArena* arena, GLFWwindow* window);
// Returns false, leaving the scene as it was, and sets file_error if it fails.
bool interfaceOpenScene(Interface* interface, const char* path, MemoryArena* scratch);
// Builds the whole interface of a frame, call it once per frame.
void interfaceUpdate(Interface* interface, MemoryArena* scratch, GLFWwindow* window);
void interfaceShutdown();
