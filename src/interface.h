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
    TOOL_PULSE,
    TOOL_BEAM,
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
    DRAG_PLACEMENT, // of something new
    DRAG_AREA, // selects what is inside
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
    bool has_waited; // written by the main program, nothing was drawn for some time before this frame
    // To know when the next frame would be the same as this one
    bool has_input;       // of the mouse, the keyboard or the window
    bool window_has_changed; // since the last frame: its size, what is visible of it or that it should close
    bool is_moving;       // something changes without more input
    bool has_text_cursor; // it blinks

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
    FileAction pending_action;
    char pending_path[MAX_PATH_LENGTH];
};

// Creates the imgui context. Must be called before rendererInitialize.
void interfaceInitialize(Interface* interface, MemoryArena* arena, GLFWwindow* window);
// Returns false, leaving the scene as it was, and sets file_error if it fails.
bool interfaceOpenScene(Interface* interface, const char* path, MemoryArena* scratch);
// Builds the whole interface of a frame, call it once per frame.
void interfaceUpdate(Interface* interface, MemoryArena* scratch, GLFWwindow* window);
// Returns when the next frame can be different from the last one: with new input, or
// after a short time if there is a text cursor.
void interfaceWaitForChange(const Interface* interface);
void interfaceShutdown();
