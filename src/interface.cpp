#include "interface.h"
#include "base.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

static const unsigned char INTERFACE_FONT[] = {
#embed "../vendor/imgui/misc/fonts/Roboto-Medium.ttf"
};

static const char* const BOUNDARY_TYPE_NAMES[] = {"Dirichlet", "Neumann", "Absorbing", "Periodic"}; // indexed by BoundaryType
static const char* const CURVE_TYPE_NAMES[] = {"Line", "Quadratic Bezier", "Cubic Bezier", "Ellipse arc", "Parabola", "Custom"}; // by CurveType

static ImU32 boundaryColor(int condition) {
    const ImU32 colors[] = {
        IM_COL32(255, 176, 32, 255), IM_COL32(38, 190, 120, 255), IM_COL32(200, 90, 230, 255), IM_COL32(20, 180, 210, 255),
        IM_COL32(240, 90, 110, 255), IM_COL32(150, 190, 40, 255), IM_COL32(110, 120, 250, 255), IM_COL32(190, 130, 80, 255),
    };
    return condition < 0 ? IM_COL32(128, 128, 128, 255) : colors[condition % ARRAY_COUNT(colors)];
}

// Selector of one of the boundaries of the scene. Returns true if it changes.
static bool boundaryCombo(const char* label, const Scene* scene, int* condition, bool allow_periodic) {
    bool has_changed = false;
    bool is_valid = *condition >= 0 && *condition < scene->boundary_condition_count;
    if (!ImGui::BeginCombo(label, is_valid ? scene->boundary_conditions[*condition].name : "(none)")) return false;
    for (int i = 0; i < scene->boundary_condition_count; i++) {
        const BoundaryCondition* option = &scene->boundary_conditions[i];
        if (option->type == BOUNDARY_PERIODIC && !allow_periodic) continue;
        ImGui::PushID(i);
        ImGui::PushStyleColor(ImGuiCol_Text, boundaryColor(i));
        if (ImGui::Selectable(option->name, i == *condition)) {
            has_changed = i != *condition;
            *condition = i;
        }
        ImGui::PopStyleColor();
        ImGui::PopID();
    }
    ImGui::EndCombo();
    return has_changed;
}

static bool dragNumber(const char* label, double* value, float speed, double min, double max, const char* format) {
    return ImGui::DragScalar(label, ImGuiDataType_Double, value, speed, &min, &max, format, ImGuiSliderFlags_AlwaysClamp);
}

static bool dragPoint(const char* label, double* point) {
    const double min = -5.0, max = 5.0;
    return ImGui::DragScalarN(label, ImGuiDataType_Double, point, 2, 0.002f, &min, &max, "%.4g", ImGuiSliderFlags_AlwaysClamp);
}

// Replaces the scene and forgets the previous one.
static void startScene(Interface* interface, const Scene* scene, const char* path) {
    if (scene != interface->scene) memcpy(interface->scene, scene, sizeof(Scene));
    if (interface->damping_override >= 0.0) interface->scene->damping = interface->damping_override;
    memcpy(interface->saved_scene, interface->scene, sizeof(Scene));
    memcpy(&interface->history[0], interface->scene, sizeof(Scene));
    interface->history_count = 1;
    interface->history_position = 0;
    interface->selection = SELECTION_NONE;
    interface->selected_condition = 0;
    interface->tool = TOOL_SELECT;
    interface->drag = DRAG_NONE;
    interface->drawn_point_count = 0;
    interface->settings.top_down_view = {0.0f, 0.0f, 1.0f};
    interface->should_restart = true;
    snprintf(interface->path, sizeof(interface->path), "%s", path);
}

static void startEmptyScene(Interface* interface) {
    Scene* scene = interface->scene;
    memset(scene, 0, sizeof(Scene));
    scene->wave_speed = 1.0;
    sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING, 0.0, 0.0, 0.0, 0.0, "absorbing"});
    sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "reflecting"});
    sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, "fixed"});
    sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 0.8, 25.0, 0.0, "oscillating"});
    startScene(interface, scene, "");
    interface->selected_condition = 1;
}

void interfaceInitialize(Interface* interface, MemoryArena* arena, GLFWwindow* window) {
    blockAllocatorInitialize(&interface->allocator, arena, 64 * 1024 * 1024);
    interface->scene = memoryArenaPushArray<Scene>(arena, 1);
    interface->saved_scene = memoryArenaPushArray<Scene>(arena, 1);
    interface->history = memoryArenaPushArray<Scene>(arena, MAX_EDIT_HISTORY);
    interface->files = memoryArenaPushArray<SceneFileList>(arena, 1);
    interface->settings.top_down_view = {0.0f, 0.0f, 1.0f};
    interface->settings.camera = cameraOrbitAtTime(0.0);
    startEmptyScene(interface);

    ImGui::SetAllocatorFunctions([](size_t size, void* allocator) { return blockAllocate((BlockAllocator*)allocator, size); },
                                 [](void* block, void* allocator) { blockFree((BlockAllocator*)allocator, block); }, &interface->allocator);
    ImGui::CreateContext();
    ImGuiIO* io = &ImGui::GetIO();
    io->IniFilename = nullptr;
    ImFontConfig font_config;
    font_config.FontDataOwnedByAtlas = false;
    io->Fonts->AddFontFromMemoryTTF((void*)INTERFACE_FONT, sizeof(INTERFACE_FONT), 16.0f, &font_config);

    // Style
    {
        ImGui::StyleColorsDark();
        ImGuiStyle* style = &ImGui::GetStyle();
        style->WindowRounding = 0.0f;
        style->WindowBorderSize = 0.0f;
        style->ChildRounding = style->FrameRounding = style->GrabRounding = style->TabRounding = 4.0f;
        style->PopupRounding = 6.0f;
        style->FramePadding = ImVec2(8.0f, 5.0f);
        style->ItemSpacing = ImVec2(8.0f, 7.0f);
        style->WindowPadding = ImVec2(12.0f, 12.0f);
        const ImVec4 accent = ImVec4(0.20f, 0.45f, 0.78f, 1.0f), bright_accent = ImVec4(0.27f, 0.55f, 0.92f, 1.0f);
        const ImVec4 panel = ImVec4(0.125f, 0.133f, 0.153f, 1.0f), field = ImVec4(0.19f, 0.20f, 0.235f, 1.0f), hovered = ImVec4(0.25f, 0.27f, 0.32f, 1.0f);
        ImVec4* colors = style->Colors;
        colors[ImGuiCol_Text] = ImVec4(0.90f, 0.91f, 0.93f, 1.0f);
        colors[ImGuiCol_WindowBg] = panel;
        colors[ImGuiCol_MenuBarBg] = ImVec4(0.10f, 0.106f, 0.122f, 1.0f);
        colors[ImGuiCol_PopupBg] = ImVec4(0.145f, 0.153f, 0.176f, 1.0f);
        colors[ImGuiCol_FrameBg] = colors[ImGuiCol_Button] = field;
        colors[ImGuiCol_FrameBgHovered] = colors[ImGuiCol_ButtonHovered] = hovered;
        colors[ImGuiCol_FrameBgActive] = colors[ImGuiCol_ButtonActive] = accent;
        colors[ImGuiCol_Header] = ImVec4(accent.x, accent.y, accent.z, 0.55f);
        colors[ImGuiCol_HeaderHovered] = ImVec4(accent.x, accent.y, accent.z, 0.75f);
        colors[ImGuiCol_HeaderActive] = accent;
        colors[ImGuiCol_CheckMark] = colors[ImGuiCol_SliderGrab] = colors[ImGuiCol_SliderGrabActive] = bright_accent;
        colors[ImGuiCol_Tab] = panel;
        colors[ImGuiCol_TabHovered] = hovered;
        colors[ImGuiCol_TabSelected] = accent;
        colors[ImGuiCol_TitleBgActive] = colors[ImGuiCol_TitleBg] = ImVec4(0.10f, 0.106f, 0.122f, 1.0f);
    }
    if (!ImGui_ImplGlfw_InitForVulkan(window, true)) fatalError("could not initialize the user interface");
}

void interfaceShutdown() {
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

bool interfaceOpenScene(Interface* interface, const char* path, MemoryArena* scratch) {
    size_t scratch_start = scratch->used;
    Scene* scene = memoryArenaPushArray<Scene>(scratch, 1);
    bool is_loaded = sceneFileLoad(scene, path, scratch, interface->file_error, sizeof(interface->file_error));
    if (is_loaded) startScene(interface, scene, path);
    scratch->used = scratch_start;
    return is_loaded;
}

void interfaceUpdate(Interface* interface, MemoryArena* scratch, GLFWwindow* window) {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    ImGuiIO* io = &ImGui::GetIO();
    Scene* scene = interface->scene;
    RenderSettings* settings = &interface->settings;
    const float panel_width = 370.0f;
    const bool has_unsaved_changes = memcmp(scene, interface->saved_scene, sizeof(Scene)) != 0;
    const bool popup_is_open = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    const bool accepts_shortcuts = !io->WantTextInput && !popup_is_open;
    const bool can_undo = interface->history_position > 0, can_redo = interface->history_position + 1 < interface->history_count;

    // What the user asks for in this frame, from any menu, button or key
    FileAction requested_action = FILE_ACTION_NONE;
    char requested_path[MAX_PATH_LENGTH] = "";
    bool wants_open_dialog = false, wants_save = false, wants_save_as = false;
    bool wants_undo = false, wants_redo = false, wants_delete = false, wants_duplicate = false;
    bool wants_next_scene = false;
    double split_position = -1.0; // where to split the selected curve, from 0 to 1

    if (accepts_shortcuts) {
        const ImGuiKeyChord ctrl = ImGuiMod_Ctrl, shift = ImGuiMod_Shift;
        if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_N)) requested_action = FILE_ACTION_NEW;
        if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_O)) wants_open_dialog = true;
        if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_S)) wants_save = true;
        if (ImGui::IsKeyChordPressed(ctrl | shift | ImGuiKey_S)) wants_save_as = true;
        if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_Q)) requested_action = FILE_ACTION_QUIT;
        if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_Z)) wants_undo = true;
        if (ImGui::IsKeyChordPressed(ctrl | shift | ImGuiKey_Z) || ImGui::IsKeyChordPressed(ctrl | ImGuiKey_Y)) wants_redo = true;
        if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_D)) wants_duplicate = interface->is_editing;
        if (ImGui::IsKeyPressed(ImGuiKey_Delete, false)) wants_delete = interface->is_editing;
        if (!io->KeyCtrl && !io->KeyAlt) {
            if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) interface->is_paused = !interface->is_paused;
            if (ImGui::IsKeyPressed(ImGuiKey_R, false)) interface->should_restart = true;
            if (ImGui::IsKeyPressed(ImGuiKey_N, false)) wants_next_scene = true;
            if (ImGui::IsKeyPressed(ImGuiKey_F, false)) interface->ambient_occlusion_enabled = !interface->ambient_occlusion_enabled;
            if (ImGui::IsKeyPressed(ImGuiKey_O, false)) interface->orbit_enabled = !interface->orbit_enabled;
            if (ImGui::Shortcut(ImGuiKey_Tab, ImGuiInputFlags_RouteGlobal)) { // owns the key, or imgui would also move the focus
                settings->view_mode = settings->view_mode == VIEW_MODE_2D ? VIEW_MODE_3D : VIEW_MODE_2D;
                // Scenes are edited in 2D
                if (settings->view_mode == VIEW_MODE_3D) {
                    interface->returns_to_editor = interface->is_editing;
                    interface->is_editing = false;
                } else {
                    interface->is_editing = interface->returns_to_editor;
                }
            }
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Backspace) && interface->drawn_point_count > 0) interface->drawn_point_count--;
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            if (interface->drawn_point_count > 0) interface->drawn_point_count = 0;
            else if (interface->tool != TOOL_SELECT) interface->tool = TOOL_SELECT;
            else if (interface->is_editing && interface->selection != SELECTION_NONE) interface->selection = SELECTION_NONE;
            else if (!interface->is_editing) requested_action = FILE_ACTION_QUIT;
        }
    }
    if (glfwWindowShouldClose(window)) {
        glfwSetWindowShouldClose(window, GLFW_FALSE);
        requested_action = FILE_ACTION_QUIT;
    }

    float menu_height = 0.0f;
    if (ImGui::BeginMainMenuBar()) {
        menu_height = ImGui::GetWindowHeight();
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("New", "Ctrl+N")) requested_action = FILE_ACTION_NEW;
            if (ImGui::MenuItem("Open...", "Ctrl+O")) wants_open_dialog = true;
            if (ImGui::MenuItem("Next scene", "N")) wants_next_scene = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Save", "Ctrl+S")) wants_save = true;
            if (ImGui::MenuItem("Save as...", "Ctrl+Shift+S")) wants_save_as = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Quit", "Ctrl+Q")) requested_action = FILE_ACTION_QUIT;
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Edit")) {
            bool has_selection = interface->is_editing && interface->selection != SELECTION_NONE;
            if (ImGui::MenuItem("Undo", "Ctrl+Z", false, can_undo)) wants_undo = true;
            if (ImGui::MenuItem("Redo", "Ctrl+Shift+Z", false, can_redo)) wants_redo = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, has_selection)) wants_duplicate = true;
            if (ImGui::MenuItem("Delete", "Del", false, has_selection)) wants_delete = true;
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Help")) {
            ImGui::TextUnformatted("Space  pause          R  restart          N  next scene\n"
                                   "Tab  2D / 3D          Esc  cancel, deselect or quit (not in the editor)\n\n"
                                   "2D view\n"
                                   "  Wheel  zoom          Drag  move the view\n\n"
                                   "3D view\n"
                                   "  Drag  look around          W A S D Q E  move (Shift: faster)\n"
                                   "  O  orbit          F  ambient occlusion\n\n"
                                   "Editor\n"
                                   "  Click a shape to select it, drag it to move it (Shift: in a straight line)\n"
                                   "  Arrows  move it a little (Shift: more)\n"
                                   "  Drag the white squares to move its points, and the circles to bend its curves\n"
                                   "  Drag the green circle to rotate it (Shift: in steps of 15 degrees),\n"
                                   "  and the green square to change its size\n"
                                   "  Double click on a curve to add a point there\n"
                                   "  Hold Alt to break a smooth joint          Right drag  move the view\n"
                                   "  While drawing: Enter  close the contour          Backspace  remove the last point");
            ImGui::EndMenu();
        }

        const char* name = strrchr(interface->path, '/');
        name = name ? name + 1 : interface->path;
        char title[MAX_PATH_LENGTH + 32];
        snprintf(title, sizeof(title), "%s%s", name[0] ? name : "Untitled", has_unsaved_changes ? " (not saved)" : "");
        ImGui::SetCursorPosX(panel_width + 12.0f);
        ImGui::TextUnformatted(title);
        char frame_rate[32];
        snprintf(frame_rate, sizeof(frame_rate), "%.0f fps", io->Framerate);
        ImGui::SetCursorPosX(ImGui::GetWindowWidth() - ImGui::CalcTextSize(frame_rate).x - 14.0f);
        ImGui::TextDisabled("%s", frame_rate);
        ImGui::EndMainMenuBar();
    }

    // Side panel
    ImGui::SetNextWindowPos(ImVec2(0.0f, menu_height));
    ImGui::SetNextWindowSize(ImVec2(panel_width, io->DisplaySize.y - menu_height));
    ImGui::Begin("Panel", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);
    {
        const float button_width = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        for (int i = 0; i < 2; i++) {
            bool is_active = interface->is_editing == (i == 1);
            if (i == 1) ImGui::SameLine();
            if (is_active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            if (ImGui::Button(i == 0 ? "Simulation" : "Scene editor", ImVec2(button_width, 34.0f))) {
                interface->is_editing = interface->returns_to_editor = i == 1;
                if (interface->is_editing) settings->view_mode = VIEW_MODE_2D;
            }
            if (is_active) ImGui::PopStyleColor();
        }
        ImGui::Spacing();

        const float third_width = (ImGui::GetContentRegionAvail().x - 2.0f * ImGui::GetStyle().ItemSpacing.x) / 3.0f;
        if (ImGui::Button(interface->is_paused ? "Play" : "Pause", ImVec2(third_width, 0.0f))) interface->is_paused = !interface->is_paused;
        ImGui::SameLine();
        if (ImGui::Button("Step", ImVec2(third_width, 0.0f))) {
            interface->is_paused = true;
            interface->should_step = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Restart", ImVec2(third_width, 0.0f))) interface->should_restart = true;
        ImGui::Spacing();
    }

    ImGui::BeginChild("Controls", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None);
    ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.58f);

    if (!interface->is_editing) {
        const SimulationStatus* status = &interface->status;
        ImGui::SeparatorText("Time");
        double min_speed = 0.01, max_speed = 3.0;
        ImGui::SliderScalar("Speed", ImGuiDataType_Double, &interface->simulation_speed, &min_speed, &max_speed, "%.2f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        if (status->is_valid) {
            ImGui::Text("Time  %.3f", status->time);
            if (!interface->is_paused && status->speed_ratio < 0.9) {
                ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.25f, 1.0f), "Slow motion: %.0f%% of the requested speed", status->speed_ratio * 100.0);
            }
        }

        ImGui::SeparatorText("Resolution");
        char label[32];
        snprintf(label, sizeof(label), "%u x %u", settings->grid_size, settings->grid_size);
        if (ImGui::BeginCombo("Vertices", label)) {
            for (int size = 64; size <= interface->max_vertices_per_side; size *= 2) {
                snprintf(label, sizeof(label), "%d x %d", size, size);
                if (!ImGui::Selectable(label, size == (int)settings->grid_size)) continue;
                settings->grid_size = (uint32_t)size;
                while (interface->cells_per_vertex * size > interface->max_cells_per_side) interface->cells_per_vertex /= 2;
                interface->should_restart = true;
            }
            ImGui::EndCombo();
        }
        snprintf(label, sizeof(label), "%d x %d", interface->cells_per_vertex, interface->cells_per_vertex);
        if (ImGui::BeginCombo("Cells per vertex", label)) {
            for (int count = 1; count <= 8 && count * (int)settings->grid_size <= interface->max_cells_per_side; count *= 2) {
                snprintf(label, sizeof(label), "%d x %d", count, count);
                if (!ImGui::Selectable(label, count == interface->cells_per_vertex)) continue;
                interface->cells_per_vertex = count;
                interface->should_restart = true;
            }
            ImGui::EndCombo();
        }
        if (status->is_valid) {
            ImGui::TextDisabled("%d x %d cells, %d next to a boundary", status->cells_per_side, status->cells_per_side, status->irregular_cell_count);
            ImGui::TextDisabled("Time step %.3g", status->time_step);
        }

        ImGui::SliderInt("Threads", &interface->thread_count, 1, interface->max_thread_count, "%d", ImGuiSliderFlags_AlwaysClamp);
        ImGui::Checkbox("Keep each thread in one core", &interface->pins_threads);
        ImGui::SetItemTooltip("Faster, unless other programs are using the processor");

        ImGui::SeparatorText("View");
        int view_mode = settings->view_mode;
        ImGui::RadioButton("2D", &view_mode, VIEW_MODE_2D);
        ImGui::SameLine();
        ImGui::RadioButton("3D", &view_mode, VIEW_MODE_3D);
        settings->view_mode = (ViewMode)view_mode;
        ImGui::SliderFloat("Color range", &settings->amplitude_range, 0.02f, 5.0f, "%.2f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        if (settings->view_mode == VIEW_MODE_2D) {
            ImGui::SliderFloat("Zoom", &settings->top_down_view.zoom, 0.2f, 50.0f, "%.2f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::Button("Reset view")) settings->top_down_view = {0.0f, 0.0f, 1.0f};
        } else {
            ImGui::SliderFloat("Wave height", &interface->height_scale, 0.005f, 1.0f, "%.3f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            float degrees = settings->camera.vertical_field_of_view * 180.0f / (float)M_PI;
            if (ImGui::SliderFloat("Field of view", &degrees, 15.0f, 100.0f, "%.0f deg")) settings->camera.vertical_field_of_view = degrees * (float)M_PI / 180.0f;
            ImGui::Checkbox("Ambient occlusion", &interface->ambient_occlusion_enabled);
            ImGui::Checkbox("Orbit around the grid", &interface->orbit_enabled);
        }
    } else {
        // Properties of the selection
        if (interface->selection == SELECTION_PULSE) {
            Pulse* pulse = &scene->pulses[interface->selected_index];
            ImGui::SeparatorText("Selected pulse");
            dragPoint("Center", &pulse->center.x);
            dragNumber("Radius", &pulse->radius, 0.001f, 0.005, 5.0, "%.4g");
            dragNumber("Height", &pulse->height, 0.01f, -100.0, 100.0, "%.3g");
            if (ImGui::Button("Duplicate")) wants_duplicate = true;
            ImGui::SameLine();
            if (ImGui::Button("Delete")) wants_delete = true;
        } else if (interface->selection == SELECTION_SHAPE) {
            const int shape_index = interface->selected_index;
            Shape* shape = &scene->shapes[shape_index];
            ImGui::PushID("shape");
            ImGui::SeparatorText("Selected shape");
            int type = shape->type;
            ImGui::RadioButton("Solid inside", &type, SHAPE_OBSTACLE);
            ImGui::SameLine();
            ImGui::RadioButton("Solid outside", &type, SHAPE_CONTAINER);
            shape->type = (ShapeType)type;
            int common_condition = scene->curves[shape->first_curve].boundary_condition;
            for (int i = 1; i < shape->curve_count; i++) {
                if (scene->curves[shape->first_curve + i].boundary_condition != common_condition) common_condition = -1;
            }
            if (boundaryCombo("Boundary", scene, &common_condition, false)) {
                for (int i = 0; i < shape->curve_count; i++) scene->curves[shape->first_curve + i].boundary_condition = common_condition;
            }
            if (ImGui::Button("Duplicate")) wants_duplicate = true;
            ImGui::SameLine();
            if (ImGui::Button("Delete")) wants_delete = true;

            if (interface->selected_curve >= shape->curve_count) interface->selected_curve = shape->curve_count - 1;
            ImGui::SeparatorText("Curve");
            ImGui::SetNextItemWidth(130.0f);
            int curve_number = interface->selected_curve + 1;
            if (ImGui::InputInt("##number", &curve_number)) {
                interface->selected_curve = (curve_number - 1 + shape->curve_count) % shape->curve_count;
            }
            ImGui::SameLine();
            ImGui::Text("of %d", shape->curve_count);

            const int curve_index = interface->selected_curve;
            Curve* curve = &scene->curves[shape->first_curve + curve_index];
            if (ImGui::BeginCombo("Type", CURVE_TYPE_NAMES[curve->type])) {
                // Any curve can be turned into the ones with free ends
                for (int i = CURVE_LINE; i <= CURVE_CUBIC_BEZIER; i++) {
                    if (!ImGui::Selectable(CURVE_TYPE_NAMES[i], (int)curve->type == i) || (int)curve->type == i) continue;
                    *curve = curveApproximate(curve, (CurveType)i, curve->t_start, curve->t_end);
                }
                ImGui::EndCombo();
            }
            boundaryCombo("Boundary##curve", scene, &curve->boundary_condition, false);

            bool has_changed = false;
            if (curveHasFreeEnds(curve)) {
                for (int i = 0; i < curvePointCount(curve); i++) {
                    char label[32];
                    bool is_end = i == 0 || i == curvePointCount(curve) - 1;
                    snprintf(label, sizeof(label), i == 0 ? "Start" : is_end ? "End" : "Control %d", i);
                    has_changed |= dragPoint(label, &curve->parameters[2 * i]);
                }
            } else if (curve->type == CURVE_ELLIPSE) {
                has_changed |= dragPoint("Center", curve->parameters);
                has_changed |= dragNumber("Radius x", &curve->parameters[2], 0.002f, 0.001, 5.0, "%.4g");
                has_changed |= dragNumber("Radius y", &curve->parameters[3], 0.002f, 0.001, 5.0, "%.4g");
                has_changed |= dragNumber("Rotation", &curve->parameters[4], 0.5f, -360.0, 360.0, "%.4g deg");
                has_changed |= dragNumber("Start angle", &curve->t_start, 0.5f, curve->t_end - 360.0, curve->t_end + 360.0, "%.4g deg");
                has_changed |= dragNumber("End angle", &curve->t_end, 0.5f, curve->t_start - 360.0, curve->t_start + 360.0, "%.4g deg");
            } else if (curve->type == CURVE_PARABOLA) {
                has_changed |= dragPoint("Vertex", curve->parameters);
                has_changed |= dragNumber("Curvature", &curve->parameters[2], 0.01f, -50.0, 50.0, "%.4g");
                has_changed |= dragNumber("Rotation", &curve->parameters[3], 0.5f, -360.0, 360.0, "%.4g deg");
                has_changed |= dragNumber("Start x", &curve->t_start, 0.002f, -3.0, 3.0, "%.4g");
                has_changed |= dragNumber("End x", &curve->t_end, 0.002f, -3.0, 3.0, "%.4g");
            }
            if (has_changed) sceneJoinCurves(scene, shape_index, curve_index);

            ImGui::BeginDisabled(scene->curve_count == MAX_CURVES || curve->type == CURVE_CUSTOM);
            if (ImGui::Button("Split in two")) split_position = 0.5;
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(shape->curve_count < 2);
            if (ImGui::Button("Delete curve")) {
                sceneRemoveCurve(scene, shape_index, curve_index);
                interface->selected_curve = curve_index > 0 ? curve_index - 1 : 0;
                sceneJoinCurves(scene, shape_index, interface->selected_curve);
            }
            ImGui::EndDisabled();

            // Arcs can't be stretched to reach their neighbors
            Vector2 end = curveEvaluate(&scene->curves[shape->first_curve + interface->selected_curve], scene->curves[shape->first_curve + interface->selected_curve].t_end);
            const Curve* next = &scene->curves[shape->first_curve + (interface->selected_curve + 1) % shape->curve_count];
            Vector2 next_start = curveEvaluate(next, next->t_start);
            if (hypot(end.x - next_start.x, end.y - next_start.y) > 1e-6 && scene->curve_count < MAX_CURVES) {
                if (ImGui::Button("Close the gap with a line")) {
                    Curve line = curveLine(end, next_start);
                    line.boundary_condition = scene->curves[shape->first_curve + interface->selected_curve].boundary_condition;
                    sceneInsertCurve(scene, shape_index, interface->selected_curve + 1, line);
                }
            }
            ImGui::PopID();
        }

        ImGui::SeparatorText("Medium");
        dragNumber("Wave speed", &scene->wave_speed, 0.01f, 0.01, 100.0, "%.3g");
        dragNumber("Damping", &scene->damping, 0.01f, 0.0, 100.0, "%.3g");

        // Boundary conditions
        ImGui::SeparatorText("Boundaries");
        if (interface->selected_condition >= scene->boundary_condition_count) interface->selected_condition = scene->boundary_condition_count - 1;
        for (int i = 0; i < scene->boundary_condition_count; i++) {
            const BoundaryCondition* condition = &scene->boundary_conditions[i];
            ImGui::PushID(i);
            ImGui::ColorButton("##color", ImGui::ColorConvertU32ToFloat4(boundaryColor(i)), ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop, ImVec2(16.0f, 16.0f));
            ImGui::SameLine();
            char label[96];
            snprintf(label, sizeof(label), "%s##boundary", condition->name);
            if (ImGui::Selectable(label, interface->selected_condition == i)) interface->selected_condition = i;
            ImGui::SameLine(ImGui::GetContentRegionAvail().x - 90.0f);
            ImGui::TextDisabled("%s", BOUNDARY_TYPE_NAMES[condition->type]);
            ImGui::PopID();
        }
        ImGui::BeginDisabled(scene->boundary_condition_count == MAX_BOUNDARY_CONDITIONS);
        if (ImGui::Button("Add boundary")) {
            BoundaryCondition condition = {BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, {}};
            for (int number = 1; !condition.name[0]; number++) {
                snprintf(condition.name, sizeof(condition.name), "boundary_%d", number);
                for (int i = 0; i < scene->boundary_condition_count; i++) {
                    if (strcmp(scene->boundary_conditions[i].name, condition.name) == 0) condition.name[0] = '\0';
                }
            }
            interface->selected_condition = sceneAddBoundaryCondition(scene, condition);
        }
        ImGui::EndDisabled();
        if (interface->selected_condition >= 0) {
            const int selected = interface->selected_condition;
            BoundaryCondition* condition = &scene->boundary_conditions[selected];
            bool is_used_by_edges = false, is_used_by_curves = false;
            for (int edge : scene->edge_conditions) is_used_by_edges = is_used_by_edges || edge == selected;
            for (int i = 0; i < scene->curve_count; i++) is_used_by_curves = is_used_by_curves || scene->curves[i].boundary_condition == selected;

            ImGui::SameLine();
            ImGui::BeginDisabled(is_used_by_edges || is_used_by_curves);
            if (ImGui::Button("Delete##boundary")) {
                scene->boundary_condition_count--;
                memmove(condition, condition + 1, (scene->boundary_condition_count - selected) * sizeof(BoundaryCondition));
                for (int& edge : scene->edge_conditions) edge -= edge > selected;
                for (int i = 0; i < scene->curve_count; i++) scene->curves[i].boundary_condition -= scene->curves[i].boundary_condition > selected;
                if (interface->selected_condition == scene->boundary_condition_count) interface->selected_condition--;
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && (is_used_by_edges || is_used_by_curves)) ImGui::SetTooltip("It is being used");

            ImGui::PushID("properties");
            ImGui::InputText("Name", condition->name, sizeof(condition->name), ImGuiInputTextFlags_CharsNoBlank);
            int type = condition->type;
            if (ImGui::Combo("Type", &type, BOUNDARY_TYPE_NAMES, ARRAY_COUNT(BOUNDARY_TYPE_NAMES))) condition->type = (BoundaryType)type;
            if (condition->type == BOUNDARY_DIRICHLET || condition->type == BOUNDARY_NEUMANN) {
                ImGui::TextDisabled(condition->type == BOUNDARY_DIRICHLET ? "Value of the wave:" : "Slope of the wave towards the wall:");
                dragNumber("Offset", &condition->offset, 0.01f, -100.0, 100.0, "%.3g");
                dragNumber("Amplitude", &condition->amplitude, 0.01f, 0.0, 100.0, "%.3g");
                dragNumber("Frequency", &condition->angular_frequency, 0.1f, 0.0, 1000.0, "%.4g rad/s");
                dragNumber("Phase", &condition->phase, 1.0f, -360.0, 360.0, "%.4g deg");
            }
            ImGui::PopID();
        }

        ImGui::SeparatorText("Edges of the domain");
        const char* const edge_names[4] = {"Left", "Right", "Bottom", "Top"};
        for (int i = 0; i < 4; i++) {
            int previous = scene->edge_conditions[i];
            if (!boundaryCombo(edge_names[i], scene, &scene->edge_conditions[i], true)) continue;
            // Periodic edges only make sense in pairs
            int opposite = i ^ 1;
            bool was_periodic = scene->boundary_conditions[previous].type == BOUNDARY_PERIODIC;
            bool is_periodic = scene->boundary_conditions[scene->edge_conditions[i]].type == BOUNDARY_PERIODIC;
            if (was_periodic || is_periodic) scene->edge_conditions[opposite] = scene->edge_conditions[i];
        }

        ImGui::SeparatorText("Shapes");
        if (scene->shape_count == 0) ImGui::TextDisabled("Add them with the buttons over the view");
        for (int i = 0; i < scene->shape_count; i++) {
            const Shape* shape = &scene->shapes[i];
            char label[64];
            snprintf(label, sizeof(label), "%d  %s, %d curve%s", i + 1, shape->type == SHAPE_OBSTACLE ? "Obstacle" : "Container", shape->curve_count,
                     shape->curve_count == 1 ? "" : "s");
            bool is_selected = interface->selection == SELECTION_SHAPE && interface->selected_index == i;
            if (ImGui::Selectable(label, is_selected) && !is_selected) {
                interface->selection = SELECTION_SHAPE;
                interface->selected_index = i;
                interface->selected_curve = 0;
            }
        }

        ImGui::SeparatorText("Initial pulses");
        if (scene->pulse_count == 0) ImGui::TextDisabled("None");
        for (int i = 0; i < scene->pulse_count; i++) {
            char label[64];
            snprintf(label, sizeof(label), "Pulse %d", i + 1);
            if (ImGui::Selectable(label, interface->selection == SELECTION_PULSE && interface->selected_index == i)) {
                interface->selection = SELECTION_PULSE;
                interface->selected_index = i;
            }
        }

        ImGui::Spacing();
    }
    ImGui::PopItemWidth();
    ImGui::EndChild();
    ImGui::End();

    // Tools of the editor, in a strip over the view
    const float toolbar_height = interface->is_editing ? 46.0f : 0.0f;
    if (interface->is_editing) {
        ImGui::SetNextWindowPos(ImVec2(panel_width, menu_height));
        ImGui::SetNextWindowSize(ImVec2(fmaxf(io->DisplaySize.x - panel_width, 32.0f), toolbar_height));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 9.0f));
        ImGui::Begin("Toolbar", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);
        ImGui::PopStyleVar();
        const int button_count = 7;
        const char* const labels[button_count] = {"Select", "Draw", "+ Ellipse", "+ Rectangle", "+ Blob", "+ Mirror", "+ Pulse"};
        const char* const tooltips[button_count] = {
            "Select, move and reshape", "Draw a contour point by point.\nClick the first point or press Enter to close it", "Add an ellipse",
            "Add a rectangle made of lines", "Add a smooth contour of Bezier curves", "Add a parabolic mirror", "Add a pulse to the initial state",
        };
        // Solid shapes can't be periodic
        int new_condition = interface->selected_condition;
        for (int i = 0; i < scene->boundary_condition_count; i++) {
            if (new_condition >= 0 && scene->boundary_conditions[new_condition].type != BOUNDARY_PERIODIC) break;
            new_condition = i;
        }
        bool can_add_shape = scene->shape_count < MAX_SHAPES && scene->curve_count + 4 <= MAX_CURVES && new_condition >= 0
            && scene->boundary_conditions[new_condition].type != BOUNDARY_PERIODIC;
        const Vector2 center = {round(settings->top_down_view.center_x * 1000.0) / 1000.0, round(settings->top_down_view.center_y * 1000.0) / 1000.0};
        const double size = 0.25;

        for (int i = 0; i < button_count; i++) {
            bool is_active = i < 2 && (int)interface->tool == i;
            ImGui::BeginDisabled(i == 6 ? scene->pulse_count == MAX_PULSES : i > 0 && !can_add_shape);
            if (is_active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            bool is_pressed = ImGui::Button(labels[i]);
            if (is_active) ImGui::PopStyleColor();
            ImGui::EndDisabled();
            ImGui::SetItemTooltip("%s", tooltips[i]);
            ImGui::SameLine();
            if (!is_pressed) continue;

            interface->tool = i == 1 ? TOOL_DRAW : TOOL_SELECT;
            interface->drawn_point_count = 0;
            if (i < 2) continue;
            if (i == 6) {
                sceneAddPulse(scene, center, 0.08, 1.0);
                interface->selection = SELECTION_PULSE;
                interface->selected_index = scene->pulse_count - 1;
                continue;
            }
            if (i == 2) {
                sceneAddEllipse(scene, SHAPE_OBSTACLE, new_condition, center, size, 0.6 * size, 0.0);
            } else if (i == 5) {
                double depth = 0.3;
                sceneBeginShape(scene, SHAPE_OBSTACLE);
                sceneAddCurve(scene, new_condition, curveParabolaArc(center, -90.0, depth / (4.0 * size * size), -2.0 * size, 2.0 * size));
                sceneAddCurve(scene, new_condition, curveLine({center.x + depth, center.y - 2.0 * size}, {center.x - 0.1, center.y - 2.0 * size}));
                sceneAddCurve(scene, new_condition, curveLine({center.x - 0.1, center.y - 2.0 * size}, {center.x - 0.1, center.y + 2.0 * size}));
                sceneAddCurve(scene, new_condition, curveLine({center.x - 0.1, center.y + 2.0 * size}, {center.x + depth, center.y + 2.0 * size}));
                sceneJoinCurves(scene, scene->shape_count - 1, 0);
            } else {
                sceneBeginShape(scene, SHAPE_OBSTACLE);
                const double corners[4][2] = {{-1.0, -0.6}, {1.0, -0.6}, {1.0, 0.6}, {-1.0, 0.6}};
                const double directions[4][2] = {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}};
                const double smoothness = 0.55; // almost a circle
                for (int j = 0; j < 4; j++) {
                    int k = (j + 1) % 4;
                    if (i == 3) {
                        sceneAddCurve(scene, new_condition, curveLine({center.x + size * corners[j][0], center.y + size * corners[j][1]},
                                                                      {center.x + size * corners[k][0], center.y + size * corners[k][1]}));
                        continue;
                    }
                    Vector2 a = {center.x + size * directions[j][0], center.y + size * directions[j][1]};
                    Vector2 b = {center.x + size * directions[k][0], center.y + size * directions[k][1]};
                    sceneAddCurve(scene, new_condition, curveCubicBezier(a, {a.x + smoothness * size * directions[k][0], a.y + smoothness * size * directions[k][1]},
                                                                         {b.x + smoothness * size * directions[j][0], b.y + smoothness * size * directions[j][1]}, b));
                }
            }
            interface->selection = SELECTION_SHAPE;
            interface->selected_index = scene->shape_count - 1;
            interface->selected_curve = 0;
        }
        ImGui::Checkbox("Snap", &interface->snap_enabled);
        ImGui::SetItemTooltip("Snap points to multiples of 0.05, and rotations to multiples of 15 degrees");
        ImGui::End();
    }

    // View: an invisible window over the grid, that receives the mouse and where
    // the editor draws
    const ImVec2 view_position = ImVec2(panel_width, menu_height + toolbar_height);
    const ImVec2 view_size = ImVec2(fmaxf(io->DisplaySize.x - panel_width, 32.0f), fmaxf(io->DisplaySize.y - menu_height - toolbar_height, 32.0f));
    settings->viewport_x = view_position.x * io->DisplayFramebufferScale.x;
    settings->viewport_y = view_position.y * io->DisplayFramebufferScale.y;
    settings->viewport_width = view_size.x * io->DisplayFramebufferScale.x;
    settings->viewport_height = view_size.y * io->DisplayFramebufferScale.y;

    ImGui::SetNextWindowPos(view_position);
    ImGui::SetNextWindowSize(view_size);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin("View", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings
                                      | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar();

    ImGui::SetCursorPos(ImVec2(0.0f, 0.0f));
    ImGui::InvisibleButton("canvas", view_size, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
    const bool view_is_hovered = ImGui::IsItemHovered(), view_is_active = ImGui::IsItemActive(), view_was_clicked = ImGui::IsItemActivated();
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    TopDownView* top_down_view = &settings->top_down_view;
    const ImVec2 view_center = ImVec2(view_position.x + 0.5f * view_size.x, view_position.y + 0.5f * view_size.y);

    if (settings->view_mode == VIEW_MODE_3D) {
        // Moving the camera by hand takes over from the orbit
        Camera* camera = &settings->camera;
        if (interface->orbit_enabled) {
            float field_of_view = camera->vertical_field_of_view;
            interface->orbit_time += io->DeltaTime;
            *camera = cameraOrbitAtTime(interface->orbit_time);
            camera->vertical_field_of_view = field_of_view;
        }
        if (view_is_active && (io->MouseDelta.x != 0.0f || io->MouseDelta.y != 0.0f)) {
            const float radians_per_pixel = 0.003f;
            const float max_pitch = 1.55f;
            interface->orbit_enabled = false;
            camera->yaw -= io->MouseDelta.x * radians_per_pixel;
            camera->pitch = fminf(fmaxf(camera->pitch - io->MouseDelta.y * radians_per_pixel, -max_pitch), max_pitch);
        }
        if (accepts_shortcuts && !io->KeyCtrl) {
            CameraAxes axes = cameraAxes(camera);
            Vector3 movement = {};
            if (ImGui::IsKeyDown(ImGuiKey_W)) movement = vectorAdd(movement, axes.forward);
            if (ImGui::IsKeyDown(ImGuiKey_S)) movement = vectorAdd(movement, vectorScale(axes.forward, -1.0f));
            if (ImGui::IsKeyDown(ImGuiKey_D)) movement = vectorAdd(movement, axes.right);
            if (ImGui::IsKeyDown(ImGuiKey_A)) movement = vectorAdd(movement, vectorScale(axes.right, -1.0f));
            if (ImGui::IsKeyDown(ImGuiKey_E)) movement.z += 1.0f;
            if (ImGui::IsKeyDown(ImGuiKey_Q)) movement.z -= 1.0f;
            float length = sqrtf(vectorDot(movement, movement));
            if (length > 0.001f) {
                interface->orbit_enabled = false;
                float distance = (io->KeyShift ? 3.0f : 1.0f) * fminf(io->DeltaTime, 0.1f);
                camera->position = vectorAdd(camera->position, vectorScale(movement, distance / length));
            }
            if (ImGui::IsKeyDown(ImGuiKey_UpArrow)) interface->height_scale = fminf(interface->height_scale * expf(io->DeltaTime), 1.0f);
            if (ImGui::IsKeyDown(ImGuiKey_DownArrow)) interface->height_scale = fmaxf(interface->height_scale * expf(-io->DeltaTime), 0.005f);
        }
    } else {
        // Zoom around the mouse
        if (view_is_hovered && io->MouseWheel != 0.0f) {
            float before = topDownPixelsPerUnit(top_down_view, view_size.x, view_size.y);
            top_down_view->zoom = fminf(fmaxf(top_down_view->zoom * powf(1.15f, io->MouseWheel), 0.2f), 50.0f);
            float after = topDownPixelsPerUnit(top_down_view, view_size.x, view_size.y);
            top_down_view->center_x += (io->MousePos.x - view_center.x) * (1.0f / before - 1.0f / after);
            top_down_view->center_y -= (io->MousePos.y - view_center.y) * (1.0f / before - 1.0f / after);
        }
        const float pixels_per_unit = topDownPixelsPerUnit(top_down_view, view_size.x, view_size.y);
        const Vector2 mouse = {top_down_view->center_x + (double)(io->MousePos.x - view_center.x) / pixels_per_unit,
                               top_down_view->center_y - (double)(io->MousePos.y - view_center.y) / pixels_per_unit};
        // Screen position of a point = origin + (x, -y) * pixels_per_unit
        const ImVec2 origin = ImVec2(view_center.x - top_down_view->center_x * pixels_per_unit, view_center.y + top_down_view->center_y * pixels_per_unit);
        const bool snaps = interface->snap_enabled;
        const double snap_step = 0.05;
        const Vector2 snapped_mouse = {snaps ? round(mouse.x / snap_step) * snap_step : mouse.x, snaps ? round(mouse.y / snap_step) * snap_step : mouse.y};
        const double pick_distance = 8.0 / pixels_per_unit;

        // Points of the selected shape or pulse that can be dragged
        struct Handle {
            int curve, point;
            Vector2 position;
            bool is_control;
        };
        const int max_handles = 1024;
        const int rotation_handle = -1, scale_handle = -2; // instead of the curve
        Handle handles[max_handles];
        int handle_count = 0;
        if (interface->is_editing && interface->selection == SELECTION_PULSE) {
            const Pulse* pulse = &scene->pulses[interface->selected_index];
            handles[handle_count++] = {0, 1, {pulse->center.x + pulse->radius, pulse->center.y}, true};
            handles[handle_count++] = {0, 0, pulse->center, false};
        } else if (interface->is_editing && interface->selection == SELECTION_SHAPE) {
            const Shape* shape = &scene->shapes[interface->selected_index];
            for (int i = 0; i < shape->curve_count && handle_count + 6 <= max_handles; i++) {
                const Curve* curve = &scene->curves[shape->first_curve + i];
                const Curve* previous = &scene->curves[shape->first_curve + (i + shape->curve_count - 1) % shape->curve_count];
                const double* p = curve->parameters;
                if (curveHasFreeEnds(curve)) {
                    // The end is moved with the start of the next curve. Ends joined
                    // to an arc follow it.
                    if (curveHasFreeEnds(previous)) handles[handle_count++] = {i, 0, {p[0], p[1]}, false};
                    for (int j = 1; j < curvePointCount(curve) - 1; j++) handles[handle_count++] = {i, j, {p[2 * j], p[2 * j + 1]}, true};
                } else if (curve->type == CURVE_ELLIPSE) {
                    double c = cos(p[4] * M_PI / 180.0), s = sin(p[4] * M_PI / 180.0);
                    handles[handle_count++] = {i, 1, {p[0] + p[2] * c, p[1] + p[2] * s}, true};
                    handles[handle_count++] = {i, 2, {p[0] - p[3] * s, p[1] + p[3] * c}, true};
                    handles[handle_count++] = {i, 0, {p[0], p[1]}, false};
                } else if (curve->type == CURVE_PARABOLA) {
                    handles[handle_count++] = {i, 1, curveEvaluate(curve, curve->t_start), true};
                    handles[handle_count++] = {i, 2, curveEvaluate(curve, curve->t_end), true};
                    handles[handle_count++] = {i, 0, {p[0], p[1]}, false};
                }
            }
            // Rotation over the shape and scale at its lower right corner, inside of the view
            Vector2 low = {INFINITY, INFINITY}, high = {-INFINITY, -INFINITY};
            bool has_custom_curves = false;
            for (int i = 0; i < shape->curve_count; i++) {
                const Curve* curve = &scene->curves[shape->first_curve + i];
                const int segment_count = 32;
                has_custom_curves = has_custom_curves || curve->type == CURVE_CUSTOM;
                for (int j = 0; j <= segment_count; j++) {
                    Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * j / segment_count);
                    low = {fmin(low.x, point.x), fmin(low.y, point.y)};
                    high = {fmax(high.x, point.x), fmax(high.y, point.y)};
                }
            }
            if (!has_custom_curves) {
                if (interface->drag != DRAG_ROTATION && interface->drag != DRAG_SCALE) interface->drag_center = {0.5 * (low.x + high.x), 0.5 * (low.y + high.y)};
                const double margin = 16.0 / pixels_per_unit;
                const double half_width = 0.5 * view_size.x / pixels_per_unit - margin, half_height = 0.5 * view_size.y / pixels_per_unit - margin;
                Vector2 positions[2] = {{0.5 * (low.x + high.x), high.y + 2.0 * margin}, {high.x + margin, low.y - margin}};
                for (int i = 0; i < 2; i++) {
                    positions[i].x = fmin(fmax(positions[i].x, top_down_view->center_x - half_width), top_down_view->center_x + half_width);
                    positions[i].y = fmin(fmax(positions[i].y, top_down_view->center_y - half_height), top_down_view->center_y + half_height);
                    if (interface->drag == (i == 0 ? DRAG_ROTATION : DRAG_SCALE)) positions[i] = mouse;
                    handles[handle_count++] = {i == 0 ? rotation_handle : scale_handle, 0, positions[i], i == 0};
                }
            }
        }

        int hovered_handle = -1;
        if (view_is_hovered && interface->tool == TOOL_SELECT) {
            double closest = pick_distance;
            for (int i = 0; i < handle_count; i++) {
                double distance = hypot(handles[i].position.x - mouse.x, handles[i].position.y - mouse.y);
                if (distance >= closest) continue;
                closest = distance;
                hovered_handle = i;
            }
        }

        // What a click would select: pulses, then outlines, then the inside of obstacles
        SelectionType picked = SELECTION_NONE;
        int picked_index = 0, picked_curve = 0;
        double picked_position = -1.0; // in the curve, from 0 to 1. Negative if it is not over an outline
        if (view_is_hovered && interface->is_editing && interface->tool == TOOL_SELECT && hovered_handle < 0 && interface->drag == DRAG_NONE) {
            for (int i = 0; i < scene->pulse_count; i++) {
                if (hypot(scene->pulses[i].center.x - mouse.x, scene->pulses[i].center.y - mouse.y) > 1.5 * pick_distance) continue;
                picked = SELECTION_PULSE;
                picked_index = i;
            }
            double closest = pick_distance;
            int inside_shape = -1;
            for (int i = 0; i < scene->shape_count && picked != SELECTION_PULSE; i++) {
                const Shape* shape = &scene->shapes[i];
                int winding = 0;
                for (int j = 0; j < shape->curve_count; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    const int segment_count = 64;
                    Vector2 a = curveEvaluate(curve, curve->t_start);
                    for (int k = 1; k <= segment_count; k++) {
                        Vector2 b = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                        Vector2 side = {b.x - a.x, b.y - a.y}, offset = {mouse.x - a.x, mouse.y - a.y};
                        double length_squared = side.x * side.x + side.y * side.y;
                        double t = length_squared > 0.0 ? (side.x * offset.x + side.y * offset.y) / length_squared : 0.0;
                        t = fmin(fmax(t, 0.0), 1.0);
                        double distance = hypot(offset.x - t * side.x, offset.y - t * side.y);
                        if (distance < closest) {
                            closest = distance;
                            picked = SELECTION_SHAPE;
                            picked_index = i;
                            picked_curve = j;
                            picked_position = (k - 1 + t) / segment_count;
                        }
                        if ((a.y <= mouse.y) != (b.y <= mouse.y)) {
                            bool is_right = a.x + side.x * (mouse.y - a.y) / side.y > mouse.x;
                            if (is_right) winding += b.y > a.y ? 1 : -1;
                        }
                        a = b;
                    }
                }
                if (winding != 0 && shape->type == SHAPE_OBSTACLE) inside_shape = i;
            }
            if (picked == SELECTION_NONE && inside_shape >= 0) {
                picked = SELECTION_SHAPE;
                picked_index = inside_shape;
                bool was_selected = interface->selection == SELECTION_SHAPE && interface->selected_index == inside_shape;
                picked_curve = was_selected ? interface->selected_curve : 0;
            }
        }

        // Start dragging something
        if (view_was_clicked) {
            interface->drag_start = mouse;
            interface->drag = DRAG_VIEW;
            bool uses_editor = interface->is_editing && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
            if (uses_editor && interface->tool == TOOL_DRAW) {
                interface->drag = DRAG_NONE;
                const Vector2* first = &interface->drawn_points[0];
                bool closes = interface->drawn_point_count >= 3 && hypot(first->x - mouse.x, first->y - mouse.y) < 1.5 * pick_distance;
                const Vector2* last = interface->drawn_point_count > 0 ? &interface->drawn_points[interface->drawn_point_count - 1] : nullptr;
                bool is_repeated = last && hypot(last->x - snapped_mouse.x, last->y - snapped_mouse.y) < 1e-3;
                if (closes) interface->drawn_point_count = -interface->drawn_point_count; // finished below
                else if (!is_repeated && interface->drawn_point_count < MAX_DRAWN_POINTS) interface->drawn_points[interface->drawn_point_count++] = snapped_mouse;
            } else if (uses_editor && hovered_handle >= 0) {
                const Handle* handle = &handles[hovered_handle];
                interface->drag = handle->curve == rotation_handle ? DRAG_ROTATION : handle->curve == scale_handle ? DRAG_SCALE : DRAG_HANDLE;
                interface->drag_start = handle->position;
                if (interface->drag == DRAG_HANDLE) {
                    interface->drag_curve = handle->curve;
                    interface->drag_point = handle->point;
                    interface->selected_curve = handle->curve;
                }
            } else if (uses_editor) {
                interface->selection = picked;
                interface->selected_index = picked_index;
                interface->selected_curve = picked_curve;
                if (picked != SELECTION_NONE) interface->drag = DRAG_SELECTION;
                if (picked == SELECTION_SHAPE && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && picked_position > 0.02 && picked_position < 0.98) {
                    split_position = picked_position;
                    interface->drag = DRAG_NONE;
                }
            }
        }

        // Dragging always starts from the last version of the scene in the
        // history, so errors don't accumulate
        if (!view_is_active) interface->drag = DRAG_NONE;
        if (interface->drag == DRAG_VIEW) {
            top_down_view->center_x -= io->MouseDelta.x / pixels_per_unit;
            top_down_view->center_y += io->MouseDelta.y / pixels_per_unit;
        }
        bool is_dragging = ImGui::IsMouseDragging(ImGuiMouseButton_Left, 3.0f);
        if (interface->drag == DRAG_SELECTION && is_dragging) {
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            Vector2 offset = {mouse.x - interface->drag_start.x, mouse.y - interface->drag_start.y};
            if (io->KeyShift) (fabs(offset.x) > fabs(offset.y) ? offset.y : offset.x) = 0.0;
            if (snaps) offset = {round(offset.x / snap_step) * snap_step, round(offset.y / snap_step) * snap_step};
            if (interface->selection == SELECTION_SHAPE) {
                sceneTranslateShape(scene, interface->selected_index, offset);
            } else {
                scene->pulses[interface->selected_index].center.x += offset.x;
                scene->pulses[interface->selected_index].center.y += offset.y;
            }
        }
        char drag_label[32] = "";
        if ((interface->drag == DRAG_ROTATION || interface->drag == DRAG_SCALE) && is_dragging) {
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            Vector2 center = interface->drag_center;
            Vector2 before = {interface->drag_start.x - center.x, interface->drag_start.y - center.y}, after = {mouse.x - center.x, mouse.y - center.y};
            if (interface->drag == DRAG_ROTATION) {
                double rotation = remainder((atan2(after.y, after.x) - atan2(before.y, before.x)) * 180.0 / M_PI, 360.0);
                if (snaps || io->KeyShift) rotation = round(rotation / 15.0) * 15.0;
                sceneRotateAndScaleShape(scene, interface->selected_index, center, rotation, 1.0);
                snprintf(drag_label, sizeof(drag_label), "%.1f deg", rotation);
            } else {
                double scale = fmin(fmax(hypot(after.x, after.y) / hypot(before.x, before.y), 0.05), 20.0);
                sceneRotateAndScaleShape(scene, interface->selected_index, center, 0.0, scale);
                snprintf(drag_label, sizeof(drag_label), "%.0f%%", scale * 100.0);
            }
        }
        if (interface->drag == DRAG_HANDLE && is_dragging) {
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            Vector2 target = snapped_mouse;
            Vector2 offset = {target.x - interface->drag_start.x, target.y - interface->drag_start.y};
            if (io->KeyShift) {
                (fabs(offset.x) > fabs(offset.y) ? offset.y : offset.x) = 0.0;
                target = {interface->drag_start.x + offset.x, interface->drag_start.y + offset.y};
            }
            const int point = interface->drag_point;
            if (interface->selection == SELECTION_PULSE) {
                Pulse* pulse = &scene->pulses[interface->selected_index];
                if (point == 0) pulse->center = target;
                else pulse->radius = fmax(hypot(target.x - pulse->center.x, target.y - pulse->center.y), 0.005);
            } else {
                const Shape* shape = &scene->shapes[interface->selected_index];
                const int count = shape->curve_count;
                Curve* curve = &scene->curves[shape->first_curve + interface->drag_curve];
                Curve* previous = &scene->curves[shape->first_curve + (interface->drag_curve + count - 1) % count];
                Curve* next = &scene->curves[shape->first_curve + (interface->drag_curve + 1) % count];
                double* p = curve->parameters;
                if (curveHasFreeEnds(curve) && point == 0) {
                    // The control points next to it move too, to keep the shape of the joint
                    p[0] = target.x;
                    p[1] = target.y;
                    if (curve->type == CURVE_CUBIC_BEZIER) {
                        p[2] += offset.x;
                        p[3] += offset.y;
                    }
                    if (previous->type == CURVE_CUBIC_BEZIER) {
                        previous->parameters[4] += offset.x;
                        previous->parameters[5] += offset.y;
                    }
                } else if (curveHasFreeEnds(curve)) {
                    p[2 * point] = target.x;
                    p[2 * point + 1] = target.y;
                    // If the joint was smooth, rotate the control point at the other side
                    Curve* other = point == 1 ? previous : next;
                    if (curve->type == CURVE_CUBIC_BEZIER && other->type == CURVE_CUBIC_BEZIER && !io->KeyAlt) {
                        Vector2 joint = point == 1 ? Vector2{p[0], p[1]} : Vector2{p[6], p[7]};
                        double* opposite = &other->parameters[point == 1 ? 4 : 2];
                        Vector2 before = {interface->drag_start.x - joint.x, interface->drag_start.y - joint.y};
                        Vector2 opposite_side = {opposite[0] - joint.x, opposite[1] - joint.y};
                        Vector2 after = {target.x - joint.x, target.y - joint.y};
                        double length_before = hypot(before.x, before.y), length_opposite = hypot(opposite_side.x, opposite_side.y);
                        double length_after = hypot(after.x, after.y);
                        double cosine = (before.x * opposite_side.x + before.y * opposite_side.y) / (length_before * length_opposite);
                        if (cosine < -0.9999 && length_after > 1e-6) {
                            opposite[0] = joint.x - after.x * length_opposite / length_after;
                            opposite[1] = joint.y - after.y * length_opposite / length_after;
                        }
                    }
                } else if (point == 0) {
                    p[0] = target.x;
                    p[1] = target.y;
                } else if (curve->type == CURVE_ELLIPSE) {
                    double dx = target.x - p[0], dy = target.y - p[1];
                    double radius = fmax(hypot(dx, dy), 0.005);
                    p[1 + point] = radius;
                    p[4] = remainder(atan2(dy, dx) * 180.0 / M_PI - (point == 2 ? 90.0 : 0.0), 360.0);
                } else {
                    double angle = p[3] * M_PI / 180.0;
                    double x = (target.x - p[0]) * cos(angle) + (target.y - p[1]) * sin(angle);
                    if (point == 1) curve->t_start = x;
                    else curve->t_end = x;
                }
                sceneJoinCurves(scene, interface->selected_index, interface->drag_curve);
            }
        }

        // Small moves with the arrows, in one change until they are released
        if (interface->is_editing && interface->selection != SELECTION_NONE && interface->drag == DRAG_NONE && accepts_shortcuts && !io->KeyCtrl) {
            const double step = snaps ? snap_step : io->KeyShift ? 0.05 : 0.005;
            Vector2 offset = {step * (ImGui::IsKeyPressed(ImGuiKey_RightArrow) - ImGui::IsKeyPressed(ImGuiKey_LeftArrow)),
                              step * (ImGui::IsKeyPressed(ImGuiKey_UpArrow) - ImGui::IsKeyPressed(ImGuiKey_DownArrow))};
            if (interface->selection == SELECTION_SHAPE) {
                sceneTranslateShape(scene, interface->selected_index, offset);
            } else {
                scene->pulses[interface->selected_index].center.x += offset.x;
                scene->pulses[interface->selected_index].center.y += offset.y;
            }
        }

        // Finish the contour being drawn
        if (interface->tool == TOOL_DRAW) {
            bool is_enter = accepts_shortcuts && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false));
            int count = interface->drawn_point_count < 0 ? -interface->drawn_point_count : is_enter ? interface->drawn_point_count : 0;
            if (count >= 3) {
                int condition = interface->selected_condition;
                for (int i = 0; i < scene->boundary_condition_count && scene->boundary_conditions[condition].type == BOUNDARY_PERIODIC; i++) condition = i;
                interface->drawn_point_count = 0;
                interface->tool = TOOL_SELECT;
                if (scene->curve_count + count <= MAX_CURVES && scene->shape_count < MAX_SHAPES) {
                    sceneBeginShape(scene, SHAPE_OBSTACLE);
                    for (int i = 0; i < count; i++) sceneAddCurve(scene, condition, curveLine(interface->drawn_points[i], interface->drawn_points[(i + 1) % count]));
                    interface->selection = SELECTION_SHAPE;
                    interface->selected_index = scene->shape_count - 1;
                    interface->selected_curve = 0;
                }
            }
        }

        // Draw the scene over the simulation
        if (interface->is_editing) {
            const ImU32 white = IM_COL32(255, 255, 255, 255), black = IM_COL32(20, 22, 28, 255), selected_color = IM_COL32(40, 120, 235, 255);
            draw_list->PushClipRect(view_position, ImVec2(view_position.x + view_size.x, view_position.y + view_size.y));
            if (snaps) {
                // One line of every 5 is darker. If they are too close, only those
                for (int i = -20; i <= 20; i++) {
                    if (i % 5 != 0 && snap_step * pixels_per_unit < 8.0) continue;
                    const ImU32 color = IM_COL32(20, 22, 28, i % 5 == 0 ? 70 : 30);
                    const float offset = (float)(i * snap_step) * pixels_per_unit;
                    draw_list->AddLine(ImVec2(origin.x + offset, origin.y - pixels_per_unit), ImVec2(origin.x + offset, origin.y + pixels_per_unit), color);
                    draw_list->AddLine(ImVec2(origin.x - pixels_per_unit, origin.y + offset), ImVec2(origin.x + pixels_per_unit, origin.y + offset), color);
                }
            }
            const ImVec2 corners[4] = {ImVec2(origin.x - pixels_per_unit, origin.y - pixels_per_unit), ImVec2(origin.x + pixels_per_unit, origin.y - pixels_per_unit),
                                       ImVec2(origin.x + pixels_per_unit, origin.y + pixels_per_unit), ImVec2(origin.x - pixels_per_unit, origin.y + pixels_per_unit)};
            const int edge_corners[4][2] = {{3, 0}, {1, 2}, {2, 3}, {0, 1}}; // indexed by DomainEdge
            for (int i = 0; i < 4; i++) draw_list->AddLine(corners[edge_corners[i][0]], corners[edge_corners[i][1]], boundaryColor(scene->edge_conditions[i]), 4.0f);

            for (int i = 0; i < scene->shape_count; i++) {
                const Shape* shape = &scene->shapes[i];
                bool is_selected = interface->selection == SELECTION_SHAPE && interface->selected_index == i;
                bool is_hovered = picked == SELECTION_SHAPE && picked_index == i;
                for (int j = 0; j < shape->curve_count; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    const int segment_count = 64;
                    ImVec2 points[segment_count + 1];
                    for (int k = 0; k <= segment_count; k++) {
                        Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                        points[k] = ImVec2(origin.x + (float)point.x * pixels_per_unit, origin.y - (float)point.y * pixels_per_unit);
                    }
                    if (is_selected) draw_list->AddPolyline(points, segment_count + 1, j == interface->selected_curve ? selected_color : white, 8.0f);
                    else if (is_hovered) draw_list->AddPolyline(points, segment_count + 1, IM_COL32(40, 120, 235, 130), 8.0f);
                    draw_list->AddPolyline(points, segment_count + 1, boundaryColor(curve->boundary_condition), 3.5f);
                }
                // Lines from the control points to their ends
                for (int j = 0; j < shape->curve_count && is_selected; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    if (!curveHasFreeEnds(curve)) continue;
                    int last = curvePointCount(curve) - 1;
                    for (int k = 0; k < last; k++) {
                        if (last == 1 || (last == 3 && k == 1)) continue;
                        const double* a = &curve->parameters[2 * k];
                        draw_list->AddLine(ImVec2(origin.x + (float)a[0] * pixels_per_unit, origin.y - (float)a[1] * pixels_per_unit),
                                           ImVec2(origin.x + (float)a[2] * pixels_per_unit, origin.y - (float)a[3] * pixels_per_unit), black, 1.5f);
                    }
                }
            }
            for (int i = 0; i < scene->pulse_count; i++) {
                const Pulse* pulse = &scene->pulses[i];
                bool is_selected = interface->selection == SELECTION_PULSE && interface->selected_index == i;
                ImVec2 position = ImVec2(origin.x + (float)pulse->center.x * pixels_per_unit, origin.y - (float)pulse->center.y * pixels_per_unit);
                draw_list->AddCircle(position, (float)pulse->radius * pixels_per_unit, is_selected ? selected_color : black, 0, is_selected ? 3.0f : 1.5f);
                draw_list->AddCircleFilled(position, 4.0f, is_selected ? selected_color : black);
            }
            for (int i = 0; i < handle_count && interface->tool == TOOL_SELECT; i++) {
                // While dragging they are one frame old, but the mouse is over the moving one
                ImVec2 position = ImVec2(origin.x + (float)handles[i].position.x * pixels_per_unit, origin.y - (float)handles[i].position.y * pixels_per_unit);
                bool is_transform = handles[i].curve < 0;
                ImU32 fill = i == hovered_handle ? selected_color : is_transform ? IM_COL32(90, 215, 130, 255) : white;
                if (handles[i].is_control) {
                    draw_list->AddCircleFilled(position, 5.0f, fill);
                    draw_list->AddCircle(position, 5.0f, black, 0, 1.5f);
                } else {
                    ImVec2 low = ImVec2(position.x - 5.0f, position.y - 5.0f), high = ImVec2(position.x + 5.0f, position.y + 5.0f);
                    draw_list->AddRectFilled(low, high, fill);
                    draw_list->AddRect(low, high, black);
                }
            }
            for (int i = 0; i < interface->drawn_point_count; i++) {
                bool is_last = i == interface->drawn_point_count - 1;
                Vector2 a = interface->drawn_points[i], b = is_last ? snapped_mouse : interface->drawn_points[i + 1];
                ImVec2 start = ImVec2(origin.x + (float)a.x * pixels_per_unit, origin.y - (float)a.y * pixels_per_unit);
                draw_list->AddLine(start, ImVec2(origin.x + (float)b.x * pixels_per_unit, origin.y - (float)b.y * pixels_per_unit), selected_color, 2.5f);
                draw_list->AddCircleFilled(start, i == 0 ? 7.0f : 4.0f, selected_color);
            }
            draw_list->PopClipRect();
            if (hovered_handle >= 0) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            else if (picked != SELECTION_NONE || interface->drag == DRAG_SELECTION) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);

            if (drag_label[0]) {
                ImVec2 size = ImGui::CalcTextSize(drag_label);
                ImVec2 low = ImVec2(io->MousePos.x + 18.0f, io->MousePos.y + 14.0f);
                draw_list->AddRectFilled(low, ImVec2(low.x + size.x + 12.0f, low.y + size.y + 8.0f), IM_COL32(20, 22, 28, 220), 4.0f);
                draw_list->AddText(ImVec2(low.x + 6.0f, low.y + 4.0f), white, drag_label);
            }
        }
        if (view_is_hovered || view_is_active) {
            char position[64];
            snprintf(position, sizeof(position), "x %.3f   y %.3f", mouse.x, mouse.y);
            ImVec2 size = ImGui::CalcTextSize(position);
            ImVec2 low = ImVec2(view_position.x + view_size.x - 190.0f, view_position.y + view_size.y - size.y - 16.0f);
            draw_list->AddRectFilled(low, ImVec2(low.x + 180.0f, low.y + size.y + 8.0f), IM_COL32(20, 22, 28, 200), 4.0f);
            draw_list->AddText(ImVec2(low.x + 10.0f, low.y + 4.0f), IM_COL32(230, 232, 238, 255), position);
        }
    }

    if (interface->status.error[0]) {
        char message[600];
        snprintf(message, sizeof(message), "This scene can't be simulated: %s", interface->status.error);
        ImVec2 size = ImGui::CalcTextSize(message);
        ImVec2 low = ImVec2(view_position.x + 12.0f, view_position.y + view_size.y - size.y - 32.0f);
        draw_list->AddRectFilled(low, ImVec2(low.x + size.x + 20.0f, low.y + size.y + 16.0f), IM_COL32(150, 40, 40, 240), 5.0f);
        draw_list->AddText(ImVec2(low.x + 10.0f, low.y + 8.0f), IM_COL32(255, 255, 255, 255), message);
    }
    ImGui::End();

    // Changes to the selection
    if (split_position >= 0.0 && scene->curve_count < MAX_CURVES) {
        const int curve_index = interface->selected_curve;
        Curve* curve = &scene->curves[scene->shapes[interface->selected_index].first_curve + curve_index];
        double middle = curve->t_start + split_position * (curve->t_end - curve->t_start);
        Curve second = *curve;
        if (curveHasFreeEnds(curve)) {
            second = curveApproximate(curve, curve->type, middle, curve->t_end);
            *curve = curveApproximate(curve, curve->type, curve->t_start, middle);
        } else {
            second.t_start = middle;
            curve->t_end = middle;
        }
        sceneInsertCurve(scene, interface->selected_index, curve_index + 1, second);
    }
    if (wants_duplicate && interface->selection == SELECTION_PULSE && scene->pulse_count < MAX_PULSES) {
        Pulse copy = scene->pulses[interface->selected_index];
        sceneAddPulse(scene, {copy.center.x + 0.1, copy.center.y - 0.1}, copy.radius, copy.height);
        interface->selected_index = scene->pulse_count - 1;
    } else if (wants_duplicate && interface->selection == SELECTION_SHAPE) {
        const Shape source = scene->shapes[interface->selected_index];
        if (scene->shape_count < MAX_SHAPES && scene->curve_count + source.curve_count <= MAX_CURVES) {
            sceneBeginShape(scene, source.type);
            for (int i = 0; i < source.curve_count; i++) {
                Curve curve = scene->curves[source.first_curve + i];
                sceneAddCurve(scene, curve.boundary_condition, curve);
            }
            interface->selected_index = scene->shape_count - 1;
            sceneTranslateShape(scene, interface->selected_index, {0.1, -0.1});
        }
    }
    if (wants_delete && interface->selection == SELECTION_SHAPE) {
        sceneRemoveShape(scene, interface->selected_index);
        interface->selection = SELECTION_NONE;
    } else if (wants_delete && interface->selection == SELECTION_PULSE) {
        scene->pulse_count--;
        memmove(&scene->pulses[interface->selected_index], &scene->pulses[interface->selected_index + 1], (scene->pulse_count - interface->selected_index) * sizeof(Pulse));
        interface->selection = SELECTION_NONE;
    }

    // History. Changes are recorded when they are finished: not while dragging or
    // typing. Every recorded change restarts the simulation.
    bool is_moving_with_keys = interface->is_editing && (ImGui::IsKeyDown(ImGuiKey_LeftArrow) || ImGui::IsKeyDown(ImGuiKey_RightArrow)
                                                         || ImGui::IsKeyDown(ImGuiKey_UpArrow) || ImGui::IsKeyDown(ImGuiKey_DownArrow));
    bool is_idle = !ImGui::IsAnyItemActive() && !ImGui::IsMouseDown(ImGuiMouseButton_Left) && !is_moving_with_keys;
    if (is_idle || wants_save) {
        Scene* current = &interface->history[interface->history_position];
        if (memcmp(scene, current, sizeof(Scene)) != 0) {
            if (interface->history_position == MAX_EDIT_HISTORY - 1) {
                memmove(interface->history, interface->history + 1, (MAX_EDIT_HISTORY - 1) * sizeof(Scene));
                interface->history_position--;
            }
            interface->history_position++;
            interface->history_count = interface->history_position + 1;
            memcpy(&interface->history[interface->history_position], scene, sizeof(Scene));
            interface->should_restart = true;
        } else if ((wants_undo && can_undo) || (wants_redo && can_redo)) {
            interface->history_position += wants_undo && can_undo ? -1 : 1;
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            interface->should_restart = true;
            bool exists = interface->selected_index < (interface->selection == SELECTION_SHAPE ? scene->shape_count : scene->pulse_count);
            if (!exists) interface->selection = SELECTION_NONE;
            if (interface->selection == SELECTION_SHAPE) {
                int curve_count = scene->shapes[interface->selected_index].curve_count;
                if (interface->selected_curve >= curve_count) interface->selected_curve = curve_count - 1;
            }
        }
    }

    // Files
    if (wants_next_scene) {
        sceneDirectoryList(interface->files);
        const char* name = strrchr(interface->path, '/');
        name = name ? name + 1 : interface->path;
        int next = 0;
        for (int i = 0; i < interface->files->count; i++) {
            char file_name[80];
            snprintf(file_name, sizeof(file_name), "%s.scene", interface->files->names[i]);
            if (strcmp(file_name, name) == 0) next = (i + 1) % interface->files->count;
        }
        if (interface->files->count > 0) {
            char directory[MAX_PATH_LENGTH - 80];
            sceneDirectoryPath(directory, sizeof(directory));
            snprintf(requested_path, sizeof(requested_path), "%s/%s.scene", directory, interface->files->names[next]);
            requested_action = FILE_ACTION_OPEN;
        }
    }
    if (wants_open_dialog) {
        sceneDirectoryList(interface->files);
        interface->file_error[0] = '\0';
        interface->path_input[0] = '\0';
        ImGui::OpenPopup("Open scene");
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Open scene", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        char directory[MAX_PATH_LENGTH - 80];
        sceneDirectoryPath(directory, sizeof(directory));
        ImGui::TextDisabled("%s", directory);
        ImGui::BeginChild("files", ImVec2(460.0f, 220.0f), ImGuiChildFlags_Borders);
        for (int i = 0; i < interface->files->count; i++) {
            if (!ImGui::Selectable(interface->files->names[i])) continue;
            snprintf(requested_path, sizeof(requested_path), "%s/%s.scene", directory, interface->files->names[i]);
        }
        ImGui::EndChild();
        ImGui::SetNextItemWidth(380.0f);
        bool is_entered = ImGui::InputTextWithHint("##path", "or the path of another file", interface->path_input, sizeof(interface->path_input), ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        ImGui::BeginDisabled(!interface->path_input[0]);
        if (ImGui::Button("Open", ImVec2(72.0f, 0.0f)) || (is_entered && interface->path_input[0])) snprintf(requested_path, sizeof(requested_path), "%s", interface->path_input);
        ImGui::EndDisabled();
        if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
        if (requested_path[0]) {
            requested_action = FILE_ACTION_OPEN;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    if (requested_action != FILE_ACTION_NONE) {
        interface->pending_action = requested_action;
        snprintf(interface->pending_path, sizeof(interface->pending_path), "%s", requested_path);
        if (memcmp(scene, interface->saved_scene, sizeof(Scene)) != 0) ImGui::OpenPopup("Unsaved changes");
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Unsaved changes", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextUnformatted("The scene has changes that have not been saved.");
        ImGui::Spacing();
        if (ImGui::Button("Save", ImVec2(110.0f, 0.0f))) {
            wants_save = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Discard", ImVec2(110.0f, 0.0f))) {
            memcpy(interface->saved_scene, scene, sizeof(Scene)); // nothing left to save, the action continues below
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(110.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            interface->pending_action = FILE_ACTION_NONE;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    bool shows_error = false;
    if (wants_save && interface->path[0]) {
        if (sceneFileSave(scene, interface->path, interface->file_error, sizeof(interface->file_error))) {
            memcpy(interface->saved_scene, scene, sizeof(Scene));
        } else {
            interface->pending_action = FILE_ACTION_NONE;
            shows_error = true;
        }
    } else if (wants_save || wants_save_as) {
        char directory[MAX_PATH_LENGTH - 80];
        sceneDirectoryPath(directory, sizeof(directory));
        if (interface->path[0]) snprintf(interface->path_input, sizeof(interface->path_input), "%s", interface->path);
        else snprintf(interface->path_input, sizeof(interface->path_input), "%s/new.scene", directory);
        interface->file_error[0] = '\0';
        ImGui::OpenPopup("Save scene as");
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Save scene as", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::SetNextItemWidth(560.0f);
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        bool is_entered = ImGui::InputText("##path", interface->path_input, sizeof(interface->path_input), ImGuiInputTextFlags_EnterReturnsTrue);
        bool replaces = strcmp(interface->path_input, interface->path) != 0 && access(interface->path_input, F_OK) == 0;
        if (replaces) ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.25f, 1.0f), "This file already exists and will be replaced");
        if (interface->file_error[0]) ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.45f, 1.0f), "%s", interface->file_error);
        // Replacing another file needs a click, Enter is not enough
        bool is_confirmed = ImGui::Button(replaces ? "Replace" : "Save", ImVec2(110.0f, 0.0f)) || (is_entered && !replaces);
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(110.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            interface->pending_action = FILE_ACTION_NONE;
            ImGui::CloseCurrentPopup();
        } else if (is_confirmed && sceneFileSave(scene, interface->path_input, interface->file_error, sizeof(interface->file_error))) {
            memcpy(interface->saved_scene, scene, sizeof(Scene));
            snprintf(interface->path, sizeof(interface->path), "%s", interface->path_input);
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    // The pending action happens as soon as there is nothing to lose
    if (interface->pending_action != FILE_ACTION_NONE && memcmp(scene, interface->saved_scene, sizeof(Scene)) == 0) {
        FileAction action = interface->pending_action;
        interface->pending_action = FILE_ACTION_NONE;
        if (action == FILE_ACTION_QUIT) interface->should_quit = true;
        if (action == FILE_ACTION_NEW) {
            startEmptyScene(interface);
            interface->is_editing = true;
            settings->view_mode = VIEW_MODE_2D;
        }
        if (action == FILE_ACTION_OPEN) shows_error = !interfaceOpenScene(interface, interface->pending_path, scratch);
    }
    if (shows_error) ImGui::OpenPopup("Error");
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Error", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::PushTextWrapPos(520.0f);
        ImGui::TextUnformatted(interface->file_error);
        ImGui::PopTextWrapPos();
        ImGui::Spacing();
        if (ImGui::Button("Close", ImVec2(110.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    settings->height_scale = interface->height_scale;
    settings->ambient_occlusion_strength = interface->ambient_occlusion_enabled ? 3.0f : 0.0f;
    ImGui::Render();
}
