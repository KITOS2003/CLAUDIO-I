#include "interface.h"
#include "alignment.h"
#include "base.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <imgui_internal.h>

static const unsigned char INTERFACE_FONT[] = {
#embed "../vendor/imgui/misc/fonts/Roboto-Medium.ttf"
};

static const char* const BOUNDARY_TYPE_NAMES[] = {"Fixed field", "Conductor", "Absorbing", "Periodic"}; // indexed by BoundaryType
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

// Of what the tools of the editor place, and where its sliders go back to
static const double NEW_PULSE_RADIUS = 0.08, NEW_BEAM_RADIUS = 0.15, NEW_WAVELENGTH = 0.08, NEW_CHARGE_RADIUS = 0.03, NEW_CHARGE = 0.3;

// A round arrow at the end of the row of the next slider, only when it has another value. It goes first, so that what is asked about the last item is about the slider
static bool resetButton(const char* label, bool has_default_value) {
    if (has_default_value) return false;
    const ImVec2 start = ImGui::GetCursorScreenPos();
    const float width = 20.0f, height = ImGui::GetFrameHeight(), radius = 5.0f;
    ImGui::SetCursorScreenPos(ImVec2(start.x + ImGui::GetContentRegionAvail().x - width, start.y));
    ImGui::PushID(label);
    const bool was_clicked = ImGui::InvisibleButton("reset", ImVec2(width, height));
    ImGui::PopID();
    ImGui::SetItemTooltip("Back to the default value");
    const ImVec2 low = ImGui::GetItemRectMin(), center = ImVec2(low.x + 0.5f * width, low.y + 0.5f * height);
    const ImU32 color = ImGui::GetColorU32(ImGui::IsItemHovered() ? ImGuiCol_Text : ImGuiCol_TextDisabled);
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    draw_list->PathArcTo(center, radius, -0.75f * (float)M_PI, 0.8f * (float)M_PI);
    draw_list->PathStroke(color, 1.5f);
    const ImVec2 end = ImVec2(center.x - 0.7071f * radius, center.y - 0.7071f * radius);
    draw_list->AddTriangleFilled(ImVec2(end.x - 2.5f, end.y - 3.5f), ImVec2(end.x - 2.5f, end.y + 3.0f), ImVec2(end.x + 4.0f, end.y + 3.0f), color);
    ImGui::SetCursorScreenPos(start);
    return was_clicked;
}

static bool floatSlider(const char* label, float* value, float low, float high, const char* format, float default_value, ImGuiSliderFlags flags = ImGuiSliderFlags_Logarithmic) {
    const bool was_reset = resetButton(label, fabsf(*value - default_value) <= 1e-5f * fabsf(default_value));
    if (was_reset) *value = default_value;
    return ImGui::SliderFloat(label, value, low, high, format, flags | ImGuiSliderFlags_AlwaysClamp) || was_reset;
}

// The slider covers the usual values, from low to high. Typing them reaches the
// others, from min to max. Without default_value it can't be reset.
static bool numberSlider(const char* label, double* value, double low, double high, double min, double max, const char* format, ImGuiSliderFlags flags = 0, double default_value = NAN) {
    if (!isnan(default_value)) {
        default_value = fmin(fmax(default_value, min), max);
        if (resetButton(label, fabs(*value - default_value) <= 1e-9 * fmax(fabs(default_value), 1.0))) {
            *value = default_value;
            ImGui::SliderScalar(label, ImGuiDataType_Double, value, &low, &high, format, flags);
            return true;
        }
    }
    bool has_changed = ImGui::SliderScalar(label, ImGuiDataType_Double, value, &low, &high, format, flags);
    // With the mouse each pixel is around two degrees, without steps it could jump over 0 or 90
    if (has_changed && strstr(format, "deg") && ImGui::IsMouseDown(ImGuiMouseButton_Left)) *value = round(*value / 5.0) * 5.0;
    if (has_changed) *value = fmin(fmax(*value, min), max);
    ImGui::SetItemTooltip("Ctrl+click to type a value");
    return has_changed;
}

static bool pointSlider(const char* label, double* point) {
    const double low = -1.0, high = 1.0, max = 5.0;
    bool has_changed = ImGui::SliderScalarN(label, ImGuiDataType_Double, point, 2, &low, &high, "%.4g");
    for (int i = 0; i < 2 && has_changed; i++) point[i] = fmin(fmax(point[i], -max), max);
    ImGui::SetItemTooltip("Ctrl+click to type a value");
    return has_changed;
}

static SceneItems selectedItems(const Interface* interface) {
    if (interface->selection == SELECTION_GROUP) return interface->group;
    SceneItems items = {};
    if (interface->selection == SELECTION_SHAPE) items.shapes = (uint64_t)1 << interface->selected_index;
    if (interface->selection == SELECTION_PULSE) items.pulses = (uint64_t)1 << interface->selected_index;
    return items;
}

// Items that don't exist are ignored.
static void selectItems(Interface* interface, SceneItems items) {
    const int counts[2] = {interface->scene->shape_count, interface->scene->pulse_count};
    uint64_t* const masks[2] = {&items.shapes, &items.pulses};
    int item_count = 0, index = 0;
    SelectionType type = SELECTION_NONE;
    for (int i = 0; i < 2; i++) {
        if (counts[i] < 64) *masks[i] &= ((uint64_t)1 << counts[i]) - 1;
        for (int j = 0; j < counts[i]; j++) {
            if (!(*masks[i] >> j & 1)) continue;
            item_count++;
            index = j;
            type = i == 0 ? SELECTION_SHAPE : SELECTION_PULSE;
        }
    }
    if (item_count > 1) {
        interface->selection = SELECTION_GROUP;
        interface->group = items;
        return;
    }
    if (interface->selection == type && interface->selected_index == index) return; // keeps the selected curve
    interface->selection = type;
    interface->selected_index = index;
    interface->selected_curve = 0;
}

static void toggleItem(Interface* interface, SelectionType type, int index) {
    SceneItems items = selectedItems(interface);
    (type == SELECTION_SHAPE ? items.shapes : items.pulses) ^= (uint64_t)1 << index;
    selectItems(interface, items);
}

// Boundary of all the curves of some shapes, -1 if there are several.
static int commonCondition(const Scene* scene, uint64_t shapes) {
    int condition = -2;
    for (int i = 0; i < scene->shape_count; i++) {
        for (int j = 0; j < scene->shapes[i].curve_count && (shapes >> i & 1); j++) {
            int other = scene->curves[scene->shapes[i].first_curve + j].boundary_condition;
            condition = condition == -2 || condition == other ? other : -1;
        }
    }
    return condition < 0 ? -1 : condition;
}

static void setCondition(Scene* scene, uint64_t shapes, int condition) {
    for (int i = 0; i < scene->shape_count; i++) {
        for (int j = 0; j < scene->shapes[i].curve_count && (shapes >> i & 1); j++) scene->curves[scene->shapes[i].first_curve + j].boundary_condition = condition;
    }
}

static const char* const QUANTITY_NAMES[] = {"Magnetic field", "Magnetic amplitude", "Energy", "Average energy", "Energy flow", "Electric field", "Electric potential", "Current", "Work and heat", "Charge"};
static const bool QUANTITY_HAS_NEGATIVES[QUANTITY_COUNT] = {true, false, false, false, false, false, true, false, true, true};
static const char* const PALETTE_NAMES[] = {"Blue and red", "Ice and fire", "Purple and green", "Gray"};
#define PALETTE_COLOR(red, green, blue) {red, green, blue}
static const float PALETTE_COLORS[][3] = {
#include "palettes.h"
};
static_assert(ARRAY_COUNT(PALETTE_COLORS) == ARRAY_COUNT(PALETTE_NAMES) * PALETTE_COLOR_COUNT);

// Position from -1 to 1. Must match shaders/grid.vert and grid.frag
static ImU32 paletteColor(int palette, float position) {
    const float scaled = 2.0f * position + 2.0f;
    const int interval = scaled < 3.0f ? (int)scaled : 3;
    const float (*colors)[3] = &PALETTE_COLORS[palette * PALETTE_COLOR_COUNT + 1 + interval];
    int channels[3];
    for (int i = 0; i < 3; i++) {
        const float linear = colors[0][i] + (colors[1][i] - colors[0][i]) * (scaled - (float)interval);
        const float encoded = linear <= 0.0031308f ? linear * 12.92f : 1.055f * powf(linear, 1.0f / 2.4f) - 0.055f;
        channels[i] = (int)(encoded * 255.0f + 0.5f);
    }
    return IM_COL32(channels[0], channels[1], channels[2], 255);
}

static const ImU32 LENS_COLOR = IM_COL32(0, 150, 136, 255);
static const double NEW_BATTERY_CONDUCTIVITY = 100.0;
static const ImU32 CONDUCTOR_COLOR = IM_COL32(190, 105, 30, 255); // of the lenses that conduct

static ImU32 lensColor(const Shape* shape, uint32_t alpha = 255) {
    return ((shape->conductivity > 0.0 ? CONDUCTOR_COLOR : LENS_COLOR) & ~IM_COL32_A_MASK) | alpha << IM_COL32_A_SHIFT;
}
static const int NEW_SLITS = 3; // of a new grating

// Of the arrow that shows where a beam goes, from the center of any of its copies
static Vector2 beamArrowTip(const Pulse* pulse, Vector2 center) {
    // Always away from the focus, both can be dragged
    const double angle = pulse->direction * M_PI / 180.0, length = pulse->focus_distance > 0.0 && pulse->focus_distance < 0.26 ? pulse->focus_distance + 0.06 : 0.2;
    return {center.x + length * cos(angle), center.y + length * sin(angle)};
}

// Fills the current path with the rule of the simulation: the inside is where the
// contour goes around some times, in any direction. The one of ImGui needs points in
// clockwise order and without crossings.
static void fillPath(ImDrawList* draw_list, MemoryArena* scratch, ImU32 color) {
    const size_t scratch_start = scratch->used;
    const int count = draw_list->_Path.Size;
    struct Side {
        float middle, low, high; // x at the heights of the slice
        int winding;
    };
    Side* sides = memoryArenaPushArray<Side>(scratch, count);
    ImVec2* points = memoryArenaPushArray<ImVec2>(scratch, count);
    memcpy(points, draw_list->_Path.Data, count * sizeof(ImVec2));
    draw_list->PathClear();

    // Between the heights of the points and of the crossings, sides don't cross
    float* heights = memoryArenaPushArray<float>(scratch, count);
    int height_count = count;
    for (int i = 0; i < count; i++) {
        const ImVec2 a = points[i], b = points[(i + 1) % count];
        heights[i] = a.y;
        for (int j = 0; j < i; j++) {
            const ImVec2 c = points[j], d = points[j + 1];
            const float cross = (b.x - a.x) * (d.y - c.y) - (b.y - a.y) * (d.x - c.x);
            if (cross == 0.0f) continue;
            const float t = ((c.x - a.x) * (d.y - c.y) - (c.y - a.y) * (d.x - c.x)) / cross, s = ((c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x)) / cross;
            if (!(t > 0.0f && t < 1.0f && s > 0.0f && s < 1.0f)) continue;
            *memoryArenaPushArray<float>(scratch, 1) = a.y + t * (b.y - a.y); // contiguous with the previous ones
            height_count++;
        }
    }
    qsort(heights, height_count, sizeof(float), [](const void* a, const void* b) { return (*(const float*)a > *(const float*)b) - (*(const float*)a < *(const float*)b); });

    // Smooth edges would leave lines between the slices
    const ImDrawFlags flags = draw_list->Flags;
    draw_list->Flags &= ~ImDrawFlags_AAFill;
    for (int i = 0; i + 1 < height_count; i++) {
        const float low = heights[i], high = heights[i + 1], middle = 0.5f * (low + high);
        if (!(low < middle && middle < high)) continue;
        int side_count = 0;
        for (int j = 0; j < count; j++) {
            const ImVec2 a = points[j], b = points[(j + 1) % count];
            if ((a.y <= middle) == (b.y <= middle)) continue;
            const float slope = (b.x - a.x) / (b.y - a.y);
            const Side side = {a.x + (middle - a.y) * slope, a.x + (low - a.y) * slope, a.x + (high - a.y) * slope, b.y > a.y ? 1 : -1};
            int k = side_count++;
            for (; k > 0 && sides[k - 1].middle > side.middle; k--) sides[k] = sides[k - 1];
            sides[k] = side;
        }
        int winding = 0, first = 0;
        for (int j = 0; j < side_count; j++) {
            if (winding == 0) first = j;
            winding += sides[j].winding;
            if (winding != 0) continue;
            draw_list->AddQuadFilled(ImVec2(sides[first].low, low), ImVec2(sides[j].low, low), ImVec2(sides[j].high, high), ImVec2(sides[first].high, high), color);
        }
    }
    draw_list->Flags = flags;
    scratch->used = scratch_start;
}

// How many lines draw a curve: less when there are so many copies that they are small
static int curveSegments(const Scene* scene, int max_count) {
    int place_count = 0;
    for (int i = 0; i < scene->shape_count; i++) place_count += repeaterPlaceCount(&scene->shapes[i].repeater);
    return place_count > 400 ? 12 : max_count;
}

// Shows where the lenses are over the simulation, that only has the waves.
// Where a shape is now in the simulation
static Placement currentPlacement(const Interface* interface, int shape_index) {
    const Scene* scene = interface->scene;
    Placement placement = motionPlacement(&scene->shapes[shape_index].motion, sceneShapeCenter(scene, shape_index), interface->status.time);
    if (interface->status.is_valid) {
        Vector2 shift, target_shift;
        simulationShapeShifts(interface->simulation, shape_index, &shift, &target_shift);
        placement.offset = {placement.offset.x + shift.x, placement.offset.y + shift.y};
    }
    return placement;
}

// Red if it is positive and blue if not. With the border they can be seen over fields of the same color
static void drawCharge(ImDrawList* draw_list, ImVec2 position, double charge) {
    const float radius = charge >= 0.0 ? 3.5f : 2.5f;
    draw_list->AddCircleFilled(position, radius + 1.0f, IM_COL32(255, 255, 255, 255));
    draw_list->AddCircleFilled(position, radius, charge >= 0.0 ? IM_COL32(215, 30, 35, 255) : IM_COL32(25, 85, 215, 255));
}

// A band over the surfaces of the conductors with their charge: the lenses that conduct, the obstacles and the closed edges
static void drawSurfaceCharges(ImDrawList* draw_list, MemoryArena* scratch, Interface* interface, ImVec2 origin, float pixels_per_unit, ImVec2 view_position, ImVec2 view_size) {
    const Scene* scene = interface->scene;
    const RenderSettings* settings = &interface->settings;
    const int vertices_per_side = (int)settings->grid_size, max_segment_count = curveSegments(scene, 256);
    const double segment_length = 0.008;
    bool has_conductors = false;
    for (int i = 0; i < scene->shape_count; i++) has_conductors = has_conductors || scene->shapes[i].conductivity > 0.0;
    const size_t scratch_start = scratch->used;
    struct Segment {
        Vector2 ends[2];
        float value;
    };
    const int max_count = (int)fmin((double)memoryArenaAvailable(scratch) / sizeof(Segment) - 1.0, 200000.0);
    Segment* segments = memoryArenaPushArrayUncleared<Segment>(scratch, max_count > 0 ? max_count : 0);
    int segment_count = 0;
    float highest = 0.0f;
    const auto addSegment = [&](Vector2 start, Vector2 end, bool is_solid) {
        const double length = hypot(end.x - start.x, end.y - start.y);
        if (length == 0.0 || segment_count >= max_count) return;
        const float value = (is_solid ? simulationSolidSurfaceCharge : simulationConductorSurfaceCharge)(interface->simulation, is_solid ? interface->displacement : interface->averages, vertices_per_side, {0.5 * (start.x + end.x), 0.5 * (start.y + end.y)}, {(end.y - start.y) / length, (start.x - end.x) / length});
        if (isnan(value)) return;
        segments[segment_count++] = {{start, end}, value};
        highest = fmaxf(highest, fabsf(value));
    };
    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        if (shape->type == SHAPE_LENS && !has_conductors) continue;
        // One that doesn't conduct can be a hole in another that does
        const Placement placement = currentPlacement(interface, i);
        for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater); copy++) {
            Vector2 offset;
            if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
            for (int j = 0; j < shape->curve_count; j++) {
                const Curve* curve = &scene->curves[shape->first_curve + j];
                if (shape->type != SHAPE_LENS && scene->boundary_conditions[curve->boundary_condition].type != BOUNDARY_NEUMANN) continue;
                double length = 0.0;
                Vector2 previous = curveEvaluate(curve, curve->t_start);
                for (int k = 1; k <= 8; k++) {
                    const Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / 8);
                    length += hypot(point.x - previous.x, point.y - previous.y);
                    previous = point;
                }
                const int count = (int)fmin(fmax(ceil(length / segment_length), 1.0), max_segment_count);
                for (int k = 0; k <= count; k++) {
                    Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / count);
                    point = placementPoint(&placement, {point.x + offset.x, point.y + offset.y});
                    if (k > 0) addSegment(previous, point, shape->type != SHAPE_LENS);
                    previous = point;
                }
            }
        }
    }
    for (int side = 0; side < 4; side++) {
        if (scene->boundary_conditions[scene->edge_conditions[side]].type != BOUNDARY_NEUMANN) continue;
        for (int i = 0; i < 256; i++) {
            const double place = side % 2 ? 1.0 : -1.0, start = -1.0 + i / 128.0, end = start + 1.0 / 128.0;
            if (side < 2) addSegment({place, start}, {place, end}, true);
            else addSegment({start, place}, {end, place}, true);
        }
    }
    // The charge of a conductor is like D next to it. What is much weaker than the strongest D of the scene is only what hasn't arrived yet and the errors of the grid
    if (interface->automatic_range || interface->surface_range == 0.0f) interface->surface_range = fmaxf(fmaxf(highest, interface->surface_range), fmaxf(0.1f * interface->max_displacement, 1e-4f));
    draw_list->PushClipRect(view_position, ImVec2(view_position.x + view_size.x, view_position.y + view_size.y), true);
    for (int i = 0; i < segment_count; i++) {
        const float curvature = settings->color_curvature, ratio = segments[i].value / interface->surface_range;
        const Vector2* ends = segments[i].ends;
        draw_list->AddLine(ImVec2(origin.x + (float)ends[0].x * pixels_per_unit, origin.y - (float)ends[0].y * pixels_per_unit), ImVec2(origin.x + (float)ends[1].x * pixels_per_unit, origin.y - (float)ends[1].y * pixels_per_unit),
            paletteColor(settings->palette, curvature > 0.0f ? asinhf(curvature * ratio) / asinhf(curvature) : ratio), 9.0f);
    }
    draw_list->PopClipRect();
    scratch->used = scratch_start;
}

static void drawLenses(ImDrawList* draw_list, MemoryArena* scratch, const Interface* interface, const Matrix4* view_projection, ImVec2 view_position, ImVec2 view_size, bool has_fill, bool has_outline) {
    const Scene* scene = interface->scene;
    draw_list->PushClipRect(view_position, ImVec2(view_position.x + view_size.x, view_position.y + view_size.y), true);
    const int max_segment_count = curveSegments(scene, 96);
    int drawn_count = 0;
    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        if (shape->type != SHAPE_LENS) continue;
        const Placement placement = currentPlacement(interface, i);
        const bool is_convex = shape->form == FORM_RECTANGLE || shape->form == FORM_CIRCLE || shape->form == FORM_BICONVEX || shape->form == FORM_GRATING || sceneIsEllipse(scene, i);
        for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater) && drawn_count < MAX_TOTAL_COPIES; copy++) {
            Vector2 offset;
            if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
            drawn_count++;
            for (int pass = has_fill ? 0 : 1; pass < (has_outline ? 2 : 1); pass++) {
                bool is_visible = true; // all of the contour is in front of the camera
                for (int j = 0; j < shape->curve_count; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    const int segment_count = curve->type == CURVE_LINE ? 1 : max_segment_count;
                    for (int k = 0; k < segment_count; k++) {
                        Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                        point = placementPoint(&placement, {point.x + offset.x, point.y + offset.y});
                        const float x = (float)point.x, y = (float)point.y;
                        float clip[4]; // the height is 0
                        for (int l = 0; l < 4; l++) clip[l] = view_projection->elements[0][l] * x + view_projection->elements[1][l] * y + view_projection->elements[3][l];
                        is_visible = is_visible && clip[3] > 0.01f;
                        if (!is_visible) continue;
                        draw_list->PathLineTo(ImVec2(view_position.x + (0.5f + 0.5f * clip[0] / clip[3]) * view_size.x, view_position.y + (0.5f + 0.5f * clip[1] / clip[3]) * view_size.y));
                    }
                    if (shapeNextCurve(shape, j) > j) continue; // the contour is not complete
                    if (!is_visible) draw_list->PathClear();
                    else if (pass == 0 && is_convex) {
                        // Much faster, for the ones with many copies
                        const ImDrawFlags flags = draw_list->Flags;
                        draw_list->Flags &= ~ImDrawFlags_AAFill;
                        draw_list->PathFillConvex(lensColor(shape, 45));
                        draw_list->Flags = flags;
                    } else if (pass == 0) fillPath(draw_list, scratch, lensColor(shape, 45));
                    else draw_list->PathStroke(lensColor(shape), 2.0f, ImDrawFlags_Closed);
                    is_visible = true;
                }
            }
            // A switch: two points and what joins them, along its longest side
            if (shape->is_switch) {
                const double rotation = sceneShapeRotation(scene, i) * M_PI / 180.0;
                const Vector2 center = sceneShapeCenter(scene, i);
                double lengths[2] = {};
                for (int j = 0; j < shape->curve_count * 16; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j / 16];
                    const Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * (j % 16) / 16.0);
                    for (int axis = 0; axis < 2; axis++) lengths[axis] = fmax(lengths[axis], fabs((point.x - center.x) * cos(rotation + 0.5 * M_PI * axis) + (point.y - center.y) * sin(rotation + 0.5 * M_PI * axis)));
                }
                const double angle = lengths[1] > lengths[0] ? rotation + 0.5 * M_PI : rotation, half_length = 0.6 * fmax(lengths[0], lengths[1]);
                const bool is_open = interface->is_editing || !interface->status.is_valid ? shape->starts_open != 0 : !(interface->simulation->closed_switches >> i & 1);
                const Vector2 ends[3] = {{-half_length, 0.0}, {half_length, 0.0}, {half_length * (2.0 * cos(0.6) - 1.0), 2.0 * half_length * sin(0.6)}};
                ImVec2 places[3];
                bool is_visible = true;
                for (int j = 0; j < 3; j++) {
                    const Vector2 point = placementPoint(&placement, {center.x + offset.x + ends[j].x * cos(angle) - ends[j].y * sin(angle), center.y + offset.y + ends[j].x * sin(angle) + ends[j].y * cos(angle)});
                    float clip[4];
                    for (int l = 0; l < 4; l++) clip[l] = view_projection->elements[0][l] * (float)point.x + view_projection->elements[1][l] * (float)point.y + view_projection->elements[3][l];
                    is_visible = is_visible && clip[3] > 0.01f;
                    places[j] = ImVec2(view_position.x + (0.5f + 0.5f * clip[0] / clip[3]) * view_size.x, view_position.y + (0.5f + 0.5f * clip[1] / clip[3]) * view_size.y);
                }
                for (int pass = 0; pass < 2 && is_visible; pass++) {
                    const ImU32 color = pass == 0 ? IM_COL32(255, 255, 255, 230) : IM_COL32(25, 27, 33, 255);
                    draw_list->AddLine(places[0], places[is_open ? 2 : 1], color, pass == 0 ? 6.0f : 3.0f);
                    for (int j = 0; j < 2; j++) draw_list->AddCircleFilled(places[j], pass == 0 ? 6.0f : 4.5f, color);
                }
            }
            // The signs of the ends of a battery
            if (shape->electromotive_field > 0.0) {
                const double angle = (sceneShapeRotation(scene, i) + shape->electromotive_direction) * M_PI / 180.0;
                const Vector2 center = sceneShapeCenter(scene, i), direction = {cos(angle), sin(angle)};
                double lowest = 0.0, highest = 0.0;
                for (int j = 0; j < shape->curve_count * 16; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j / 16];
                    const Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * (j % 16) / 16.0);
                    const double distance = (point.x - center.x) * direction.x + (point.y - center.y) * direction.y;
                    lowest = fmin(lowest, distance), highest = fmax(highest, distance);
                }
                ImVec2 ends[2];
                bool is_visible = true;
                for (int j = 0; j < 2; j++) {
                    const double distance = j ? highest : lowest;
                    const Vector2 point = placementPoint(&placement, {center.x + offset.x + distance * direction.x, center.y + offset.y + distance * direction.y});
                    float clip[4];
                    for (int l = 0; l < 4; l++) clip[l] = view_projection->elements[0][l] * (float)point.x + view_projection->elements[1][l] * (float)point.y + view_projection->elements[3][l];
                    is_visible = is_visible && clip[3] > 0.01f;
                    ends[j] = ImVec2(view_position.x + (0.5f + 0.5f * clip[0] / clip[3]) * view_size.x, view_position.y + (0.5f + 0.5f * clip[1] / clip[3]) * view_size.y);
                }
                const float x = ends[1].x - ends[0].x, y = ends[1].y - ends[0].y, length = hypotf(x, y);
                if (is_visible && length > 24.0f) {
                    const float inset = fminf(12.0f, 0.25f * length) / length, size = 5.0f;
                    for (int j = 0; j < 2; j++) {
                        const ImVec2 place = ImVec2(ends[j].x + (j ? -inset : inset) * x, ends[j].y + (j ? -inset : inset) * y);
                        const ImU32 color = j ? IM_COL32(200, 25, 30, 255) : IM_COL32(20, 75, 200, 255);
                        draw_list->AddRectFilled(ImVec2(place.x - size, place.y - 1.5f), ImVec2(place.x + size, place.y + 1.5f), color);
                        if (j) draw_list->AddRectFilled(ImVec2(place.x - 1.5f, place.y - size), ImVec2(place.x + 1.5f, place.y + size), color);
                    }
                }
            }
        }
    }
    draw_list->PopClipRect();
}

// smith_purcell -> Smith purcell
static void readableName(const char* name, char* readable, size_t readable_size) {
    snprintf(readable, readable_size, "%s", name);
    for (char* letter = readable; *letter; letter++) *letter = *letter == '_' ? ' ' : *letter;
    if (readable[0] >= 'a' && readable[0] <= 'z') readable[0] += 'A' - 'a';
}

// Index of a file in the list, or -1
static int listedFile(const SceneFileList* files, const char* path) {
    for (int i = 0; i < files->count; i++) {
        char other_path[MAX_PATH_LENGTH];
        sceneEntryPath(&files->entries[i], other_path, sizeof(other_path));
        if (strcmp(path, other_path) == 0) return i;
    }
    return -1;
}

// A small drawing of a scene, without waves
static void drawPreview(ImDrawList* draw_list, MemoryArena* scratch, const Scene* scene, ImVec2 corner, float side) {
    const ImU32 solid = IM_COL32(92, 96, 102, 255), medium = IM_COL32(240, 240, 238, 255), source = IM_COL32(225, 60, 60, 255);
    const float scale = 0.5f * side;
    const ImVec2 origin = ImVec2(corner.x + scale, corner.y + scale), end = ImVec2(corner.x + side, corner.y + side);
    draw_list->PushClipRect(corner, end, true);
    bool has_containers = false;
    for (int i = 0; i < scene->shape_count; i++) has_containers = has_containers || scene->shapes[i].type == SHAPE_CONTAINER;
    draw_list->AddRectFilled(corner, end, has_containers ? solid : medium);
    // The insides of the containers first, then the lenses, and the obstacles over all
    const ShapeType types[3] = {SHAPE_CONTAINER, SHAPE_LENS, SHAPE_OBSTACLE};
    const int segment_count = curveSegments(scene, 32);
    for (ShapeType type : types) {
        for (int i = 0; i < scene->shape_count; i++) {
            const Shape* shape = &scene->shapes[i];
            if (shape->type != type) continue;
            for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater); copy++) {
                Vector2 offset;
                if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
                bool is_source = false;
                for (int j = 0; j < shape->curve_count; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    const int count = curve->type == CURVE_LINE ? 1 : segment_count;
                    is_source = is_source || (type != SHAPE_LENS && scene->boundary_conditions[curve->boundary_condition].amplitude != 0.0);
                    for (int k = 0; k < count; k++) {
                        const Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / count);
                        draw_list->PathLineTo(ImVec2(origin.x + (float)(point.x + offset.x) * scale, origin.y - (float)(point.y + offset.y) * scale));
                    }
                    if (shapeNextCurve(shape, j) > j) continue; // the contour is not complete
                    const int point_count = draw_list->_Path.Size;
                    const size_t scratch_start = scratch->used;
                    ImVec2* points = memoryArenaPushArrayUncleared<ImVec2>(scratch, point_count);
                    memcpy(points, draw_list->_Path.Data, point_count * sizeof(ImVec2));
                    fillPath(draw_list, scratch, type == SHAPE_CONTAINER ? medium : type == SHAPE_LENS ? lensColor(shape, 70) : is_source ? source : solid);
                    if (type == SHAPE_LENS || is_source) draw_list->AddPolyline(points, point_count, is_source ? source : lensColor(shape), 1.5f, ImDrawFlags_Closed);
                    scratch->used = scratch_start;
                    is_source = false;
                }
            }
        }
    }
    // What moves, and where it goes first
    for (int i = 0; i < scene->shape_count + scene->pulse_count; i++) {
        const int pulse_index = i - scene->shape_count;
        const Pulse* pulse = pulse_index >= 0 ? &scene->pulses[pulse_index] : nullptr;
        for (int copy = 0; copy < (pulse ? repeaterPlaceCount(&pulse->repeater) : 1); copy++) {
            Vector2 center = pulse ? pulse->center : sceneShapeCenter(scene, i), offset = {}, direction = {};
            if (pulse && !repeaterOffset(&pulse->repeater, copy, &offset)) continue;
            center = {center.x + offset.x, center.y + offset.y};
            const Motion* motion = pulse ? &pulse->motion : &scene->shapes[i].motion;
            const ImVec2 position = ImVec2(origin.x + (float)center.x * scale, origin.y - (float)center.y * scale);
            const bool is_beam = pulse && pulse->angular_frequency > 0.0;
            if (is_beam) direction = {cos(pulse->direction * M_PI / 180.0), sin(pulse->direction * M_PI / 180.0)};
            else if (!motionIsStill(motion)) {
                const Placement placement = motionPlacement(motion, pulse ? scenePulseCenter(pulse) : center, 0.0);
                const Vector2 velocity = placementVelocity(&placement, center);
                const double speed = hypot(velocity.x, velocity.y);
                if (motion->free_mass > 0.0 && hypot(motion->velocity.x, motion->velocity.y) > 0.0) direction = {motion->velocity.x / hypot(motion->velocity.x, motion->velocity.y), motion->velocity.y / hypot(motion->velocity.x, motion->velocity.y)};
                else if (motion->free_density == 0.0 && speed > 0.0) direction = {velocity.x / speed, velocity.y / speed};
            }
            const float x = (float)direction.x, y = -(float)direction.y, length = 0.16f * side;
            if (x != 0.0f || y != 0.0f) {
                const ImVec2 tip = ImVec2(position.x + length * x, position.y + length * y);
                if (is_beam) {
                    const float half = (float)pulse->radius * scale;
                    draw_list->AddLine(ImVec2(position.x - half * y, position.y + half * x), ImVec2(position.x + half * y, position.y - half * x), source, 2.0f);
                }
                draw_list->AddLine(position, tip, source, 2.0f);
                draw_list->AddTriangleFilled(ImVec2(tip.x + 5.0f * x, tip.y + 5.0f * y), ImVec2(tip.x - 5.0f * x - 4.0f * y, tip.y - 5.0f * y + 4.0f * x), ImVec2(tip.x - 5.0f * x + 4.0f * y, tip.y - 5.0f * y - 4.0f * x), source);
            }
            if (pulse && pulse->is_charge) drawCharge(draw_list, position, pulse->height);
            else if (pulse && !is_beam) draw_list->AddCircleFilled(position, fmaxf((float)pulse->radius * scale, 2.0f), source);
        }
    }
    // The edges that send waves
    for (int i = 0; i < 4 && scene->boundary_condition_count > 0; i++) {
        if (scene->boundary_conditions[scene->edge_conditions[i]].amplitude == 0.0) continue;
        const float low_x = i == EDGE_RIGHT ? end.x - 5.0f : corner.x, high_x = i == EDGE_LEFT ? corner.x + 5.0f : end.x;
        const float low_y = i == EDGE_BOTTOM ? end.y - 5.0f : corner.y, high_y = i == EDGE_TOP ? corner.y + 5.0f : end.y;
        draw_list->AddRectFilled(ImVec2(low_x, low_y), ImVec2(high_x, high_y), source);
    }
    draw_list->PopClipRect();
}

static const ImU32 METER_COLORS[MAX_METERS] = {IM_COL32(255, 205, 80, 255), IM_COL32(95, 215, 255, 255), IM_COL32(140, 230, 120, 255), IM_COL32(255, 130, 170, 255), IM_COL32(190, 150, 255, 255), IM_COL32(255, 160, 90, 255), IM_COL32(120, 160, 255, 255), IM_COL32(215, 220, 130, 255)};
static const ImU32 PROBE_COLORS[MAX_PROBES] = {IM_COL32(255, 176, 32, 255), IM_COL32(64, 200, 120, 255), IM_COL32(220, 110, 255, 255), IM_COL32(60, 190, 255, 255)};

// What is shown at a point. NaN in the solid and out of the grid.
static float shownValue(const Interface* interface, Quantity quantity, double x, double y) {
    const Simulation* simulation = interface->simulation;
    if (!interface->status.is_valid || !(fabs(x) < 1.0) || !(fabs(y) < 1.0)) return NAN;
    const int column = (int)((x + 1.0) * 0.5 * simulation->cells_per_side), row = (int)((y + 1.0) * 0.5 * simulation->cells_per_side);
    const int cell = simulationCell(simulation, column, row);
    if (!simulation->has_fluid[cell] || simulation->center_is_solid[cell]) return NAN;
    if (quantity == QUANTITY_WAVE && interface->drawn_amplitudes) {
        const float amplitude = interface->drawn_amplitudes[(size_t)row * simulation->cells_per_side + column];
        return amplitude < SOLID_AMPLITUDE ? amplitude : NAN;
    }
    if (quantity == QUANTITY_WAVE) return (float)simulationWave(simulation)[cell];
    const int vertices_per_side = (int)interface->settings.grid_size;
    const int vertex_column = (int)((x + 1.0) * 0.5 * vertices_per_side), vertex_row = (int)((y + 1.0) * 0.5 * vertices_per_side);
    if (quantity == QUANTITY_ENERGY_FLOW) {
        const float* flow = interface->flows + 2 * ((size_t)vertex_row * vertices_per_side + vertex_column);
        return interface->has_flows ? hypotf(flow[0], flow[1]) : NAN;
    }
    float value = interface->averages[(size_t)vertex_row * vertices_per_side + vertex_column];
    if (quantity == QUANTITY_AVERAGE_AMPLITUDE) value = sqrtf(2.0f * value);
    return value;
}

// Flow of energy or electric field at any point, between the centers of the vertices
static Vector2 vectorAt(const Interface* interface, const float* vectors, double x, double y) {
    const int vertices_per_side = (int)interface->settings.grid_size;
    const double column = fmin(fmax((x + 1.0) * 0.5 * vertices_per_side - 0.5, 0.0), vertices_per_side - 1.0);
    const double row = fmin(fmax((y + 1.0) * 0.5 * vertices_per_side - 0.5, 0.0), vertices_per_side - 1.0);
    const int left = (int)column, bottom = (int)row, right = left + (left < vertices_per_side - 1), top = bottom + (bottom < vertices_per_side - 1);
    const float *lower = vectors + 2 * (size_t)bottom * vertices_per_side, *upper = vectors + 2 * (size_t)top * vertices_per_side;
    const double s = column - left, t = row - bottom;
    double values[2];
    for (int i = 0; i < 2; i++) values[i] = (1.0 - t) * ((1.0 - s) * lower[2 * left + i] + s * lower[2 * right + i]) + t * ((1.0 - s) * upper[2 * left + i] + s * upper[2 * right + i]);
    return {values[0], values[1]};
}

// Energy that crosses the profile per unit of time. Positive towards the left of who goes along it
static double powerAcrossProfile(const Interface* interface) {
    const Vector2 start = interface->profile_ends[0], along = {interface->profile_ends[1].x - start.x, interface->profile_ends[1].y - start.y};
    const int sample_count = (int)fmin(hypot(along.x, along.y) * interface->settings.grid_size, 10000.0) + 1; // two in each vertex
    double power = 0.0;
    for (int i = 0; i < sample_count; i++) {
        const double t = (i + 0.5) / sample_count, x = start.x + t * along.x, y = start.y + t * along.y;
        if (!(fabs(x) < 1.0) || !(fabs(y) < 1.0)) continue;
        const Vector2 flow = vectorAt(interface, interface->flows, x, y);
        power += (flow.y * along.x - flow.x * along.y) / sample_count;
    }
    return power;
}

// Height of what is drawn in 3D.
static float surfaceHeight(const Interface* interface, float x, float y) {
    const float value = shownValue(interface, interface->quantity, x, y);
    return isnan(value) ? interface->settings.solid_height : value * interface->settings.height_scale;
}

static double meterValue(const Interface* interface, int index, double* total) {
    const Meter* meter = &interface->meters[index];
    *total = NAN;
    if (!interface->status.is_valid) return NAN;
    const Simulation* simulation = interface->simulation;
    switch (meter->type) {
        case METER_VOLTAGE: return simulationVoltage(simulation, meter->ends[0], meter->ends[1]);
        case METER_CURRENT: return simulationLineCurrent(simulation, meter->ends[0], meter->ends[1], total);
        case METER_CHARGE: return simulationAreaCharge(simulation, meter->ends[0], meter->ends[1]);
        default: return simulationAreaFlux(simulation, meter->ends[0], meter->ends[1]);
    }
}

// V1, V2, A1... each kind has its own numbers
static void meterName(const Interface* interface, int index, char* name, size_t name_size) {
    int number = 1;
    for (int i = 0; i < index; i++) number += interface->meters[i].type == interface->meters[index].type;
    snprintf(name, name_size, "%c%d", "VAQF"[interface->meters[index].type], number);
}

// B1 a battery, S1 a switch, and R1 the other ones that conduct, also the wires
static void elementName(const Scene* scene, int index, char* name, size_t name_size) {
    const auto kindOf = [=](const Shape* shape) { return shape->conductivity == 0.0 ? ' ' : shape->electromotive_field > 0.0 ? 'B' : shape->is_switch ? 'S' : 'R'; };
    int number = 1;
    for (int i = 0; i < index; i++) number += kindOf(&scene->shapes[i]) == kindOf(&scene->shapes[index]);
    snprintf(name, name_size, "%c%d", kindOf(&scene->shapes[index]), number);
}

// The switch at a point or closer to it than reach. -1 if there is none
static int switchAt(const Simulation* simulation, Vector2 point, double reach) {
    const int n = simulation->cells_per_side;
    for (int i = 0; i < 9 && simulation->switches != 0; i++) {
        const double angle = 0.25 * M_PI * i, distance = i == 0 ? 0.0 : reach;
        const double x = (point.x + distance * cos(angle) + 1.0) / simulation->cell_size, y = (point.y + distance * sin(angle) + 1.0) / simulation->cell_size;
        if (!(x >= 0.0 && x < n && y >= 0.0 && y < n)) continue;
        const int shape = simulation->conductor_shapes[(size_t)y * n + (size_t)x];
        if (shape > 0 && (simulation->switches >> (shape - 1) & 1)) return shape - 1;
    }
    return -1;
}

void interfaceStartMeasures(Interface* interface) {
    const Simulation* simulation = interface->simulation;
    const int n = simulation->cells_per_side, step = (n + 255) / 256;
    memset(interface->element_cell_counts, 0, sizeof(interface->element_cell_counts));
    if (!simulation->has_conductors) return;
    Vector2 centers[MAX_SHAPES] = {};
    double closest[MAX_SHAPES];
    for (double& distance : closest) distance = INFINITY;
    const auto positionOf = [=](int i) { return (i + 0.5) * simulation->cell_size - 1.0; };
    // The cell that is closest to the mean of all of them, and not at its border if there is any other
    for (int pass = 0; pass < 2; pass++) {
        for (int row = step / 2; row < n; row += step) {
            for (int column = step / 2; column < n; column += step) {
                const uint8_t* shape = &simulation->conductor_shapes[(size_t)row * n + column];
                if (*shape == 0) continue;
                const int index = *shape - 1;
                const double x = positionOf(column), y = positionOf(row);
                if (pass == 0) {
                    centers[index] = {centers[index].x + x, centers[index].y + y};
                    interface->element_cell_counts[index]++;
                    continue;
                }
                const int margin = n / 50, count = interface->element_cell_counts[index];
                const bool is_inside = column >= margin && column + margin < n && row >= margin && row + margin < n && shape[-margin] == *shape && shape[margin] == *shape
                    && shape[-(ptrdiff_t)margin * n] == *shape && shape[(ptrdiff_t)margin * n] == *shape;
                const double distance = hypot(x - centers[index].x / count, y - centers[index].y / count) + (is_inside ? 0.0 : 10.0);
                if (distance < closest[index]) closest[index] = distance, interface->element_places[index] = {x, y};
            }
        }
    }
}

// What alternates in the samples of a meter, if it does. NaN at the start is skipped
struct Oscillation {
    bool is_periodic;
    double frequency;    // angular
    double start, end;   // a whole number of periods
    double effective;    // square root of the mean of the square
    double mean;
    double cosine, sine; // of the time. Both are the whole wave
};

// Between two times, with a frequency
static void fitOscillation(const float* times, const float* values, int count, double start, double end, double frequency, Oscillation* result) {
    double sums[4] = {};
    for (int i = 0; i + 1 < count; i++) {
        const double first_time = times[i], last_time = times[i + 1], low = fmax(first_time, start), high = fmin(last_time, end);
        if (!(high > low) || isnan(values[i]) || isnan(values[i + 1])) continue;
        // Simpson in each interval, with the values in a line
        for (int j = 0; j < 3; j++) {
            const double time = low + 0.5 * j * (high - low), weight = (j == 1 ? 4.0 : 1.0) / 6.0 * (high - low) / (end - start);
            const double value = values[i] + ((double)values[i + 1] - (double)values[i]) * (time - first_time) / (last_time - first_time);
            sums[0] += weight * value;
            sums[1] += weight * value * value;
            sums[2] += 2.0 * weight * value * cos(frequency * time);
            sums[3] += 2.0 * weight * value * sin(frequency * time);
        }
    }
    *result = {true, frequency, start, end, sqrt(sums[1]), sums[0], sums[2], sums[3]};
}

// The frequency is the one of the times that it goes up through its middle
static Oscillation findOscillation(const float* times, const float* values, int count) {
    Oscillation result = {};
    double lowest = INFINITY, highest = -INFINITY;
    for (int i = 0; i < count; i++) {
        if (isnan(values[i])) continue;
        lowest = fmin(lowest, (double)values[i]), highest = fmax(highest, (double)values[i]);
    }
    const double middle = 0.5 * (lowest + highest), margin = 0.15 * (highest - lowest);
    if (!(margin > 1e-5 * fabs(middle)) || !(margin > 0.0)) return result;
    bool was_low = false;
    double crossing = 0.0, first = 0.0, last = 0.0, shortest = INFINITY, longest = 0.0;
    int crossing_count = 0, sample_count = 0;
    for (int i = 1; i < count; i++) {
        if (isnan(values[i]) || isnan(values[i - 1])) continue;
        sample_count += crossing_count > 0;
        const double before = values[i - 1], value = values[i];
        if (before < middle && value >= middle) crossing = times[i - 1] + (middle - before) / (value - before) * ((double)times[i] - (double)times[i - 1]);
        was_low = was_low || value < middle - margin;
        if (!was_low || value < middle + margin) continue;
        was_low = false;
        if (crossing_count++ == 0) first = crossing;
        else shortest = fmin(shortest, crossing - last), longest = fmax(longest, crossing - last);
        last = crossing;
    }
    if (crossing_count < 3 || longest > 1.15 * shortest || sample_count < 12 * (crossing_count - 1)) return result;
    fitOscillation(times, values, count, first, last, 2.0 * M_PI * (crossing_count - 1) / (last - first), &result);
    return result;
}

void interfaceSampleProbes(Interface* interface, ThreadPool* pool) {
    if (interface->powers_are_shown && interface->simulation->has_conductors) {
        PowerSamples* samples = interface->power_samples;
        simulationElementPowers(interface->simulation, pool, interface->thread_count, samples->element_heats, samples->element_batteries);
        const int position = (int)(samples->count++ % MAX_PROBE_SAMPLES);
        double battery = 0.0, heat = 0.0;
        for (int i = 0; i < MAX_SHAPES; i++) battery += samples->element_batteries[i], heat += samples->element_heats[i];
        samples->times[position] = (float)interface->simulation->time;
        samples->batteries[position] = (float)battery;
        samples->heats[position] = (float)heat;
    }
    if (interface->meter_count > 0) {
        MeterSamples* samples = interface->meter_samples;
        const int position = (int)(samples->count++ % MAX_PROBE_SAMPLES);
        samples->times[position] = (float)interface->simulation->time;
        for (int i = 0; i < MAX_METERS; i++) {
            double total = NAN;
            samples->values[i][position] = i < interface->meter_count ? (float)meterValue(interface, i, &total) : NAN;
            samples->totals[i][position] = (float)total;
        }
    }
    if (interface->probe_count == 0) return;
    ProbeSamples* samples = interface->probe_samples;
    const int position = (int)(samples->count++ % MAX_PROBE_SAMPLES);
    samples->times[position] = (float)interface->simulation->time;
    for (int i = 0; i < MAX_PROBES; i++) {
        samples->values[i][position] = i < interface->probe_count ? shownValue(interface, QUANTITY_WAVE, interface->probes[i].x, interface->probes[i].y) : NAN;
    }
}

void interfaceCapturePath(const Interface* interface, const char* suffix, char* path, size_t path_size) {
    char directory[MAX_PATH_LENGTH - 80];
    sceneDirectoryPath(directory, sizeof(directory));
    char* slash = strrchr(directory, '/');
    if (slash) *slash = '\0';
    const char* name = strrchr(interface->path, '/');
    name = name ? name + 1 : interface->path;
    const char* extension = strrchr(name, '.');
    const int name_length = extension ? (int)(extension - name) : (int)strlen(name);
    snprintf(path, path_size, "%s/captures", directory);
    mkdir(path, 0777); // it fails if it already exists
    for (int i = 1; i < 100000; i++) {
        snprintf(path, path_size, "%s/captures/%.*s_%d%s", directory, name_length > 0 ? name_length : 8, name_length > 0 ? name : "untitled", i, suffix);
        if (access(path, F_OK) != 0) return;
    }
}

// Of the charges in the phase space: the sign, and if they started towards positive x
static const ImU32 PHASE_COLORS[2][2] = {{IM_COL32(70, 150, 255, 255), IM_COL32(90, 220, 170, 255)}, {IM_COL32(240, 70, 75, 255), IM_COL32(255, 180, 60, 255)}};

struct PlotLine {
    const float* x;
    const float* y; // NaN where there is nothing
    int count;
    ImU32 color;
    bool is_filled; // down to zero, only for lines made of horizontal and vertical parts
    const char* name; // next to the value under the mouse, or null
};

struct PlotAxis {
    const char* label;
    double first, last; // the first one can be the highest in a logarithmic one
    bool is_logarithmic;
};

// Where the data goes
struct PlotFrame {
    PlotAxis x, y;
    ImVec2 low, high;
    ImDrawList* draw_list;
    bool has_mouse;
};

static const ImU32 PLOT_TEXT_COLOR = IM_COL32(170, 175, 186, 255);

static ImVec2 plotPoint(const PlotFrame* plot, double x, double y) {
    const double values[2] = {x, y};
    double parts[2];
    for (int i = 0; i < 2; i++) {
        const PlotAxis* axis = i == 0 ? &plot->x : &plot->y;
        parts[i] = axis->is_logarithmic ? log(values[i] / axis->first) / log(axis->last / axis->first) : (values[i] - axis->first) / (axis->last - axis->first);
    }
    return ImVec2(plot->low.x + (float)parts[0] * (plot->high.x - plot->low.x), plot->high.y - (float)parts[1] * (plot->high.y - plot->low.y));
}

// A plot in the current window, as wide as it, with its axes. Until plotEnd only what is inside of them is drawn
static PlotFrame plotBegin(PlotAxis x, PlotAxis y, float height) {
    const float left_margin = 62.0f, top_margin = 7.0f, bottom_margin = 20.0f, font_size = 13.0f;
    PlotFrame plot = {x, y};
    for (int i = 0; i < 2; i++) {
        PlotAxis* axis = i == 0 ? &plot.x : &plot.y;
        if (!isfinite(axis->first) || !isfinite(axis->last) || axis->first == axis->last) axis->first = 0.0, axis->last = 1.0, axis->is_logarithmic = false;
    }
    const ImVec2 corner = ImGui::GetCursorScreenPos(), size = ImVec2(ImGui::GetContentRegionAvail().x, top_margin + height + bottom_margin);
    ImGui::InvisibleButton(y.label, size);
    plot.low = ImVec2(corner.x + left_margin, corner.y + top_margin);
    plot.high = ImVec2(corner.x + size.x - 4.0f, plot.low.y + height);
    plot.has_mouse = ImGui::IsItemHovered() && ImGui::IsMouseHoveringRect(plot.low, plot.high);
    ImDrawList* draw_list = plot.draw_list = ImGui::GetWindowDrawList();
    draw_list->AddRectFilled(plot.low, plot.high, IM_COL32(14, 15, 19, 255));
    ImGui::PushFont(nullptr, font_size);

    // The names: the one of x after its numbers, and the one of y turned. Letters out of the window are not written, so it is turned from the center of the plot
    const ImVec2 x_size = ImGui::CalcTextSize(x.label), y_size = ImGui::CalcTextSize(y.label);
    const ImVec2 middle = ImVec2(0.5f * (plot.low.x + plot.high.x), 0.5f * (plot.low.y + plot.high.y)), y_middle = ImVec2(corner.x + 7.0f, middle.y);
    const float x_label_start = plot.high.x - x_size.x;
    draw_list->AddText(ImVec2(x_label_start, plot.high.y + 5.0f), IM_COL32(215, 219, 228, 255), x.label);
    const int first_vertex = draw_list->VtxBuffer.Size;
    draw_list->AddText(ImVec2(floorf(middle.x - 0.5f * y_size.x), floorf(middle.y - 0.5f * y_size.y)), IM_COL32(215, 219, 228, 255), y.label);
    for (int i = first_vertex; i < draw_list->VtxBuffer.Size; i++) {
        ImVec2* position = &draw_list->VtxBuffer[i].pos;
        *position = ImVec2(floorf(y_middle.x) + position->y - floorf(middle.y), floorf(y_middle.y) - position->x + floorf(middle.x));
    }

    for (int i = 0; i < 2; i++) {
        const PlotAxis* axis = i == 0 ? &plot.x : &plot.y;
        const double low = fmin(axis->first, axis->last), high = fmax(axis->first, axis->last), length = i == 0 ? plot.high.x - plot.low.x : height, closest = i == 0 ? 55.0 : 24.0;
        // Steps of 1, 2 or 5 by a power of 10. In a logarithmic scale those are the values, if they fit
        const double smallest_step = (high - low) * closest / length, power = axis->is_logarithmic ? 1.0 : pow(10.0, floor(log10(smallest_step)));
        const double step = power * (smallest_step <= power ? 1.0 : smallest_step <= 2.0 * power ? 2.0 : smallest_step <= 5.0 * power ? 5.0 : 10.0);
        const bool has_all = axis->is_logarithmic && length / log10(high / low) * 0.3 > 0.8 * closest;
        const int decimals = (int)fmax(-floor(log10(step) + 1e-9), 0.0);
        const int64_t first = axis->is_logarithmic ? 3 * (int64_t)floor(log10(low)) : (int64_t)ceil(low / step - 1e-6);
        for (int64_t j = first; j < first + 60; j++) {
            const int place = (int)(((j % 3) + 3) % 3);
            const double value = axis->is_logarithmic ? pow(10.0, (double)((j - place) / 3)) * (place == 0 ? 1.0 : place == 1 ? 2.0 : 5.0) : (double)j * step;
            if (value > high + 1e-6 * (axis->is_logarithmic ? high : step)) break;
            if (axis->is_logarithmic && ((place != 0 && !has_all) || value < low * (1.0 - 1e-6))) continue;
            char text[32];
            if (axis->is_logarithmic || value == 0.0) snprintf(text, sizeof(text), "%g", value);
            else if (decimals > 4 || fabs(value) >= 1e6) snprintf(text, sizeof(text), "%.3g", value);
            else snprintf(text, sizeof(text), "%.*f", decimals, value);
            const ImVec2 text_size = ImGui::CalcTextSize(text), point = plotPoint(&plot, i == 0 ? value : plot.x.first, i == 0 ? plot.y.first : value);
            const ImU32 color = value == 0.0 ? IM_COL32(95, 100, 112, 255) : IM_COL32(42, 45, 53, 255);
            if (i == 0) {
                draw_list->AddLine(ImVec2(point.x, plot.low.y), ImVec2(point.x, plot.high.y + 3.0f), color);
                if (point.x + 0.5f * text_size.x < x_label_start - 8.0f) draw_list->AddText(ImVec2(floorf(point.x - 0.5f * text_size.x), plot.high.y + 5.0f), PLOT_TEXT_COLOR, text);
            } else {
                draw_list->AddLine(ImVec2(plot.low.x - 3.0f, point.y), ImVec2(plot.high.x, point.y), color);
                draw_list->AddText(ImVec2(floorf(plot.low.x - 6.0f - text_size.x), floorf(point.y - 0.5f * text_size.y)), PLOT_TEXT_COLOR, text);
            }
        }
    }
    draw_list->AddLine(ImVec2(plot.low.x, plot.low.y), ImVec2(plot.low.x, plot.high.y), PLOT_TEXT_COLOR);
    draw_list->AddLine(ImVec2(plot.low.x, plot.high.y), ImVec2(plot.high.x, plot.high.y), PLOT_TEXT_COLOR);
    ImGui::PopFont();
    draw_list->PushClipRect(plot.low, plot.high, true);
    return plot;
}

static void plotEnd(const PlotFrame* plot) {
    plot->draw_list->PopClipRect();
}

// Lines with the values under the mouse. The axis of y goes from zero, or is the same in both directions, up to the highest value.
static void drawPlot(const char* x_label, const char* y_label, const PlotLine* lines, int line_count, float first_x, float last_x, bool has_negatives, float height = 100.0f) {
    float range = 0.0f;
    for (int i = 0; i < line_count; i++) {
        for (int j = 0; j < lines[i].count; j++) range = fmaxf(range, fabsf(lines[i].y[j])); // ignores NaN
    }
    if (range == 0.0f || !isfinite(range)) range = 1.0f;
    range *= 1.08f;
    const PlotFrame plot = plotBegin({x_label, first_x, last_x}, {y_label, has_negatives ? -range : 0.0, range}, height);
    ImDrawList* draw_list = plot.draw_list;
    for (int i = 0; i < line_count; i++) {
        for (int j = 0; j + 1 < lines[i].count && lines[i].is_filled; j++) {
            const ImVec2 first = plotPoint(&plot, lines[i].x[j], lines[i].y[j]), last = plotPoint(&plot, lines[i].x[j + 1], 0.0);
            if (last.x > first.x) draw_list->AddRectFilled(first, last, (lines[i].color & ~IM_COL32_A_MASK) | (70u << IM_COL32_A_SHIFT));
        }
        for (int j = 0; j < lines[i].count; j++) {
            if (isnan(lines[i].y[j])) draw_list->PathStroke(lines[i].color, 1.5f);
            else draw_list->PathLineTo(plotPoint(&plot, lines[i].x[j], lines[i].y[j]));
        }
        draw_list->PathStroke(lines[i].color, 1.5f);
    }
    if (plot.has_mouse) {
        const float mouse_x = ImGui::GetIO().MousePos.x, x = (float)(plot.x.first + (mouse_x - plot.low.x) / (plot.high.x - plot.low.x) * (plot.x.last - plot.x.first));
        draw_list->AddLine(ImVec2(mouse_x, plot.low.y), ImVec2(mouse_x, plot.high.y), IM_COL32(120, 125, 138, 255));
        float text_y = plot.low.y + 3.0f;
        for (int i = -1; i < line_count; i++) {
            const char* name = x_label;
            float value = x;
            if (i >= 0) {
                int closest = 0;
                for (int j = 1; j < lines[i].count; j++) closest = fabsf(lines[i].x[j] - x) < fabsf(lines[i].x[closest] - x) ? j : closest;
                if (lines[i].count == 0 || isnan(lines[i].y[closest])) continue;
                name = lines[i].name ? lines[i].name : "";
                value = lines[i].y[closest];
            }
            char text[96];
            snprintf(text, sizeof(text), "%s %.4g", name, value);
            const ImVec2 position = ImVec2(plot.high.x - 6.0f - ImGui::CalcTextSize(text).x, text_y);
            draw_list->AddRectFilled(ImVec2(position.x - 4.0f, text_y), ImVec2(plot.high.x, text_y + ImGui::GetTextLineHeight()), IM_COL32(14, 15, 19, 210));
            draw_list->AddText(position, i < 0 ? PLOT_TEXT_COLOR : lines[i].color, text);
            text_y += ImGui::GetTextLineHeight();
        }
    }
    plotEnd(&plot);
}

// The outlines of the lenses in 3D, over the waves and weaker where something hides them.
static void drawLensesOnSurface(ImDrawList* draw_list, const Interface* interface, const Matrix4* view_projection, ImVec2 view_position, ImVec2 view_size) {
    const Scene* scene = interface->scene;
    const Vector3 camera = interface->settings.camera.position;
    const float max_height = fmaxf(interface->settings.height_scale * interface->settings.max_amplitude, interface->settings.solid_height);
    int copy_count = 0;
    for (int i = 0; i < scene->shape_count; i++) copy_count += scene->shapes[i].type == SHAPE_LENS ? repeaterPlaceCount(&scene->shapes[i].repeater) : 0;
    const bool has_few = copy_count <= 24; // many are small, and what hides them takes time to find
    const int segment_count = has_few ? 48 : 14;
    draw_list->PushClipRect(view_position, ImVec2(view_position.x + view_size.x, view_position.y + view_size.y), true);
    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        if (shape->type != SHAPE_LENS) continue;
        const Placement placement = currentPlacement(interface, i);
        for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater); copy++) {
            Vector2 offset;
            if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
            bool was_hidden = false;
            for (int j = 0; j < shape->curve_count; j++) {
                const Curve* curve = &scene->curves[shape->first_curve + j];
                for (int k = 0; k <= segment_count; k++) {
                    Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                    point = placementPoint(&placement, {point.x + offset.x, point.y + offset.y});
                    const float x = (float)point.x, y = (float)point.y;
                    const float height = surfaceHeight(interface, x, y) + 0.002f;
                    float clip[4];
                    for (int l = 0; l < 4; l++) clip[l] = view_projection->elements[0][l] * x + view_projection->elements[1][l] * y + view_projection->elements[2][l] * height + view_projection->elements[3][l];
                    if (clip[3] <= 0.01f || fabsf(x) > 1.0f || fabsf(y) > 1.0f) { // behind the camera, or out of the grid
                        draw_list->PathStroke(lensColor(shape, was_hidden ? 70 : 255), 2.0f);
                        continue;
                    }
                    // Go towards the camera until nothing can be higher
                    bool is_hidden = false;
                    const Vector3 direction = {camera.x - x, camera.y - y, camera.z - height};
                    const float distance = sqrtf(vectorDot(direction, direction)), march_step = 0.01f;
                    for (float t = 2.0f * march_step; has_few && !is_hidden && t < distance; t += march_step) {
                        const float other_x = x + direction.x * t / distance, other_y = y + direction.y * t / distance, other_height = height + direction.z * t / distance;
                        if (fabsf(other_x) >= 1.0f || fabsf(other_y) >= 1.0f || (other_height > max_height && direction.z >= 0.0f)) break;
                        is_hidden = surfaceHeight(interface, other_x, other_y) > other_height;
                    }
                    const ImVec2 pixel = ImVec2(view_position.x + (0.5f + 0.5f * clip[0] / clip[3]) * view_size.x, view_position.y + (0.5f + 0.5f * clip[1] / clip[3]) * view_size.y);
                    draw_list->PathLineTo(pixel);
                    if (is_hidden != was_hidden) {
                        draw_list->PathStroke(lensColor(shape, was_hidden ? 70 : 255), 2.0f);
                        draw_list->PathLineTo(pixel);
                        was_hidden = is_hidden;
                    }
                }
            }
            draw_list->PathStroke(lensColor(shape, was_hidden ? 70 : 255), 2.0f);
        }
    }
    draw_list->PopClipRect();
}

// Lenses like glass, without a permeability of their own, stay like that when their speed or the one outside changes
static bool lensIsDielectric(const Scene* scene, const Shape* shape) {
    const double index = scene->wave_speed / shape->wave_speed;
    return shape->type == SHAPE_LENS && fabs(shape->slope_ratio - index * index) < 1e-6 * index * index;
}

static void setDielectric(const Scene* scene, Shape* shape) {
    const double index = scene->wave_speed / shape->wave_speed;
    shape->slope_ratio = fmin(fmax(index * index, 0.01), 100.0);
}

static void changeShapeType(Scene* scene, int shape_index, ShapeType type) {
    const bool is_new_lens = type == SHAPE_LENS && scene->shapes[shape_index].type != SHAPE_LENS;
    sceneSetShapeType(scene, shape_index, type);
    if (is_new_lens) setDielectric(scene, &scene->shapes[shape_index]);
}

// Selector of what is inside of some shapes.
static void shapeTypeButtons(Scene* scene, uint64_t shapes) {
    int type = -2;
    for (int i = 0; i < scene->shape_count; i++) {
        if (shapes >> i & 1) type = type == -2 || type == (int)scene->shapes[i].type ? (int)scene->shapes[i].type : -1;
    }
    bool has_changed = ImGui::RadioButton("Obstacle", &type, SHAPE_OBSTACLE);
    ImGui::SetItemTooltip("The inside is solid");
    ImGui::SameLine();
    has_changed |= ImGui::RadioButton("Inside out", &type, SHAPE_CONTAINER);
    ImGui::SetItemTooltip("Only the inside is free. With several, the inside of all of them");
    ImGui::SameLine();
    has_changed |= ImGui::RadioButton("Lens", &type, SHAPE_LENS);
    ImGui::SetItemTooltip("Light goes through it with other speed");
    for (int i = 0; i < scene->shape_count && has_changed; i++) {
        if (shapes >> i & 1) changeShapeType(scene, i, (ShapeType)type);
    }
}

// The motion of several shapes and charges. Other pulses don't have any
struct CommonMotion {
    bool has_items, is_common;
    Motion motion;         // of the first one
    Vector2 center;        // of all of them
    Vector2 turning_point; // the center if they don't turn
    double radius;         // from the turning point to the farthest one of theirs, approximately but never less
};

static CommonMotion commonMotion(const Scene* scene, SceneItems items) {
    CommonMotion common = {};
    common.is_common = true;
    SceneItems moving = {items.shapes, 0};
    int item_count = 0;
    for (int i = 0; i < scene->shape_count + scene->pulse_count; i++) {
        const int pulse = i - scene->shape_count;
        if (pulse < 0 ? !(items.shapes >> i & 1) : !(items.pulses >> pulse & 1) || !scene->pulses[pulse].is_charge) continue;
        if (pulse >= 0) moving.pulses |= (uint64_t)1 << pulse;
        const Motion *a = &common.motion, *b = pulse < 0 ? &scene->shapes[i].motion : &scene->pulses[pulse].motion;
        const Vector2 center = pulse < 0 ? sceneShapeCenter(scene, i) : scenePulseCenter(&scene->pulses[pulse]);
        if (item_count++ == 0) {
            common.has_items = true;
            common.motion = *b;
            common.center = center;
            common.turning_point = {center.x + b->center_offset.x, center.y + b->center_offset.y};
            continue;
        }
        common.is_common = common.is_common && a->velocity.x == b->velocity.x && a->velocity.y == b->velocity.y && a->angular_frequency == b->angular_frequency && a->angular_velocity == b->angular_velocity && a->free_density == b->free_density && a->free_mass == b->free_mass
            && (a->angular_velocity == 0.0 || hypot(center.x + b->center_offset.x - common.turning_point.x, center.y + b->center_offset.y - common.turning_point.y) < 1e-6);
    }
    if (!common.has_items) return common;
    Vector2 low, high;
    sceneItemsBounds(scene, moving, &low, &high);
    if (item_count > 1) common.center = {0.5 * (low.x + high.x), 0.5 * (low.y + high.y)};
    if (common.motion.angular_velocity == 0.0) common.turning_point = common.center;
    common.radius = hypot(fmax(high.x - common.turning_point.x, common.turning_point.x - low.x), fmax(high.y - common.turning_point.y, common.turning_point.y - low.y));
    return common;
}

// Shapes can't be faster than a part of the slowest one, in any medium
static double slowestWaveSpeed(const Scene* scene) {
    double speed = scene->wave_speed;
    for (int i = 0; i < scene->shape_count; i++) speed = scene->shapes[i].type == SHAPE_LENS ? fmin(speed, scene->shapes[i].wave_speed) : speed;
    return speed;
}

// Of everything that moves together. Charges have no walls and can be faster than the waves
static double maxItemSpeed(const Scene* scene, SceneItems items) {
    bool is_relativistic = false;
    for (int i = 0; i < scene->pulse_count && scene->charges_are_relativistic; i++) is_relativistic = is_relativistic || ((items.pulses >> i & 1) && scene->pulses[i].motion.free_mass > 0.0);
    return items.shapes ? MAX_SHAPE_SPEED * slowestWaveSpeed(scene) : (is_relativistic ? MAX_RELATIVISTIC_SPEED : MAX_CHARGE_SPEED) * scene->wave_speed;
}

static void motionSliders(Scene* scene, SceneItems items) {
    const CommonMotion common = commonMotion(scene, items);
    if (!common.has_items) return;
    const bool has_charges = scene->pulse_count > 0 && commonMotion(scene, {0, items.pulses}).has_items, is_charge = !items.shapes;
    ImGui::PushID("motion");
    ImGui::SeparatorText("Motion");
    if (!common.is_common) ImGui::TextDisabled("They move in different ways. Any change here\nmakes them move together, like the first one");
    Motion motion = common.motion;
    Vector2 turning_point = common.turning_point;
    const double wave_speed = is_charge ? scene->wave_speed : slowestWaveSpeed(scene), max_speed = maxItemSpeed(scene, items);
    double speed = hypot(motion.velocity.x, motion.velocity.y), direction = speed > 0.0 ? atan2(motion.velocity.y, motion.velocity.x) * 180.0 / M_PI : 0.0;
    bool has_changed = false;
    int type = motion.free_density > 0.0 || motion.free_mass > 0.0 ? 3 : speed == 0.0 ? 0 : motion.angular_frequency == 0.0 ? 1 : 2;
    const char* const type_names[] = {"Still", "Constant speed", "Back and forth", is_charge ? "Dynamic" : "Pushed by the waves"};
    if (ImGui::Combo("Along a line", &type, type_names, has_charges && !is_charge ? 3 : ARRAY_COUNT(type_names))) {
        has_changed = true;
        if (type == 2) speed = (is_charge ? 0.6 : 0.15) * wave_speed;
        else if (type == 1 && speed == 0.0) speed = (is_charge ? 0.6 : 0.2) * wave_speed;
        else if (type == 0 || (type == 3 && !is_charge)) speed = 0.0;
        motion.free_density = type == 3 && !is_charge ? 50.0 : 0.0;
        motion.free_mass = type == 3 && is_charge ? 1.0 : 0.0;
        if (motion.free_mass > 0.0 && scene->charges_are_relativistic) speed = fmin(speed, MAX_RELATIVISTIC_SPEED * wave_speed);
        if (type == 3) motion.angular_velocity = 0.0;
        motion.angular_frequency = type == 2 ? speed / (is_charge ? 0.05 : 0.2) : 0.0;
    }
    if (is_charge) ImGui::SetItemTooltip("Dynamic: the electric and magnetic fields push it, also its own,\nwith the Lorentz force q (E + v x B / c)");
    // What the rotation leaves
    const double max_line_speed = fmax(max_speed - fabs(motion.angular_velocity) * M_PI / 180.0 * common.radius, 0.001 * wave_speed);
    if (type == 1) {
        has_changed |= numberSlider("Speed", &speed, 0.001 * wave_speed, fmin(max_line_speed, 2.0 * wave_speed), 0.001 * wave_speed, max_line_speed, "%.4g", 0, (is_charge ? 0.6 : 0.2) * wave_speed);
    } else if (type == 2) {
        double distance = speed / motion.angular_frequency, period = 2.0 * M_PI / motion.angular_frequency;
        const double max_distance = max_line_speed / motion.angular_frequency, min_period = 2.0 * M_PI * distance / max_line_speed;
        const bool changes_distance = numberSlider("Distance", &distance, 0.005, fmin(max_distance, 1.0), 0.001, max_distance, "%.4g", 0, is_charge ? 0.05 : 0.2);
        ImGui::SetItemTooltip("To each side of where it is drawn");
        const bool changes_period = numberSlider("Period", &period, min_period, fmax(20.0 / wave_speed, 2.0 * min_period), min_period, 1e4 / wave_speed, "%.4g", ImGuiSliderFlags_Logarithmic, 2.0 * M_PI * (is_charge ? 0.05 / 0.6 : 0.2 / 0.15) / wave_speed);
        ImGui::SetItemTooltip("Time to go and come back. The shortest one depends on the distance");
        if (changes_distance || changes_period) {
            has_changed = true;
            if (changes_period) motion.angular_frequency = 2.0 * M_PI / period;
            speed = distance * motion.angular_frequency;
        }
    }
    if (type == 3 && is_charge) {
        has_changed |= numberSlider("Mass", &motion.free_mass, 0.01, 100.0, MIN_FREE_MASS, MAX_FREE_MASS, "%.3g", ImGuiSliderFlags_Logarithmic, 1.0);
        ImGui::SetItemTooltip("Its acceleration is the force divided by this. What it carries around, its own field, also has some inertia");
        has_changed |= numberSlider("Initial speed", &speed, 0.0, fmin(max_line_speed, wave_speed), 0.0, max_line_speed, "%.4g", 0, 0.6 * wave_speed);
        if (scene->charges_are_relativistic && speed < wave_speed) ImGui::TextDisabled("Lorentz factor %.4g", 1.0 / sqrt(1.0 - speed * speed / (wave_speed * wave_speed)));
    } else if (type == 3) {
        has_changed |= numberSlider("Density", &motion.free_density, 1.0, 1e5, 1.0, 1e12, "%.3g", ImGuiSliderFlags_Logarithmic, 50.0);
        ImGui::SetItemTooltip("Mass for each unit of area, if the medium has 1. The push grows with the square\nof the strength of the waves and of their frequency. It does not make them turn");
        has_changed |= numberSlider("First speed", &speed, 0.0, max_line_speed, 0.0, max_line_speed, "%.4g", 0, 0.0);
    }
    if (type != 0) has_changed |= numberSlider("Direction", &direction, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0);
    const double max_turn = fmax(max_speed - speed, 0.0) / common.radius * 180.0 / M_PI, usual_turn = fmin(max_turn, is_charge ? 720.0 : 180.0);
    const bool turned = motion.angular_velocity != 0.0;
    if (type != 3) has_changed |= numberSlider("Turning speed", &motion.angular_velocity, -usual_turn, usual_turn, -max_turn, max_turn, "%.4g deg/time", 0, 0.0);
    if (type != 3) ImGui::SetItemTooltip(is_charge ? "Counterclockwise. Near the speed of light, what it sends goes in front of it" : "Counterclockwise. Its farthest point can't go faster than half of the speed of the waves, in the slowest lens");
    // A charge that turns around itself does nothing
    if (is_charge && !turned && motion.angular_velocity != 0.0) turning_point.x -= 0.2;
    if (turned) {
        has_changed |= pointSlider("Turns around", &turning_point.x);
        if (hypot(turning_point.x - common.center.x, turning_point.y - common.center.y) > 1e-9 && ImGui::Button("Turn around its center")) {
            turning_point = common.center;
            has_changed = true;
        }
    }
    if ((type != 0 && type != 3) || turned) {
        const double turning_radius = is_charge ? hypot(common.center.x - common.turning_point.x, common.center.y - common.turning_point.y) : common.radius;
        const double fastest = speed + fabs(motion.angular_velocity) * M_PI / 180.0 * turning_radius;
        ImGui::TextDisabled(wave_speed < scene->wave_speed ? "Up to %.0f%% of the speed in the slowest lens" : "Up to %.0f%% of the speed of light", 100.0 * fastest / wave_speed);
        if (fastest > max_speed * 1.001) ImGui::TextDisabled("The maximum is %.0f%%", 100.0 * max_speed / wave_speed);
    }
    if (has_changed) {
        // Without rounding errors in the usual directions
        double x = cos(direction * M_PI / 180.0), y = sin(direction * M_PI / 180.0);
        if (fabs(x) < 1e-12) x = 0.0;
        if (fabs(y) < 1e-12) y = 0.0;
        motion.velocity = speed > 0.0 ? Vector2{speed * x, speed * y} : Vector2{};
        sceneSetMotion(scene, items, motion, turning_point);
    }
    ImGui::PopID();
}

// Of all the lenses in shapes, the rest don't change. If they have different values, the
// sliders say it and changing one gives the same value to all of them.
static void lensSliders(Scene* scene, uint64_t shapes) {
    const double outside = scene->wave_speed;
    // Speed of light, index, permittivity, that is the slope ratio, and conductivity
    double lowest[4] = {INFINITY, INFINITY, INFINITY, INFINITY}, highest[4] = {}, values[4];
    int last_lens = -1;
    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        if (!(shapes >> i & 1) || shape->type != SHAPE_LENS) continue;
        const double own[4] = {shape->wave_speed, outside / shape->wave_speed, shape->slope_ratio, shape->conductivity};
        last_lens = i;
        for (int j = 0; j < 4; j++) {
            lowest[j] = fmin(lowest[j], own[j]);
            highest[j] = fmax(highest[j], own[j]);
        }
    }
    const char* formats[4];
    for (int j = 0; j < 4; j++) {
        const bool is_common = highest[j] - lowest[j] <= 1e-12 * highest[j];
        formats[j] = is_common ? "%.4g" : "different";
        // Between them, but not a round number: typing the value it already has would change nothing
        values[j] = is_common ? lowest[j] : sqrt(lowest[j] * highest[j]) * (1.0 + 1e-9);
    }
    const bool changes_speed = numberSlider("Speed of light##lens", &values[0], 0.1 * outside, 5.0 * outside, 0.001 * outside, 10.0 * outside, formats[0], ImGuiSliderFlags_Logarithmic, outside / 1.5);
    const bool changes_index = numberSlider("Refractive index", &values[1], 0.5, 3.0, 0.1, 1000.0, formats[1], 0, 1.5);
    ImGui::SetItemTooltip("Speed of light outside divided by the one inside");
    const bool changes_slope = numberSlider("Permittivity", &values[2], 0.1, 10.0, 0.01, 100.0, formats[2], ImGuiSliderFlags_Logarithmic, values[1] * values[1]);
    ImGui::SetItemTooltip("Relative to the one outside. The permeability is the square of the index divided by it");
    const bool conducts = highest[3] > 0.0, is_common_conductivity = highest[3] - lowest[3] <= 1e-12 * highest[3];
    const bool changes_conductivity = numberSlider("Conductivity", &values[3], 0.0, 1000.0, 0.0, MAX_CONDUCTIVITY, formats[3], ImGuiSliderFlags_Logarithmic, 0.0);
    ImGui::SetItemTooltip("The current is the electric field multiplied by it. With 0 it is an insulator, and with a lot it is\nalmost like an obstacle that is a conductor, without resistance");
    if (conducts && is_common_conductivity && last_lens >= 0) {
        ImGui::TextDisabled("Its charge goes to the surface in %.3g", sceneRelaxationTime(scene, last_lens));
        ImGui::SetItemTooltip("In that time the electric field inside is divided by 2.7, until it is 0");
        double frequency = 0.0; // of the first source
        for (int i = 0; i < 4 && frequency == 0.0; i++) {
            const BoundaryCondition* condition = &scene->boundary_conditions[scene->edge_conditions[i]];
            if (condition->amplitude != 0.0) frequency = fabs(condition->angular_frequency);
        }
        for (int i = 0; i < scene->pulse_count && frequency == 0.0; i++) frequency = scene->pulses[i].is_charge ? fabs(scene->pulses[i].motion.angular_frequency) : scene->pulses[i].angular_frequency;
        for (int i = 0; i < scene->shape_count && frequency == 0.0; i++) frequency = scene->shapes[i].electromotive_frequency;
        if (frequency > 0.0) {
            ImGui::TextDisabled("Skin depth of %.3g", sceneSkinDepth(scene, last_lens, frequency));
            ImGui::SetItemTooltip("How far the waves of the source of the scene get into it until they are 2.7 times weaker. If it is less than\na cell, what they lose at the surface is not exact");
        }
    }
    // Batteries
    bool changes_field = false, changes_direction = false, changes_wave[3] = {};
    double field = 0.0, direction = 0.0, wave[3] = {}; // frequency, phase and rise time
    if (lowest[3] > 0.0 && last_lens >= 0) {
        double low_field = INFINITY, high_field = 0.0;
        bool is_common_direction = true, is_common_wave[3] = {true, true, true};
        direction = scene->shapes[last_lens].electromotive_direction;
        wave[0] = scene->shapes[last_lens].electromotive_frequency, wave[1] = scene->shapes[last_lens].electromotive_phase, wave[2] = scene->shapes[last_lens].electromotive_rise_time;
        for (int i = 0; i < scene->shape_count; i++) {
            const Shape* shape = &scene->shapes[i];
            if (!(shapes >> i & 1) || shape->type != SHAPE_LENS) continue;
            low_field = fmin(low_field, shape->electromotive_field);
            high_field = fmax(high_field, shape->electromotive_field);
            is_common_direction = is_common_direction && shape->electromotive_direction == direction;
            const double own_wave[3] = {shape->electromotive_frequency, shape->electromotive_phase, shape->electromotive_rise_time};
            for (int j = 0; j < 3; j++) is_common_wave[j] = is_common_wave[j] && own_wave[j] == wave[j];
        }
        const bool is_common_field = high_field - low_field <= 1e-12 * high_field;
        field = is_common_field ? low_field : 0.5 * (low_field + high_field) * (1.0 + 1e-9);
        changes_field = numberSlider("Electromotive field", &field, 0.0, 100.0, 0.0, MAX_ELECTROMOTIVE_FIELD, is_common_field ? "%.4g" : "different", ImGuiSliderFlags_Logarithmic, 0.0);
        ImGui::SetItemTooltip("With it the conductor is a battery: something that is not the electric field pushes its charges towards\nthe positive end, as strong as this field would. With 0 it is not a battery");
        if (high_field > 0.0) {
            changes_direction = numberSlider("Battery direction", &direction, -180.0, 180.0, -360.0, 360.0, is_common_direction ? "%.4g deg" : "different", 0, 0.0);
            ImGui::SetItemTooltip("Where its positive end is, with respect to the shape. It turns with it");
            const Shape* shape = &scene->shapes[last_lens];
            const double quarter = remainder(direction, 90.0);
            if (!(shapes & (shapes - 1)) && shape->form == FORM_RECTANGLE && fabs(quarter) < 1e-6) {
                const Rectangle rectangle = sceneGetRectangle(scene, last_lens);
                const bool is_along = fabs(remainder(direction, 180.0)) < 1e-6;
                const double length = is_along ? rectangle.width : rectangle.height, width = is_along ? rectangle.height : rectangle.width;
                double voltage = field * length;
                if (numberSlider("Voltage", &voltage, 0.0, 10.0, 0.0, MAX_ELECTROMOTIVE_FIELD * length, "%.4g", ImGuiSliderFlags_Logarithmic)) field = fmin(voltage / length, MAX_ELECTROMOTIVE_FIELD), changes_field = true;
                ImGui::SetItemTooltip("Between its ends with nothing connected: the electromotive field by the length. A longer battery with the same field has more");
                ImGui::TextDisabled("Internal resistance of %.3g", length / (shape->conductivity * width));
                ImGui::SetItemTooltip("For each unit of depth: length / (conductivity * width)");
            }
            changes_wave[0] = numberSlider("Frequency##battery", &wave[0], 0.0, 100.0, 0.0, MAX_ELECTROMOTIVE_FREQUENCY, is_common_wave[0] ? "%.4g rad/s" : "different", ImGuiSliderFlags_Logarithmic, 0.0);
            ImGui::SetItemTooltip("With 0 the voltage is constant. With any other it alternates, and this one is the highest");
            if (wave[0] > 0.0) {
                changes_wave[1] = numberSlider("Phase##battery", &wave[1], -180.0, 180.0, -360.0, 360.0, is_common_wave[1] ? "%.4g deg" : "different", 0, 0.0);
                ImGui::SetItemTooltip("It is a cosine: with 0 it starts at the highest voltage, and with -90 it starts at 0 and goes up");
            } else if (changes_wave[0]) changes_wave[1] = true, wave[1] = 0.0;
            changes_wave[2] = numberSlider("Rise time", &wave[2], 0.0, 20.0, 0.0, 1000.0, is_common_wave[2] ? "%.4g" : "different", ImGuiSliderFlags_Logarithmic, 0.0);
            ImGui::SetItemTooltip("How long it takes to start, smoothly. With 0 it is there at once, and that sends a wave");
        }
    }
    bool changes_switch = false, changes_start = false, changes_time = false, is_switch = false, starts_closed = true;
    double switch_time = 0.0;
    if (lowest[3] > 0.0 && last_lens >= 0) {
        const Shape* shape = &scene->shapes[last_lens];
        is_switch = shape->is_switch != 0, starts_closed = shape->starts_open == 0, switch_time = shape->switch_time;
        changes_switch = ImGui::Checkbox("Switch", &is_switch);
        ImGui::SetItemTooltip("It can be opened and closed with a click while the simulation runs. Open it doesn't conduct");
        if (is_switch) {
            ImGui::SameLine();
            changes_start = ImGui::Checkbox("Starts closed", &starts_closed);
            changes_time = numberSlider("Changes at", &switch_time, 0.0, 100.0, 0.0, 1e6, switch_time > 0.0 ? "%.4g" : "never", ImGuiSliderFlags_Logarithmic, 0.0);
            ImGui::SetItemTooltip("The time when it opens or closes by itself. With 0 it only changes with a click");
        }
    }
    // They use the current index of each lens, changing it later only changes the permittivity of the dielectric ones
    const bool is_only_magnetic = ImGui::Button("Magnetic");
    ImGui::SetItemTooltip("Permittivity of 1: only the permeability is different, the square of the index");
    ImGui::SameLine();
    const bool is_dielectric = ImGui::Button("Dielectric");
    ImGui::SetItemTooltip("Like glass: the permittivity is the square of the index, and the permeability is 1.\nThere is no reflection at Brewster's angle");
    ImGui::SameLine();
    const bool is_matched = ImGui::Button("Matched");
    ImGui::SetItemTooltip("Permittivity and permeability are the same as the index: waves that reach the lens head-on\nare not reflected");
    for (int i = 0; i < scene->shape_count; i++) {
        Shape* shape = &scene->shapes[i];
        if (!(shapes >> i & 1) || shape->type != SHAPE_LENS) continue;
        const bool was_dielectric = lensIsDielectric(scene, shape);
        if (changes_speed) shape->wave_speed = values[0];
        if (changes_index) shape->wave_speed = outside / values[1];
        const double index = outside / shape->wave_speed;
        if (was_dielectric) setDielectric(scene, shape);
        if (changes_slope) shape->slope_ratio = values[2];
        if (changes_conductivity) shape->conductivity = values[3];
        if (changes_field) shape->electromotive_field = field;
        if (changes_direction) shape->electromotive_direction = direction;
        if (changes_switch) shape->is_switch = is_switch;
        if (changes_start) shape->starts_open = !starts_closed;
        if (changes_time) shape->switch_time = switch_time;
        if (shape->conductivity == 0.0) shape->is_switch = 0;
        if (!shape->is_switch) shape->starts_open = 0, shape->switch_time = 0.0;
        if (changes_wave[0]) shape->electromotive_frequency = wave[0];
        if (changes_wave[1]) shape->electromotive_phase = wave[1];
        if (changes_wave[2]) shape->electromotive_rise_time = wave[2];
        if (shape->conductivity == 0.0 || shape->electromotive_field == 0.0) {
            shape->electromotive_field = shape->electromotive_direction = 0.0;
            shape->electromotive_frequency = shape->electromotive_phase = shape->electromotive_rise_time = 0.0;
        }
        if (is_only_magnetic) shape->slope_ratio = 1.0;
        if (is_dielectric) setDielectric(scene, shape);
        if (is_matched) shape->slope_ratio = fmin(fmax(index, 0.01), 100.0);
    }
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
    interface->reference_count = 0;
    interface->settings.top_down_view = {0.0f, 0.0f, 1.0f};
    for (int i = 0; i < QUANTITY_COUNT; i++) {
        if (interface->other_automatic_ranges[i]) interface->other_ranges[i] = 0.0f;
    }
    if (interface->automatic_range) interface->settings.amplitude_range = interface->surface_range = 0.0f;
    interface->should_restart = true;
    snprintf(interface->path, sizeof(interface->path), "%s", path);
}

static void startEmptyScene(Interface* interface) {
    Scene* scene = interface->scene;
    memset(scene, 0, sizeof(Scene));
    scene->wave_speed = 1.0;
    sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING, 0.0, 0.0, 0.0, 0.0, "absorbing"});
    sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "conductor"});
    sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, "fixed"});
    sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 0.8, 25.0, 0.0, "oscillating"});
    startScene(interface, scene, "");
    interface->selected_condition = 1;
}

void interfaceInitialize(Interface* interface, MemoryArena* arena, GLFWwindow* window) {
    blockAllocatorInitialize(&interface->allocator, arena, 256 * 1024 * 1024); // the system only gives what is used. Thousands of copies need many vertices
    interface->scene = memoryArenaPushArray<Scene>(arena, 1);
    interface->saved_scene = memoryArenaPushArray<Scene>(arena, 1);
    interface->history = memoryArenaPushArray<Scene>(arena, MAX_EDIT_HISTORY);
    interface->clipboard = memoryArenaPushArray<Scene>(arena, 1);
    interface->probe_samples = memoryArenaPushArray<ProbeSamples>(arena, 1);
    interface->meter_samples = memoryArenaPushArray<MeterSamples>(arena, 1);
    interface->power_samples = memoryArenaPushArray<PowerSamples>(arena, 1);
    interface->compared_meters[0] = interface->compared_meters[1] = -1;
    interface->files = memoryArenaPushArray<SceneFileList>(arena, 1);
    interface->preview = memoryArenaPushArray<Scene>(arena, 1);
    interface->settings.top_down_view = {0.0f, 0.0f, 1.0f};
    interface->settings.camera = cameraOrbitAtTime(0.0);
    interface->guides_enabled = interface->alignment_turns = interface->shape_drag_enabled = interface->charges_are_shown = true;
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
        style->GrabMinSize = 8.0f;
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
        colors[ImGuiCol_CheckMark] = colors[ImGuiCol_SliderGrabActive] = bright_accent;
        colors[ImGuiCol_SliderGrab] = accent; // the number is drawn over it
        colors[ImGuiCol_Tab] = panel;
        colors[ImGuiCol_TabHovered] = hovered;
        colors[ImGuiCol_TabSelected] = accent;
        colors[ImGuiCol_TitleBgActive] = colors[ImGuiCol_TitleBg] = ImVec4(0.10f, 0.106f, 0.122f, 1.0f);
    }
    if (!ImGui_ImplGlfw_InitForVulkan(window, true)) fatalError("could not initialize the user interface");
    glfwSetWindowUserPointer(window, interface);
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow* changed_window, int, int) { ((Interface*)glfwGetWindowUserPointer(changed_window))->window_has_changed = true; });
    glfwSetWindowCloseCallback(window, [](GLFWwindow* changed_window) { ((Interface*)glfwGetWindowUserPointer(changed_window))->window_has_changed = true; });
    glfwSetWindowRefreshCallback(window, [](GLFWwindow* changed_window) { ((Interface*)glfwGetWindowUserPointer(changed_window))->window_has_changed = true; });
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

void interfaceWaitForChange(const Interface* interface) {
    const double end_time = glfwGetTime() + 0.1; // only for the cursor
    // The window system also sends events that change nothing, like its answer to the
    // last frame. Drawing another one after them would never end
    while (ImGui::GetCurrentContext()->InputEventsQueue.Size == 0 && !interface->window_has_changed) {
        if (interface->has_text_cursor) {
            const double time_left = end_time - glfwGetTime();
            if (time_left <= 0.0) break;
            glfwWaitEventsTimeout(time_left);
        } else {
            glfwWaitEvents();
        }
    }
}

void interfaceUpdate(Interface* interface, MemoryArena* scratch, GLFWwindow* window) {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    interface->has_input = interface->window_has_changed || ImGui::GetCurrentContext()->InputEventsQueue.Size > 0;
    interface->window_has_changed = false;
    interface->dragged_shape = -1;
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
    bool wants_copy = false, wants_cut = false, wants_paste = false, wants_select_all = false;
    bool pastes_at_menu = false, wants_separate = false, wants_walls = false;
    Vector2 paste_center = {settings->top_down_view.center_x, settings->top_down_view.center_y}; // or the mouse, if it is over the view
    bool shows_error = false;
    int wanted_quantity = interface->quantity;
    bool wants_image = false, changes_recording = false, saves_data = false;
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
        if (interface->is_editing) {
            if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_C)) wants_copy = true;
            if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_X)) wants_cut = true;
            if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_V)) wants_paste = true;
            if (ImGui::IsKeyChordPressed(ctrl | ImGuiKey_A)) wants_select_all = true;
        }
        if (!io->KeyCtrl && !io->KeyAlt) {
            if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) interface->is_paused = !interface->is_paused;
            if (ImGui::IsKeyPressed(ImGuiKey_R, false)) interface->should_restart = true;
            if (ImGui::IsKeyPressed(ImGuiKey_N, false)) wants_next_scene = true;
            if (ImGui::IsKeyPressed(ImGuiKey_F, false)) interface->ambient_occlusion_enabled = !interface->ambient_occlusion_enabled;
            if (ImGui::IsKeyPressed(ImGuiKey_V, false)) wanted_quantity = (wanted_quantity + 1) % QUANTITY_COUNT;
            if (ImGui::IsKeyPressed(ImGuiKey_P, false)) wants_image = true;
            if (ImGui::IsKeyPressed(ImGuiKey_C, false)) settings->palette = (settings->palette + 1) % ARRAY_COUNT(PALETTE_NAMES);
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
            const DragType drag = interface->drag;
            if (interface->end_follows_mouse) {
                // The new one is the last one
                if (drag == DRAG_PROFILE) interface->has_profile = false;
                else if (drag == DRAG_METER && interface->meter_count > 0) interface->meter_count--;
                interface->drag = DRAG_NONE;
            } else if (interface->measure_tool != MEASURE_NONE) interface->measure_tool = MEASURE_NONE;
            else if (drag == DRAG_SELECTION || drag == DRAG_HANDLE || drag == DRAG_ROTATION || drag == DRAG_SCALE || drag == DRAG_SPACING || drag == DRAG_COPY_ROTATION || drag == DRAG_MOTION) {
                memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
                interface->drag = DRAG_NONE;
            } else if (drag == DRAG_AREA) {
                selectItems(interface, interface->area_items);
                interface->drag = DRAG_NONE;
            } else if (interface->reference_count > 0) interface->reference_count = 0;
            else if (interface->drawn_point_count > 0) interface->drawn_point_count = 0;
            else if (interface->tool != TOOL_SELECT) interface->tool = TOOL_SELECT;
            else if (interface->is_editing && interface->selection != SELECTION_NONE) interface->selection = SELECTION_NONE;
            else if (!interface->is_editing) requested_action = FILE_ACTION_QUIT;
        }
    }

    // While this key is down, clicks choose what to align with
    const bool picks_references = interface->is_editing && accepts_shortcuts && interface->tool == TOOL_SELECT && ImGui::IsKeyDown(ImGuiKey_A) && !io->KeyCtrl;
    if (picks_references && ImGui::IsKeyPressed(ImGuiKey_A, false) && interface->drag == DRAG_NONE) {
        interface->reference_count = 0;
        interface->was_rotated = false;
    }
    if (picks_references || (interface->drag == DRAG_SELECTION && interface->drag_aligns)) {
        interface->aligned_items = selectedItems(interface);
    } else {
        const SceneItems items = selectedItems(interface);
        if (!(items.shapes | items.pulses) || items.shapes != interface->aligned_items.shapes || items.pulses != interface->aligned_items.pulses) interface->reference_count = 0;
    }
    if (scene->shape_count != interface->aligned_shape_count || scene->pulse_count != interface->aligned_pulse_count) interface->reference_count = 0;

    if (glfwWindowShouldClose(window)) {
        glfwSetWindowShouldClose(window, GLFW_FALSE);
        requested_action = FILE_ACTION_QUIT;
    }

    float menu_height = 0.0f;
    if (ImGui::BeginMainMenuBar()) {
        menu_height = ImGui::GetWindowHeight();
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("New", "Ctrl+N")) requested_action = FILE_ACTION_NEW;
            if (ImGui::MenuItem("Scenes...", "Ctrl+O")) wants_open_dialog = true;
            if (ImGui::MenuItem("Next scene", "N")) wants_next_scene = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Save", "Ctrl+S")) wants_save = true;
            if (ImGui::MenuItem("Save as...", "Ctrl+Shift+S")) wants_save_as = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Save image of the view", "P")) wants_image = true;
            if (ImGui::MenuItem(interface->is_recording ? "Stop recording" : "Record images for a video")) changes_recording = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Quit", "Ctrl+Q")) requested_action = FILE_ACTION_QUIT;
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Edit")) {
            bool has_selection = interface->is_editing && interface->selection != SELECTION_NONE;
            if (ImGui::MenuItem("Undo", "Ctrl+Z", false, can_undo)) wants_undo = true;
            if (ImGui::MenuItem("Redo", "Ctrl+Shift+Z", false, can_redo)) wants_redo = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Cut", "Ctrl+X", false, has_selection)) wants_cut = true;
            if (ImGui::MenuItem("Copy", "Ctrl+C", false, has_selection)) wants_copy = true;
            if (ImGui::MenuItem("Paste", "Ctrl+V", false, interface->is_editing && interface->clipboard->shape_count + interface->clipboard->pulse_count > 0)) wants_paste = true;
            if (ImGui::MenuItem("Duplicate", "Ctrl+D", false, has_selection)) wants_duplicate = true;
            if (ImGui::MenuItem("Delete", "Del", false, has_selection)) wants_delete = true;
            ImGui::Separator();
            if (ImGui::MenuItem("Select all", "Ctrl+A", false, interface->is_editing)) wants_select_all = true;
            ImGui::EndMenu();
        }
        if (ImGui::MenuItem("Scenes")) wants_open_dialog = true;
        ImGui::SetItemTooltip("Choose a scene (Ctrl+O)");
        if (ImGui::BeginMenu("Help")) {
            ImGui::TextUnformatted("Space  pause          R  restart          N  next scene          Ctrl+O  choose a scene\n"
                                   "Tab  2D / 3D          C  next palette          V  magnetic field, energy, electric field...\n"
                                   "Esc  cancel, deselect or quit (not in the editor)\n\n"
                                   "P  save an image of the view, in the directory captures\n\n"
                                   "Statistics of the charges  how fast they go, the phase space, their temperature, the one of the waves and the energy. Two beams of the same charges count as one\n\n"
                                   "2D view\n"
                                   "  Wheel  zoom          Drag  move the view\n"
                                   "  Probe, Profile  plot the magnetic field at a point, or what is shown along a line. Drag them to move them\n"
                                   "  Drag a shape  move it while the waves go on (Shift: in a straight line). Restart takes it back\n\n"
                                   "3D view\n"
                                   "  Drag  look around          W A S D Q E  move (Shift: faster)\n"
                                   "  O  orbit          F  ambient occlusion\n\n"
                                   "Editor\n"
                                   "  + buttons: click in the view to place it, or drag to choose its size\n"
                                   "  (circles from their center. Shift: same width and height, or mirrors and gratings in steps of 15 degrees)\n"
                                   "  Click a shape to select it, drag it to move it (Shift: in a straight line)\n"
                                   "  Drag from an empty place to select everything inside of the area\n"
                                   "  Ctrl+click  add to the selection or remove from it          Ctrl+A  select all\n"
                                   "  Ctrl+C, Ctrl+X, Ctrl+V  copy, cut and paste where the mouse is, also in another scene\n"
                                   "  Right click  menu of a shape or of the selected group\n"
                                   "  Arrows  move it a little (Shift: more)\n"
                                   "  Drag the white squares to move its points, and the circles to bend its curves\n"
                                   "  Lenses are shapes where light has other speed: + Lens, or turn any other into one\n"
                                   "  + Grating: a wall with slits. The panel changes how many (one, two...), their width and their spacing\n"
                                   "  Drag the green circle to rotate it (Shift: to multiples of 15 degrees). It turns with the shape,\n"
                                   "  and the green square to change its size\n"
                                   "  Double click on a curve to add a point there (rectangles, mirrors, lenses and circles must be turned into free lines\n"
                                   "  or ellipses before)\n"
                                   "  Ctrl+click on a slider to type a value. The round arrow next to it takes it back to the default one\n"
                                   "  Right click, Turn into a repeater: equidistant copies along a line. Drag the orange circle\n"
                                   "  to change their distance and direction (Shift: in steps of 15 degrees), and the violet one to\n"
                                   "  rotate every copy in its place. The green circle rotates the whole set\n"
                                   "  In its panel, Pattern makes several rows: grid, triangular, honeycomb or kagome. The orange circle\n"
                                   "  of the last row changes the step between them. Disorder moves every copy at random\n"
                                   "  Motion, at the end of its panel, makes a shape or a group move at a constant speed, back and forth, or\n"
                                   "  turn. Drag the red circle to change its speed and direction (Shift: in steps of 15 degrees) or how far\n"
                                   "  it goes, and the red square to change the point it turns around. It can also be pushed by the waves\n"
                                   "  + Charge: an electric charge that moves. Its magnetic field is out of the plane, and the electric one in it\n"
                                   "  Its first copy and these circles are only aligned with the repeater itself and with what was\n"
                                   "  marked with A\n"
                                   "  Hold A to align: click one or two things and drag another. With one it follows its center,\n"
                                   "  focus and axes, with two the angle between them. The exact numbers are in the panel\n"
                                   "  Then the green circle rotates it in its place until its axes match (Alt: freely)\n"
                                   "  Guides: align with the rest while moving something (Alt: move it freely)\n"
                                   "  Snap: points to multiples of 0.05, rotations to multiples of 15 degrees\n"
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
        if (interface->is_recording) {
            ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.45f, 1.0f), "  Recording: %d images", interface->recorded_frame_count);
            if (ImGui::SmallButton("Stop")) changes_recording = true;
        } else if (interface->saved_message[0]) {
            const char* file_name = strstr(interface->saved_message, "captures/"); // the rest is long
            ImGui::TextDisabled("  %.*s%s", (int)strcspn(interface->saved_message, "/"), interface->saved_message, file_name ? file_name : "");
            ImGui::SetItemTooltip("%s", interface->saved_message);
        }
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
        // Two ways to write the same. What is kept is the time, so that the waves go on at the same pace with another resolution
        const double min_speed = 0.01, max_speed = 3.0;
        if (resetButton("Time units / s", interface->simulation_speed == DEFAULT_SIMULATION_SPEED)) interface->simulation_speed = DEFAULT_SIMULATION_SPEED;
        ImGui::SliderScalar("Time units / s", ImGuiDataType_Double, &interface->simulation_speed, &min_speed, &max_speed, "%.3g", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
        ImGui::SetItemTooltip("Simulated time in each second. It only changes how fast it is shown:\nthe time step and the accuracy stay the same");
        if (status->time_step > 0.0) {
            const double min_steps = min_speed / status->time_step, max_steps = max_speed / status->time_step;
            if (resetButton("Time steps / s", interface->simulation_speed == DEFAULT_SIMULATION_SPEED)) interface->simulation_speed = DEFAULT_SIMULATION_SPEED;
            double steps = interface->simulation_speed / status->time_step;
            if (ImGui::SliderScalar("Time steps / s", ImGuiDataType_Double, &steps, &min_steps, &max_steps, "%.0f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp)) {
                // It rounds them to whole ones, that can be 0 with few cells
                interface->simulation_speed = fmin(fmax(steps * status->time_step, min_speed), max_speed);
            }
            ImGui::SetItemTooltip("The same speed, in steps of %.3g units of time", status->time_step);
        }
        if (status->is_valid) {
            ImGui::Text("Time  %.3f", status->time);
            if (!interface->is_paused && status->speed_ratio < 0.9) {
                ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.25f, 1.0f), "Slow motion: %.0f%% of the requested speed", status->speed_ratio * 100.0);
            } else {
                ImGui::NewLine(); // its place is kept, so that what is below doesn't move when it comes and goes
            }
            if (status->notice && interface->simulation_device == SIMULATION_DEVICE_GRAPHICS) ImGui::TextWrapped("%s", status->notice);
        }

        if (interface->status.is_valid && interface->simulation->switches != 0) {
            ImGui::SeparatorText("Switches");
            const Simulation* simulation = interface->simulation;
            for (int i = 0; i < interface->scene->shape_count; i++) {
                if (!(simulation->switches >> i & 1)) continue;
                char name[8], label[32];
                elementName(interface->scene, i, name, sizeof(name));
                bool is_closed = (simulation->closed_switches ^ interface->toggled_switches) >> i & 1;
                snprintf(label, sizeof(label), "%s %s###%s", name, is_closed ? "closed" : "open", name);
                if (ImGui::Checkbox(label, &is_closed)) interface->toggled_switches ^= (uint64_t)1 << i;
                ImGui::SetItemTooltip("Closed it conducts, open it doesn't. In 2D a click on it does the same");
                if (isfinite(simulation->switch_times[i])) {
                    ImGui::SameLine();
                    ImGui::TextDisabled("changes at %.4g", simulation->switch_times[i]);
                }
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

        if (interface->can_use_graphics_device) {
            int device = interface->simulation_device;
            if (ImGui::Combo("Device", &device, "Automatic\0Processor\0Graphics card\0")) interface->simulation_device = (SimulationDevice)device;
            ImGui::SetItemTooltip("Where the fields are computed. The graphics card is smoother in big grids");
            if (device == SIMULATION_DEVICE_AUTOMATIC && status->is_valid) {
                ImGui::TextDisabled("Now the %s", status->uses_graphics_device ? "graphics card" : "processor");
                if (status->notice) ImGui::SetItemTooltip("%s", status->notice);
            }
        }

        if (ImGui::TreeNode("Processor")) {
            if (resetButton("Threads", interface->thread_count == interface->default_thread_count)) interface->thread_count = interface->default_thread_count;
            ImGui::SliderInt("Threads", &interface->thread_count, 1, interface->max_thread_count, "%d", ImGuiSliderFlags_AlwaysClamp);
            ImGui::Checkbox("Keep each thread in one core", &interface->pins_threads);
            ImGui::SetItemTooltip("Faster, unless other programs are using the processor");
            ImGui::TreePop();
        }

        ImGui::SeparatorText("View");
        int view_mode = settings->view_mode;
        ImGui::RadioButton("2D", &view_mode, VIEW_MODE_2D);
        ImGui::SameLine();
        ImGui::RadioButton("3D", &view_mode, VIEW_MODE_3D);
        settings->view_mode = (ViewMode)view_mode;
        ImGui::Combo("Show", &wanted_quantity, QUANTITY_NAMES, ARRAY_COUNT(QUANTITY_NAMES));
        ImGui::SetItemTooltip("The magnetic field is out of the plane, and the electric one in it. The amplitude and the average energy\nshow beams, foci and interference without the oscillation. They start when they are chosen.\nThe current is the one of conductors and of moving charges. Work and heat is E * J, what the electric field gives to it: the heat of conductors, and the work on moving charges.\nIt is negative where a charge or a battery gives energy to the field. The field that each charge carries with it doesn't count.\nThe charge is for each unit of area, and in 2D the surfaces of conductors have theirs in a band, for each unit of length");
        if (settings->view_mode == VIEW_MODE_2D) {
            if (ImGui::Checkbox("Energy flow arrows", &interface->flow_arrows_enabled)) interface->field_arrows_enabled = interface->current_arrows_enabled = false;
            ImGui::SetItemTooltip("Where the energy goes, on average, over what is shown.\nTheir length grows like the amplitude of the waves that carry it");
            if (ImGui::Checkbox("Electric field arrows", &interface->field_arrows_enabled)) interface->flow_arrows_enabled = interface->current_arrows_enabled = false;
            ImGui::SetItemTooltip("The one of this moment, over what is shown. Four times stronger is twice as long");
            if (ImGui::Checkbox("Current arrows", &interface->current_arrows_enabled)) interface->flow_arrows_enabled = interface->field_arrows_enabled = false;
            ImGui::SetItemTooltip("Of conductors and of moving charges, at this moment. Four times stronger is twice as long");
        }
        {
            bool has_charges = false;
            for (int i = 0; i < interface->scene->pulse_count; i++) has_charges = has_charges || interface->scene->pulses[i].is_charge;
            bool has_potential = has_charges; // also with the charge that waves move
            for (int i = 0; i < interface->scene->shape_count; i++) has_potential = has_potential || interface->scene->shapes[i].conductivity > 0.0;
            if (has_charges && settings->view_mode == VIEW_MODE_2D) {
                ImGui::Checkbox("Charges", &interface->charges_are_shown);
                ImGui::SetItemTooltip("A dot where each one is: the positive ones red, and the negative ones blue and smaller");
            }
            ImGui::Checkbox("Electric field lines", &settings->field_lines_enabled);
            ImGui::SetItemTooltip("The ones of this moment. They are closer where the field is stronger,\nand only start and end in charges and conductors");
            ImGui::BeginDisabled(!has_potential);
            ImGui::Checkbox("Equipotential lines", &settings->equipotentials_enabled);
            ImGui::SetItemTooltip("Of the electric potential of the charges, without the field of the waves");
            ImGui::EndDisabled();
            bool has_lenses = false;
            for (int i = 0; i < interface->scene->shape_count; i++) has_lenses = has_lenses || interface->scene->shapes[i].type == SHAPE_LENS;
            if (has_lenses) {
                int lens_display = interface->lens_display;
                if (ImGui::Combo("Lenses", &lens_display, "Fill and outline\0Fill\0Outline\0Hidden\0")) interface->lens_display = (LensDisplay)lens_display;
                ImGui::SetItemTooltip("How lenses and conductors are drawn over what is shown. In 3D they only have the outline, without a fill.\nThe editor always shows them");
            }
            if (settings->field_lines_enabled || (settings->equipotentials_enabled && has_potential)) {
                const double min_lines = 1.0, max_lines = 64.0;
                if (resetButton("Line density", interface->lines_per_charge == DEFAULT_LINES_PER_CHARGE)) interface->lines_per_charge = DEFAULT_LINES_PER_CHARGE;
                ImGui::SliderScalar("Line density", ImGuiDataType_Double, &interface->lines_per_charge, &min_lines, &max_lines, "%.0f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
                ImGui::SetItemTooltip("Lines that come out of the strongest charge. There can be more for the others\nto have a whole number, and less if there are many charges");
                if (interface->line_notice) ImGui::TextDisabled("%s", interface->line_notice);
            }
            if (interface->quantity == QUANTITY_POTENTIAL && !has_potential) ImGui::TextDisabled("Without charges there is no potential");
            if ((interface->quantity == QUANTITY_CURRENT || interface->quantity == QUANTITY_WORK) && !has_potential) ImGui::TextDisabled("Without charges or conductors there is no current");
        }
        if (interface->has_flows || interface->quantity == QUANTITY_AVERAGE_AMPLITUDE || interface->quantity == QUANTITY_AVERAGE_ENERGY) {
            double min_time = 0.05, max_time = 20.0;
            if (resetButton("Averaged time", interface->averaging_time == DEFAULT_AVERAGING_TIME)) interface->averaging_time = DEFAULT_AVERAGING_TIME;
            ImGui::SliderScalar("Averaged time", ImGuiDataType_Double, &interface->averaging_time, &min_time, &max_time, "%.2f", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            ImGui::SetItemTooltip("Simulated time that they remember");
            if (ImGui::Button("Average from now")) interface->should_restart_average = true;
        }
        if (settings->view_mode == VIEW_MODE_2D) {
            floatSlider("Zoom", &settings->top_down_view.zoom, 0.2f, 50.0f, "%.2f", 1.0f);
            if (ImGui::Button("Reset view")) settings->top_down_view = {0.0f, 0.0f, 1.0f};
            if (MOVING_SHAPES_ENABLED) {
                ImGui::SameLine();
                ImGui::Checkbox("Drag shapes", &interface->shape_drag_enabled);
                ImGui::SetItemTooltip("With the mouse, while the waves go on. They follow it at up to half of the speed\nof the waves. The scene does not change, and Restart takes them back");
            }
        } else {
            floatSlider("Field height", &interface->height_scale, 0.005f, 1.0f, "%.3f", DEFAULT_HEIGHT_SCALE);
            float degrees = settings->camera.vertical_field_of_view * 180.0f / (float)M_PI;
            if (floatSlider("Field of view", &degrees, 15.0f, 100.0f, "%.0f deg", cameraOrbitAtTime(0.0).vertical_field_of_view * 180.0f / (float)M_PI, 0)) settings->camera.vertical_field_of_view = degrees * (float)M_PI / 180.0f;
            floatSlider("Obstacle height", &interface->solid_height, 0.0f, 0.3f, "%.3f", DEFAULT_SOLID_HEIGHT, 0);
            ImGui::Checkbox("Light", &interface->light_enabled);
            ImGui::SameLine();
            ImGui::Checkbox("Occlusion", &interface->ambient_occlusion_enabled);
            ImGui::SetItemTooltip("Less light where the surroundings are higher");
            ImGui::SameLine();
            ImGui::Checkbox("Orbit", &interface->orbit_enabled);
        }

        ImGui::SeparatorText("Colors");
        ImGui::Combo("Palette", &settings->palette, PALETTE_NAMES, ARRAY_COUNT(PALETTE_NAMES));
        // The magnetic field starts with a fixed one, and the rest with the automatic one
        if (resetButton("Color range", interface->automatic_range || (interface->quantity == QUANTITY_WAVE && settings->amplitude_range == DEFAULT_AMPLITUDE_RANGE))) {
            interface->automatic_range = interface->quantity != QUANTITY_WAVE;
            settings->amplitude_range = interface->automatic_range ? fmaxf(settings->max_amplitude, lowestRange(interface->quantity)) : DEFAULT_AMPLITUDE_RANGE;
        }
        if (ImGui::SliderFloat("Color range", &settings->amplitude_range, 0.001f, interface->quantity == QUANTITY_WAVE || interface->quantity == QUANTITY_AVERAGE_AMPLITUDE ? 5.0f : 1e5f, "%.3g", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp)) interface->automatic_range = false;
        ImGui::SetItemTooltip("Amplitude with the most intense color");
        if (interface->quantity == QUANTITY_CHARGE && settings->view_mode == VIEW_MODE_2D) {
            if (ImGui::SliderFloat("Surface range", &interface->surface_range, 1e-4f, 1e3f, "%.3g", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp)) interface->automatic_range = false;
            ImGui::SetItemTooltip("The same for the charge in the surfaces of conductors, for each unit of length");
        }
        floatSlider("Weak fields", &interface->weak_wave_boost, 1.0f, 100.0f, "x %.3g", 1.0f);
        ImGui::SetItemTooltip("How much stronger they look, to see them next to strong ones.\nx 1 is a linear scale");
        if (ImGui::Checkbox("Automatic range", &interface->automatic_range) && interface->automatic_range) settings->amplitude_range = fmaxf(settings->max_amplitude, lowestRange(interface->quantity));
        ImGui::SetItemTooltip("The strongest value since the scene was opened. It only grows, and Restart keeps it:\nafter a first run, a second one shows from the start how everything grows and decays");
        ImGui::SameLine();
        ImGui::Checkbox("Color bar", &interface->color_bar_enabled);
        if (ImGui::Button("Fit range now")) {
            settings->amplitude_range = fmaxf(settings->max_amplitude, lowestRange(interface->quantity));
            interface->surface_range = 0.0f;
        }
        ImGui::SetItemTooltip("To the strongest value of this moment");

        if (settings->view_mode == VIEW_MODE_2D) {
            ImGui::SeparatorText("Measure");
            for (int i = MEASURE_PROBE; i <= MEASURE_PROFILE; i++) {
                const bool is_active = interface->measure_tool == i;
                if (i > MEASURE_PROBE) ImGui::SameLine();
                if (is_active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
                ImGui::BeginDisabled(i == MEASURE_PROBE && interface->probe_count == MAX_PROBES);
                if (ImGui::Button(i == MEASURE_PROBE ? "Probe" : "Profile")) interface->measure_tool = is_active ? MEASURE_NONE : (MeasureTool)i;
                ImGui::EndDisabled();
                ImGui::SetItemTooltip(i == MEASURE_PROBE ? "Click a point of the view to plot its magnetic field" : "Click the two ends of a line in the view, or drag it, to plot what is shown along it,\nand measure the energy that crosses it");
                if (is_active) ImGui::PopStyleColor();
            }
            for (int type = 0; type < METER_TYPE_COUNT; type++) {
                static const char* const NAMES[METER_TYPE_COUNT] = {"Voltage", "Current", "Charge", "Flux"};
                static const char* const TOOLTIPS[METER_TYPE_COUNT] = {
                    "Click two points of the view, or drag from one to the other, to measure the voltage between them: the integral of\nthe electric field. While the magnetic field changes it also depends on where the line goes",
                    "Click the two ends of a line in the view, or drag it, to measure all the current that crosses it, like across a wire.\nIt is the one of conductors and of moving charges",
                    "Click two corners in the view, or drag a rectangle, to measure all the charge inside, like a plate of a capacitor.\nIts sides can't cross obstacles",
                    "Click two corners in the view, or drag a rectangle, to measure the magnetic flux through it, like the inside of a circuit.\nWhen it changes there is a voltage around it",
                };
                const int i = MEASURE_METER + type;
                const bool is_active = interface->measure_tool == i;
                if (type != METER_CHARGE) ImGui::SameLine();
                if (is_active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
                ImGui::BeginDisabled(interface->meter_count == MAX_METERS);
                if (ImGui::Button(NAMES[type])) interface->measure_tool = is_active ? MEASURE_NONE : (MeasureTool)i;
                ImGui::EndDisabled();
                ImGui::SetItemTooltip("%s", TOOLTIPS[type]);
                if (is_active) ImGui::PopStyleColor();
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(interface->probe_count == 0 && !interface->has_profile && interface->meter_count == 0);
            if (ImGui::Button("Save data")) saves_data = true;
            ImGui::SetItemTooltip("In text files, in the directory captures");
            ImGui::SameLine();
            if (ImGui::Button("Clear")) {
                interface->probe_count = 0;
                interface->probe_samples->count = 0;
                interface->has_profile = false;
                interface->meter_count = 0;
                interface->meter_samples->count = 0;
                interface->compared_meters[0] = interface->compared_meters[1] = -1;
                interface->drag = DRAG_NONE;
            }
            ImGui::EndDisabled();
            if (interface->status.is_valid && interface->simulation->has_conductors) {
                if (ImGui::Checkbox("Power of each element", &interface->powers_are_shown)) interface->power_samples->count = 0;
                ImGui::SetItemTooltip("What each battery gives and what each conductor turns into heat, with their names in the view");
            }
        }
        bool has_free_charges = false;
        for (int i = 0; i < interface->scene->pulse_count; i++) has_free_charges = has_free_charges || (interface->scene->pulses[i].is_charge && interface->scene->pulses[i].motion.free_mass > 0.0);
        if (has_free_charges) {
            ImGui::Checkbox("Statistics of the charges", &interface->statistics_are_shown);
            ImGui::SetItemTooltip("The speeds of the ones that the fields push, where they are in the phase space,\ntheir temperature and where the energy is");
        }
    } else {
        // Properties of the selection
        const SceneItems selected = selectedItems(interface);
        bool references_selected = false;
        for (int i = 0; i < interface->reference_count; i++) {
            references_selected = references_selected || (selected.shapes & interface->references[i].shapes) || (selected.pulses & interface->references[i].pulses);
        }

        // Exact position with respect to the references
        if (interface->reference_count > 0 && (selected.shapes | selected.pulses) && !references_selected) {
            const SceneItems* references = interface->references;
            const AlignmentFrame frame = alignmentFrame(scene, selected), other = alignmentFrame(scene, references[0]);
            const Vector2 position = frame.points[0], a = other.points[0];
            Vector2 new_position = position;
            bool has_changed = false;
            bool turns = interface->alignment_turns && !interface->was_rotated;
            ImGui::PushID("alignment");
            ImGui::SeparatorText("Alignment");
            if (interface->reference_count == 1) {
                const double base = other.axis_count > 0 ? other.axes[0] : 0.0;
                double distance = hypot(position.x - a.x, position.y - a.y);
                double direction = distance > 1e-9 ? remainder(atan2(position.y - a.y, position.x - a.x) * 180.0 / M_PI - base, 360.0) : 0.0;
                has_changed |= numberSlider("Distance", &distance, 0.0, 2.0, 0.0, 5.0, "%.4g");
                const bool direction_has_changed = numberSlider("Direction", &direction, -180.0, 180.0, -360.0, 360.0, "%.4g deg");
                has_changed |= direction_has_changed;
                if (ImGui::IsItemHovered() && other.axis_count > 0) ImGui::SetTooltip("From the axis of 1. Ctrl+click to type a value");
                const double angle = (direction + base) * M_PI / 180.0;
                if (has_changed) new_position = {a.x + distance * cos(angle), a.y + distance * sin(angle)};
                if (!frame.is_mirror && !other.is_mirror) {
                    if (ImGui::Button("Same center")) {
                        new_position = a;
                        has_changed = true;
                    }
                    ImGui::SameLine();
                }
                if (frame.point_count > 1 || other.point_count > 1) {
                    if (ImGui::Button(frame.point_count > 1 && other.point_count > 1 ? "Same focus" : "At the focus")) {
                        const Vector2 from = frame.points[frame.point_count > 1 ? 1 : 0], to = other.points[other.point_count > 1 ? 1 : 0];
                        new_position = {position.x + to.x - from.x, position.y + to.y - from.y};
                        has_changed = true;
                    }
                    ImGui::SameLine();
                }
                double axis_angle;
                if (other.axis_count > 0 && ImGui::Button("On its axis")) alignmentShareAxis(scene, selected, references[0], turns, INFINITY, &axis_angle);
                if (other.axis_count == 0) ImGui::NewLine();
                if (has_changed) sceneTranslateItems(scene, selected, {new_position.x - position.x, new_position.y - position.y});
                if (frame.axis_count > 0 && other.axis_count > 0) {
                    const bool was_checked = ImGui::Checkbox("Turn to be parallel", &turns);
                    ImGui::SetItemTooltip("When it is on an axis of 1");
                    if (was_checked) {
                        interface->alignment_turns = turns;
                        interface->was_rotated = false;
                    }
                    // Only if it is already on an axis
                    if (turns && (was_checked || direction_has_changed)) alignmentShareAxis(scene, selected, references[0], true, 1e-9, &axis_angle);
                }
            } else {
                const Vector2 b = alignmentFrame(scene, references[1]).points[0];
                const double reference_distance = hypot(b.x - a.x, b.y - a.y);
                double distances[2] = {fmax(hypot(position.x - a.x, position.y - a.y), 1e-6), fmax(hypot(position.x - b.x, position.y - b.y), 1e-6)};
                if (reference_distance < 1e-6) {
                    ImGui::TextDisabled("1 and 2 are in the same place");
                } else {
                    double angle = fmax(alignmentAngle(a, b, position), 1.0), proportion = distances[0] / distances[1];
                    const bool is_left = (b.x - a.x) * (position.y - a.y) - (b.y - a.y) * (position.x - a.x) >= 0.0;
                    has_changed |= numberSlider("Angle", &angle, 1.0, 180.0, 1.0, 180.0, "%.4g deg");
                    for (int i = 0; i < 2; i++) {
                        // With the same angle, the other distance has up to two solutions
                        if (!numberSlider(i == 0 ? "Distance to 1" : "Distance to 2", &distances[i], 0.01, 2.0, 0.001, 5.0, "%.4g")) continue;
                        const double cosine = cos(angle * M_PI / 180.0), sine = sin(angle * M_PI / 180.0);
                        distances[i] = fmin(distances[i], cosine > 0.0 ? reference_distance / sine : reference_distance);
                        const double middle = distances[i] * cosine;
                        const double half = sqrt(fmax(reference_distance * reference_distance - distances[i] * distances[i] * sine * sine, 0.0));
                        const bool is_low = middle - half > 0.0 && fabs(middle - half - distances[1 - i]) < fabs(middle + half - distances[1 - i]);
                        distances[1 - i] = fmax(is_low ? middle - half : middle + half, 1e-6);
                        proportion = distances[0] / distances[1];
                        has_changed = true;
                    }
                    if (ImGui::Button("Same distance")) {
                        proportion = 1.0;
                        has_changed = true;
                    }
                    if (has_changed) {
                        new_position = alignmentPosition(a, b, angle, proportion, is_left);
                        sceneTranslateItems(scene, selected, {new_position.x - position.x, new_position.y - position.y});
                    }
                    if (frame.axis_count > 0) {
                        if (ImGui::Checkbox("Face halfway between them", &turns)) {
                            interface->alignment_turns = turns;
                            interface->was_rotated = false;
                            has_changed = true;
                        }
                        ImGui::SetItemTooltip("A flat side or a mirror sends the waves from one to the other");
                        if (has_changed && turns) alignmentFace(scene, selected, a, b);
                    }
                }
            }
            // Around its first point, that stays in its place
            if (frame.axis_count > 0) {
                const AlignmentFrame current = alignmentFrame(scene, selected);
                const bool has_two = interface->reference_count == 2;
                const double base = has_two ? alignmentMiddleAngle(a, alignmentFrame(scene, references[1]).points[0], current.points[0]) : other.axis_count > 0 ? other.axes[0] : 0.0;
                double rotation = remainder(current.axes[has_two ? current.facing_axis : 0] - base, 360.0);
                const double previous = rotation;
                if (numberSlider("Rotation", &rotation, -180.0, 180.0, -360.0, 360.0, "%.4g deg")) {
                    sceneRotateAndScaleItems(scene, selected, current.points[0], rotation - previous, 1.0);
                    interface->was_rotated = true;
                }
                ImGui::SetItemTooltip("%s. Ctrl+click to type a value", has_two ? "At 0 it faces halfway between 1 and 2" : other.axis_count > 0 ? "From the axis of 1" : "From horizontal");
            }
            ImGui::PopID();
        }

        // Copies along a line or in rows. Everything here keeps the center of the set, except moving it
        if ((interface->selection == SELECTION_SHAPE || interface->selection == SELECTION_PULSE) && sceneGetRepeater(scene, selected).count > 1) {
            Repeater repeater = sceneGetRepeater(scene, selected);
            ImGui::PushID("repeater");
            ImGui::SeparatorText("Repeater");
            const Vector2 previous_center = alignmentFrame(scene, selected).points[0];
            // Without the rounding errors around zero, that are ugly to read
            Vector2 center = {fabs(previous_center.x) < 1e-12 ? 0.0 : previous_center.x, fabs(previous_center.y) < 1e-12 ? 0.0 : previous_center.y};
            if (pointSlider("Center", &center.x)) sceneTranslateItems(scene, selected, {center.x - previous_center.x, center.y - previous_center.y});
            double count = (double)repeater.count, distance = hypot(repeater.step.x, repeater.step.y);
            double direction = atan2(repeater.step.y, repeater.step.x) * 180.0 / M_PI;
            const bool has_rows = repeater.row_count > 1;
            bool has_changed = numberSlider(has_rows ? "In each row" : "Copies", &count, 2.0, 20.0, 2.0, has_rows ? MAX_COPIES / (int)repeater.row_count : MAX_COPIES, "%.0f");
            has_changed |= numberSlider("Distance", &distance, 0.01, 1.0, 0.001, 5.0, "%.4g");
            ImGui::SetItemTooltip("Between the centers of two copies. Ctrl+click to type a value");
            has_changed |= numberSlider("Direction", &direction, -180.0, 180.0, -360.0, 360.0, "%.4g deg");
            if (has_changed) {
                repeater.count = (int64_t)round(count);
                repeaterSetStep(&repeater, {distance * cos(direction * M_PI / 180.0), distance * sin(direction * M_PI / 180.0)});
            }
            {
                const char* const names[] = {"Line", "Grid", "Triangular", "Honeycomb", "Kagome"}; // the others by RepeaterPattern
                int choice = has_rows ? (int)repeater.pattern + 1 : 0;
                if (ImGui::Combo("Pattern", &choice, names, (int)ARRAY_COUNT(names))) {
                    has_changed = true;
                    if (choice == 0) {
                        repeater.row_count = repeater.pattern = 0;
                        repeater.row_step = {};
                    } else {
                        repeater.pattern = choice - 1;
                        if (repeater.count > 50 && !has_rows) repeater.count = 50;
                        if (!has_rows) repeater.row_count = repeater.count;
                        repeater.row_step = repeaterRegularRowStep(&repeater);
                    }
                }
                ImGui::SetItemTooltip("Choosing one makes it regular");
            }
            if (repeater.row_count > 1) {
                double row_count = (double)repeater.row_count, row_distance = hypot(repeater.row_step.x, repeater.row_step.y);
                const double line = atan2(repeater.step.y, repeater.step.x);
                double row_angle = remainder(atan2(repeater.row_step.y, repeater.row_step.x) - line, 2.0 * M_PI) * 180.0 / M_PI;
                bool changes_rows = numberSlider("Rows", &row_count, 2.0, 20.0, 2.0, MAX_COPIES / (int)repeater.count, "%.0f");
                changes_rows |= numberSlider("Row distance", &row_distance, 0.01, 1.0, 0.001, 5.0, "%.4g");
                ImGui::SetItemTooltip("From each row to the next one. Changing \"Distance\" changes this too");
                changes_rows |= numberSlider("Row angle", &row_angle, -180.0, 180.0, -360.0, 360.0, "%.4g deg");
                ImGui::SetItemTooltip("From the direction of the rows to the next one. At 90 the pattern is straight");
                if (changes_rows) {
                    has_changed = true;
                    const double angle = line + row_angle * M_PI / 180.0;
                    repeater.row_count = (int64_t)round(row_count);
                    repeater.row_step = {row_distance * cos(angle), row_distance * sin(angle)};
                }
            }
            double percentage = 100.0 * repeater.disorder;
            if (numberSlider("Disorder", &percentage, 0.0, 50.0, 0.0, 100.0, "%.3g%%", 0, 0.0)) {
                has_changed = true;
                repeater.disorder = 0.01 * percentage;
            }
            ImGui::SetItemTooltip("Each copy moves at random up to this part of the distance. The first one stays in its place");
            if (repeater.disorder > 0.0) {
                if (ImGui::Button("Shuffle")) {
                    has_changed = true;
                    repeater.seed = (repeater.seed + 1) % 1000000;
                }
                ImGui::SetItemTooltip("Other random places");
                ImGui::SameLine();
            }
            if (repeater.row_count > 1 || repeater.disorder > 0.0) ImGui::TextDisabled("%d copies", repeaterCopyCount(&repeater));
            if (has_changed) sceneSetRepeater(scene, selected, repeater);
            if (ImGui::Button("Stop repeating")) sceneSetRepeater(scene, selected, {{0.0, 0.0}, 1});
            ImGui::SetItemTooltip("Leaves only one, in the center");
            ImGui::SameLine();
            if (ImGui::Button("Separate")) wants_separate = true;
            ImGui::SetItemTooltip("Turns every copy into an independent object");
            ImGui::PopID();
        }

        if (interface->selection == SELECTION_PULSE) {
            Pulse* pulse = &scene->pulses[interface->selected_index];
            const bool is_beam = pulse->angular_frequency > 0.0, is_charge = pulse->is_charge;
            ImGui::SeparatorText(is_charge ? "Selected charge" : is_beam ? "Selected beam" : "Selected pulse");
            pointSlider("Center", &pulse->center.x);
            numberSlider("Radius", &pulse->radius, 0.005, 0.5, 0.005, 5.0, "%.4g", 0, is_charge ? NEW_CHARGE_RADIUS : is_beam ? NEW_BEAM_RADIUS : NEW_PULSE_RADIUS);
            if (is_beam) ImGui::SetItemTooltip("At its center. The narrower it is, the more it spreads");
            if (is_charge) {
                ImGui::SetItemTooltip("It is not a point. It hardly sends waves shorter than this");
                numberSlider("Charge", &pulse->height, -1.0, 1.0, -100.0, 100.0, "%.3g", 0, NEW_CHARGE);
                ImGui::SetItemTooltip("Moving, it makes a magnetic field out of the plane. At rest it only has an electric field");
                const double cells = 0.5 * pulse->radius * interface->status.cells_per_side;
                if (interface->status.cells_per_side > 0 && cells < 3.0) ImGui::TextDisabled("Its radius is only %.1f cells", cells);
            } else numberSlider("Strength", &pulse->height, -2.0, 2.0, -100.0, 100.0, "%.3g", 0, 1.0);
            if (is_beam) {
                numberSlider("Direction##beam", &pulse->direction, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0);
                double wavelength = 2.0 * M_PI * scene->wave_speed / pulse->angular_frequency;
                if (numberSlider("Wavelength", &wavelength, 0.02, 0.5, 0.001, 10.0, "%.4g", ImGuiSliderFlags_Logarithmic, NEW_WAVELENGTH)) pulse->angular_frequency = 2.0 * M_PI * scene->wave_speed / wavelength;
                ImGui::SetItemTooltip("Outside of the lenses. The frequency is what stays the same if the speed of light changes");
                numberSlider("Frequency##beam", &pulse->angular_frequency, 10.0, 300.0, 1e-3, 1e6, "%.4g", ImGuiSliderFlags_Logarithmic, 2.0 * M_PI * scene->wave_speed / NEW_WAVELENGTH);
                ImGui::SetItemTooltip("Angular frequency, like the one of the boundaries");
                const double sine = wavelength / (M_PI * pulse->radius), cells = 0.5 * wavelength * interface->status.cells_per_side;
                const double wave_number = 2.0 * M_PI / wavelength, max_focus = beamMaxFocusDistance(pulse->radius, wave_number);
                bool converges = pulse->focus_distance > 0.0;
                if (ImGui::Checkbox("Converges", &converges)) pulse->focus_distance = converges ? fmin(0.6, 0.7 * max_focus) : 0.0;
                ImGui::SetItemTooltip("Like after a lens, until it is narrowest at some distance");
                if (converges) {
                    numberSlider("Focus distance", &pulse->focus_distance, 0.05, 2.0, 0.01, 100.0, "%.4g", 0, fmin(0.6, 0.7 * max_focus));
                    ImGui::SetItemTooltip("From its center to where it is narrowest. In the view, drag the circle on its axis");
                    ImGui::TextDisabled("Radius at the focus: %.3g", beamFocusRadius(pulse->radius, pulse->focus_distance, wave_number));
                    if (pulse->focus_distance > max_focus) ImGui::TextDisabled("It can't converge further than %.3g.\nA wider beam or shorter waves can", max_focus);
                } else if (sine < 0.5) ImGui::TextDisabled("Spreads %.1f deg to each side", atan(sine) * 180.0 / M_PI);
                else ImGui::TextDisabled("Too narrow for its wavelength to be a beam");
                if (interface->status.cells_per_side > 0 && cells < 8.0) ImGui::TextDisabled("Only %.1f cells per wavelength", cells);
            }
            if (ImGui::Button("Duplicate")) wants_duplicate = true;
            ImGui::SameLine();
            if (ImGui::Button("Delete")) wants_delete = true;
            if (is_charge) motionSliders(scene, selectedItems(interface));
        } else if (interface->selection == SELECTION_SHAPE) {
            const int shape_index = interface->selected_index;
            Shape* shape = &scene->shapes[shape_index];
            ImGui::PushID("shape");
            ImGui::SeparatorText("Selected shape");
            const uint64_t shape_bit = (uint64_t)1 << shape_index;
            shapeTypeButtons(scene, shape_bit);
            int common_condition = commonCondition(scene, shape_bit);
            const bool is_lens = shape->type == SHAPE_LENS;
            if (is_lens) {
                lensSliders(scene, shape_bit);
            } else if (boundaryCombo("Boundary", scene, &common_condition, false)) {
                setCondition(scene, shape_bit, common_condition);
            }
            bool has_custom_curves = false;
            for (int i = 0; i < shape->curve_count; i++) has_custom_curves = has_custom_curves || scene->curves[shape->first_curve + i].type == CURVE_CUSTOM;
            if (shape->form == FORM_FREE && !sceneIsEllipse(scene, shape_index) && !has_custom_curves) {
                // The others have it with their sizes. Copies are rotated each one in its place
                const Repeater repeater = shape->repeater;
                shape->repeater = {{0.0, 0.0}, 1};
                const double previous = alignmentOrientation(scene, {shape_bit, 0});
                double rotation = previous;
                if (numberSlider("Rotation##shape", &rotation, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0)) {
                    Vector2 low, high;
                    sceneItemsBounds(scene, {shape_bit, 0}, &low, &high, previous);
                    const double x = 0.5 * (low.x + high.x), y = 0.5 * (low.y + high.y), c = cos(previous * M_PI / 180.0), d = sin(previous * M_PI / 180.0);
                    sceneRotateCopies(scene, shape_index, {c * x - d * y, d * x + c * y}, rotation - previous);
                }
                shape->repeater = repeater;
            }
            if (ImGui::Button("Duplicate")) wants_duplicate = true;
            ImGui::SameLine();
            if (ImGui::Button("Delete")) wants_delete = true;

            const double previous_orientation = alignmentOrientation(scene, {shape_bit, 0});
            const ShapeForm previous_form = shape->form;
            const bool is_grating = shape->form == FORM_GRATING, has_fixed_sides = shape->form == FORM_RECTANGLE || shape->form == FORM_MIRROR || shape->form == FORM_BICONVEX || is_grating;
            if (shape->form == FORM_RECTANGLE) {
                Rectangle rectangle = sceneGetRectangle(scene, shape_index);
                ImGui::SeparatorText("Rectangle");
                bool has_changed = pointSlider("Center", &rectangle.center.x);
                has_changed |= numberSlider("Width", &rectangle.width, 0.01, 2.0, 0.005, 10.0, "%.4g");
                has_changed |= numberSlider("Height", &rectangle.height, 0.01, 2.0, 0.005, 10.0, "%.4g");
                has_changed |= numberSlider("Rotation", &rectangle.rotation, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0);
                if (has_changed) sceneSetRectangle(scene, shape_index, rectangle);
            } else if (shape->form == FORM_MIRROR) {
                // It can't be deeper than two times its width
                Mirror mirror = sceneGetMirror(scene, shape_index);
                ImGui::SeparatorText("Mirror");
                bool has_changed = pointSlider("Vertex", &mirror.vertex.x);
                has_changed |= numberSlider("Focal distance", &mirror.focus, 0.01, 2.0, mirror.width / 32.0, 100.0, "%.4g");
                ImGui::SetItemTooltip("From the vertex. The focus stays when the width changes");
                has_changed |= numberSlider("Width", &mirror.width, 0.01, 2.0, 0.01, fmin(32.0 * mirror.focus, 10.0), "%.4g");
                has_changed |= numberSlider("Thickness", &mirror.thickness, 0.01, 0.5, 0.005, 5.0, "%.4g");
                has_changed |= numberSlider("Rotation", &mirror.rotation, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0);
                if (has_changed) sceneSetMirror(scene, shape_index, mirror);
            } else if (shape->form == FORM_BICONVEX) {
                Biconvex biconvex = sceneGetBiconvex(scene, shape_index);
                ImGui::SeparatorText("Biconvex");
                bool has_changed = pointSlider("Center", &biconvex.center.x);
                has_changed |= numberSlider("Height", &biconvex.height, 0.01, 2.0, fmax(biconvex.thickness, 0.01), 10.0, "%.4g");
                has_changed |= numberSlider("Thickness", &biconvex.thickness, 0.005, fmin(biconvex.height, 1.0), 0.005, biconvex.height, "%.4g");
                has_changed |= numberSlider("Rotation", &biconvex.rotation, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0);
                if (has_changed) sceneSetBiconvex(scene, shape_index, biconvex);
                if (is_lens) {
                    const double focus = sceneFocalDistance(scene, shape_index);
                    if (isinf(focus)) ImGui::TextDisabled("Without focus");
                    else ImGui::Text("Focus at %.4g from the center%s", fabs(focus), focus < 0.0 ? ", diverging" : "");
                    ImGui::SetItemTooltip("For waves much shorter than the lens, close to its axis");
                }
            } else if (is_grating) {
                // Each size is limited by the others, so that there is always something between the slits
                Grating grating = sceneGetGrating(scene, shape_index);
                const double min_wall = 0.005;
                if (grating.slit_count > 1) interface->slit_spacing = grating.spacing;
                ImGui::SeparatorText("Grating");
                bool has_changed = pointSlider("Center", &grating.center.x);
                const double free_length = grating.length - 2.0 * min_wall;
                if (grating.slit_count == 1) {
                    if (interface->slit_spacing > 0.0) grating.spacing = interface->slit_spacing;
                    grating.spacing = fmax(fmin(grating.spacing, free_length - grating.slit_width), grating.slit_width + min_wall);
                }
                const int space = (shape->curve_count + MAX_CURVES - scene->curve_count) / 4 - 1;
                double count = grating.slit_count, max_count = fmin(1.0 + floor((free_length - grating.slit_width) / grating.spacing + 1e-9), fmin(space, MAX_SLITS));
                max_count = fmax(max_count, count);
                if (numberSlider("Slits", &count, 1.0, fmin(max_count, 20.0), 1.0, max_count, "%.0f")) {
                    grating.slit_count = (int)round(count);
                    has_changed = true;
                }
                ImGui::SetItemTooltip("The ones that fit in its length. With less spacing there is place for more");
                double max_width = free_length - (grating.slit_count - 1) * grating.spacing;
                if (grating.slit_count > 1) max_width = fmin(max_width, grating.spacing - min_wall);
                has_changed |= numberSlider("Slit width", &grating.slit_width, 0.005, fmin(max_width, 0.5), 0.005, fmax(max_width, 0.005), "%.4g");
                if (grating.slit_count > 1) {
                    const double max_spacing = (free_length - grating.slit_width) / (grating.slit_count - 1), min_spacing = grating.slit_width + min_wall;
                    has_changed |= numberSlider("Slit spacing", &grating.spacing, min_spacing, fmax(max_spacing, min_spacing), min_spacing, fmax(max_spacing, min_spacing), "%.4g");
                    ImGui::SetItemTooltip("Between the centers of two slits");
                }
                const double min_length = gratingMinLength(&grating) + 2.0 * min_wall;
                has_changed |= numberSlider("Length", &grating.length, min_length, fmax(min_length, 2.5), min_length, 10.0, "%.4g");
                ImGui::SetItemTooltip("From end to end. The first and the last wall cover what the slits leave");
                has_changed |= numberSlider("Thickness", &grating.thickness, 0.01, 0.5, 0.005, 5.0, "%.4g");
                has_changed |= numberSlider("Rotation", &grating.rotation, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0);
                if (has_changed) sceneSetGrating(scene, shape_index, grating);
                const double narrowest = fmin(fmin(grating.slit_width, grating.thickness), grating.slit_count > 1 ? grating.spacing - grating.slit_width : INFINITY);
                const double cells = 0.5 * narrowest * interface->status.cells_per_side;
                if (interface->status.cells_per_side > 0 && cells < 4.0) ImGui::TextDisabled("Only %.1f cells in the narrowest part", cells);
            }
            if (is_grating) {
                if (ImGui::Button("Separate the walls")) wants_walls = true;
                ImGui::SetItemTooltip("Each one will be a rectangle, to change it on its own");
            } else if (has_fixed_sides) {
                if (ImGui::Button("Turn into free lines")) sceneFreeForm(scene, shape_index);
                ImGui::SetItemTooltip("To move each corner on its own, bend the sides or add points");
            } else if (shape->form == FORM_FREE && sceneIsMirror(scene, shape_index)) {
                if (ImGui::Button("Turn into a mirror")) shape->form = FORM_MIRROR;
                ImGui::SetItemTooltip("To keep its shape when it is edited");
            }

            if (shape->form == FORM_CIRCLE) {
                double* p = scene->curves[shape->first_curve].parameters;
                interface->selected_curve = 0;
                ImGui::SeparatorText("Circle");
                pointSlider("Center", p);
                if (numberSlider("Radius", &p[2], 0.005, 1.0, 0.001, 5.0, "%.4g")) p[3] = p[2];
                if (ImGui::Button("Turn into an ellipse")) shape->form = FORM_FREE;
                ImGui::SetItemTooltip("To change each radius on its own or add points");
            } else {
                if (interface->selected_curve >= shape->curve_count) interface->selected_curve = shape->curve_count - 1;
                ImGui::SeparatorText(has_fixed_sides ? "Side" : "Curve");
                ImGui::SetNextItemWidth(130.0f);
                int curve_number = interface->selected_curve + 1;
                if (ImGui::InputInt("##number", &curve_number)) {
                    interface->selected_curve = (curve_number - 1 + shape->curve_count) % shape->curve_count;
                }
                ImGui::SameLine();
                ImGui::Text("of %d", shape->curve_count);

                const int curve_index = interface->selected_curve;
                Curve* curve = &scene->curves[shape->first_curve + curve_index];
                if (!has_fixed_sides && ImGui::BeginCombo("Type", CURVE_TYPE_NAMES[curve->type])) {
                    // Any curve can be turned into the ones with free ends
                    for (int i = CURVE_LINE; i <= CURVE_CUBIC_BEZIER; i++) {
                        if (!ImGui::Selectable(CURVE_TYPE_NAMES[i], (int)curve->type == i) || (int)curve->type == i) continue;
                        sceneFreeForm(scene, shape_index);
                        *curve = curveApproximate(curve, (CurveType)i, curve->t_start, curve->t_end);
                    }
                    ImGui::EndCombo();
                }
                if (!is_lens) boundaryCombo("Boundary##curve", scene, &curve->boundary_condition, false);

                bool has_changed = false;
                if (has_fixed_sides) {
                    // Its sides only change together
                } else if (curveHasFreeEnds(curve)) {
                    for (int i = 0; i < curvePointCount(curve); i++) {
                        char label[32];
                        bool is_end = i == 0 || i == curvePointCount(curve) - 1;
                        snprintf(label, sizeof(label), i == 0 ? "Start" : is_end ? "End" : "Control %d", i);
                        has_changed |= pointSlider(label, &curve->parameters[2 * i]);
                    }
                } else if (curve->type == CURVE_ELLIPSE) {
                    has_changed |= pointSlider("Center", curve->parameters);
                    has_changed |= numberSlider("Radius x", &curve->parameters[2], 0.005, 1.0, 0.001, 5.0, "%.4g");
                    has_changed |= numberSlider("Radius y", &curve->parameters[3], 0.005, 1.0, 0.001, 5.0, "%.4g");
                    has_changed |= numberSlider("Rotation", &curve->parameters[4], -180.0, 180.0, -360.0, 360.0, "%.4g deg");
                    has_changed |= numberSlider("Start angle", &curve->t_start, -360.0, 360.0, curve->t_end - 360.0, curve->t_end + 360.0, "%.4g deg");
                    has_changed |= numberSlider("End angle", &curve->t_end, -360.0, 360.0, curve->t_start - 360.0, curve->t_start + 360.0, "%.4g deg");
                    if (sceneIsEllipse(scene, shape_index) && ImGui::Button("Turn into a circle")) sceneTurnIntoCircle(scene, shape_index);
                } else if (curve->type == CURVE_PARABOLA) {
                    has_changed |= pointSlider("Vertex", curve->parameters);
                    has_changed |= numberSlider("Curvature", &curve->parameters[2], -10.0, 10.0, -50.0, 50.0, "%.4g");
                    has_changed |= numberSlider("Rotation", &curve->parameters[3], -180.0, 180.0, -360.0, 360.0, "%.4g deg");
                    has_changed |= numberSlider("Start x", &curve->t_start, -1.0, 1.0, -3.0, 3.0, "%.4g");
                    has_changed |= numberSlider("End x", &curve->t_end, -1.0, 1.0, -3.0, 3.0, "%.4g");
                }
                if (has_changed) sceneJoinCurves(scene, shape_index, curve_index);

                if (!has_fixed_sides) {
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
                }

                // Arcs can't be stretched to reach their neighbors
                Vector2 end = curveEvaluate(&scene->curves[shape->first_curve + interface->selected_curve], scene->curves[shape->first_curve + interface->selected_curve].t_end);
                const Curve* next = &scene->curves[shape->first_curve + shapeNextCurve(shape, interface->selected_curve)];
                Vector2 next_start = curveEvaluate(next, next->t_start);
                if (hypot(end.x - next_start.x, end.y - next_start.y) > 1e-6 && scene->curve_count < MAX_CURVES) {
                    if (ImGui::Button("Close the gap with a line")) {
                        Curve line = curveLine(end, next_start);
                        line.boundary_condition = scene->curves[shape->first_curve + interface->selected_curve].boundary_condition;
                        sceneInsertCurve(scene, shape_index, interface->selected_curve + 1, line);
                    }
                }
            }
            // With the sliders it also turns with the shape
            const double rotation = shape->form == previous_form ? remainder(alignmentOrientation(scene, {shape_bit, 0}) - previous_orientation, 360.0) : 0.0;
            if (rotation != 0.0 && shape->repeater.count <= 1 && !motionIsStill(&shape->motion)) {
                Motion* motion = &shape->motion;
                const double c = cos(rotation * M_PI / 180.0), d = sin(rotation * M_PI / 180.0);
                motion->velocity = {c * motion->velocity.x - d * motion->velocity.y, d * motion->velocity.x + c * motion->velocity.y};
                motion->center_offset = {c * motion->center_offset.x - d * motion->center_offset.y, d * motion->center_offset.x + c * motion->center_offset.y};
            }
            motionSliders(scene, {shape_bit, 0});
            ImGui::PopID();
        }

        if (interface->selection == SELECTION_GROUP) {
            const SceneItems group = interface->group;
            const int shape_count = __builtin_popcountll(group.shapes), pulse_count = __builtin_popcountll(group.pulses);
            ImGui::PushID("group");
            ImGui::SeparatorText("Selected group");
            ImGui::Text("%d shape%s, %d pulse%s", shape_count, shape_count == 1 ? "" : "s", pulse_count, pulse_count == 1 ? "" : "s");
            if (shape_count > 0) {
                shapeTypeButtons(scene, group.shapes);
                int condition = commonCondition(scene, group.shapes);
                bool has_solids = false, has_lenses = false;
                for (int i = 0; i < scene->shape_count; i++) {
                    has_solids = has_solids || ((group.shapes >> i & 1) && scene->shapes[i].type != SHAPE_LENS);
                    has_lenses = has_lenses || ((group.shapes >> i & 1) && scene->shapes[i].type == SHAPE_LENS);
                }
                if (has_solids && boundaryCombo("Boundary", scene, &condition, false)) setCondition(scene, group.shapes, condition);
                if (has_lenses) lensSliders(scene, group.shapes);
            }
            if (ImGui::Button("Copy")) wants_copy = true;
            ImGui::SameLine();
            if (ImGui::Button("Duplicate")) wants_duplicate = true;
            ImGui::SameLine();
            if (ImGui::Button("Delete")) wants_delete = true;
            motionSliders(scene, group);
            ImGui::PopID();
        }

        ImGui::SeparatorText("Medium");
        {
            uint64_t dielectrics = 0;
            for (int i = 0; i < scene->shape_count; i++) dielectrics |= (uint64_t)lensIsDielectric(scene, &scene->shapes[i]) << i;
            if (numberSlider("Speed of light", &scene->wave_speed, 0.1, 10.0, 0.01, 100.0, "%.3g", ImGuiSliderFlags_Logarithmic, 1.0)) {
                for (int i = 0; i < scene->shape_count; i++) if (dielectrics >> i & 1) setDielectric(scene, &scene->shapes[i]);
            }
        }
        numberSlider("Damping", &scene->damping, 0.0, 5.0, 0.0, 100.0, "%.3g", 0, 0.0);
        {
            bool is_relativistic = scene->charges_are_relativistic != 0;
            if (ImGui::Checkbox("Relativistic charges", &is_relativistic)) scene->charges_are_relativistic = is_relativistic;
            ImGui::SetItemTooltip("The dynamic charges get heavier as they get close to the speed of light, and never reach it.\nWithout it they follow Newton and can be faster");
            bool has_free_charges = false;
            for (int i = 0; i < scene->pulse_count; i++) has_free_charges = has_free_charges || (scene->pulses[i].is_charge && scene->pulses[i].motion.free_mass > 0.0);
            if (has_free_charges) {
                double core = scene->collision_core == 0.0 ? 1.0 : scene->collision_core;
                if (numberSlider("Collision core", &core, MIN_COLLISION_CORE, 1.0, MIN_COLLISION_CORE, 1.0, "x %.3g", ImGuiSliderFlags_Logarithmic, 1.0)) scene->collision_core = core == 1.0 ? 0.0 : core;
                ImGui::SetItemTooltip("The dynamic charges are wide and collide softly. With less than 1 they attract and repel each other\nas if their radius was this part of it, and the collisions are harder. Their waves don't change.\nClose to the speed of light the force between them is not exact");
            }
        }

        {
            bool has_conductors = false, has_charges = false, starts_unscreened = scene->conductors_start_unscreened != 0;
            for (int i = 0; i < scene->shape_count; i++) has_conductors = has_conductors || scene->shapes[i].conductivity > 0.0;
            for (int i = 0; i < scene->pulse_count; i++) has_charges = has_charges || scene->pulses[i].is_charge;
            if (has_conductors && has_charges) {
                if (ImGui::Checkbox("Conductors start without charge", &starts_unscreened)) scene->conductors_start_unscreened = starts_unscreened;
                ImGui::SetItemTooltip("The field of the charges is inside of the lenses that conduct at the start, and their own charge begins to move then.\nWithout it, it is already in the surface and nothing moves until the charges do");
            }
        }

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
            ImGui::SetItemTooltip("Conductor: a perfect one, without electric field along it (Neumann, of the magnetic field).\nFixed field: the magnetic field has a given value there, and with 0 it is a perfect magnetic\nconductor (Dirichlet)");
            if (condition->type == BOUNDARY_DIRICHLET || condition->type == BOUNDARY_NEUMANN) {
                ImGui::TextDisabled(condition->type == BOUNDARY_DIRICHLET ? "Value of the magnetic field:" : "Slope of the magnetic field towards the wall:");
                numberSlider("Offset", &condition->offset, -2.0, 2.0, -100.0, 100.0, "%.3g", 0, 0.0);
                numberSlider("Amplitude", &condition->amplitude, 0.0, 2.0, 0.0, 100.0, "%.3g", 0, 0.0);
                numberSlider("Frequency", &condition->angular_frequency, 0.0, 100.0, 0.0, 1000.0, "%.4g rad/s", 0, 0.0);
                numberSlider("Phase", &condition->phase, -180.0, 180.0, -360.0, 360.0, "%.4g deg", 0, 0.0);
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
            const char* const type_names[] = {"Obstacle", "Inside out", "Lens"}; // by ShapeType
            const char* type_name = type_names[shape->type];
            const char* const form_names[] = {"", "rectangle", "circle", "mirror", "biconvex", "grating"}; // by ShapeForm
            if (shape->form != FORM_FREE) snprintf(label, sizeof(label), "%d  %s, %s", i + 1, type_name, form_names[shape->form]);
            else snprintf(label, sizeof(label), "%d  %s, %d curve%s", i + 1, type_name, shape->curve_count, shape->curve_count == 1 ? "" : "s");
            const size_t length = strlen(label);
            if (shape->repeater.count > 1) snprintf(label + length, sizeof(label) - length, ", x%d", repeaterCopyCount(&shape->repeater));
            if (!motionIsStill(&shape->motion)) snprintf(label + strlen(label), sizeof(label) - strlen(label), shape->motion.free_density > 0.0 ? ", pushed" : ", moves");
            if (ImGui::Selectable(label, selectedItems(interface).shapes >> i & 1)) {
                if (io->KeyCtrl) toggleItem(interface, SELECTION_SHAPE, i);
                else selectItems(interface, {(uint64_t)1 << i, 0});
            }
        }

        ImGui::SeparatorText("Pulses, beams and charges");
        if (scene->pulse_count == 0) ImGui::TextDisabled("None");
        for (int i = 0; i < scene->pulse_count; i++) {
            char label[64];
            const int copy_count = repeaterCopyCount(&scene->pulses[i].repeater);
            const char* const name = scene->pulses[i].is_charge ? "Charge" : scene->pulses[i].angular_frequency > 0.0 ? "Beam" : "Pulse";
            snprintf(label, sizeof(label), copy_count > 1 ? "%s %d, x%d" : "%s %d", name, i + 1, copy_count);
            if (ImGui::Selectable(label, selectedItems(interface).pulses >> i & 1)) {
                if (io->KeyCtrl) toggleItem(interface, SELECTION_PULSE, i);
                else selectItems(interface, {0, (uint64_t)1 << i});
            }
        }

        ImGui::Spacing();
    }
    ImGui::PopItemWidth();
    ImGui::EndChild();
    ImGui::End();

    // Solid shapes can't be periodic
    int new_condition = interface->selected_condition;
    for (int i = 0; i < scene->boundary_condition_count; i++) {
        if (new_condition >= 0 && scene->boundary_conditions[new_condition].type != BOUNDARY_PERIODIC) break;
        new_condition = i;
    }
    const bool can_add_shape = scene->shape_count < MAX_SHAPES && scene->curve_count + 4 <= MAX_CURVES && new_condition >= 0
        && scene->boundary_conditions[new_condition].type != BOUNDARY_PERIODIC;
    const bool can_add_pulse = scene->pulse_count < MAX_PULSES, can_add_grating = can_add_shape && scene->curve_count + 4 * (NEW_SLITS + 1) <= MAX_CURVES;

    // Tools of the editor, in a strip over the view
    const float toolbar_height = interface->is_editing ? 46.0f : 0.0f;
    if (interface->is_editing) {
        ImGui::SetNextWindowPos(ImVec2(panel_width, menu_height));
        ImGui::SetNextWindowSize(ImVec2(fmaxf(io->DisplaySize.x - panel_width, 32.0f), toolbar_height));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 9.0f));
        ImGui::Begin("Toolbar", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);
        ImGui::PopStyleVar();
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(3.0f, 5.0f)); // everything fits in the initial window
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(2.0f, 7.0f));
        const int button_count = 13;
        const char* const labels[button_count] = {"Select", "Draw", "+ Circle", "+ Ellipse", "+ Rectangle", "+ Blob", "+ Mirror", "+ Lens", "+ Grating", "+ Battery", "+ Pulse", "+ Beam", "+ Charge"};
        const char* const tooltips[button_count] = {
            "Select, move and reshape.\nDrag from an empty place to select an area", "Draw a contour point by point.\nClick the first point or press Enter to close it",
            "Circle.\nClick to place it, or drag from its center to choose its radius",
            "Ellipse.\nClick to place it, or drag from corner to corner", "Rectangle.\nClick to place it, or drag from corner to corner",
            "Smooth contour of Bezier curves.\nClick to place it, or drag from corner to corner",
            "Parabolic mirror.\nClick to place it, or drag towards where it opens",
            "Lens, where light has other speed.\nClick to place it, or drag from corner to corner. Any other shape can be turned into a lens",
            "Diffraction grating, a wall with slits. The panel changes how many: one, two...\nClick to place it, or drag from end to end",
            "Battery, a conductor that pushes the charges towards its positive end.\nClick to place it, or drag from corner to corner. Close the circuit with other lenses that conduct",
            "Pulse in the initial state.\nClick to place it, or drag to choose its radius",
            "Beam of waves, like a laser.\nClick to place it, or drag towards where it goes",
            "Electric charge, that makes waves when it moves.\nClick to place it, or drag towards where it goes",
        };
        for (int i = 0; i < button_count; i++) {
            bool is_active = (int)interface->tool == i;
            ImGui::BeginDisabled(i >= TOOL_PULSE ? !can_add_pulse : i == TOOL_GRATING ? !can_add_grating : i != TOOL_SELECT && !can_add_shape);
            if (is_active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            if (ImGui::Button(labels[i])) {
                interface->tool = (EditorTool)i;
                interface->drawn_point_count = 0;
            }
            if (is_active) ImGui::PopStyleColor();
            ImGui::EndDisabled();
            ImGui::SetItemTooltip("%s", tooltips[i]);
            ImGui::SameLine();
        }
        ImGui::Checkbox("Snap", &interface->snap_enabled);
        ImGui::SetItemTooltip("Snap points to multiples of 0.05, and rotations to multiples of 15 degrees");
        ImGui::SameLine();
        ImGui::Checkbox("Guides", &interface->guides_enabled);
        ImGui::SetItemTooltip("Align with the centers, axes and foci of the rest while moving something.\nOnly without Snap. Hold Alt to move it freely");
        ImGui::PopStyleVar(2);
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
        // After waiting, the time since the last frame is not the one of any movement
        const float movement_time = interface->has_waited || interface->is_recording ? 1.0f / 60.0f : fminf(io->DeltaTime, 0.1f);
        // Moving the camera by hand takes over from the orbit
        Camera* camera = &settings->camera;
        if (interface->orbit_enabled) {
            float field_of_view = camera->vertical_field_of_view;
            interface->orbit_time += movement_time;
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
                float distance = (io->KeyShift ? 3.0f : 1.0f) * movement_time;
                camera->position = vectorAdd(camera->position, vectorScale(movement, distance / length));
            }
            if (ImGui::IsKeyDown(ImGuiKey_UpArrow)) interface->height_scale = fminf(interface->height_scale * expf(movement_time), 1.0f);
            if (ImGui::IsKeyDown(ImGuiKey_DownArrow)) interface->height_scale = fmaxf(interface->height_scale * expf(-movement_time), 0.005f);
        }
        const Matrix4 view_projection = cameraViewProjection(camera, view_size.x / view_size.y);
        if (interface->lens_display == LENSES_FILLED_AND_OUTLINED || interface->lens_display == LENSES_OUTLINED) drawLensesOnSurface(draw_list, interface, &view_projection, view_position, view_size);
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
        if (view_is_hovered) paste_center = mouse;

        // Points of the selected shape or pulse that can be dragged
        struct Handle {
            int curve, point;
            Vector2 position;
            bool is_control;
        };
        const int max_handles = 1024;
        const int rotation_handle = -1, scale_handle = -2, spacing_handle = -3, copy_rotation_handle = -4, motion_handle = -5; // instead of the curve
        Handle handles[max_handles];
        int handle_count = 0;
        // Before the others, the ones of a circle could be in the same place. The arrow is what it moves in a unit of
        // time if the waves have speed 1, or half of the way that goes back and forth
        const CommonMotion common_motion = interface->is_editing && interface->selection != SELECTION_NONE ? commonMotion(scene, selectedItems(interface)) : CommonMotion{};
        const bool shows_common_motion = common_motion.has_items && common_motion.is_common && !motionIsStill(&common_motion.motion);
        const double motion_scale = 1.0 / (common_motion.motion.angular_frequency > 0.0 ? common_motion.motion.angular_frequency : scene->wave_speed);
        if (shows_common_motion) {
            const Motion* motion = &common_motion.motion;
            const Vector2 start = common_motion.turning_point;
            if (motion->velocity.x != 0.0 || motion->velocity.y != 0.0) handles[handle_count++] = {motion_handle, 0, {start.x + motion_scale * motion->velocity.x, start.y + motion_scale * motion->velocity.y}, true};
            // At the center it would hide the handle that moves the shape
            if (motion->angular_velocity != 0.0 && hypot(start.x - common_motion.center.x, start.y - common_motion.center.y) > 0.5 * pick_distance) handles[handle_count++] = {motion_handle, 1, start, false};
        }
        if (interface->is_editing && interface->selection == SELECTION_PULSE) {
            const Pulse* pulse = &scene->pulses[interface->selected_index];
            // The one of a beam is at its left
            const double angle = pulse->angular_frequency > 0.0 ? (pulse->direction + 90.0) * M_PI / 180.0 : 0.0;
            handles[handle_count++] = {0, 1, {pulse->center.x + pulse->radius * cos(angle), pulse->center.y + pulse->radius * sin(angle)}, true};
            handles[handle_count++] = {0, 0, pulse->center, false};
            if (pulse->angular_frequency > 0.0 && pulse->focus_distance > 0.0) handles[handle_count++] = {0, 2, alignmentFrame(scene, selectedItems(interface), 0).points[1], true};
        } else if (interface->is_editing && interface->selection == SELECTION_SHAPE) {
            const Shape* shape = &scene->shapes[interface->selected_index];
            if (shape->form == FORM_RECTANGLE) {
                handles[handle_count++] = {0, 2, sceneGetRectangle(scene, interface->selected_index).center, false};
                for (int i = 0; i < 4; i++) {
                    const Curve* side = &scene->curves[shape->first_curve + i];
                    handles[handle_count++] = {i, 0, curveEvaluate(side, 0.0), false};
                    handles[handle_count++] = {i, 1, curveEvaluate(side, 0.5), true};
                }
            }
            if (shape->form == FORM_MIRROR) {
                const Curve *parabola = &scene->curves[shape->first_curve], *back = &parabola[2];
                handles[handle_count++] = {0, 1, curveEvaluate(parabola, parabola->t_start), false};
                handles[handle_count++] = {0, 2, curveEvaluate(parabola, parabola->t_end), false};
                handles[handle_count++] = {0, 3, curveEvaluate(back, 0.5), true};
                handles[handle_count++] = {0, 0, {parabola->parameters[0], parabola->parameters[1]}, false};
            }
            if (shape->form == FORM_BICONVEX) {
                const Biconvex biconvex = sceneGetBiconvex(scene, interface->selected_index);
                const double c = cos(biconvex.rotation * M_PI / 180.0), d = sin(biconvex.rotation * M_PI / 180.0);
                const double points[4][2] = {{0.0, 0.5 * biconvex.height}, {0.0, -0.5 * biconvex.height}, {0.5 * biconvex.thickness, 0.0}, {-0.5 * biconvex.thickness, 0.0}};
                for (int i = 0; i < 4; i++) {
                    handles[handle_count++] = {0, i + 1, {biconvex.center.x + c * points[i][0] - d * points[i][1], biconvex.center.y + d * points[i][0] + c * points[i][1]}, i >= 2};
                }
                handles[handle_count++] = {0, 0, biconvex.center, false};
            }
            if (shape->form == FORM_GRATING) {
                // Its ends, its sides, the outer edge of the first slit and the center of the last one
                const Grating grating = sceneGetGrating(scene, interface->selected_index);
                const double c = cos(grating.rotation * M_PI / 180.0), d = sin(grating.rotation * M_PI / 180.0);
                const double x = 0.5 * grating.thickness, last_slit = 0.5 * (grating.slit_count - 1) * grating.spacing, edge = last_slit + 0.5 * grating.slit_width;
                const double wall = 0.5 * (edge + 0.5 * grating.length); // center of the last one
                const double points[6][2] = {{0.0, 0.5 * grating.length}, {0.0, -0.5 * grating.length}, {x, wall}, {-x, wall}, {0.0, -edge}, {0.0, last_slit}};
                for (int i = 0; i < (grating.slit_count > 1 ? 6 : 5); i++) {
                    handles[handle_count++] = {0, i + 1, {grating.center.x + c * points[i][0] - d * points[i][1], grating.center.y + d * points[i][0] + c * points[i][1]}, i >= 2};
                }
                handles[handle_count++] = {0, 0, grating.center, false};
            }
            if (shape->form == FORM_CIRCLE) {
                const double* p = scene->curves[shape->first_curve].parameters;
                const double directions[4][2] = {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}};
                for (int i = 0; i < 4; i++) handles[handle_count++] = {0, i + 1, {p[0] + directions[i][0] * p[2], p[1] + directions[i][1] * p[2]}, true};
                handles[handle_count++] = {0, 0, {p[0], p[1]}, false};
            }
            for (int i = 0; i < shape->curve_count && shape->form == FORM_FREE && handle_count + 6 <= max_handles; i++) {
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
        }
        // References of the selection, if it is not one of them
        int aligned_count = interface->reference_count;
        for (int i = 0; i < interface->reference_count; i++) {
            const SceneItems items = selectedItems(interface);
            if ((items.shapes & interface->references[i].shapes) || (items.pulses & interface->references[i].pulses)) aligned_count = 0;
        }
        // Rotation over the selection and scale at its lower right corner, inside of the view
        Vector2 selection_low = {}, selection_high = {}, selection_corners[4] = {};
        double selection_orientation = 0.0, copy_orientation = 0.0; // of the first copy of a repeater
        Vector2 copy_center = {};
        if (interface->selection != SELECTION_GROUP) interface->oriented_group = {};
        const bool is_repeater = interface->is_editing && (interface->selection == SELECTION_SHAPE || interface->selection == SELECTION_PULSE)
            && sceneGetRepeater(scene, selectedItems(interface)).count > 1;
        const bool is_beam = interface->is_editing && interface->selection == SELECTION_PULSE && scene->pulses[interface->selected_index].angular_frequency > 0.0 && !is_repeater;
        if (is_repeater) {
            // At the center of the last copy of the first row, and of the first one of the last
            const Repeater repeater = sceneGetRepeater(scene, selectedItems(interface));
            const Vector2 first = alignmentFrame(scene, selectedItems(interface), 0).points[0];
            const double last = (double)(repeater.count - 1), last_row = (double)(repeater.row_count - 1);
            handles[handle_count++] = {spacing_handle, 0, {first.x + last * repeater.step.x, first.y + last * repeater.step.y}, true};
            if (repeater.row_count > 1) handles[handle_count++] = {spacing_handle, 1, {first.x + last_row * repeater.row_step.x, first.y + last_row * repeater.row_step.y}, true};
        }
        if (interface->is_editing && (interface->selection == SELECTION_SHAPE || interface->selection == SELECTION_GROUP || is_repeater || is_beam)) {
            const SceneItems items = selectedItems(interface);
            sceneItemsBounds(scene, items, &selection_low, &selection_high);
            bool has_custom_curves = false;
            for (int i = 0; i < scene->shape_count; i++) {
                for (int j = 0; j < scene->shapes[i].curve_count && (items.shapes >> i & 1); j++) {
                    has_custom_curves = has_custom_curves || scene->curves[scene->shapes[i].first_curve + j].type == CURVE_CUSTOM;
                }
            }
            if (!has_custom_curves) {
                // The handles and the center belong to a box that is rotated with the
                // selection, so they are always in the same place with respect to it
                if (interface->selection == SELECTION_GROUP) {
                    const double first_orientation = items.shapes ? alignmentOrientation(scene, {items.shapes & -items.shapes, 0}) : 0.0;
                    if (items.shapes != interface->oriented_group.shapes || items.pulses != interface->oriented_group.pulses) interface->group_orientation = first_orientation;
                    interface->oriented_group = items;
                    selection_orientation = remainder(first_orientation - interface->group_orientation, 360.0);
                } else {
                    selection_orientation = alignmentOrientation(scene, items);
                }
                Vector2 low, high;
                sceneItemsBounds(scene, items, &low, &high, selection_orientation);
                const double c = cos(selection_orientation * M_PI / 180.0), d = sin(selection_orientation * M_PI / 180.0);
                const double margin = 16.0 / pixels_per_unit;
                // Its corners, its center, and the handles over it and at its lower right corner
                Vector2 points[7] = {{low.x, low.y}, {high.x, low.y}, {high.x, high.y}, {low.x, high.y}, {0.5 * (low.x + high.x), 0.5 * (low.y + high.y)},
                                     {0.5 * (low.x + high.x), high.y + 2.0 * margin}, {high.x + margin, low.y - margin}};
                for (Vector2& point : points) point = {c * point.x - d * point.y, d * point.x + c * point.y};
                memcpy(selection_corners, points, sizeof(selection_corners));
                const Vector2 center = points[4];
                Vector2* const positions = &points[5];
                // A beam is rotated from the tip of its arrow, and its radius has its own handle
                if (is_beam) positions[0] = beamArrowTip(&scene->pulses[interface->selected_index], scene->pulses[interface->selected_index].center);
                if (interface->drag != DRAG_ROTATION && interface->drag != DRAG_SCALE && interface->drag != DRAG_COPY_ROTATION) {
                    // With references it keeps its place with respect to them
                    interface->drag_center = aligned_count > 0 ? alignmentFrame(scene, items).points[0] : center;
                }
                const double half_width = 0.5 * view_size.x / pixels_per_unit - margin, half_height = 0.5 * view_size.y / pixels_per_unit - margin;
                // Rotating a circle does nothing
                const bool is_circle = interface->selection == SELECTION_SHAPE && scene->shapes[interface->selected_index].form == FORM_CIRCLE && !is_repeater;
                for (int i = is_circle ? 1 : 0; i < (is_beam ? 1 : 2); i++) {
                    // If it is out of the view, move it towards the center
                    const double center_x = center.x - top_down_view->center_x, center_y = center.y - top_down_view->center_y;
                    if (fabs(center_x) < half_width && fabs(center_y) < half_height) {
                        const double x = positions[i].x - center.x, y = positions[i].y - center.y;
                        double t = 1.0;
                        if (x != 0.0) t = fmin(t, (half_width - (x > 0.0 ? center_x : -center_x)) / fabs(x));
                        if (y != 0.0) t = fmin(t, (half_height - (y > 0.0 ? center_y : -center_y)) / fabs(y));
                        positions[i] = {center.x + t * x, center.y + t * y};
                    } else {
                        positions[i].x = fmin(fmax(positions[i].x, top_down_view->center_x - half_width), top_down_view->center_x + half_width);
                        positions[i].y = fmin(fmax(positions[i].y, top_down_view->center_y - half_height), top_down_view->center_y + half_height);
                    }
                    if (interface->drag == (i == 0 ? DRAG_ROTATION : DRAG_SCALE)) positions[i] = mouse;
                    handles[handle_count++] = {i == 0 ? rotation_handle : scale_handle, 0, positions[i], i == 0};
                }
                if (is_repeater && interface->selection == SELECTION_SHAPE && scene->shapes[interface->selected_index].form != FORM_CIRCLE) {
                    // The same over the first copy, as if it was alone
                    Repeater* repeater = &scene->shapes[interface->selected_index].repeater;
                    const Repeater previous = *repeater;
                    *repeater = {{0.0, 0.0}, 1};
                    copy_center = alignmentFrame(scene, items).points[0];
                    copy_orientation = alignmentOrientation(scene, items);
                    sceneItemsBounds(scene, items, &low, &high, copy_orientation);
                    *repeater = previous;
                    const double cosine = cos(copy_orientation * M_PI / 180.0), sine = sin(copy_orientation * M_PI / 180.0);
                    const double x = 0.5 * (low.x + high.x), y = high.y + 2.0 * margin;
                    handles[handle_count++] = {copy_rotation_handle, 0, interface->drag == DRAG_COPY_ROTATION ? mouse : Vector2{cosine * x - sine * y, sine * x + cosine * y}, true};
                }
            }
        }

        int hovered_handle = -1;
        if (view_is_hovered && interface->tool == TOOL_SELECT && !io->KeyCtrl) { // those clicks are for whole shapes
            double closest = pick_distance;
            for (int i = 0; i < handle_count; i++) {
                double distance = hypot(handles[i].position.x - mouse.x, handles[i].position.y - mouse.y);
                if (distance >= closest || (picks_references && (handles[i].curve >= 0 || handles[i].curve == scale_handle || handles[i].curve == motion_handle))) continue;
                closest = distance;
                hovered_handle = i;
            }
        }

        // A right click without moving the mouse opens a menu, with movement it moves the view
        const bool opens_menu = interface->is_editing && interface->tool == TOOL_SELECT && interface->drag == DRAG_VIEW && view_is_hovered
            && ImGui::IsMouseReleased(ImGuiMouseButton_Right) && io->MouseDragMaxDistanceSqr[ImGuiMouseButton_Right] < 9.0f;

        // What a click would select: pulses, then outlines, then the inside of obstacles
        SelectionType picked = SELECTION_NONE;
        int picked_index = 0, picked_curve = 0, picked_copy = 0;
        double picked_position = -1.0; // in the curve, from 0 to 1. Negative if it is not over an outline
        const bool can_drag_shapes = MOVING_SHAPES_ENABLED && !interface->is_editing && interface->shape_drag_enabled && interface->measure_tool == MEASURE_NONE && interface->status.is_valid;
        if (view_is_hovered && ((interface->is_editing && interface->tool == TOOL_SELECT && (opens_menu || (hovered_handle < 0 && interface->drag == DRAG_NONE))) || (can_drag_shapes && interface->drag == DRAG_NONE))) {
            for (int i = 0; i < scene->pulse_count && interface->is_editing; i++) {
                const Pulse* pulse = &scene->pulses[i];
                for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater); copy++) {
                    Vector2 offset;
                    if (!repeaterOffset(&pulse->repeater, copy, &offset) || hypot(pulse->center.x + offset.x - mouse.x, pulse->center.y + offset.y - mouse.y) > 1.5 * pick_distance) continue;
                    picked = SELECTION_PULSE;
                    picked_index = i;
                    picked_copy = copy;
                }
            }
            double closest = pick_distance;
            int inside_shape = -1, inside_container = -1, inside_copy = 0;
            for (int i = 0; i < scene->shape_count && picked != SELECTION_PULSE; i++) {
                const Shape* shape = &scene->shapes[i];
                // In the simulation it can be in other place
                Vector2 point = mouse;
                if (!interface->is_editing) {
                    const Placement placement = currentPlacement(interface, i);
                    point = placementInversePoint(&placement, mouse);
                }
                // Only the copies that have the mouse near
                Vector2 shape_low, shape_high;
                sceneItemsBounds(scene, {(uint64_t)1 << i, 0}, &shape_low, &shape_high, 0.0, true);
                const double margin = pick_distance + 0.01 * hypot(shape_high.x - shape_low.x, shape_high.y - shape_low.y); // the box comes from a few points
                Vector2 offsets[MAX_COPIES];
                int copies[MAX_COPIES], windings[MAX_COPIES], near_count = 0;
                for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater) && copy < MAX_COPIES; copy++) {
                    Vector2 offset;
                    if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
                    const double x = point.x - offset.x, y = point.y - offset.y;
                    if (x < shape_low.x - margin || x > shape_high.x + margin || y < shape_low.y - margin || y > shape_high.y + margin) continue;
                    offsets[near_count] = offset;
                    copies[near_count] = copy;
                    windings[near_count++] = 0;
                }
                for (int j = 0; j < shape->curve_count; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    const int segment_count = 64;
                    Vector2 a = curveEvaluate(curve, curve->t_start);
                    for (int k = 1; k <= segment_count; k++) {
                        Vector2 b = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                        const Vector2 side = {b.x - a.x, b.y - a.y};
                        const double length_squared = side.x * side.x + side.y * side.y;
                        for (int l = 0; l < near_count; l++) {
                            const Vector2 offset = {point.x - offsets[l].x - a.x, point.y - offsets[l].y - a.y};
                            double t = length_squared > 0.0 ? (side.x * offset.x + side.y * offset.y) / length_squared : 0.0;
                            t = fmin(fmax(t, 0.0), 1.0);
                            double distance = hypot(offset.x - t * side.x, offset.y - t * side.y);
                            if (distance < closest) {
                                closest = distance;
                                picked = SELECTION_SHAPE;
                                picked_index = i;
                                picked_curve = j;
                                picked_copy = copies[l];
                                picked_position = (k - 1 + t) / segment_count;
                            }
                            if ((offset.y >= 0.0) != (offset.y >= side.y)) {
                                bool is_right = side.x * offset.y / side.y > offset.x;
                                if (is_right) windings[l] += side.y > 0.0 ? 1 : -1;
                            }
                        }
                        a = b;
                    }
                }
                for (int l = 0; l < near_count; l++) {
                    if (windings[l] == 0) continue;
                    (shape->type != SHAPE_CONTAINER ? inside_shape : inside_container) = i;
                    if (shape->type != SHAPE_CONTAINER || inside_shape < 0) inside_copy = copies[l];
                }
            }
            // The inside of the others is only for the menu, there has to be a place
            // to start an area
            const bool is_in_selection = hovered_handle >= 0 || (interface->selection == SELECTION_GROUP && mouse.x >= selection_low.x
                && mouse.x <= selection_high.x && mouse.y >= selection_low.y && mouse.y <= selection_high.y);
            if ((picks_references || (opens_menu && !is_in_selection)) && inside_shape < 0) inside_shape = inside_container;
            if (picked == SELECTION_NONE && inside_shape >= 0) {
                picked = SELECTION_SHAPE;
                picked_index = inside_shape;
                picked_copy = inside_copy;
                bool was_selected = interface->selection == SELECTION_SHAPE && interface->selected_index == inside_shape;
                picked_curve = was_selected ? interface->selected_curve : 0;
            }

            if (opens_menu) {
                const SceneItems items = selectedItems(interface);
                const bool is_selected = picked != SELECTION_NONE && ((picked == SELECTION_SHAPE ? items.shapes : items.pulses) >> picked_index & 1);
                if (picked == SELECTION_NONE ? !is_in_selection : !is_selected) interface->selection = picked;
                if (picked != SELECTION_NONE && interface->selection != SELECTION_GROUP) {
                    interface->selected_index = picked_index;
                    interface->selected_curve = picked_curve;
                }
                interface->menu_point = mouse;
                interface->menu_curve_position = picked == SELECTION_SHAPE ? picked_position : -1.0;
                ImGui::OpenPopup("Selection menu");
            }
        }

        const int hovered_switch = view_is_hovered && !interface->is_editing && interface->measure_tool == MEASURE_NONE && interface->drag == DRAG_NONE && interface->status.is_valid && interface->simulation->switches != 0
            ? switchAt(interface->simulation, mouse, 0.5 * pick_distance) : -1;
        if (hovered_switch >= 0) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

        // Start dragging something
        const bool can_place = interface->tool >= TOOL_CIRCLE && (interface->tool >= TOOL_PULSE ? can_add_pulse : interface->tool == TOOL_GRATING ? can_add_grating : can_add_shape);
        if ((interface->drag != DRAG_METER && interface->drag != DRAG_PROFILE) || interface->is_editing) {
            if (interface->end_follows_mouse) interface->drag = DRAG_NONE;
            interface->is_placing_measure = interface->end_follows_mouse = false;
        }
        if (view_was_clicked && interface->end_follows_mouse) {
            interface->is_placing_measure = interface->end_follows_mouse = false; // the second click. Until the button goes up it is a drag like any other
        } else if (view_was_clicked) {
            interface->drag_start = mouse;
            interface->drag = DRAG_VIEW;
            interface->drag_aligns = false;
            bool uses_editor = interface->is_editing && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
            if (!interface->is_editing && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                if (interface->measure_tool == MEASURE_PROBE && interface->probe_count < MAX_PROBES) {
                    // The others keep their previous samples
                    interface->drag = DRAG_PROBE;
                    interface->drag_point = interface->probe_count;
                    interface->probes[interface->probe_count++] = mouse;
                } else if (interface->measure_tool == MEASURE_PROFILE) {
                    interface->drag = DRAG_PROFILE;
                    interface->is_placing_measure = true;
                    interface->drag_point = 1;
                    interface->has_profile = true;
                    interface->profile_ends[0] = interface->profile_ends[1] = mouse;
                } else if (interface->measure_tool >= MEASURE_METER && interface->meter_count < MAX_METERS) {
                    interface->drag = DRAG_METER;
                    interface->is_placing_measure = true;
                    interface->drag_point = 2 * interface->meter_count + 1;
                    interface->meters[interface->meter_count++] = {(MeterType)(interface->measure_tool - MEASURE_METER), {mouse, mouse}};
                } else {
                    for (int i = 0; i < 2 * interface->meter_count; i++) {
                        const Vector2 end = interface->meters[i / 2].ends[i % 2];
                        if (hypot(end.x - mouse.x, end.y - mouse.y) > 1.5 * pick_distance) continue;
                        interface->drag = DRAG_METER;
                        interface->drag_point = i;
                    }
                    for (int i = 0; i < 2 && interface->has_profile; i++) {
                        if (hypot(interface->profile_ends[i].x - mouse.x, interface->profile_ends[i].y - mouse.y) > 1.5 * pick_distance) continue;
                        interface->drag = DRAG_PROFILE;
                        interface->drag_point = i;
                    }
                    for (int i = 0; i < interface->probe_count; i++) {
                        if (hypot(interface->probes[i].x - mouse.x, interface->probes[i].y - mouse.y) > 1.5 * pick_distance) continue;
                        interface->drag = DRAG_PROBE;
                        interface->drag_point = i;
                    }
                    if (interface->drag == DRAG_VIEW && hovered_switch >= 0) {
                        interface->drag = DRAG_NONE;
                        interface->toggled_switches ^= (uint64_t)1 << hovered_switch;
                    }
                    if (interface->drag == DRAG_VIEW && picked == SELECTION_SHAPE) {
                        Vector2 target_shift;
                        interface->drag = DRAG_SHAPE;
                        interface->pressed_index = picked_index;
                        simulationShapeShifts(interface->simulation, picked_index, &interface->dragged_shift_start, &target_shift);
                    }
                }
                interface->measure_tool = MEASURE_NONE;
            }
            if (uses_editor && interface->tool == TOOL_DRAW) {
                interface->drag = DRAG_NONE;
                const Vector2* first = &interface->drawn_points[0];
                bool closes = interface->drawn_point_count >= 3 && hypot(first->x - mouse.x, first->y - mouse.y) < 1.5 * pick_distance;
                const Vector2* last = interface->drawn_point_count > 0 ? &interface->drawn_points[interface->drawn_point_count - 1] : nullptr;
                bool is_repeated = last && hypot(last->x - snapped_mouse.x, last->y - snapped_mouse.y) < 1e-3;
                if (closes) interface->drawn_point_count = -interface->drawn_point_count; // finished below
                else if (!is_repeated && interface->drawn_point_count < MAX_DRAWN_POINTS) interface->drawn_points[interface->drawn_point_count++] = snapped_mouse;
            } else if (uses_editor && interface->tool != TOOL_SELECT) {
                interface->drag = can_place ? DRAG_PLACEMENT : DRAG_NONE;
                interface->drag_start = snapped_mouse;
            } else if (uses_editor && hovered_handle >= 0) {
                const Handle* handle = &handles[hovered_handle];
                interface->drag = handle->curve == rotation_handle ? DRAG_ROTATION : handle->curve == scale_handle ? DRAG_SCALE : handle->curve == spacing_handle ? DRAG_SPACING
                    : handle->curve == copy_rotation_handle ? DRAG_COPY_ROTATION : handle->curve == motion_handle ? DRAG_MOTION : DRAG_HANDLE;
                interface->drag_start = handle->position;
                interface->drag_orientation = interface->drag == DRAG_COPY_ROTATION ? copy_orientation : selection_orientation;
                if (interface->drag == DRAG_COPY_ROTATION) interface->drag_center = copy_center;
                interface->drag_copy = 0;
                interface->drag_point = handle->point;
                if (interface->drag == DRAG_HANDLE) {
                    interface->drag_curve = handle->curve;
                    interface->drag_point = handle->point;
                    interface->selected_curve = handle->curve;
                }
            } else if (uses_editor && picks_references && picked == SELECTION_NONE) {
                interface->drag = DRAG_NONE;
            } else if (uses_editor && picked == SELECTION_NONE) {
                interface->drag = DRAG_AREA;
                interface->area_items = io->KeyCtrl ? selectedItems(interface) : SceneItems{};
                selectItems(interface, interface->area_items);
            } else if (uses_editor && io->KeyCtrl) {
                interface->drag = DRAG_NONE;
                toggleItem(interface, picked, picked_index);
            } else if (uses_editor) {
                interface->drag = DRAG_SELECTION;
                interface->drag_copy = picked_copy;
                interface->pressed = SELECTION_NONE;
                if (picks_references) {
                    // If it is only a click, the selection goes back to this
                    interface->drag_aligns = true;
                    interface->area_items = selectedItems(interface);
                }
                const bool is_in_group = interface->selection == SELECTION_GROUP
                    && ((picked == SELECTION_SHAPE ? interface->group.shapes : interface->group.pulses) >> picked_index & 1);
                if (is_in_group) {
                    // The whole group is dragged. If it is only a click, it is selected at the end
                    interface->pressed = picked;
                } else {
                    interface->selection = picked;
                    interface->selected_index = picked_index;
                    interface->selected_curve = picked_curve;
                }
                if (interface->drag_aligns) interface->pressed = picked;
                interface->pressed_index = picked_index;
                interface->pressed_curve = picked_curve;
                if (!is_in_group && !picks_references && picked == SELECTION_SHAPE && scene->shapes[picked_index].form == FORM_FREE && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)
                    && picked_position > 0.02 && picked_position < 0.98) {
                    split_position = picked_position;
                    interface->drag = DRAG_NONE;
                }
            }
        }

        // Dragging always starts from the last version of the scene in the
        // history, so errors don't accumulate
        const bool is_placing = interface->drag == DRAG_PLACEMENT && !view_was_clicked; // also in the frame of the release
        if (!view_is_active && interface->drag == DRAG_SELECTION && interface->pressed != SELECTION_NONE && io->MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < 9.0f) {
            if (interface->drag_aligns) {
                // Choose it, or stop using it. A third one replaces the second
                selectItems(interface, interface->area_items);
                interface->aligned_items = interface->area_items;
                interface->aligned_shape_count = scene->shape_count;
                interface->aligned_pulse_count = scene->pulse_count;
                const uint64_t bit = (uint64_t)1 << interface->pressed_index;
                const SceneItems item = interface->pressed == SELECTION_SHAPE ? SceneItems{bit, 0} : SceneItems{0, bit};
                SceneItems* references = interface->references;
                int position = 0;
                while (position < interface->reference_count && (references[position].shapes != item.shapes || references[position].pulses != item.pulses)) position++;
                if (position < interface->reference_count) {
                    if (position == 0) references[0] = references[1];
                    interface->reference_count--;
                } else {
                    interface->reference_count = position < 2 ? position + 1 : 2;
                    references[interface->reference_count - 1] = item;
                }
            } else {
                interface->selection = interface->pressed;
                interface->selected_index = interface->pressed_index;
                interface->selected_curve = interface->pressed_curve;
            }
        }
        if (interface->is_placing_measure && !interface->end_follows_mouse && !view_is_active && interface->drag != DRAG_NONE) {
            // The button goes up. In the same place as where it went down the first time it was a click, and the other end is still missing
            const Vector2* ends = interface->drag == DRAG_PROFILE ? interface->profile_ends : interface->meters[interface->drag_point / 2].ends;
            interface->end_follows_mouse = hypot(ends[1].x - ends[0].x, ends[1].y - ends[0].y) < 0.5 * pick_distance;
            interface->is_placing_measure = interface->end_follows_mouse;
        }
        const bool is_held = view_is_active || interface->end_follows_mouse;
        if (interface->drag == DRAG_PROFILE && !is_held && hypot(interface->profile_ends[1].x - interface->profile_ends[0].x, interface->profile_ends[1].y - interface->profile_ends[0].y) < 0.5 * pick_distance) {
            interface->has_profile = false; // only a click
        }
        if (interface->drag == DRAG_METER) {
            const int index = interface->drag_point / 2;
            Meter* meter = &interface->meters[index];
            MeterSamples* samples = interface->meter_samples;
            if ((io->MouseDelta.x != 0.0f || io->MouseDelta.y != 0.0f) && (view_is_active || view_is_hovered)) {
                meter->ends[interface->drag_point % 2] = mouse;
                for (int i = 0; i < MAX_PROBE_SAMPLES; i++) samples->values[index][i] = samples->totals[index][i] = NAN;
            }
            if (!is_held && hypot(meter->ends[1].x - meter->ends[0].x, meter->ends[1].y - meter->ends[0].y) < 0.5 * pick_distance) {
                // Only a click, or both ends together: that takes it away
                interface->meter_count--;
                for (int i = index; i < interface->meter_count; i++) {
                    interface->meters[i] = interface->meters[i + 1];
                    memcpy(samples->values[i], samples->values[i + 1], sizeof(samples->values[i]));
                    memcpy(samples->totals[i], samples->totals[i + 1], sizeof(samples->totals[i]));
                }
                interface->compared_meters[0] = interface->compared_meters[1] = -1;
            }
        }
        if (!is_held) interface->drag = DRAG_NONE;
        if (interface->drag == DRAG_PROBE && (io->MouseDelta.x != 0.0f || io->MouseDelta.y != 0.0f)) {
            interface->probes[interface->drag_point] = mouse;
            // What it measured was in another place
            for (float& value : interface->probe_samples->values[interface->drag_point]) value = NAN;
        }
        if (interface->drag == DRAG_PROFILE) interface->profile_ends[interface->drag_point] = mouse;
        if (interface->drag == DRAG_VIEW) {
            top_down_view->center_x -= io->MouseDelta.x / pixels_per_unit;
            top_down_view->center_y += io->MouseDelta.y / pixels_per_unit;
        }
        bool is_dragging = ImGui::IsMouseDragging(ImGuiMouseButton_Left, 3.0f);
        if (interface->drag == DRAG_SHAPE && is_dragging && interface->status.is_valid) {
            interface->dragged_shape = interface->pressed_index;
            Vector2 offset = {mouse.x - interface->drag_start.x, mouse.y - interface->drag_start.y};
            if (io->KeyShift) (fabs(offset.x) > fabs(offset.y) ? offset.y : offset.x) = 0.0;
            // Not far out of the domain
            interface->dragged_shift = {fmin(fmax(interface->dragged_shift_start.x + offset.x, -4.0), 4.0), fmin(fmax(interface->dragged_shift_start.y + offset.y, -4.0), 4.0)};
        }
        if (interface->drag == DRAG_SELECTION && is_dragging) {
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            Vector2 offset = {mouse.x - interface->drag_start.x, mouse.y - interface->drag_start.y};
            if (io->KeyShift) (fabs(offset.x) > fabs(offset.y) ? offset.y : offset.x) = 0.0;
            if (snaps && !interface->drag_aligns) offset = {round(offset.x / snap_step) * snap_step, round(offset.y / snap_step) * snap_step};
            sceneTranslateItems(scene, selectedItems(interface), offset);
        }
        if (interface->drag == DRAG_AREA && is_dragging) {
            // Shapes that are completely inside, and pulses with their center inside
            const Vector2 low = {fmin(mouse.x, interface->drag_start.x), fmin(mouse.y, interface->drag_start.y)};
            const Vector2 high = {fmax(mouse.x, interface->drag_start.x), fmax(mouse.y, interface->drag_start.y)};
            SceneItems items = interface->area_items;
            for (int i = 0; i < scene->shape_count; i++) {
                Vector2 shape_low, shape_high;
                sceneItemsBounds(scene, {(uint64_t)1 << i, 0}, &shape_low, &shape_high);
                if (shape_low.x >= low.x && shape_low.y >= low.y && shape_high.x <= high.x && shape_high.y <= high.y) items.shapes |= (uint64_t)1 << i;
            }
            for (int i = 0; i < scene->pulse_count; i++) {
                const Pulse* pulse = &scene->pulses[i];
                Vector2 first_offset, last_offset;
                repeaterBounds(&pulse->repeater, 0.0, &first_offset, &last_offset);
                const Vector2 centers[2] = {{pulse->center.x + first_offset.x, pulse->center.y + first_offset.y}, {pulse->center.x + last_offset.x, pulse->center.y + last_offset.y}};
                bool is_inside = true;
                for (Vector2 center : centers) is_inside = is_inside && center.x >= low.x && center.y >= low.y && center.x <= high.x && center.y <= high.y;
                if (is_inside) items.pulses |= (uint64_t)1 << i;
            }
            selectItems(interface, items);
        }
        char drag_label[96] = "";
        Vector2 aligned_line[2] = {}; // axis of what is being rotated
        bool has_aligned_line = false;
        const bool rotates_copies = interface->drag == DRAG_COPY_ROTATION;
        if ((interface->drag == DRAG_ROTATION || interface->drag == DRAG_SCALE || rotates_copies) && is_dragging) {
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            Vector2 center = interface->drag_center;
            Vector2 before = {interface->drag_start.x - center.x, interface->drag_start.y - center.y}, after = {mouse.x - center.x, mouse.y - center.y};
            if (interface->drag != DRAG_SCALE) {
                double rotation = remainder((atan2(after.y, after.x) - atan2(before.y, before.x)) * 180.0 / M_PI, 360.0);
                const bool has_steps = snaps || io->KeyShift;
                const double tolerance = fmin(pick_distance / fmax(hypot(after.x, after.y), 1e-6) * 180.0 / M_PI, 5.0);
                const bool is_attracted = !io->KeyAlt && !has_steps && (aligned_count > 0 || interface->guides_enabled);
                const AlignedRotation aligned = alignmentRotation(scene, selectedItems(interface), interface->references, aligned_count, rotation,
                                                                  has_steps ? 15.0 : 0.0, is_attracted ? tolerance : 0.0, rotates_copies ? 0 : -1);
                if (aligned.description || (has_steps && aligned_count > 0)) {
                    rotation = aligned.rotation;
                } else {
                    // The steps are of the whole angle, to be able to go back to a round one
                    const double orientation = interface->drag_orientation + rotation;
                    const double step = has_steps ? 15.0 : 90.0, correction = round(orientation / step) * step - orientation;
                    if (has_steps || (is_attracted && !rotates_copies && interface->guides_enabled && fabs(correction) < tolerance)) rotation += correction;
                }
                if (aligned.description) {
                    const double angle = aligned.direction * M_PI / 180.0, length = 4.0; // more than the domain
                    aligned_line[0] = {center.x - length * cos(angle), center.y - length * sin(angle)};
                    aligned_line[1] = {center.x + length * cos(angle), center.y + length * sin(angle)};
                    has_aligned_line = true;
                }
                if (rotates_copies) sceneRotateCopies(scene, interface->selected_index, center, rotation);
                else sceneRotateAndScaleItems(scene, selectedItems(interface), center, rotation, 1.0);
                if (aligned_count > 0 && !rotates_copies) interface->was_rotated = true;
                snprintf(drag_label, sizeof(drag_label), "%.1f deg%s%s", remainder(interface->drag_orientation + rotation, 360.0), aligned.description ? ", " : "",
                         aligned.description ? aligned.description : "");
            } else {
                double scale = fmin(fmax(hypot(after.x, after.y) / hypot(before.x, before.y), 0.05), 20.0);
                sceneRotateAndScaleItems(scene, selectedItems(interface), center, 0.0, scale);
                snprintf(drag_label, sizeof(drag_label), "%.0f%%", scale * 100.0);
            }
        }
        const bool drags_rows = interface->drag == DRAG_SPACING && interface->drag_point == 1;
        if (drags_rows && is_dragging) {
            // The first row stays in its place
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            const SceneItems item = selectedItems(interface);
            Repeater repeater = sceneGetRepeater(scene, item);
            const Vector2 first = alignmentFrame(scene, item, 0).points[0], previous_center = repeaterCenter(&repeater);
            const double rows = (double)(repeater.row_count - 1), line = atan2(repeater.step.y, repeater.step.x) * 180.0 / M_PI;
            Vector2 row_step = {(snapped_mouse.x - first.x) / rows, (snapped_mouse.y - first.y) / rows};
            const char* description = "";
            if (io->KeyShift) {
                const double angle = (line + round((atan2(row_step.y, row_step.x) * 180.0 / M_PI - line) / 15.0) * 15.0) * M_PI / 180.0, length = hypot(row_step.x, row_step.y);
                row_step = {length * cos(angle), length * sin(angle)};
            } else if (!snaps && !io->KeyAlt && interface->guides_enabled) {
                // A regular pattern, or straight rows
                const Vector2 regular = repeaterRegularRowStep(&repeater);
                const double side = row_step.x * regular.x + row_step.y * regular.y < 0.0 ? -1.0 : 1.0, tolerance = pick_distance / rows;
                const double along = (row_step.x * regular.x + row_step.y * regular.y) / (regular.x * regular.x + regular.y * regular.y);
                if (hypot(row_step.x - side * regular.x, row_step.y - side * regular.y) < tolerance) {
                    row_step = {side * regular.x, side * regular.y};
                    description = ", regular";
                } else if (hypot(row_step.x - along * regular.x, row_step.y - along * regular.y) < tolerance) {
                    row_step = {along * regular.x, along * regular.y};
                }
            }
            if (hypot(row_step.x, row_step.y) > 1e-3) repeater.row_step = row_step;
            sceneSetRepeater(scene, item, repeater);
            const Vector2 center = repeaterCenter(&repeater);
            sceneTranslateItems(scene, item, {center.x - previous_center.x, center.y - previous_center.y});
            snprintf(drag_label, sizeof(drag_label), "rows at %.3f, %.1f deg%s", hypot(repeater.row_step.x, repeater.row_step.y),
                     remainder(atan2(repeater.row_step.y, repeater.row_step.x) * 180.0 / M_PI - line, 360.0), description);
        } else if (interface->drag == DRAG_SPACING && is_dragging) {
            // The last copy follows the mouse and the first one stays in its place
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            const SceneItems item = selectedItems(interface);
            Repeater repeater = sceneGetRepeater(scene, item);
            const double copies = (double)(repeater.count - 1);
            const Vector2 first = alignmentFrame(scene, item, 0).points[0], previous_center = repeaterCenter(&repeater);
            const double distance = fmax(hypot(snapped_mouse.x - first.x, snapped_mouse.y - first.y) / copies, 0.001);
            double direction = atan2(snapped_mouse.y - first.y, snapped_mouse.x - first.x) * 180.0 / M_PI;
            if (io->KeyShift) direction = round(direction / 15.0) * 15.0;
            repeaterSetStep(&repeater, {distance * cos(direction * M_PI / 180.0), distance * sin(direction * M_PI / 180.0)});
            sceneSetRepeater(scene, item, repeater);
            const Vector2 center = repeaterCenter(&repeater);
            sceneTranslateItems(scene, item, {center.x - previous_center.x, center.y - previous_center.y});
        }
        if (interface->drag == DRAG_MOTION && is_dragging) {
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            const SceneItems items = selectedItems(interface);
            const CommonMotion common = commonMotion(scene, items);
            Motion motion = common.motion;
            Vector2 turning_point = common.turning_point;
            if (interface->drag_point == 1) {
                turning_point = snapped_mouse;
                if (!io->KeyAlt && hypot(mouse.x - common.center.x, mouse.y - common.center.y) < pick_distance) turning_point = common.center;
                snprintf(drag_label, sizeof(drag_label), "turns around %.3f, %.3f", turning_point.x, turning_point.y);
            } else {
                const double scale = 1.0 / (motion.angular_frequency > 0.0 ? motion.angular_frequency : scene->wave_speed);
                const double max_speed = fmax(maxItemSpeed(scene, items) - fabs(motion.angular_velocity) * M_PI / 180.0 * common.radius, 0.001 * scene->wave_speed);
                double distance = hypot(snapped_mouse.x - turning_point.x, snapped_mouse.y - turning_point.y);
                double direction = distance > 0.0 ? atan2(snapped_mouse.y - turning_point.y, snapped_mouse.x - turning_point.x) : 0.0;
                if (io->KeyShift) direction = round(direction * 12.0 / M_PI) * M_PI / 12.0;
                const double speed = fmin(fmax(distance, 0.005) / scale, max_speed);
                motion.velocity = {speed * cos(direction), speed * sin(direction)};
                if (motion.angular_frequency > 0.0) snprintf(drag_label, sizeof(drag_label), "%.3f to each side, %.1f deg", speed * scale, direction * 180.0 / M_PI);
                else snprintf(drag_label, sizeof(drag_label), "speed %.3f, %.1f deg", speed, direction * 180.0 / M_PI);
            }
            sceneSetMotion(scene, items, motion, turning_point);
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
                else if (point == 2) {
                    const double angle = pulse->direction * M_PI / 180.0;
                    double distance = (mouse.x - pulse->center.x) * cos(angle) + (mouse.y - pulse->center.y) * sin(angle);
                    if (snaps) distance = round(distance / snap_step) * snap_step;
                    pulse->focus_distance = fmin(fmax(distance, 0.05), fmax(beamMaxFocusDistance(pulse->radius, pulse->angular_frequency / scene->wave_speed), 0.05));
                    snprintf(drag_label, sizeof(drag_label), "focus at %.3f", pulse->focus_distance);
                } else pulse->radius = fmax(hypot(target.x - pulse->center.x, target.y - pulse->center.y), 0.005);
            } else if (scene->shapes[interface->selected_index].form == FORM_CIRCLE) {
                double* p = scene->curves[scene->shapes[interface->selected_index].first_curve].parameters;
                if (point == 0) {
                    p[0] = target.x;
                    p[1] = target.y;
                } else {
                    double radius = hypot(mouse.x - p[0], mouse.y - p[1]);
                    if (snaps) radius = fmax(round(radius / snap_step), 1.0) * snap_step;
                    p[2] = p[3] = fmax(radius, 0.005);
                    snprintf(drag_label, sizeof(drag_label), "radius %.3f", p[2]);
                }
            } else if (scene->shapes[interface->selected_index].form == FORM_RECTANGLE) {
                Rectangle rectangle = sceneGetRectangle(scene, interface->selected_index);
                if (point == 2) {
                    rectangle.center = target;
                } else {
                    // The opposite corner or side stays in its place. In the axes of the
                    // rectangle, from its center:
                    const double corners[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
                    const double sides[4][2] = {{0.0, -1.0}, {1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}};
                    const double* direction = point == 0 ? corners[interface->drag_curve] : sides[interface->drag_curve];
                    const double c = cos(rectangle.rotation * M_PI / 180.0), d = sin(rectangle.rotation * M_PI / 180.0);
                    const double dx = target.x - rectangle.center.x, dy = target.y - rectangle.center.y;
                    const double min_size = 0.005;
                    double width = rectangle.width, height = rectangle.height;
                    if (direction[0] != 0.0) rectangle.width = fmax(0.5 * width + direction[0] * (c * dx + d * dy), min_size);
                    if (direction[1] != 0.0) rectangle.height = fmax(0.5 * height + direction[1] * (c * dy - d * dx), min_size);
                    double x = 0.5 * direction[0] * (rectangle.width - width), y = 0.5 * direction[1] * (rectangle.height - height);
                    rectangle.center = {rectangle.center.x + c * x - d * y, rectangle.center.y + d * x + c * y};
                }
                sceneSetRectangle(scene, interface->selected_index, rectangle);
            } else if (scene->shapes[interface->selected_index].form == FORM_MIRROR) {
                Mirror mirror = sceneGetMirror(scene, interface->selected_index);
                if (point == 0) {
                    mirror.vertex = target;
                } else {
                    // From the vertex, in the axes of the mirror. It stays symmetric
                    const double c = cos(mirror.rotation * M_PI / 180.0), d = sin(mirror.rotation * M_PI / 180.0);
                    const double dx = snapped_mouse.x - mirror.vertex.x, dy = snapped_mouse.y - mirror.vertex.y;
                    const double x = c * dx + d * dy, y = c * dy - d * dx;
                    if (point == 3) {
                        mirror.thickness = fmax(-x, 0.005);
                        snprintf(drag_label, sizeof(drag_label), "thickness %.3f", mirror.thickness);
                    } else {
                        // The end follows the mouse, or with Shift slides along the parabola
                        mirror.width = fmax(2.0 * (point == 1 ? y : -y), 0.01);
                        if (io->KeyShift) mirror.width = fmin(mirror.width, 32.0 * mirror.focus);
                        else mirror.focus = mirror.width * mirror.width / (16.0 * fmin(fmax(x, 0.0025 * mirror.width), 2.0 * mirror.width));
                        snprintf(drag_label, sizeof(drag_label), "width %.3f, focal distance %.3f", mirror.width, mirror.focus);
                    }
                }
                sceneSetMirror(scene, interface->selected_index, mirror);
            } else if (scene->shapes[interface->selected_index].form == FORM_BICONVEX) {
                Biconvex biconvex = sceneGetBiconvex(scene, interface->selected_index);
                if (point == 0) {
                    biconvex.center = target;
                } else {
                    // Both sides change, the center stays
                    const double c = cos(biconvex.rotation * M_PI / 180.0), d = sin(biconvex.rotation * M_PI / 180.0);
                    const double dx = snapped_mouse.x - biconvex.center.x, dy = snapped_mouse.y - biconvex.center.y, side = point % 2 == 1 ? 2.0 : -2.0;
                    if (point <= 2) biconvex.height = fmax(side * (c * dy - d * dx), fmax(biconvex.thickness, 0.01));
                    else biconvex.thickness = fmin(fmax(side * (c * dx + d * dy), 0.005), biconvex.height);
                }
                sceneSetBiconvex(scene, interface->selected_index, biconvex);
                if (point != 0 && scene->shapes[interface->selected_index].type == SHAPE_LENS) snprintf(drag_label, sizeof(drag_label), "focus at %.3f", sceneFocalDistance(scene, interface->selected_index));
            } else if (scene->shapes[interface->selected_index].form == FORM_GRATING) {
                Grating grating = sceneGetGrating(scene, interface->selected_index);
                if (point == 0) {
                    grating.center = target;
                } else {
                    // The center stays and everything is symmetric
                    const double c = cos(grating.rotation * M_PI / 180.0), d = sin(grating.rotation * M_PI / 180.0), min_wall = 0.005;
                    const double dx = snapped_mouse.x - grating.center.x, dy = snapped_mouse.y - grating.center.y;
                    const double x = c * dx + d * dy, y = c * dy - d * dx, free_length = grating.length - 2.0 * min_wall, slits = grating.slit_count - 1;
                    if (point <= 2) {
                        grating.length = fmax(point == 1 ? 2.0 * y : -2.0 * y, gratingMinLength(&grating) + 2.0 * min_wall);
                        snprintf(drag_label, sizeof(drag_label), "length %.3f", grating.length);
                    } else if (point <= 4) {
                        grating.thickness = fmax(point == 3 ? 2.0 * x : -2.0 * x, 0.005);
                        snprintf(drag_label, sizeof(drag_label), "thickness %.3f", grating.thickness);
                    } else if (point == 5) {
                        double max_width = free_length - slits * grating.spacing;
                        if (slits > 0.0) max_width = fmin(max_width, grating.spacing - min_wall);
                        grating.slit_width = fmax(fmin(-2.0 * y - slits * grating.spacing, max_width), 0.005);
                        snprintf(drag_label, sizeof(drag_label), "slit width %.3f", grating.slit_width);
                    } else {
                        grating.spacing = fmax(fmin(2.0 * y / slits, (free_length - grating.slit_width) / slits), grating.slit_width + min_wall);
                        snprintf(drag_label, sizeof(drag_label), "slit spacing %.3f", grating.spacing);
                    }
                }
                sceneSetGrating(scene, interface->selected_index, grating);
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

        // Align what was moved with the references, or with everything else
        AlignmentGuides guides = {};
        if (has_aligned_line) {
            guides.lines[0][0] = aligned_line[0];
            guides.lines[0][1] = aligned_line[1];
            guides.line_count = 1;
        }
        if (is_dragging) {
            bool moves_everything = interface->drag == DRAG_SELECTION;
            if (interface->drag == DRAG_HANDLE) {
                // Handles in the center are the same as dragging it from any other place
                const bool is_shape = interface->selection == SELECTION_SHAPE;
                const int center_point = is_shape && scene->shapes[interface->selected_index].form == FORM_RECTANGLE ? 2 : 0;
                moves_everything = interface->drag_point == center_point && (!is_shape || center_point == 2 || scene->shapes[interface->selected_index].form == FORM_MIRROR || scene->shapes[interface->selected_index].form == FORM_BICONVEX
                    || scene->shapes[interface->selected_index].form == FORM_GRATING || sceneIsEllipse(scene, interface->selected_index));
            }
            const SceneItems items = selectedItems(interface);
            const bool chooses = interface->drag == DRAG_SELECTION && interface->drag_aligns;
            int reference_count = interface->reference_count;
            for (int i = interface->reference_count - 1; i >= 0; i--) {
                // The one that is dragged is not a reference
                if (!(interface->references[i].shapes & items.shapes) && !(interface->references[i].pulses & items.pulses)) continue;
                reference_count = 0;
                if (!chooses) continue;
                if (i == 0) interface->references[0] = interface->references[1];
                interface->reference_count--;
            }
            // Without the key the first copy of a repeater still uses the references, and
            // dragging it from another copy is like dragging any other thing
            const bool moves_base = moves_everything && !chooses && interface->selection != SELECTION_GROUP && interface->drag_copy == 0 && sceneGetRepeater(scene, items).count > 1;
            if (chooses) reference_count = interface->reference_count;
            else if (interface->drag == DRAG_SELECTION && !moves_base) reference_count = 0;
            const bool changes_step = interface->drag == DRAG_SPACING && !drags_rows;
            const bool has_steps = snaps || io->KeyShift;
            const bool aligns = !io->KeyAlt && ((chooses && reference_count > 0) || (!has_steps && (reference_count > 0 || interface->guides_enabled)));
            if (aligns && changes_step) {
                alignmentSnapStep(scene, &interface->history[interface->history_position], items, interface->references, reference_count, pick_distance, &guides);
            } else if (aligns && moves_everything) {
                if (moves_base) alignmentSnapBase(scene, &interface->history[interface->history_position], items, interface->references, reference_count, pick_distance, &guides);
                else alignmentSnap(scene, items, interface->references, reference_count, interface->alignment_turns && !interface->was_rotated, pick_distance, &guides);
                if (reference_count == 1) {
                    const Vector2 a = alignmentFrame(scene, interface->references[0]).points[0], b = alignmentFrame(scene, items, moves_base ? 0 : -1).points[0];
                    snprintf(drag_label, sizeof(drag_label), "distance %.3f", hypot(b.x - a.x, b.y - a.y));
                } else if (reference_count == 2) {
                    snprintf(drag_label, sizeof(drag_label), "%.1f deg%s", guides.angle, guides.is_same_distance ? ", same distance" : "");
                }
            }
            if (changes_step) {
                const Vector2 step = sceneGetRepeater(scene, items).step;
                snprintf(drag_label, sizeof(drag_label), "distance %.3f, %.1f deg", hypot(step.x, step.y), atan2(step.y, step.x) * 180.0 / M_PI);
            }
        } else if (picks_references && view_is_hovered) {
            const char* const hints[3] = {"Click what to align with", "Drag something to align it with 1, or click another", "Drag something to choose its angle with 1 and 2"};
            const bool can_rotate = hovered_handle >= 0 && aligned_count > 0;
            snprintf(drag_label, sizeof(drag_label), "%s", can_rotate ? handles[hovered_handle].curve == spacing_handle ? "Drag to align the last copy, the center or the line" : "Drag to rotate it into alignment" : hints[interface->reference_count]);
        }

        // Small moves with the arrows, in one change until they are released
        if (interface->is_editing && interface->selection != SELECTION_NONE && interface->drag == DRAG_NONE && accepts_shortcuts && !io->KeyCtrl) {
            const double step = snaps ? snap_step : io->KeyShift ? 0.05 : 0.005;
            Vector2 offset = {step * (ImGui::IsKeyPressed(ImGuiKey_RightArrow) - ImGui::IsKeyPressed(ImGuiKey_LeftArrow)),
                              step * (ImGui::IsKeyPressed(ImGuiKey_UpArrow) - ImGui::IsKeyPressed(ImGuiKey_DownArrow))};
            sceneTranslateItems(scene, selectedItems(interface), offset);
        }

        // Finish the contour being drawn
        if (interface->tool == TOOL_DRAW) {
            bool is_enter = accepts_shortcuts && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false));
            int count = interface->drawn_point_count < 0 ? -interface->drawn_point_count : is_enter ? interface->drawn_point_count : 0;
            if (count >= 3) {
                interface->drawn_point_count = 0;
                interface->tool = TOOL_SELECT;
                if (can_add_shape && scene->curve_count + count <= MAX_CURVES) {
                    sceneBeginShape(scene, SHAPE_OBSTACLE);
                    for (int i = 0; i < count; i++) sceneAddCurve(scene, new_condition, curveLine(interface->drawn_points[i], interface->drawn_points[(i + 1) % count]));
                    interface->selection = SELECTION_SHAPE;
                    interface->selected_index = scene->shape_count - 1;
                    interface->selected_curve = 0;
                }
            }
        }

        // Place something new. Before the click it is only in the scene while it is
        // drawn, at the position of the mouse
        const size_t scratch_start = scratch->used;
        Scene* scene_without_preview = nullptr;
        if (is_placing && interface->tool == TOOL_SELECT) {
            // Canceled with Esc
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            interface->selection = SELECTION_NONE;
            interface->drag = DRAG_NONE;
        } else if (is_placing || (can_place && interface->is_editing && view_is_hovered && (interface->drag == DRAG_NONE || view_was_clicked))) {
            if (is_placing) {
                memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            } else {
                scene_without_preview = memoryArenaPushArrayUncleared<Scene>(scratch, 1);
                memcpy(scene_without_preview, scene, sizeof(Scene));
            }
            const EditorTool tool = interface->tool;
            const Vector2 start = is_placing ? interface->drag_start : snapped_mouse;
            Vector2 offset = {snapped_mouse.x - start.x, snapped_mouse.y - start.y};
            // When it is released the button is not down, but it still knows if it was dragged
            const bool was_dragged = is_placing && io->MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] >= 9.0f;
            const bool has_size = was_dragged && hypot(offset.x, offset.y) > 0.5 * pick_distance;
            const double min_size = 0.5 * pick_distance;

            if (tool == TOOL_PULSE) {
                double radius = has_size ? fmax(hypot(offset.x, offset.y), 0.005) : NEW_PULSE_RADIUS;
                sceneAddPulse(scene, start, radius, 1.0);
                if (has_size) snprintf(drag_label, sizeof(drag_label), "radius %.3f", radius);
            } else if (tool == TOOL_BEAM) {
                double direction = has_size ? atan2(offset.y, offset.x) * 180.0 / M_PI : 0.0;
                if (io->KeyShift) direction = round(direction / 15.0) * 15.0;
                sceneAddBeam(scene, start, NEW_BEAM_RADIUS, 1.0, direction, 2.0 * M_PI * scene->wave_speed / NEW_WAVELENGTH);
                if (has_size) snprintf(drag_label, sizeof(drag_label), "%.1f deg", direction);
            } else if (tool == TOOL_CHARGE) {
                // The arrow of its velocity goes until the mouse
                const double distance = hypot(offset.x, offset.y), speed = has_size ? fmin(distance, MAX_CHARGE_SPEED) * scene->wave_speed : 0.6 * scene->wave_speed;
                double direction = has_size ? atan2(offset.y, offset.x) : 0.0;
                if (io->KeyShift) direction = round(direction * 12.0 / M_PI) * M_PI / 12.0;
                Motion motion = {};
                motion.velocity = {speed * cos(direction), speed * sin(direction)};
                sceneAddCharge(scene, start, NEW_CHARGE_RADIUS, NEW_CHARGE, motion);
                if (has_size) snprintf(drag_label, sizeof(drag_label), "speed %.3f, %.1f deg", speed, direction * 180.0 / M_PI);
            } else if (tool == TOOL_CIRCLE) {
                double radius = has_size ? fmax(hypot(mouse.x - start.x, mouse.y - start.y), min_size) : 0.2;
                if (snaps) radius = fmax(round(radius / snap_step), 1.0) * snap_step;
                sceneAddCircle(scene, SHAPE_OBSTACLE, new_condition, start, radius);
                if (has_size) snprintf(drag_label, sizeof(drag_label), "radius %.3f", radius);
            } else if (tool == TOOL_MIRROR) {
                const double depth = 0.3, half_height = 0.5, thickness = 0.1;
                sceneAddMirror(scene, SHAPE_OBSTACLE, new_condition, {start, 0.25 * half_height * half_height / depth, 2.0 * half_height, thickness, 0.0});
                if (has_size) {
                    // The mouse is at the center of the opening
                    double rotation = atan2(offset.y, offset.x) * 180.0 / M_PI;
                    if (io->KeyShift) rotation = round(rotation / 15.0) * 15.0;
                    sceneRotateAndScaleShape(scene, scene->shape_count - 1, start, rotation, hypot(offset.x, offset.y) / depth);
                    snprintf(drag_label, sizeof(drag_label), "%.1f deg", rotation);
                }
            } else if (tool == TOOL_GRATING) {
                Grating grating = {start, NEW_SLITS, 0.05, 0.15, 1.0, 0.04, 0.0};
                if (has_size) {
                    // From end to end. The slits only get smaller if they don't fit
                    double direction = atan2(offset.y, offset.x) * 180.0 / M_PI;
                    if (io->KeyShift) direction = round(direction / 15.0) * 15.0;
                    grating.length = fmax(hypot(offset.x, offset.y), 0.06);
                    grating.center = {start.x + 0.5 * grating.length * cos(direction * M_PI / 180.0), start.y + 0.5 * grating.length * sin(direction * M_PI / 180.0)};
                    grating.rotation = remainder(direction - 90.0, 360.0);
                    const double scale = fmin(1.0, 0.7 * grating.length / gratingMinLength(&grating));
                    grating.slit_width *= scale;
                    grating.spacing *= scale;
                    snprintf(drag_label, sizeof(drag_label), "length %.3f, %.1f deg", grating.length, direction);
                }
                sceneAddGrating(scene, SHAPE_OBSTACLE, new_condition, grating);
            } else {
                Vector2 center = start;
                Vector2 half_size = {0.25, tool == TOOL_BLOB ? 0.25 : 0.15};
                if (tool == TOOL_LENS) half_size = {0.15, 0.5};
                if (tool == TOOL_BATTERY) half_size = {0.15, 0.06};
                if (has_size) {
                    if (io->KeyShift) {
                        double side = fmax(fabs(offset.x), fabs(offset.y));
                        offset = {copysign(side, offset.x), copysign(side, offset.y)};
                    }
                    center = {start.x + 0.5 * offset.x, start.y + 0.5 * offset.y};
                    half_size = {fmax(0.5 * fabs(offset.x), min_size), fmax(0.5 * fabs(offset.y), min_size)};
                    snprintf(drag_label, sizeof(drag_label), "%.3f x %.3f", 2.0 * half_size.x, 2.0 * half_size.y);
                }
                if (tool == TOOL_ELLIPSE) {
                    sceneAddEllipse(scene, SHAPE_OBSTACLE, new_condition, center, half_size.x, half_size.y, 0.0);
                } else if (tool == TOOL_RECTANGLE) {
                    sceneAddRectangle(scene, SHAPE_OBSTACLE, new_condition, {center, 2.0 * half_size.x, 2.0 * half_size.y, 0.0});
                } else if (tool == TOOL_BATTERY) {
                    // Its ends are in the short sides, and its voltage is 1
                    sceneAddRectangle(scene, SHAPE_LENS, new_condition, {center, 2.0 * half_size.x, 2.0 * half_size.y, 0.0});
                    Shape* shape = &scene->shapes[scene->shape_count - 1];
                    shape->wave_speed = scene->wave_speed;
                    shape->conductivity = NEW_BATTERY_CONDUCTIVITY;
                    shape->electromotive_field = fmin(0.5 / fmax(half_size.x, half_size.y), MAX_ELECTROMOTIVE_FIELD);
                    shape->electromotive_direction = half_size.y > half_size.x ? 90.0 : 0.0;
                } else if (tool == TOOL_LENS) {
                    // The axis goes along the short side
                    const bool is_wide = half_size.x > half_size.y;
                    sceneAddBiconvex(scene, SHAPE_LENS, new_condition, {center, 2.0 * fmax(half_size.x, half_size.y), 2.0 * fmin(half_size.x, half_size.y), is_wide ? 90.0 : 0.0});
                    setDielectric(scene, &scene->shapes[scene->shape_count - 1]);
                } else {
                    sceneBeginShape(scene, SHAPE_OBSTACLE);
                    const double directions[4][2] = {{1.0, 0.0}, {0.0, 1.0}, {-1.0, 0.0}, {0.0, -1.0}};
                    const double smoothness = 0.55; // almost an ellipse
                    for (int i = 0; i < 4; i++) {
                        const double *p = directions[i], *q = directions[(i + 1) % 4];
                        Vector2 a = {center.x + half_size.x * p[0], center.y + half_size.y * p[1]};
                        Vector2 b = {center.x + half_size.x * q[0], center.y + half_size.y * q[1]};
                        sceneAddCurve(scene, new_condition, curveCubicBezier(a, {a.x + smoothness * half_size.x * q[0], a.y + smoothness * half_size.y * q[1]},
                                                                             {b.x + smoothness * half_size.x * p[0], b.y + smoothness * half_size.y * p[1]}, b));
                    }
                }
            }
            if (is_placing) {
                interface->selection = tool >= TOOL_PULSE ? SELECTION_PULSE : SELECTION_SHAPE;
                interface->selected_index = (tool >= TOOL_PULSE ? scene->pulse_count : scene->shape_count) - 1;
                interface->selected_curve = 0;
                if (!view_is_active) interface->tool = TOOL_SELECT;
            }
        }

        // Draw the scene over the simulation
        const Matrix4 view_projection = topDownViewProjection(top_down_view, view_size.x, view_size.y);
        if (interface->quantity == QUANTITY_CHARGE && interface->has_displacement && !interface->is_editing && interface->status.is_valid) drawSurfaceCharges(draw_list, scratch, interface, origin, pixels_per_unit, view_position, view_size);
        if (interface->is_editing || interface->lens_display != LENSES_HIDDEN) drawLenses(draw_list, scratch, interface, &view_projection, view_position, view_size, interface->is_editing || interface->lens_display != LENSES_OUTLINED, !interface->is_editing && interface->lens_display != LENSES_FILLED);
        // In the simulation, where the charges are now
        for (int i = 0; i < scene->pulse_count && interface->charges_are_shown && !interface->is_editing && interface->status.is_valid; i++) {
            const Pulse* pulse = &scene->pulses[i];
            const Placement placement = motionPlacement(&pulse->motion, scenePulseCenter(pulse), interface->status.time);
            draw_list->PushClipRect(view_position, ImVec2(view_position.x + view_size.x, view_position.y + view_size.y), true);
            for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater) && pulse->is_charge; copy++) {
                Vector2 offset;
                if (!repeaterOffset(&pulse->repeater, copy, &offset)) continue;
                Vector2 point = placementPoint(&placement, {pulse->center.x + offset.x, pulse->center.y + offset.y});
                Vector2 velocity;
                simulationFreeCharge(interface->simulation, i, copy, &point, &velocity);
                // Through periodic edges it comes back at the other side
                if (interface->simulation->is_periodic[0]) point.x -= 2.0 * floor(0.5 * (point.x + 1.0));
                if (interface->simulation->is_periodic[1]) point.y -= 2.0 * floor(0.5 * (point.y + 1.0));
                if (fabs(point.x) > 1.0 || fabs(point.y) > 1.0) continue;
                drawCharge(draw_list, ImVec2(origin.x + (float)point.x * pixels_per_unit, origin.y - (float)point.y * pixels_per_unit), pulse->height);
            }
            draw_list->PopClipRect();
        }
        // In the simulation, the outline of what a click would drag, and of where the dragged ones are going
        for (int i = 0; i < 2 * scene->shape_count && !interface->is_editing && interface->status.is_valid; i++) {
            const int shape_index = i / 2;
            const Shape* shape = &scene->shapes[shape_index];
            const bool is_target = i % 2 == 1;
            Placement placement = currentPlacement(interface, shape_index);
            Vector2 shift, target_shift;
            simulationShapeShifts(interface->simulation, shape_index, &shift, &target_shift);
            if (shape_index == interface->dragged_shape) target_shift = interface->dragged_shift; // also while it is paused
            if (is_target ? hypot(target_shift.x - shift.x, target_shift.y - shift.y) * pixels_per_unit < 1.0 : (picked != SELECTION_SHAPE || picked_index != shape_index) && !(interface->drag == DRAG_SHAPE && interface->pressed_index == shape_index)) continue;
            if (is_target) placement.offset = {placement.offset.x + target_shift.x - shift.x, placement.offset.y + target_shift.y - shift.y};
            draw_list->PushClipRect(view_position, ImVec2(view_position.x + view_size.x, view_position.y + view_size.y), true);
            for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater) && copy < MAX_COPIES; copy++) {
                Vector2 offset;
                if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
                for (int j = 0; j < shape->curve_count; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    const int segment_count = curve->type == CURVE_LINE ? 1 : curveSegments(scene, 32);
                    for (int k = 0; k <= segment_count; k++) {
                        Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                        point = placementPoint(&placement, {point.x + offset.x, point.y + offset.y});
                        draw_list->PathLineTo(ImVec2(origin.x + (float)point.x * pixels_per_unit, origin.y - (float)point.y * pixels_per_unit));
                    }
                    draw_list->PathStroke(is_target ? IM_COL32(225, 60, 60, 170) : IM_COL32(40, 120, 235, 255), is_target ? 1.5f : 2.5f);
                }
            }
            draw_list->PopClipRect();
        }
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

            const ImU32 motion_color = IM_COL32(225, 60, 60, 255);
            const SceneItems selected = selectedItems(interface);
            const bool is_group = interface->selection == SELECTION_GROUP;
            const int curve_segment_count = curveSegments(scene, 64);
            int drawn_count = 0;
            for (int i = 0; i < scene->shape_count; i++) {
                const Shape* shape = &scene->shapes[i];
                bool is_selected = selected.shapes >> i & 1;
                bool is_hovered = picked == SELECTION_SHAPE && picked_index == i;
                for (int j = 0; j < shape->curve_count; j++) {
                    const Curve* curve = &scene->curves[shape->first_curve + j];
                    const int max_segment_count = 64;
                    const int segment_count = curve->type == CURVE_LINE ? 1 : curve_segment_count;
                    ImVec2 points[max_segment_count + 1];
                    for (int k = 0; k <= segment_count; k++) {
                        Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                        points[k] = ImVec2(origin.x + (float)point.x * pixels_per_unit, origin.y - (float)point.y * pixels_per_unit);
                    }
                    ImVec2 first_points[max_segment_count + 1];
                    memcpy(first_points, points, sizeof(points));
                    for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater) && drawn_count + copy < MAX_TOTAL_COPIES; copy++) {
                        Vector2 offset;
                        if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
                        for (int k = 0; k <= segment_count; k++) {
                            points[k] = ImVec2(first_points[k].x + (float)offset.x * pixels_per_unit, first_points[k].y - (float)offset.y * pixels_per_unit);
                        }
                        if (is_selected) draw_list->AddPolyline(points, segment_count + 1, is_group || j == interface->selected_curve ? selected_color : white, 8.0f);
                        else if (is_hovered) draw_list->AddPolyline(points, segment_count + 1, IM_COL32(40, 120, 235, 130), 8.0f);
                        draw_list->AddPolyline(points, segment_count + 1, shape->type == SHAPE_LENS ? lensColor(shape) : boundaryColor(curve->boundary_condition), 3.5f);
                    }
                }
                drawn_count += repeaterPlaceCount(&shape->repeater);
                // Lines from the control points to their ends
                for (int j = 0; j < shape->curve_count && is_selected && !is_group; j++) {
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
                bool is_selected = selected.pulses >> i & 1;
                for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater) && copy < MAX_COPIES; copy++) {
                    Vector2 offset;
                    if (!repeaterOffset(&pulse->repeater, copy, &offset)) continue;
                    const Vector2 center = {pulse->center.x + offset.x, pulse->center.y + offset.y};
                    ImVec2 position = ImVec2(origin.x + (float)center.x * pixels_per_unit, origin.y - (float)center.y * pixels_per_unit);
                    const ImU32 color = is_selected ? selected_color : black;
                    const float thickness = is_selected ? 3.0f : 1.5f;
                    if (pulse->angular_frequency > 0.0) {
                        // Its width, and an arrow
                        const Vector2 tip = beamArrowTip(pulse, center);
                        const ImVec2 end = ImVec2(origin.x + (float)tip.x * pixels_per_unit, origin.y - (float)tip.y * pixels_per_unit);
                        const float x = (float)cos(pulse->direction * M_PI / 180.0), y = -(float)sin(pulse->direction * M_PI / 180.0), half = (float)pulse->radius * pixels_per_unit;
                        draw_list->AddLine(ImVec2(position.x - y * half, position.y + x * half), ImVec2(position.x + y * half, position.y - x * half), color, thickness);
                        draw_list->AddLine(position, end, color, thickness);
                        if (pulse->focus_distance > 0.0) {
                            // Its sides, until as far after the focus
                            const double wave_number = pulse->angular_frequency / scene->wave_speed, distance = fmin(pulse->focus_distance, beamMaxFocusDistance(pulse->radius, wave_number));
                            const double focus_radius = beamFocusRadius(pulse->radius, distance, wave_number), length = 0.5 * wave_number * focus_radius * focus_radius;
                            for (int side = -1; side <= 1; side += 2) {
                                for (int j = 0; j <= 32; j++) {
                                    const double along = distance * j / 16.0, across = side * focus_radius * sqrt(1.0 + pow((along - distance) / length, 2.0));
                                    draw_list->PathLineTo(ImVec2(position.x + (float)(along * x - across * y) * pixels_per_unit, position.y + (float)(along * y + across * x) * pixels_per_unit));
                                }
                                draw_list->PathStroke(color, 1.0f);
                            }
                        }
                        draw_list->AddTriangleFilled(end, ImVec2(end.x - 12.0f * x - 6.0f * y, end.y - 12.0f * y + 6.0f * x), ImVec2(end.x - 12.0f * x + 6.0f * y, end.y - 12.0f * y - 6.0f * x), color);
                    } else {
                        draw_list->AddCircle(position, (float)pulse->radius * pixels_per_unit, color, 0, thickness);
                    }
                    if (pulse->is_charge) drawCharge(draw_list, position, pulse->height);
                    else draw_list->AddCircleFilled(position, 4.0f, is_selected ? selected_color : black);
                }
            }
            // The paths of what moves. A selected group that moves together only has one
            bool common_was_drawn = false;
            for (int i = 0; i < scene->shape_count + scene->pulse_count; i++) {
                const int pulse = i - scene->shape_count; // negative for shapes
                const Shape* shape = pulse < 0 ? &scene->shapes[i] : nullptr;
                const Motion* motion = shape ? &shape->motion : &scene->pulses[pulse].motion;
                const bool is_selected = shape ? selected.shapes >> i & 1 : selected.pulses >> pulse & 1;
                if (motionIsStill(motion)) continue;
                const ImU32 color = is_selected ? motion_color : IM_COL32(225, 60, 60, 130);
                const float thickness = is_selected ? 2.0f : 1.5f;
                // Its outline at both ends of the way
                for (int end = -1; end <= 1 && shape && is_selected && motion->angular_frequency > 0.0 && motion->angular_velocity == 0.0; end += 2) {
                    const double x = end * motion->velocity.x / motion->angular_frequency, y = end * motion->velocity.y / motion->angular_frequency;
                    for (int j = 0; j < shape->curve_count && repeaterPlaceCount(&shape->repeater) <= 24; j++) {
                        const Curve* curve = &scene->curves[shape->first_curve + j];
                        for (int copy = 0; copy < repeaterPlaceCount(&shape->repeater); copy++) {
                            Vector2 offset;
                            if (!repeaterOffset(&shape->repeater, copy, &offset)) continue;
                            for (int k = 0; k <= 32; k++) {
                                const Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / 32);
                                draw_list->PathLineTo(ImVec2(origin.x + (float)(point.x + offset.x + x) * pixels_per_unit, origin.y - (float)(point.y + offset.y + y) * pixels_per_unit));
                            }
                            draw_list->PathStroke(IM_COL32(225, 60, 60, 110), 1.5f);
                        }
                    }
                }
                const bool uses_common = is_selected && shows_common_motion;
                if (uses_common && common_was_drawn) continue;
                common_was_drawn = common_was_drawn || uses_common;
                const Vector2 own_center = shape ? sceneShapeCenter(scene, i) : scenePulseCenter(&scene->pulses[pulse]);
                const Vector2 center = uses_common ? common_motion.turning_point : Vector2{own_center.x + motion->center_offset.x, own_center.y + motion->center_offset.y};
                const ImVec2 start = ImVec2(origin.x + (float)center.x * pixels_per_unit, origin.y - (float)center.y * pixels_per_unit);
                const double speed = hypot(motion->velocity.x, motion->velocity.y);
                if (speed > 0.0) {
                    const bool goes_back = motion->angular_frequency > 0.0;
                    const float x = (float)(motion->velocity.x / speed), y = -(float)(motion->velocity.y / speed); // on the screen
                    const float length = (float)(speed / (goes_back ? motion->angular_frequency : scene->wave_speed)) * pixels_per_unit;
                    const ImVec2 tip = ImVec2(start.x + length * x, start.y + length * y), other_end = ImVec2(start.x - length * x, start.y - length * y);
                    draw_list->AddLine(goes_back ? other_end : start, tip, color, thickness);
                    if (goes_back) draw_list->AddLine(ImVec2(other_end.x - 7.0f * y, other_end.y + 7.0f * x), ImVec2(other_end.x + 7.0f * y, other_end.y - 7.0f * x), color, thickness);
                    // Where it goes after that, until it is far out of the domain
                    for (float along = length + 6.0f; !goes_back && motion->free_density == 0.0 && motion->free_mass == 0.0 && along < 4.0f * pixels_per_unit; along += 12.0f) {
                        const ImVec2 dash = ImVec2(start.x + along * x, start.y + along * y);
                        draw_list->AddLine(dash, ImVec2(dash.x + 5.0f * x, dash.y + 5.0f * y), color, 1.0f);
                    }
                    // Before the handle, that would cover it
                    const float back = is_selected ? 6.0f : 0.0f;
                    const ImVec2 point = ImVec2(tip.x - back * x, tip.y - back * y);
                    draw_list->AddTriangleFilled(point, ImVec2(point.x - 11.0f * x - 5.0f * y, point.y - 11.0f * y + 5.0f * x), ImVec2(point.x - 11.0f * x + 5.0f * y, point.y - 11.0f * y - 5.0f * x), color);
                }
                if (motion->angular_velocity != 0.0) {
                    // An arc around the point with an arrow in its direction, clockwise angles on the screen are positive
                    const float radius = 20.0f, sense = motion->angular_velocity > 0.0 ? -1.0f : 1.0f, end = sense * 4.4f;
                    draw_list->PathArcTo(start, radius, fminf(0.0f, end), fmaxf(0.0f, end), 32);
                    draw_list->PathStroke(color, thickness);
                    const ImVec2 tip = ImVec2(start.x + radius * cosf(end), start.y + radius * sinf(end));
                    const float x = -sense * sinf(end), y = sense * cosf(end);
                    draw_list->AddTriangleFilled(ImVec2(tip.x + 10.0f * x, tip.y + 10.0f * y), ImVec2(tip.x - 5.0f * y, tip.y + 5.0f * x), ImVec2(tip.x + 5.0f * y, tip.y - 5.0f * x), color);
                    draw_list->AddLine(ImVec2(start.x - 6.0f, start.y), ImVec2(start.x + 6.0f, start.y), color, thickness);
                    draw_list->AddLine(ImVec2(start.x, start.y - 6.0f), ImVec2(start.x, start.y + 6.0f), color, thickness);
                }
            }
            if (is_group && interface->tool == TOOL_SELECT) {
                ImVec2 corners[4];
                for (int i = 0; i < 4; i++) corners[i] = ImVec2(origin.x + (float)selection_corners[i].x * pixels_per_unit, origin.y - (float)selection_corners[i].y * pixels_per_unit);
                draw_list->AddQuad(corners[0], corners[1], corners[2], corners[3], selected_color, 1.5f);
            }
            if (interface->drag == DRAG_AREA && is_dragging) {
                ImVec2 a = ImVec2(origin.x + (float)interface->drag_start.x * pixels_per_unit, origin.y - (float)interface->drag_start.y * pixels_per_unit), b = io->MousePos;
                ImVec2 low = ImVec2(fminf(a.x, b.x), fminf(a.y, b.y)), high = ImVec2(fmaxf(a.x, b.x), fmaxf(a.y, b.y));
                draw_list->AddRectFilled(low, high, IM_COL32(40, 120, 235, 45));
                draw_list->AddRect(low, high, selected_color, 0.0f, 1.5f);
            }
            for (int i = 0; i < handle_count && interface->tool == TOOL_SELECT; i++) {
                if (picks_references && (handles[i].curve >= 0 || handles[i].curve == scale_handle || handles[i].curve == motion_handle)) continue; // they can't be used now
                // While dragging they are one frame old, but the mouse is over the moving one
                ImVec2 position = ImVec2(origin.x + (float)handles[i].position.x * pixels_per_unit, origin.y - (float)handles[i].position.y * pixels_per_unit);
                bool is_transform = handles[i].curve < 0;
                ImU32 fill = i == hovered_handle ? selected_color : handles[i].curve == spacing_handle ? IM_COL32(250, 175, 50, 255) : handles[i].curve == copy_rotation_handle ? IM_COL32(185, 125, 255, 255) : handles[i].curve == motion_handle ? motion_color : is_transform ? IM_COL32(90, 215, 130, 255) : white;
                if (handles[i].is_control) {
                    draw_list->AddCircleFilled(position, 5.0f, fill);
                    draw_list->AddCircle(position, 5.0f, black, 0, 1.5f);
                } else {
                    ImVec2 low = ImVec2(position.x - 5.0f, position.y - 5.0f), high = ImVec2(position.x + 5.0f, position.y + 5.0f);
                    draw_list->AddRectFilled(low, high, fill);
                    draw_list->AddRect(low, high, black);
                }
            }
            // Alignments
            {
                const ImU32 guide_color = IM_COL32(215, 30, 160, 255);
                Vector2 centers[2] = {};
                for (int i = 0; i < interface->reference_count; i++) centers[i] = alignmentFrame(scene, interface->references[i]).points[0];
                const SceneItems items = selectedItems(interface);
                bool is_reference = false;
                for (int i = 0; i < interface->reference_count; i++) is_reference = is_reference || (items.shapes & interface->references[i].shapes) || (items.pulses & interface->references[i].pulses);
                if (interface->reference_count == 2 && guides.line_count == 0 && (items.shapes | items.pulses) && !is_reference) {
                    // The angle of the panel
                    guides.line_count = 2;
                    for (int i = 0; i < 2; i++) {
                        guides.lines[i][0] = alignmentFrame(scene, items).points[0];
                        guides.lines[i][1] = centers[i];
                    }
                }
                for (int i = 0; i < guides.line_count; i++) {
                    const Vector2 a = guides.lines[i][0], b = guides.lines[i][1];
                    draw_list->AddLine(ImVec2(origin.x + (float)a.x * pixels_per_unit, origin.y - (float)a.y * pixels_per_unit),
                                       ImVec2(origin.x + (float)b.x * pixels_per_unit, origin.y - (float)b.y * pixels_per_unit), guide_color, 1.5f);
                }
                if (guides.has_point) {
                    const ImVec2 center = ImVec2(origin.x + (float)guides.point.x * pixels_per_unit, origin.y - (float)guides.point.y * pixels_per_unit);
                    draw_list->AddCircle(center, 10.0f, guide_color, 0, 2.0f);
                }
                for (int i = 0; i < interface->reference_count; i++) {
                    const ImVec2 center = ImVec2(origin.x + (float)centers[i].x * pixels_per_unit, origin.y - (float)centers[i].y * pixels_per_unit);
                    const char number[2] = {(char)('1' + i), '\0'};
                    const ImVec2 size = ImGui::CalcTextSize(number);
                    draw_list->AddCircleFilled(center, 11.0f, guide_color);
                    draw_list->AddText(ImVec2(center.x - 0.5f * size.x, center.y - 0.5f * size.y), white, number);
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
        if (scene_without_preview) memcpy(scene, scene_without_preview, sizeof(Scene));
        scratch->used = scratch_start;
        if (!interface->is_editing) {
            const ImU32 outline = IM_COL32(20, 22, 28, 255), white = IM_COL32(255, 255, 255, 255);
            const float* arrow_vectors = interface->flow_arrows_enabled && interface->has_flows ? interface->flows
                : (interface->field_arrows_enabled && interface->has_electric_field) || (interface->current_arrows_enabled && interface->has_current) ? interface->electric_field : nullptr;
            if (arrow_vectors) {
                // As dense with any zoom, each one with the average of its square of the domain
                const int arrows_per_side = (int)fmaxf(roundf(2.0f * pixels_per_unit / 30.0f), 1.0f);
                const double spacing = 2.0 / arrows_per_side;
                const int samples_per_side = (int)fmin(ceil((double)settings->grid_size / arrows_per_side), 8.0);
                const int first_column = (int)fmax((view_position.x - origin.x) / pixels_per_unit / spacing + 0.5 * arrows_per_side, 0.0);
                const int last_column = (int)fmin((view_position.x + view_size.x - origin.x) / pixels_per_unit / spacing + 0.5 * arrows_per_side, arrows_per_side - 1.0);
                const int first_row = (int)fmax((origin.y - view_position.y - view_size.y) / pixels_per_unit / spacing + 0.5 * arrows_per_side, 0.0);
                const int last_row = (int)fmin((origin.y - view_position.y) / pixels_per_unit / spacing + 0.5 * arrows_per_side, arrows_per_side - 1.0);
                const int max_count = last_column >= first_column && last_row >= first_row ? (last_column - first_column + 1) * (last_row - first_row + 1) : 0;
                Vector2* vectors = memoryArenaPushArrayUncleared<Vector2>(scratch, max_count);
                double max_strength = 0.0;
                for (int i = 0; i < max_count; i++) {
                    const double x = (first_column + i % (last_column - first_column + 1)) * spacing - 1.0, y = (first_row + i / (last_column - first_column + 1)) * spacing - 1.0;
                    vectors[i] = {};
                    if (isnan(shownValue(interface, QUANTITY_WAVE, x + 0.5 * spacing, y + 0.5 * spacing))) continue;
                    for (int j = 0; j < samples_per_side * samples_per_side; j++) {
                        const Vector2 vector = vectorAt(interface, arrow_vectors, x + (j % samples_per_side + 0.5) * spacing / samples_per_side, y + (j / samples_per_side + 0.5) * spacing / samples_per_side);
                        vectors[i].x += vector.x / (samples_per_side * samples_per_side);
                        vectors[i].y += vector.y / (samples_per_side * samples_per_side);
                    }
                    max_strength = fmax(max_strength, hypot(vectors[i].x, vectors[i].y));
                }
                draw_list->PushClipRect(view_position, ImVec2(view_position.x + view_size.x, view_position.y + view_size.y), true);
                for (int i = 0; i < max_count; i++) {
                    const double strength = hypot(vectors[i].x, vectors[i].y);
                    const float length = strength > 0.0 ? (float)(sqrt(strength / max_strength) * spacing * pixels_per_unit) : 0.0f;
                    if (length < 3.0f) continue;
                    const double x = (first_column + i % (last_column - first_column + 1) + 0.5) * spacing - 1.0, y = (first_row + i / (last_column - first_column + 1) + 0.5) * spacing - 1.0;
                    const ImVec2 center = ImVec2(origin.x + (float)x * pixels_per_unit, origin.y - (float)y * pixels_per_unit);
                    const ImVec2 along = ImVec2((float)(vectors[i].x / strength), (float)(-vectors[i].y / strength));
                    const ImVec2 tip = ImVec2(center.x + 0.5f * length * along.x, center.y + 0.5f * length * along.y), tail = ImVec2(center.x - 0.5f * length * along.x, center.y - 0.5f * length * along.y);
                    const float head = fminf(0.4f * length, 7.0f);
                    const ImVec2 neck = ImVec2(tip.x - head * along.x, tip.y - head * along.y);
                    const ImVec2 left = ImVec2(neck.x + 0.45f * head * along.y, neck.y - 0.45f * head * along.x), right = ImVec2(neck.x - 0.45f * head * along.y, neck.y + 0.45f * head * along.x);
                    draw_list->AddLine(tail, neck, outline, 3.0f);
                    draw_list->AddTriangle(tip, left, right, outline, 2.0f);
                    draw_list->AddLine(tail, neck, white, 1.2f);
                    draw_list->AddTriangleFilled(tip, left, right, white);
                }
                draw_list->PopClipRect();
                scratch->used = scratch_start;
            }
            if (interface->has_profile) {
                ImVec2 ends[2];
                for (int i = 0; i < 2; i++) ends[i] = ImVec2(origin.x + (float)interface->profile_ends[i].x * pixels_per_unit, origin.y - (float)interface->profile_ends[i].y * pixels_per_unit);
                draw_list->AddLine(ends[0], ends[1], outline, 4.0f);
                draw_list->AddLine(ends[0], ends[1], IM_COL32(255, 255, 255, 255), 2.0f);
                // Towards where the energy crosses it
                const float length = hypotf(ends[1].x - ends[0].x, ends[1].y - ends[0].y);
                const double power = interface->has_flows ? powerAcrossProfile(interface) : 0.0;
                if (power != 0.0 && length > 30.0f) {
                    const float side = power > 0.0 ? 1.0f : -1.0f;
                    const ImVec2 along = ImVec2((ends[1].x - ends[0].x) / length, (ends[1].y - ends[0].y) / length), across = ImVec2(side * along.y, -side * along.x);
                    const ImVec2 middle = ImVec2(0.5f * (ends[0].x + ends[1].x), 0.5f * (ends[0].y + ends[1].y)), tip = ImVec2(middle.x + 15.0f * across.x, middle.y + 15.0f * across.y);
                    const ImVec2 left = ImVec2(middle.x + 7.0f * along.x, middle.y + 7.0f * along.y), right = ImVec2(middle.x - 7.0f * along.x, middle.y - 7.0f * along.y);
                    draw_list->AddTriangleFilled(tip, left, right, white);
                    draw_list->AddTriangle(tip, left, right, outline, 1.5f);
                }
                for (int i = 0; i < 2; i++) {
                    draw_list->AddCircleFilled(ends[i], 6.0f, outline);
                    draw_list->AddCircleFilled(ends[i], 4.5f, i == 0 ? IM_COL32(255, 255, 255, 255) : IM_COL32(170, 175, 186, 255));
                }
            }
            for (int i = 0; i < interface->probe_count; i++) {
                const ImVec2 center = ImVec2(origin.x + (float)interface->probes[i].x * pixels_per_unit, origin.y - (float)interface->probes[i].y * pixels_per_unit);
                draw_list->AddCircleFilled(center, 7.5f, outline);
                draw_list->AddCircleFilled(center, 5.5f, PROBE_COLORS[i]);
            }
            for (int i = 0; i < interface->meter_count; i++) {
                const Meter* meter = &interface->meters[i];
                ImVec2 ends[2];
                for (int j = 0; j < 2; j++) ends[j] = ImVec2(origin.x + (float)meter->ends[j].x * pixels_per_unit, origin.y - (float)meter->ends[j].y * pixels_per_unit);
                const float x = ends[1].x - ends[0].x, y = ends[1].y - ends[0].y, length = fmaxf(hypotf(x, y), 1e-3f);
                double total;
                const double value = meterValue(interface, i, &total);
                if (meter->type == METER_CHARGE || meter->type == METER_FLUX) {
                    const ImVec2 low = ImVec2(fminf(ends[0].x, ends[1].x), fminf(ends[0].y, ends[1].y)), high = ImVec2(fmaxf(ends[0].x, ends[1].x), fmaxf(ends[0].y, ends[1].y));
                    draw_list->AddRect(low, high, outline, 0.0f, 4.5f);
                    draw_list->AddRect(low, high, METER_COLORS[i], 0.0f, 2.5f);
                } else {
                    draw_list->AddLine(ends[0], ends[1], outline, 4.5f);
                    draw_list->AddLine(ends[0], ends[1], METER_COLORS[i], 2.5f);
                }
                const ImVec2 middle = ImVec2(0.5f * (ends[0].x + ends[1].x), 0.5f * (ends[0].y + ends[1].y));
                if (meter->type == METER_CURRENT && length > 20.0f && fabs(value) > 0.0) {
                    // Towards where the current goes
                    const float side = value > 0.0 ? 1.0f : -1.0f;
                    const ImVec2 along = ImVec2(x / length, y / length), across = ImVec2(side * along.y, -side * along.x), tip = ImVec2(middle.x + 13.0f * across.x, middle.y + 13.0f * across.y);
                    const ImVec2 left = ImVec2(middle.x + 6.0f * along.x, middle.y + 6.0f * along.y), right = ImVec2(middle.x - 6.0f * along.x, middle.y - 6.0f * along.y);
                    draw_list->AddTriangleFilled(tip, left, right, METER_COLORS[i]);
                    draw_list->AddTriangle(tip, left, right, outline, 1.5f);
                }
                for (int j = 0; j < 2; j++) {
                    draw_list->AddCircleFilled(ends[j], 7.5f, outline);
                    draw_list->AddCircleFilled(ends[j], 6.0f, METER_COLORS[i]);
                    if (meter->type != METER_VOLTAGE) continue;
                    draw_list->AddRectFilled(ImVec2(ends[j].x - 3.5f, ends[j].y - 0.75f), ImVec2(ends[j].x + 3.5f, ends[j].y + 0.75f), outline);
                    if (j == 0) draw_list->AddRectFilled(ImVec2(ends[j].x - 0.75f, ends[j].y - 3.5f), ImVec2(ends[j].x + 0.75f, ends[j].y + 3.5f), outline);
                }
                char name[8], label[64];
                meterName(interface, i, name, sizeof(name));
                snprintf(label, sizeof(label), "%s  %.3g", name, value);
                // At the right of the highest end, far from the line
                const ImVec2 text_size = ImGui::CalcTextSize(label), high = meter->type == METER_CHARGE || meter->type == METER_FLUX ? ImVec2(fmaxf(ends[0].x, ends[1].x), fminf(ends[0].y, ends[1].y)) : ends[0].y < ends[1].y ? ends[0] : ends[1], place = ImVec2(high.x + 12.0f, high.y - text_size.y - 6.0f);
                draw_list->AddRectFilled(ImVec2(place.x - 5.0f, place.y - 2.0f), ImVec2(place.x + text_size.x + 5.0f, place.y + text_size.y + 2.0f), IM_COL32(20, 22, 28, 215), 4.0f);
                draw_list->AddText(place, METER_COLORS[i], label);
            }
            if (interface->powers_are_shown && interface->status.is_valid && interface->simulation->has_conductors) {
                for (int i = 0; i < scene->shape_count; i++) {
                    if (interface->element_cell_counts[i] == 0) continue;
                    char name[8];
                    elementName(scene, i, name, sizeof(name));
                    const ImVec2 text_size = ImGui::CalcTextSize(name), center = ImVec2(origin.x + (float)interface->element_places[i].x * pixels_per_unit, origin.y - (float)interface->element_places[i].y * pixels_per_unit + (name[0] == 'S' ? 20.0f : 0.0f)); // under what shows if it is open
                    const ImVec2 place = ImVec2(center.x - 0.5f * text_size.x, center.y - 0.5f * text_size.y);
                    draw_list->AddRectFilled(ImVec2(place.x - 4.0f, place.y - 1.0f), ImVec2(place.x + text_size.x + 4.0f, place.y + text_size.y + 1.0f), IM_COL32(20, 22, 28, 200), 4.0f);
                    draw_list->AddText(place, IM_COL32(235, 237, 242, 255), name);
                }
            }
            if (interface->measure_tool != MEASURE_NONE && view_is_hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        }
        // Not over an image that is going to be saved
        if ((view_is_hovered || view_is_active) && interface->image_countdown == 0 && !interface->is_recording) {
            char position[96];
            const float value = interface->is_editing ? NAN : shownValue(interface, interface->quantity, mouse.x, mouse.y);
            if (isnan(value)) snprintf(position, sizeof(position), "x %.3f   y %.3f", mouse.x, mouse.y);
            else snprintf(position, sizeof(position), "x %.3f   y %.3f   value %.3g", mouse.x, mouse.y, value);
            ImVec2 size = ImGui::CalcTextSize(position);
            const float width = isnan(value) ? 180.0f : 310.0f; // it doesn't move with each digit
            ImVec2 low = ImVec2(view_position.x + view_size.x - width - 10.0f, view_position.y + view_size.y - size.y - 16.0f);
            draw_list->AddRectFilled(low, ImVec2(low.x + width, low.y + size.y + 8.0f), IM_COL32(20, 22, 28, 200), 4.0f);
            draw_list->AddText(ImVec2(low.x + 10.0f, low.y + 4.0f), IM_COL32(230, 232, 238, 255), position);
        }
    }

    if (ImGui::BeginPopup("Selection menu")) {
        const SceneItems items = selectedItems(interface);
        if (interface->selection != SELECTION_NONE) {
            if (ImGui::MenuItem("Cut", "Ctrl+X")) wants_cut = true;
            if (ImGui::MenuItem("Copy", "Ctrl+C")) wants_copy = true;
        }
        if (ImGui::MenuItem("Paste here", "Ctrl+V", false, interface->clipboard->shape_count + interface->clipboard->pulse_count > 0)) wants_paste = pastes_at_menu = true;
        if (interface->selection != SELECTION_NONE) {
            if (ImGui::MenuItem("Duplicate", "Ctrl+D")) wants_duplicate = true;
            if (ImGui::MenuItem("Delete", "Del")) wants_delete = true;
        }
        if (items.shapes) {
            ImGui::Separator();
            bool are_containers = true, are_lenses = true, has_fixed_sides = false, has_free_mirrors = false, has_circles = false, has_ellipses = false;
            const bool is_grating = interface->selection == SELECTION_SHAPE && scene->shapes[interface->selected_index].form == FORM_GRATING;
            for (int i = 0; i < scene->shape_count; i++) {
                if (!(items.shapes >> i & 1)) continue;
                are_containers = are_containers && scene->shapes[i].type == SHAPE_CONTAINER;
                are_lenses = are_lenses && scene->shapes[i].type == SHAPE_LENS;
                has_fixed_sides = has_fixed_sides || scene->shapes[i].form == FORM_RECTANGLE || scene->shapes[i].form == FORM_MIRROR || scene->shapes[i].form == FORM_BICONVEX;
                has_free_mirrors = has_free_mirrors || (scene->shapes[i].form == FORM_FREE && sceneIsMirror(scene, i));
                has_circles = has_circles || scene->shapes[i].form == FORM_CIRCLE;
                has_ellipses = has_ellipses || (scene->shapes[i].form == FORM_FREE && sceneIsEllipse(scene, i));
            }
            const bool turns = ImGui::MenuItem("Inside out", nullptr, are_containers);
            ImGui::SetItemTooltip("Only the inside is free. With several, the inside of all of them");
            const bool turns_lens = ImGui::MenuItem("Lens", nullptr, are_lenses);
            ImGui::SetItemTooltip("Light goes through it with other speed");
            const bool frees = has_fixed_sides && ImGui::MenuItem("Turn into free lines");
            if (is_grating && ImGui::MenuItem("Separate the walls")) wants_walls = true;
            const bool fixes = has_free_mirrors && ImGui::MenuItem(items.shapes & (items.shapes - 1) ? "Turn into mirrors" : "Turn into a mirror");
            const bool rounds = has_ellipses && ImGui::MenuItem(items.shapes & (items.shapes - 1) ? "Turn ellipses into circles" : "Turn into a circle");
            const bool stretches = has_circles && ImGui::MenuItem(items.shapes & (items.shapes - 1) ? "Turn circles into ellipses" : "Turn into an ellipse");
            for (int i = 0; i < scene->shape_count; i++) {
                if (!(items.shapes >> i & 1)) continue;
                if (turns) changeShapeType(scene, i, are_containers ? SHAPE_OBSTACLE : SHAPE_CONTAINER);
                if (turns_lens) changeShapeType(scene, i, are_lenses ? SHAPE_OBSTACLE : SHAPE_LENS);
                if (frees && scene->shapes[i].form != FORM_CIRCLE) sceneFreeForm(scene, i);
                if (fixes && scene->shapes[i].form == FORM_FREE && sceneIsMirror(scene, i)) scene->shapes[i].form = FORM_MIRROR;
                if (stretches && scene->shapes[i].form == FORM_CIRCLE) scene->shapes[i].form = FORM_FREE;
                if (rounds && scene->shapes[i].form == FORM_FREE && sceneIsEllipse(scene, i)) sceneTurnIntoCircle(scene, i);
            }
            if (!are_lenses && ImGui::BeginMenu("Boundary")) {
                const int condition = commonCondition(scene, items.shapes);
                for (int i = 0; i < scene->boundary_condition_count; i++) {
                    if (scene->boundary_conditions[i].type == BOUNDARY_PERIODIC) continue;
                    ImGui::PushID(i);
                    ImGui::PushStyleColor(ImGuiCol_Text, boundaryColor(i));
                    if (ImGui::MenuItem(scene->boundary_conditions[i].name, nullptr, i == condition)) setCondition(scene, items.shapes, i);
                    ImGui::PopStyleColor();
                    ImGui::PopID();
                }
                ImGui::EndMenu();
            }
            const double position = interface->menu_curve_position;
            if (interface->selection == SELECTION_SHAPE && scene->shapes[interface->selected_index].form == FORM_FREE && position > 0.02 && position < 0.98
                && scene->curves[scene->shapes[interface->selected_index].first_curve + interface->selected_curve].type != CURVE_CUSTOM) {
                if (ImGui::MenuItem("Add a point here", "Double click", false, scene->curve_count < MAX_CURVES)) split_position = position;
            }
        }
        if (interface->selection == SELECTION_SHAPE || interface->selection == SELECTION_PULSE) {
            if (!items.shapes) ImGui::Separator();
            if (sceneGetRepeater(scene, items).count > 1) {
                if (ImGui::MenuItem("Separate the copies")) wants_separate = true;
                if (ImGui::MenuItem("Stop repeating")) sceneSetRepeater(scene, items, {{0.0, 0.0}, 1});
            } else if (ImGui::MenuItem("Turn into a repeater")) {
                // With half of its size between them, in multiples of 0.05
                Vector2 low, high;
                sceneItemsBounds(scene, items, &low, &high);
                sceneSetRepeater(scene, items, {{ceil(1.5 * (high.x - low.x) / 0.05 - 1e-6) * 0.05, 0.0}, 3});
            }
            ImGui::SetItemTooltip("Copies along a line. The panel turns them into grids, honeycombs...");
        }
        ImGui::Separator();
        if (ImGui::MenuItem("Select all", "Ctrl+A")) wants_select_all = true;
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    // Each quantity has its own range
    if (wanted_quantity != interface->quantity) {
        interface->other_ranges[interface->quantity] = settings->amplitude_range;
        interface->other_automatic_ranges[interface->quantity] = interface->automatic_range;
        interface->quantity = (Quantity)wanted_quantity;
        interface->automatic_range = interface->other_automatic_ranges[wanted_quantity];
        settings->amplitude_range = interface->other_ranges[wanted_quantity];
    }

    // The curvature whose slope at 0 is the boost
    settings->color_curvature = 0.0f;
    if (interface->weak_wave_boost > 1.001f) {
        float curvature = 10.0f * interface->weak_wave_boost;
        for (int i = 0; i < 20; i++) { // Newton
            curvature -= (curvature - interface->weak_wave_boost * asinhf(curvature)) / (1.0f - interface->weak_wave_boost / sqrtf(1.0f + curvature * curvature));
        }
        settings->color_curvature = curvature;
    }

    // The charge has another one for the surfaces
    const int color_bar_count = !interface->color_bar_enabled ? 0 : interface->quantity == QUANTITY_CHARGE && interface->has_displacement && settings->view_mode == VIEW_MODE_2D ? 2 : 1;
    for (int bar = 0; bar < color_bar_count; bar++) {
        const float curvature = settings->color_curvature, range = bar == 0 ? settings->amplitude_range : interface->surface_range, title_height = color_bar_count > 1 ? ImGui::GetTextLineHeight() + 6.0f : 0.0f;
        const bool has_negatives = QUANTITY_HAS_NEGATIVES[interface->quantity];
        const float half_height = has_negatives ? 90.0f : 180.0f, text_height = ImGui::GetTextLineHeight();
        const ImVec2 high = ImVec2(view_position.x + view_size.x - 14.0f - 104.0f * (float)bar, view_position.y + view_size.y - 56.0f);
        const ImVec2 low = ImVec2(high.x - 14.0f, high.y - 180.0f);
        const float middle = has_negatives ? high.y - half_height : high.y;
        draw_list->AddRectFilled(ImVec2(low.x - 78.0f, low.y - 12.0f - title_height), ImVec2(high.x + 8.0f, high.y + 12.0f), IM_COL32(20, 22, 28, 200), 4.0f);
        if (color_bar_count > 1) draw_list->AddText(ImVec2(low.x - 72.0f, low.y - 10.0f - title_height), IM_COL32(230, 232, 238, 255), bar == 0 ? "Per area" : "Surfaces");
        const int slice_count = 60;
        for (int i = 0; i < slice_count; i++) {
            const float span = has_negatives ? 2.0f : 1.0f, top = 1.0f - span * (float)i / slice_count, bottom = 1.0f - span * (float)(i + 1) / slice_count;
            const ImU32 top_color = paletteColor(settings->palette, top), bottom_color = paletteColor(settings->palette, bottom);
            draw_list->AddRectFilledMultiColor(ImVec2(low.x, middle - top * half_height), ImVec2(high.x, middle - bottom * half_height), top_color, top_color, bottom_color, bottom_color);
        }
        // Halves in a linear scale. In others, powers of 10 while there is space between them
        const float ratio = curvature > 0.0f ? 0.1f : 0.5f;
        float amplitude = 1.0f, previous = INFINITY;
        for (int i = 0; i < (curvature > 0.0f ? 5 : 2); i++, amplitude *= ratio) {
            const float position = half_height * (curvature > 0.0f ? asinhf(curvature * amplitude) / asinhf(curvature) : amplitude);
            if (previous - position < text_height || position < text_height) break;
            previous = position;
            for (int sign = has_negatives ? -1 : 1; sign <= 1; sign += 2) {
                char label[32];
                snprintf(label, sizeof(label), "%.3g", (float)sign * amplitude * range);
                const float y = middle - (float)sign * position;
                draw_list->AddLine(ImVec2(low.x - 5.0f, y), ImVec2(low.x, y), IM_COL32(230, 232, 238, 255));
                draw_list->AddText(ImVec2(low.x - 9.0f - ImGui::CalcTextSize(label).x, y - 0.5f * text_height), IM_COL32(230, 232, 238, 255), label);
            }
        }
        draw_list->AddLine(ImVec2(low.x - 5.0f, middle), ImVec2(low.x, middle), IM_COL32(230, 232, 238, 255));
        draw_list->AddText(ImVec2(low.x - 9.0f - ImGui::CalcTextSize("0").x, middle - 0.5f * text_height), IM_COL32(230, 232, 238, 255), "0");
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

    // Plots of the measures
    if (!interface->is_editing && !interface->is_placing_measure && (interface->probe_count > 0 || interface->has_profile || interface->meter_count > 0)) {
        const size_t scratch_start = scratch->used;
        const ProbeSamples* samples = interface->probe_samples;
        const int sample_count = samples->count < MAX_PROBE_SAMPLES ? (int)samples->count : MAX_PROBE_SAMPLES;
        float* times = memoryArenaPushArrayUncleared<float>(scratch, MAX_PROBE_SAMPLES);
        float* values = memoryArenaPushArrayUncleared<float>(scratch, MAX_PROBES * MAX_PROBE_SAMPLES);
        for (int i = 0; i < sample_count; i++) {
            const int position = (int)((samples->count - sample_count + i) % MAX_PROBE_SAMPLES);
            times[i] = samples->times[position];
            for (int j = 0; j < MAX_PROBES; j++) values[j * MAX_PROBE_SAMPLES + i] = samples->values[j][position];
        }
        const MeterSamples* meter_samples = interface->meter_samples;
        const int meter_sample_count = meter_samples->count < MAX_PROBE_SAMPLES ? (int)meter_samples->count : MAX_PROBE_SAMPLES;
        float* meter_times = memoryArenaPushArrayUncleared<float>(scratch, MAX_PROBE_SAMPLES);
        float* meter_values = memoryArenaPushArrayUncleared<float>(scratch, 2 * MAX_METERS * MAX_PROBE_SAMPLES); // and then the totals
        for (int i = 0; i < meter_sample_count && interface->meter_count > 0; i++) {
            const int position = (int)((meter_samples->count - meter_sample_count + i) % MAX_PROBE_SAMPLES);
            meter_times[i] = meter_samples->times[position];
            for (int j = 0; j < MAX_METERS; j++) meter_values[j * MAX_PROBE_SAMPLES + i] = meter_samples->values[j][position], meter_values[(MAX_METERS + j) * MAX_PROBE_SAMPLES + i] = meter_samples->totals[j][position];
        }
        const int profile_count = 512;
        float* distances = memoryArenaPushArrayUncleared<float>(scratch, profile_count);
        float* profile = memoryArenaPushArrayUncleared<float>(scratch, profile_count);
        const Vector2 *start = &interface->profile_ends[0], *end = &interface->profile_ends[1];
        const double length = hypot(end->x - start->x, end->y - start->y);
        for (int i = 0; i < profile_count && interface->has_profile; i++) {
            const double t = (double)i / (profile_count - 1);
            distances[i] = (float)(t * length);
            profile[i] = shownValue(interface, interface->quantity, start->x + t * (end->x - start->x), start->y + t * (end->y - start->y));
        }

        ImGui::SetNextWindowPos(ImVec2(view_position.x + 12.0f, view_position.y + view_size.y - 12.0f), ImGuiCond_FirstUseEver, ImVec2(0.0f, 1.0f));
        // It appears while the first measure is being dragged. With the focus it would interrupt it
        ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(INFINITY, fmaxf(view_size.y - 24.0f, 100.0f)));
        if (ImGui::Begin("Measures", nullptr, ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoFocusOnAppearing)) {
            ImGui::Dummy(ImVec2(380.0f, 0.0f));
            if (interface->probe_count > 0) {
                ImGui::TextDisabled("Magnetic field at the probes, time");
                const float last_time = sample_count > 0 ? times[sample_count - 1] : 0.0f, first_time = fmaxf(last_time - interface->shown_probe_time, 0.0f);
                int first = 0;
                while (first < sample_count && times[first] < first_time) first++;
                PlotLine lines[MAX_PROBES];
                for (int i = 0; i < interface->probe_count; i++) lines[i] = {times + first, values + i * MAX_PROBE_SAMPLES + first, sample_count - first, PROBE_COLORS[i]};
                drawPlot("time", "Magnetic field", lines, interface->probe_count, first_time, first_time + interface->shown_probe_time, true);
            }
            const float last_meter_time = meter_sample_count > 0 ? meter_times[meter_sample_count - 1] : 0.0f, first_meter_time = fmaxf(last_meter_time - interface->shown_probe_time, 0.0f);
            int first_sample = 0;
            while (first_sample < meter_sample_count && meter_times[first_sample] < first_meter_time) first_sample++;
            const int shown_sample_count = meter_sample_count - first_sample;
            Oscillation oscillations[MAX_METERS];
            for (int i = 0; i < interface->meter_count; i++) oscillations[i] = findOscillation(meter_times + first_sample, meter_values + i * MAX_PROBE_SAMPLES + first_sample, shown_sample_count);
            int type_count = 0;
            for (int type = 0; type < METER_TYPE_COUNT; type++) {
                bool has_type = false;
                for (int i = 0; i < interface->meter_count; i++) has_type = has_type || interface->meters[i].type == type;
                type_count += has_type;
            }
            for (int type = 0; type < METER_TYPE_COUNT; type++) {
                static const char* const AXES[METER_TYPE_COUNT] = {"Voltage", "Current", "Charge", "Flux"};
                PlotLine lines[MAX_METERS];
                int line_count = 0;
                for (int i = 0; i < interface->meter_count; i++) {
                    if (interface->meters[i].type == type) lines[line_count++] = {meter_times + first_sample, meter_values + i * MAX_PROBE_SAMPLES + first_sample, shown_sample_count, METER_COLORS[i]};
                }
                if (line_count == 0) continue;
                ImGui::PushID(type);
                drawPlot("time", AXES[type], lines, line_count, first_meter_time, first_meter_time + interface->shown_probe_time, true, type_count > 1 ? 60.0f : 100.0f);
                for (int i = 0; i < interface->meter_count; i++) {
                    Meter* meter = &interface->meters[i];
                    if (meter->type != type) continue;
                    double total;
                    const double value = meterValue(interface, i, &total);
                    char name[8];
                    meterName(interface, i, name, sizeof(name));
                    ImGui::PushID(i);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(ImColor(METER_COLORS[i]), "%s  %.4g", name, value);
                    if (type == METER_CURRENT) {
                        ImGui::SameLine(100.0f);
                        ImGui::Text("total %.4g", total);
                        ImGui::SetItemTooltip("With the displacement current, that is the change of the electric field: it also goes between the plates\nof a capacitor. If the line crosses an obstacle it isn't right");
                    }
                    float lowest = INFINITY, highest = -INFINITY; // ignores NaN
                    for (int j = first_sample; j < meter_sample_count; j++) lowest = fminf(lowest, meter_values[i * MAX_PROBE_SAMPLES + j]), highest = fmaxf(highest, meter_values[i * MAX_PROBE_SAMPLES + j]);
                    if (lowest <= highest) {
                        ImGui::SameLine(200.0f);
                        ImGui::TextDisabled("%.3g to %.3g", lowest, highest);
                        ImGui::SetItemTooltip("The lowest and the highest one of the time shown");
                    }
                    if (type == METER_VOLTAGE || type == METER_CURRENT) {
                        ImGui::SameLine(332.0f);
                        if (ImGui::SmallButton("Turn")) {
                            const Vector2 end = meter->ends[0];
                            meter->ends[0] = meter->ends[1], meter->ends[1] = end;
                            for (int j = 0; j < MAX_PROBE_SAMPLES; j++) interface->meter_samples->values[i][j] *= -1.0f, interface->meter_samples->totals[i][j] *= -1.0f;
                        }
                        ImGui::SetItemTooltip("Measures it in the opposite direction");
                    }
                    if (oscillations[i].is_periodic) {
                        ImGui::TextDisabled("     effective %.4g, frequency %.4g rad/s", oscillations[i].effective, oscillations[i].frequency);
                        ImGui::SetItemTooltip("It alternates. The effective value is the square root of the mean of its square, in whole periods of the time shown:\na constant one like that would give the same power");
                    }
                    ImGui::PopID();
                }
                ImGui::PopID();
            }
            if (interface->meter_count > 1) {
                // Without a choice, a voltage with a current, or what there is
                int chosen[2] = {interface->compared_meters[0], interface->compared_meters[1]};
                if (chosen[0] < 0 || chosen[1] < 0) {
                    const MeterType pairs[3][2] = {{METER_VOLTAGE, METER_CURRENT}, {METER_CHARGE, METER_VOLTAGE}, {METER_FLUX, METER_CURRENT}};
                    chosen[0] = 0, chosen[1] = 1;
                    for (int pair = 2; pair >= 0; pair--) {
                        int found[2] = {-1, -1};
                        for (int i = 0; i < 2 * interface->meter_count; i++) if (found[i % 2] < 0 && interface->meters[i / 2].type == pairs[pair][i % 2]) found[i % 2] = i / 2;
                        if (found[0] >= 0 && found[1] >= 0) chosen[0] = found[0], chosen[1] = found[1];
                    }
                }
                ImGui::TextDisabled("Compare");
                for (int j = 0; j < 2; j++) {
                    char name[8];
                    meterName(interface, chosen[j], name, sizeof(name));
                    ImGui::SameLine(j == 0 ? 90.0f : 0.0f);
                    if (j == 1) ImGui::TextUnformatted("with"), ImGui::SameLine();
                    ImGui::PushID(j);
                    ImGui::SetNextItemWidth(70.0f);
                    if (ImGui::BeginCombo("##compared", name)) {
                        for (int i = 0; i < interface->meter_count; i++) {
                            meterName(interface, i, name, sizeof(name));
                            if (ImGui::Selectable(name, i == chosen[j])) chosen[j] = i, interface->compared_meters[0] = chosen[0], interface->compared_meters[1] = chosen[1];
                        }
                        ImGui::EndCombo();
                    }
                    ImGui::PopID();
                }
                MeterType types[2] = {interface->meters[chosen[0]].type, interface->meters[chosen[1]].type};
                const auto areThese = [&](MeterType first, MeterType second) {
                    if (types[0] == second && types[1] == first) {
                        const int other = chosen[0];
                        chosen[0] = chosen[1], chosen[1] = other;
                        types[0] = first, types[1] = second;
                    }
                    return types[0] == first && types[1] == second;
                };
                const bool is_impedance = areThese(METER_VOLTAGE, METER_CURRENT), is_capacitance = areThese(METER_CHARGE, METER_VOLTAGE), is_inductance = areThese(METER_FLUX, METER_CURRENT);
                double total;
                const double values[2] = {meterValue(interface, chosen[0], &total), meterValue(interface, chosen[1], &total)};
                Oscillation waves[2] = {oscillations[chosen[0]], oscillations[chosen[1]]};
                bool alternates = waves[0].is_periodic && waves[1].is_periodic && fabs(waves[0].frequency - waves[1].frequency) < 0.03 * waves[1].frequency;
                double real = 0.0, imaginary = 0.0; // of the first one divided by the second one
                if (alternates) {
                    // The same periods for both
                    const double frequency = waves[1].frequency, start = fmax(waves[0].start, waves[1].start), period_count = floor((fmin(waves[0].end, waves[1].end) - start) * frequency / (2.0 * M_PI) + 1e-6);
                    alternates = period_count >= 1.0;
                    for (int j = 0; j < 2 && alternates; j++) fitOscillation(meter_times + first_sample, meter_values + chosen[j] * MAX_PROBE_SAMPLES + first_sample, shown_sample_count, start, start + period_count * 2.0 * M_PI / frequency, frequency, &waves[j]);
                    const double square = waves[1].cosine * waves[1].cosine + waves[1].sine * waves[1].sine;
                    alternates = alternates && square > 0.0;
                    if (alternates) real = (waves[0].cosine * waves[1].cosine + waves[0].sine * waves[1].sine) / square, imaginary = (waves[0].cosine * waves[1].sine - waves[0].sine * waves[1].cosine) / square;
                }
                const double size = hypot(real, imaginary), degrees = atan2(imaginary, real) * 180.0 / M_PI;
                if (chosen[0] == chosen[1]) ImGui::TextDisabled("Choose two different ones");
                else if (is_impedance && alternates) {
                    ImGui::Text("Impedance %.4g, the voltage is %.3g deg %s", size, fabs(degrees), degrees >= 0.0 ? "ahead" : "behind");
                    ImGui::SetItemTooltip("The amplitude of the voltage by the one of the current, and the phase between them.\nBehind a coil the current is late, so the voltage is ahead of it. In a capacitor it is behind");
                    ImGui::Text("Resistance %.4g, reactance %.4g", real, imaginary);
                    ImGui::SetItemTooltip("The part of the voltage that follows the current, and the one that is a quarter of a period away.\nA negative resistance gives energy, or one of them is measured in the opposite direction: see Turn");
                    if (imaginary > 0.0) ImGui::Text("Like an inductance of %.4g", imaginary / waves[1].frequency);
                    else if (imaginary < 0.0) ImGui::Text("Like a capacitance of %.4g", -1.0 / (imaginary * waves[1].frequency));
                    ImGui::Text("Mean power %.4g", 0.5 * (waves[0].cosine * waves[1].cosine + waves[0].sine * waves[1].sine) + waves[0].mean * waves[1].mean);
                } else if (is_impedance) {
                    ImGui::Text("Resistance %.4g, power %.4g", values[0] / values[1], values[0] * values[1]);
                    ImGui::SetItemTooltip("The voltage by the current, and their product, at this moment");
                } else {
                    const char* name = is_capacitance ? "Capacitance" : is_inductance ? "Inductance" : "One by the other";
                    if (alternates && (is_capacitance || is_inductance)) ImGui::Text("%s %.4g", name, real);
                    else if (alternates) ImGui::Text("%s %.4g, %.3g deg %s", name, size, fabs(degrees), degrees >= 0.0 ? "ahead" : "behind");
                    else ImGui::Text("%s %.4g", name, values[0] / values[1]);
                    ImGui::SetItemTooltip(is_capacitance ? "The charge of a plate by the voltage from it to the other one" : is_inductance ? "The magnetic flux inside of the circuit by its current" : "If both alternate, of their amplitudes, and the phase of the first one with respect to the second one");
                }
            }
            if (interface->probe_count > 0 || interface->meter_count > 0) {
                ImGui::SetNextItemWidth(200.0f);
                floatSlider("Time shown", &interface->shown_probe_time, 0.1f, 100.0f, "%.2f", DEFAULT_PROBE_TIME);
            }
            if (interface->has_profile) {
                ImGui::TextDisabled("%s along the line, from its white end", QUANTITY_NAMES[interface->quantity]);
                const PlotLine line = {distances, profile, profile_count, IM_COL32(230, 232, 238, 255)};
                ImGui::PushID("profile"); // it can have the same name as the other one
                drawPlot("distance", QUANTITY_NAMES[interface->quantity], &line, 1, 0.0f, (float)length, QUANTITY_HAS_NEGATIVES[interface->quantity]);
                ImGui::PopID();
                if (interface->has_flows) ImGui::Text("Power across the line, on average: %.4g", fabs(powerAcrossProfile(interface)));
                else ImGui::TextDisabled("Power across the line, only in 2D");
                ImGui::SetItemTooltip("Energy that crosses it per unit of time, towards the side of the arrow");
            }
        }
        {
            // When it grows it goes up and not out of the view
            const ImVec2 position = ImGui::GetWindowPos();
            const float height = ImGui::GetWindowSize().y, lowest = view_position.y + view_size.y - 12.0f;
            if (height > interface->measures_height && position.y + height > lowest) ImGui::SetWindowPos(ImVec2(position.x, fmaxf(lowest - height, view_position.y + 12.0f)));
            interface->measures_height = height;
        }
        ImGui::End();

        if (saves_data) {
            char path[MAX_PATH_LENGTH] = "";
            bool is_saved = true;
            for (int i = 0; i < 3; i++) {
                if (i == 0 ? interface->probe_count == 0 : i == 1 ? !interface->has_profile : interface->meter_count == 0) continue;
                interfaceCapturePath(interface, i == 0 ? "_probes.csv" : i == 1 ? "_profile.csv" : "_meters.csv", path, sizeof(path));
                FILE* file = fopen(path, "w");
                is_saved = is_saved && file;
                if (!file) continue;
                if (i == 0) {
                    fprintf(file, "time");
                    for (int j = 0; j < interface->probe_count; j++) fprintf(file, ",probe %d (%.6g %.6g)", j + 1, interface->probes[j].x, interface->probes[j].y);
                    fprintf(file, "\n");
                    for (int j = 0; j < sample_count; j++) {
                        fprintf(file, "%.7g", times[j]);
                        for (int k = 0; k < interface->probe_count; k++) {
                            const float value = values[k * MAX_PROBE_SAMPLES + j];
                            fprintf(file, isnan(value) ? "," : ",%.7g", value);
                        }
                        fprintf(file, "\n");
                    }
                } else if (i == 2) {
                    fprintf(file, "time");
                    for (int j = 0; j < interface->meter_count; j++) {
                        const Meter* meter = &interface->meters[j];
                        char name[8];
                        meterName(interface, j, name, sizeof(name));
                        fprintf(file, ",%s (%.6g %.6g to %.6g %.6g)", name, meter->ends[0].x, meter->ends[0].y, meter->ends[1].x, meter->ends[1].y);
                        if (meter->type == METER_CURRENT) fprintf(file, ",%s with displacement", name);
                    }
                    fprintf(file, "\n");
                    for (int j = 0; j < meter_sample_count; j++) {
                        fprintf(file, "%.7g", meter_times[j]);
                        for (int k = 0; k < 2 * interface->meter_count; k++) {
                            if (k % 2 && interface->meters[k / 2].type != METER_CURRENT) continue;
                            const float value = meter_values[(k / 2 + (k % 2 ? MAX_METERS : 0)) * MAX_PROBE_SAMPLES + j];
                            fprintf(file, isnan(value) ? "," : ",%.7g", value);
                        }
                        fprintf(file, "\n");
                    }
                } else {
                    fprintf(file, "distance,x,y,%s\n", QUANTITY_NAMES[interface->quantity]);
                    for (int j = 0; j < profile_count; j++) {
                        const double t = (double)j / (profile_count - 1);
                        fprintf(file, "%.7g,%.7g,%.7g", distances[j], start->x + t * (end->x - start->x), start->y + t * (end->y - start->y));
                        fprintf(file, isnan(profile[j]) ? ",\n" : ",%.7g\n", profile[j]);
                    }
                }
                is_saved = fclose(file) == 0 && is_saved;
            }
            snprintf(interface->saved_message, sizeof(interface->saved_message), is_saved ? "Saved %s" : "Could not save %s", path);
        }
        scratch->used = scratch_start;
    }

    // Power of each element
    if (interface->powers_are_shown && !interface->is_editing && interface->settings.view_mode == VIEW_MODE_2D && interface->status.is_valid && interface->simulation->has_conductors) {
        const size_t scratch_start = scratch->used;
        const PowerSamples* samples = interface->power_samples;
        const int sample_count = samples->count < MAX_PROBE_SAMPLES ? (int)samples->count : MAX_PROBE_SAMPLES;
        float* times = memoryArenaPushArrayUncleared<float>(scratch, 4 * MAX_PROBE_SAMPLES);
        float *batteries = times + MAX_PROBE_SAMPLES, *heats = batteries + MAX_PROBE_SAMPLES, *others = heats + MAX_PROBE_SAMPLES;
        for (int i = 0; i < sample_count; i++) {
            const int position = (int)((samples->count - sample_count + i) % MAX_PROBE_SAMPLES);
            times[i] = samples->times[position], batteries[i] = samples->batteries[position], heats[i] = samples->heats[position], others[i] = batteries[i] - heats[i];
        }
        ImGui::SetNextWindowPos(ImVec2(view_position.x + view_size.x - 90.0f, view_position.y + 12.0f), ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f));
        ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(INFINITY, fmaxf(view_size.y - 24.0f, 100.0f)));
        if (ImGui::Begin("Power", &interface->powers_are_shown, ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoFocusOnAppearing)) {
            ImGui::Dummy(ImVec2(300.0f, 0.0f));
            const float last_time = sample_count > 0 ? times[sample_count - 1] : 0.0f, first_time = fmaxf(last_time - interface->shown_probe_time, 0.0f);
            int first = 0;
            while (first < sample_count && times[first] < first_time) first++;
            const ImU32 colors[3] = {IM_COL32(235, 90, 80, 255), PROBE_COLORS[1], PROBE_COLORS[3]};
            const PlotLine lines[3] = {{times + first, batteries + first, sample_count - first, colors[0], false, "Batteries"}, {times + first, heats + first, sample_count - first, colors[1], false, "Heat"}, {times + first, others + first, sample_count - first, colors[2], false, "To the fields"}};
            drawPlot("time", "power", lines, 3, first_time, first_time + interface->shown_probe_time, true);
            ImGui::SetItemTooltip("Energy in each unit of time: what the batteries give, what turns into heat, and the rest, that goes to the electric\nand the magnetic fields, and to the waves that leave. If it is negative the fields give it back");
            for (int i = 0; i < 3 && sample_count > 0; i++) {
                if (i > 0) ImGui::SameLine();
                ImGui::TextColored(ImColor(colors[i]), "%s %.3g", lines[i].name, (i == 0 ? batteries : i == 1 ? heats : others)[sample_count - 1]);
            }
            if (ImGui::BeginTable("elements", 3, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableSetupColumn("Element");
                ImGui::TableSetupColumn("Gives");
                ImGui::TableSetupColumn("Heat");
                ImGui::TableHeadersRow();
                for (int i = 0; i < scene->shape_count; i++) {
                    if (interface->element_cell_counts[i] == 0) continue;
                    char name[8];
                    elementName(scene, i, name, sizeof(name));
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextUnformatted(name);
                    ImGui::TableNextColumn();
                    if (scene->shapes[i].electromotive_field > 0.0) ImGui::Text("%.4g", samples->element_batteries[i]);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.4g", samples->element_heats[i]);
                }
                ImGui::EndTable();
            }
        }
        ImGui::End();
        scratch->used = scratch_start;
    }

    // Statistics of the charges
    if (interface->statistics_are_shown && !interface->is_editing && interface->status.is_valid && interface->statistics->sample_count > 0 && interface->statistics->species_count > 0) {
        const size_t scratch_start = scratch->used;
        const ChargeStatistics* statistics = interface->statistics;
        ImGui::SetNextWindowPos(ImVec2(view_position.x + view_size.x - 90.0f, view_position.y + 12.0f), ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f));
        ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(INFINITY, fmaxf(view_size.y - 24.0f, 100.0f)));
        if (ImGui::Begin("Statistics", &interface->statistics_are_shown, ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoFocusOnAppearing)) {
            ImGui::Dummy(ImVec2(380.0f, 0.0f));
            const bool is_relativistic = statistics->is_relativistic;
            const ImU32 x_color = PROBE_COLORS[0], y_color = PROBE_COLORS[3], white = IM_COL32(230, 232, 238, 255);

            // Which ones. Two beams of the same are one
            if (interface->shown_species >= statistics->species_count) interface->shown_species = 0;
            char labels[MAX_PULSES][96];
            for (int i = 0; i < statistics->species_count; i++) {
                const ChargeSpecies* species = &statistics->species[i];
                snprintf(labels[i], sizeof(labels[i]), "%d with charge %.3g and mass %.3g", species->count, species->charge, species->mass);
            }
            const ChargeSpecies* species = &statistics->species[interface->shown_species];
            if (statistics->species_count > 1) {
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::BeginCombo("##species", labels[interface->shown_species])) {
                    for (int i = 0; i < statistics->species_count; i++) {
                        ImGui::PushID(i);
                        if (ImGui::Selectable(labels[i], i == interface->shown_species)) interface->shown_species = i;
                        ImGui::PopID();
                    }
                    ImGui::EndCombo();
                }
            } else {
                ImGui::TextUnformatted(labels[0]);
            }

            if (ImGui::CollapsingHeader("Speeds", ImGuiTreeNodeFlags_DefaultOpen)) {
                const int curve_count = 128;
                float* steps_x = memoryArenaPushArrayUncleared<float>(scratch, 2 * MAX_SPEED_BINS);
                float* steps_y = memoryArenaPushArrayUncleared<float>(scratch, 2 * MAX_SPEED_BINS);
                float* curve_x = memoryArenaPushArrayUncleared<float>(scratch, curve_count);
                float* curve_y = memoryArenaPushArrayUncleared<float>(scratch, curve_count);
                const int bin_count = species->count > 0 ? species->bin_count : 0;
                for (int i = 0; i < 2 * bin_count; i++) {
                    steps_x[i] = (float)(species->speed_range * ((i + 1) / 2) / bin_count);
                    steps_y[i] = species->densities[i / 2];
                }
                for (int i = 0; i < curve_count; i++) {
                    curve_x[i] = (float)(species->speed_range * i / (curve_count - 1));
                    curve_y[i] = (float)equilibriumSpeedDensity(statistics, species, curve_x[i]);
                }
                const PlotLine lines[2] = {{steps_x, steps_y, 2 * bin_count, y_color, true, "charges"}, {curve_x, curve_y, curve_count, white, false, "equilibrium"}};
                drawPlot(is_relativistic ? "momentum / mass" : "speed", "probability density", lines, 2, 0.0f, (float)species->speed_range, false);
                ImGui::SetItemTooltip("How many there are at each %s, without the mean velocity.\nThe white line is the distribution of %s, the one of equilibrium with the same temperature", is_relativistic ? "momentum" : "speed", is_relativistic ? "Maxwell-Juttner" : "Maxwell");
                ImGui::TextColored(ImColor(y_color), "charges");
                ImGui::SameLine();
                ImGui::TextColored(ImColor(white), "equilibrium");
                ImGui::SameLine(190.0f);
                ImGui::TextDisabled("Mean velocity %.3g, %.3g", species->mean_velocity.x, species->mean_velocity.y);
            }

            if (ImGui::CollapsingHeader("Phase space", ImGuiTreeNodeFlags_DefaultOpen)) {
                const double range = statistics->velocity_range > 0.0 ? statistics->velocity_range : 1.0;
                const PlotFrame plot = plotBegin({"x", -1.0, 1.0}, {is_relativistic ? "momentum / mass" : "velocity along x", -range, range}, 140.0f);
                ImGui::SetItemTooltip("A dot for each charge: where it is along x, and its %s along x", is_relativistic ? "momentum divided by its mass" : "velocity");
                const float radius = statistics->point_count > 2000 ? 0.75f : 1.25f;
                bool has_color[2][2] = {};
                for (int i = 0; i < statistics->point_count; i++) {
                    const ChargePoint* point = &statistics->points[i];
                    const int sign = statistics->species[point->species].charge >= 0.0;
                    const ImVec2 position = plotPoint(&plot, point->position[0], point->velocity[0]);
                    plot.draw_list->AddRectFilled(ImVec2(position.x - radius, position.y - radius), ImVec2(position.x + radius, position.y + radius), PHASE_COLORS[sign][point->started_forwards]);
                    has_color[sign][point->started_forwards] = true;
                }
                plotEnd(&plot);
                // What the colors are, only if they say something
                for (int sign = 0, count = 0; sign < 2; sign++) {
                    const char* names[2] = {sign ? "positive, others" : "negative, others", sign ? "positive, started to the right" : "negative, started to the right"};
                    for (int i = 1; i >= 0; i--) {
                        if (!has_color[sign][i]) continue;
                        if (count++ % 2) ImGui::SameLine(250.0f);
                        ImGui::TextColored(ImColor(PHASE_COLORS[sign][i]), "%s", i == 0 && !has_color[sign][1] ? (sign ? "positive" : "negative") : names[i]);
                    }
                }
            }

            // What is kept, in order
            const int sample_count = statistics->sample_count < MAX_STATISTICS_SAMPLES ? (int)statistics->sample_count : MAX_STATISTICS_SAMPLES;
            const int64_t first_sample = statistics->sample_count - sample_count;
            float* times = memoryArenaPushArrayUncleared<float>(scratch, MAX_STATISTICS_SAMPLES);
            float* values = memoryArenaPushArrayUncleared<float>(scratch, ENERGY_COUNT * MAX_STATISTICS_SAMPLES);
            for (int i = 0; i < sample_count; i++) times[i] = statistics->times[(first_sample + i) % MAX_STATISTICS_SAMPLES];
            const float last_time = times[sample_count - 1], first_time = fmaxf(last_time - interface->shown_statistics_time, 0.0f);
            int first = 0;
            while (first < sample_count - 1 && times[first] < first_time) first++;

            if (ImGui::CollapsingHeader("Temperature", ImGuiTreeNodeFlags_DefaultOpen)) {
                for (int axis = 0; axis < 2; axis++) {
                    for (int i = 0; i < sample_count; i++) values[axis * MAX_STATISTICS_SAMPLES + i] = statistics->temperature_samples[interface->shown_species][axis][(first_sample + i) % MAX_STATISTICS_SAMPLES];
                }
                const PlotLine lines[2] = {{times + first, values + first, sample_count - first, x_color, false, "along x"}, {times + first, values + MAX_STATISTICS_SAMPLES + first, sample_count - first, y_color, false, "along y"}};
                drawPlot("time", "temperature", lines, 2, first_time, first_time + interface->shown_statistics_time, false);
                ImGui::SetItemTooltip("From how much the velocities differ from the mean one, in units of energy.\nIn equilibrium it is the same along x and along y");
                ImGui::TextColored(ImColor(x_color), "along x %.3g", species->temperatures[0]);
                ImGui::SameLine(190.0f);
                ImGui::TextColored(ImColor(y_color), "along y %.3g", species->temperatures[1]);
            }

            interface->spectrum_is_shown = ImGui::CollapsingHeader("Temperature of the waves", ImGuiTreeNodeFlags_DefaultOpen);
            if (interface->spectrum_is_shown && !statistics->has_plane_waves) {
                ImGui::TextDisabled("Only in periodic scenes without obstacles or lenses");
            } else if (interface->spectrum_is_shown) {
                // Both scales are logarithmic, with the temperatures divided by the one of the charges
                const double lowest = 1e-4, charge_temperature = statistics->mode_charge_temperature;
                const int mode_count = charge_temperature > 0.0 ? statistics->mode_count : 0;
                const PlotFrame plot = plotBegin({"wavelength", 2.0, 2.0 / (mode_count > 2 ? mode_count - 1 : 100), true}, {"waves / charges", lowest, 10.0, true}, 130.0f);
                const ImVec2 charges = plotPoint(&plot, 2.0, 1.0);
                plot.draw_list->AddLine(charges, ImVec2(plot.high.x, charges.y), white);
                plot.draw_list->AddText(ImVec2(charges.x + 5.0f, charges.y + 1.0f), PLOT_TEXT_COLOR, "charges");
                for (int i = 1; i < mode_count; i++) plot.draw_list->PathLineTo(plotPoint(&plot, 2.0 / i, fmax(statistics->mode_temperatures[i] / charge_temperature, 0.1 * lowest))); // also if it is 0
                plot.draw_list->PathStroke(y_color, 1.5f);
                if (plot.has_mouse && mode_count > 2) {
                    const float mouse_x = ImGui::GetIO().MousePos.x;
                    int mode = (int)lround(exp((mouse_x - plot.low.x) / (plot.high.x - plot.low.x) * log(mode_count - 1.0)));
                    mode = mode < 1 ? 1 : mode < mode_count ? mode : mode_count - 1;
                    plot.draw_list->AddLine(ImVec2(mouse_x, plot.low.y), ImVec2(mouse_x, plot.high.y), IM_COL32(120, 125, 138, 255));
                    char text[96];
                    snprintf(text, sizeof(text), "wavelength %.3g: %.3g, x %.2g", 2.0 / mode, statistics->mode_temperatures[mode], statistics->mode_temperatures[mode] / charge_temperature);
                    plot.draw_list->AddText(ImVec2(plot.high.x - 6.0f - ImGui::CalcTextSize(text).x, plot.low.y + 3.0f), y_color, text);
                }
                plotEnd(&plot);
                ImGui::SetItemTooltip("Twice the magnetic energy of the waves of each length, from the longest on the left to the shortest, divided by the temperature of the charges.\n"
                                      "In equilibrium they have the temperature of the charges, the white line. The ones shorter than the charges take extremely long to heat up");
                ImGui::SetNextItemWidth(160.0f);
                floatSlider("Averaged over", &interface->spectrum_averaging_time, 0.1f, 100.0f, "%.2f", DEFAULT_SPECTRUM_TIME);
            }

            interface->energies_are_shown = ImGui::CollapsingHeader("Energy", ImGuiTreeNodeFlags_DefaultOpen);
            if (interface->energies_are_shown) {
                static const char* const ENERGY_NAMES[ENERGY_COUNT] = {"Kinetic", "Electric", "Magnetic", "Heat", "Batteries", "Total"};
                const ImU32 colors[ENERGY_COUNT] = {PROBE_COLORS[0], PROBE_COLORS[3], PROBE_COLORS[2], PROBE_COLORS[1], IM_COL32(235, 90, 80, 255), white};
                PlotLine lines[ENERGY_COUNT];
                int line_count = 0;
                for (int i = 0; i < ENERGY_COUNT; i++) {
                    if ((i == ENERGY_HEAT && !interface->simulation->has_conductors) || (i == ENERGY_BATTERIES && !interface->simulation->has_batteries)) continue;
                    float* changes = values + i * MAX_STATISTICS_SAMPLES;
                    for (int j = 0; j < sample_count; j++) changes[j] = statistics->energy_samples[i][(first_sample + j) % MAX_STATISTICS_SAMPLES];
                    lines[line_count++] = {times + first, changes + first, sample_count - first, colors[i], false, ENERGY_NAMES[i]};
                }
                drawPlot("time", "energy change", lines, line_count, first_time, first_time + interface->shown_statistics_time, true);
                ImGui::SetItemTooltip("How much each one has changed since it is measured. All the charges count, and everything that there is in the fields.\nThe total only changes with waves or charges that enter or leave, damping and other sources. What the batteries give is subtracted from it");
                int shown_count = 0;
                for (int i = 0; i < ENERGY_COUNT && statistics->has_energies; i++) {
                    if ((i == ENERGY_HEAT && !interface->simulation->has_conductors) || (i == ENERGY_BATTERIES && !interface->simulation->has_batteries)) continue;
                    if (shown_count++ % 2) ImGui::SameLine(190.0f);
                    ImGui::TextColored(ImColor(colors[i]), "%s %.4g", ENERGY_NAMES[i], statistics->energies[i]);
                }
            }
            ImGui::SetNextItemWidth(200.0f);
            floatSlider("Time shown", &interface->shown_statistics_time, 0.1f, 100.0f, "%.2f", DEFAULT_STATISTICS_TIME);
        } else {
            interface->energies_are_shown = interface->spectrum_is_shown = false;
        }
        ImGui::End();
        scratch->used = scratch_start;
    }

    // Images
    if (wants_image && interface->image_countdown == 0) interface->image_countdown = 3;
    if (changes_recording && interface->is_recording) {
        interface->is_recording = false;
        snprintf(interface->saved_message, sizeof(interface->saved_message), "Saved %d images in %s", interface->recorded_frame_count, interface->recording_path);
    } else if (changes_recording) {
        interfaceCapturePath(interface, "_frames", interface->recording_path, sizeof(interface->recording_path));
        interface->is_recording = mkdir(interface->recording_path, 0777) == 0;
        interface->recorded_frame_count = 0;
        interface->saved_message[0] = '\0';
        if (!interface->is_recording) snprintf(interface->saved_message, sizeof(interface->saved_message), "Could not create %s", interface->recording_path);
    }

    // Changes to the selection
    if (split_position >= 0.0 && interface->selection == SELECTION_SHAPE && scene->curve_count < MAX_CURVES) {
        const int curve_index = interface->selected_curve;
        sceneFreeForm(scene, interface->selected_index);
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
    // What is being dragged is copied from the history in every frame, nothing else
    // can change meanwhile
    if (interface->is_editing && (interface->drag == DRAG_NONE || interface->drag == DRAG_VIEW)) {
        const SceneItems items = selectedItems(interface);
        const bool has_items = items.shapes || items.pulses;
        if ((wants_copy || wants_cut) && has_items) sceneCopyItems(interface->clipboard, scene, items);
        if (wants_select_all) {
            selectItems(interface, {~(uint64_t)0, ~(uint64_t)0});
            interface->tool = TOOL_SELECT;
            interface->drawn_point_count = 0;
        }
        const bool pastes = wants_paste && interface->clipboard->shape_count + interface->clipboard->pulse_count > 0;
        if (pastes || (wants_duplicate && has_items)) {
            const size_t scratch_start = scratch->used;
            const Scene* copy = interface->clipboard;
            Vector2 offset = {0.1, -0.1};
            if (pastes) {
                Vector2 low, high;
                sceneItemsBounds(copy, {~(uint64_t)0, ~(uint64_t)0}, &low, &high);
                if (pastes_at_menu) paste_center = interface->menu_point;
                offset = {paste_center.x - 0.5 * (low.x + high.x), paste_center.y - 0.5 * (low.y + high.y)};
                if (interface->snap_enabled) offset = {round(offset.x / 0.05) * 0.05, round(offset.y / 0.05) * 0.05};
            } else {
                Scene* duplicate = memoryArenaPushArrayUncleared<Scene>(scratch, 1);
                sceneCopyItems(duplicate, scene, items);
                copy = duplicate;
            }
            SceneItems pasted;
            if (scenePasteItems(scene, copy, offset, &pasted)) {
                selectItems(interface, pasted);
                interface->tool = TOOL_SELECT;
                interface->drawn_point_count = 0;
            } else {
                snprintf(interface->file_error, sizeof(interface->file_error), "There is no space for that in the scene. It can have %d shapes, %d curves, %d pulses and %d boundaries.",
                         MAX_SHAPES, MAX_CURVES, MAX_PULSES, MAX_BOUNDARY_CONDITIONS);
                shows_error = true;
            }
            scratch->used = scratch_start;
        }
        if (wants_walls && interface->selection == SELECTION_SHAPE && scene->shapes[interface->selected_index].form == FORM_GRATING) {
            SceneItems walls;
            if (sceneSeparateGrating(scene, interface->selected_index, &walls)) {
                interface->reference_count = 0; // their indices can be other ones now
                selectItems(interface, walls);
            } else {
                snprintf(interface->file_error, sizeof(interface->file_error), "There is no space to separate them in the scene. It can have %d shapes, and %d copies of all the repeaters.",
                         MAX_SHAPES, MAX_TOTAL_COPIES);
                shows_error = true;
            }
        } else if (wants_separate && has_items) {
            // One stays, the others are pasted
            Repeater repeater = sceneGetRepeater(scene, items);
            const int place_count = repeaterPlaceCount(&repeater), copies = repeaterCopyCount(&repeater) - 1;
            const int curve_count = items.shapes ? scene->shapes[interface->selected_index].curve_count : 0;
            const Motion motion = items.shapes ? scene->shapes[interface->selected_index].motion : scene->pulses[interface->selected_index].motion;
            const Vector2 center = items.shapes ? sceneShapeCenter(scene, interface->selected_index) : scenePulseCenter(&scene->pulses[interface->selected_index]);
            const Vector2 turning_point = {center.x + motion.center_offset.x, center.y + motion.center_offset.y};
            if (scene->shape_count + (items.shapes ? copies : 0) > MAX_SHAPES || scene->curve_count + copies * curve_count > MAX_CURVES
                || scene->pulse_count + (items.pulses ? copies : 0) > MAX_PULSES) {
                snprintf(interface->file_error, sizeof(interface->file_error), "There is no space to separate them in the scene. It can have %d shapes, %d curves and %d pulses.",
                         MAX_SHAPES, MAX_CURVES, MAX_PULSES);
                shows_error = true;
            } else {
                if (items.shapes) scene->shapes[interface->selected_index].repeater = {{0.0, 0.0}, 1};
                else scene->pulses[interface->selected_index].repeater = {{0.0, 0.0}, 1};
                const size_t scratch_start = scratch->used;
                Scene* object = memoryArenaPushArrayUncleared<Scene>(scratch, 1);
                sceneCopyItems(object, scene, items);
                SceneItems all = items;
                for (int i = 1; i < place_count; i++) {
                    Vector2 offset;
                    if (!repeaterOffset(&repeater, i, &offset)) continue;
                    SceneItems pasted;
                    scenePasteItems(scene, object, offset, &pasted);
                    all.shapes |= pasted.shapes;
                    all.pulses |= pasted.pulses;
                }
                if (!motionIsStill(&motion)) sceneSetMotion(scene, all, motion, turning_point); // still together
                scratch->used = scratch_start;
                selectItems(interface, all);
            }
        }
        if ((wants_delete || wants_cut) && has_items) {
            sceneRemoveItems(scene, items);
            interface->selection = SELECTION_NONE;
        }
    }

    // History. Changes are recorded when they are finished: not while dragging or
    // typing. Every recorded change restarts the simulation. A click in the view
    // finishes what was being typed, and what it drags starts from there.
    bool is_moving_with_keys = interface->is_editing && (ImGui::IsKeyDown(ImGuiKey_LeftArrow) || ImGui::IsKeyDown(ImGuiKey_RightArrow)
                                                         || ImGui::IsKeyDown(ImGuiKey_UpArrow) || ImGui::IsKeyDown(ImGuiKey_DownArrow));
    bool is_idle = !ImGui::IsAnyItemActive() && !ImGui::IsMouseDown(ImGuiMouseButton_Left) && !is_moving_with_keys;
    if (is_idle || wants_save || view_was_clicked) {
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
        } else if (is_idle && ((wants_undo && can_undo) || (wants_redo && can_redo))) {
            interface->history_position += wants_undo && can_undo ? -1 : 1;
            memcpy(scene, &interface->history[interface->history_position], sizeof(Scene));
            interface->should_restart = true;
            selectItems(interface, selectedItems(interface)); // some may not exist now
            if (interface->selection == SELECTION_SHAPE) {
                int curve_count = scene->shapes[interface->selected_index].curve_count;
                if (interface->selected_curve >= curve_count) interface->selected_curve = curve_count - 1;
            }
        }
    }

    // Files
    if (wants_next_scene) {
        sceneDirectoryList(interface->files);
        if (interface->files->count > 0) {
            const int next = (listedFile(interface->files, interface->path) + 1) % interface->files->count;
            sceneEntryPath(&interface->files->entries[next], requested_path, sizeof(requested_path));
            requested_action = FILE_ACTION_OPEN;
        }
    }
    if (wants_open_dialog) {
        sceneDirectoryList(interface->files);
        interface->file_error[0] = '\0';
        interface->path_input[0] = interface->scene_search[0] = '\0';
        interface->highlighted_file = listedFile(interface->files, interface->path);
        if (interface->highlighted_file < 0 && interface->files->count > 0) interface->highlighted_file = 0;
        interface->previewed_file = -1;
        ImGui::OpenPopup("Open scene");
    }
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Open scene", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const SceneFileList* files = interface->files;
        int* highlighted = &interface->highlighted_file;
        const float preview_side = 320.0f, height = fminf(preview_side + 230.0f, fmaxf(io->DisplaySize.y - 160.0f, 200.0f));
        ImGui::BeginGroup();
        ImGui::SetNextItemWidth(270.0f);
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        const bool searches = ImGui::InputTextWithHint("##search", "Search", interface->scene_search, sizeof(interface->scene_search));
        // Every word has to be in the name, the category or the description
        int shown[MAX_LISTED_SCENES], shown_count = 0, position = -1;
        for (int i = 0; i < files->count; i++) {
            const SceneFileEntry* entry = &files->entries[i];
            char words[sizeof(interface->scene_search)], readable_name[64], readable_category[64];
            snprintf(words, sizeof(words), "%s", interface->scene_search);
            readableName(entry->name, readable_name, sizeof(readable_name));
            readableName(entry->category, readable_category, sizeof(readable_category));
            bool is_shown = true;
            char* rest = nullptr;
            for (const char* word = strtok_r(words, " ", &rest); word; word = strtok_r(nullptr, " ", &rest)) {
                const char* const texts[] = {entry->name, readable_name, readable_category, entry->description};
                bool is_found = false;
                for (const char* text : texts) is_found = is_found || ImStristr(text, nullptr, word, nullptr);
                is_shown = is_shown && is_found;
            }
            if (!is_shown) continue;
            if (i == *highlighted) position = shown_count;
            shown[shown_count++] = i;
        }
        if (position < 0 || searches) {
            position = shown_count > 0 ? 0 : -1;
            // The first one with the text in its name is better than the ones that only mention it
            for (int i = shown_count - 1; i >= 0 && interface->scene_search[0]; i--) {
                char readable_name[64];
                readableName(files->entries[shown[i]].name, readable_name, sizeof(readable_name));
                if (ImStristr(readable_name, nullptr, interface->scene_search, nullptr)) position = i;
            }
        }
        const int step = (int)ImGui::IsKeyPressed(ImGuiKey_DownArrow) - (int)ImGui::IsKeyPressed(ImGuiKey_UpArrow);
        if (step != 0 && shown_count > 0) position = (position + step + shown_count) % shown_count;
        *highlighted = position >= 0 ? shown[position] : -1;
        const bool scrolls = step != 0 || searches || ImGui::IsWindowAppearing(), mouse_has_moved = io->MouseDelta.x != 0.0f || io->MouseDelta.y != 0.0f;
        const bool is_enter = ImGui::GetActiveID() != ImGui::GetID("##path") && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false));
        bool is_chosen = is_enter && *highlighted >= 0;
        if (is_enter && !is_chosen) ImGui::SetKeyboardFocusHere(-1); // Enter leaves the text

        const int current = listedFile(files, interface->path);
        ImGui::BeginChild("files", ImVec2(270.0f, height - ImGui::GetFrameHeightWithSpacing()), ImGuiChildFlags_Borders);
        if (shown_count == 0) ImGui::TextDisabled(files->count > 0 ? "Nothing found" : "There are no scenes");
        for (int i = 0; i < shown_count; i++) {
            const SceneFileEntry* entry = &files->entries[shown[i]];
            char readable[64], label[160];
            if (i == 0 || strcmp(entry->category, files->entries[shown[i - 1]].category) != 0) {
                readableName(entry->category, readable, sizeof(readable));
                ImGui::SeparatorText(entry->category[0] ? readable : "Other scenes");
            }
            readableName(entry->name, readable, sizeof(readable));
            snprintf(label, sizeof(label), "%s%s##%d", readable, shown[i] == current ? "  (open)" : "", shown[i]);
            if (ImGui::Selectable(label, shown[i] == *highlighted)) {
                *highlighted = shown[i];
                is_chosen = true;
            }
            if (ImGui::IsItemHovered() && mouse_has_moved) *highlighted = shown[i];
            if (shown[i] == *highlighted && scrolls) ImGui::SetScrollHereY();
        }
        ImGui::EndChild();
        ImGui::EndGroup();

        ImGui::SameLine();
        ImGui::BeginChild("preview", ImVec2(preview_side + 100.0f, height));
        if (*highlighted >= 0) {
            const SceneFileEntry* entry = &files->entries[*highlighted];
            if (interface->previewed_file != *highlighted) {
                char path[MAX_PATH_LENGTH];
                sceneEntryPath(entry, path, sizeof(path));
                interface->previewed_file = *highlighted;
                interface->preview_error[0] = '\0';
                if (!sceneFileLoad(interface->preview, path, scratch, interface->preview_error, sizeof(interface->preview_error))) memset(interface->preview, 0, sizeof(Scene));
            }
            const ImVec2 corner = ImGui::GetCursorScreenPos();
            const float side = fminf(preview_side, height - 120.0f);
            if (interface->preview_error[0]) ImGui::TextWrapped("%s", interface->preview_error);
            else {
                drawPreview(ImGui::GetWindowDrawList(), scratch, interface->preview, ImVec2(corner.x + 0.5f * (preview_side + 100.0f - side), corner.y), side);
                ImGui::Dummy(ImVec2(preview_side, side));
            }
            char readable[64];
            readableName(entry->name, readable, sizeof(readable));
            ImGui::SeparatorText(readable);
            if (entry->description[0]) ImGui::TextWrapped("%s", entry->description);
            else ImGui::TextDisabled("Without description. It is the comment at the start of its file");
        }
        ImGui::EndChild();

        ImGui::SetNextItemWidth(420.0f);
        bool opens_path = false;
        bool is_entered = ImGui::InputTextWithHint("##path", "or the path of another file", interface->path_input, sizeof(interface->path_input), ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::SameLine();
        ImGui::BeginDisabled(!interface->path_input[0] && *highlighted < 0);
        if (ImGui::Button("Open", ImVec2(110.0f, 0.0f)) || is_entered) is_chosen = opens_path = true; // a path that is written comes first
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Cancel", ImVec2(110.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) ImGui::CloseCurrentPopup();
        else if (opens_path && interface->path_input[0]) snprintf(requested_path, sizeof(requested_path), "%s", interface->path_input);
        else if (is_chosen && *highlighted >= 0) sceneEntryPath(&files->entries[*highlighted], requested_path, sizeof(requested_path));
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

    // The height of the most intense color doesn't depend on the quantity
    settings->height_scale = interface->height_scale * (interface->quantity == QUANTITY_WAVE ? 1.0f : 0.6f / fmaxf(settings->amplitude_range, 1e-4f));
    settings->solid_height = interface->solid_height;
    settings->light_strength = interface->light_enabled ? 1.0f : 0.0f;
    settings->ambient_occlusion_strength = interface->ambient_occlusion_enabled ? 3.0f : 0.0f;
    // What changes in the next frames without more input. Keys and buttons that are held move things
    interface->is_moving = (settings->view_mode == VIEW_MODE_3D && interface->orbit_enabled) || interface->image_countdown > 0 || interface->is_recording;
    for (int key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; key++) {
        if (ImGui::IsKeyDown((ImGuiKey)key)) interface->is_moving = true;
    }
    interface->has_text_cursor = io->WantTextInput;

    ImGui::Render();
}
