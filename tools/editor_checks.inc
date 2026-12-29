// Scripted checks of the editor, added to the end of interface.cpp by
// instrument.py. They send mouse and keyboard events, one step per frame.

static int test_failures;
static void expect(bool ok, const char* what) { printf("%s %s\n", ok ? "ok    " : "FAILED", what); fflush(stdout); test_failures += !ok; }
static ImVec2 at(Interface* i, double x, double y) {
    ImVec2 s = ImGui::GetIO().DisplayFramebufferScale; RenderSettings* r = &i->settings;
    float w = r->viewport_width / s.x, h = r->viewport_height / s.y, k = topDownPixelsPerUnit(&r->top_down_view, w, h);
    return ImVec2(r->viewport_x / s.x + w * 0.5f + ((float)x - r->top_down_view.center_x) * k, r->viewport_y / s.y + h * 0.5f - ((float)y - r->top_down_view.center_y) * k);
}
static void testInput(Interface* i, GLFWwindow*) {
    ImGuiIO* io = &ImGui::GetIO();
    static int frame; int f = ++frame; i->thread_count = 1 + f % i->max_thread_count; i->pins_threads = f % 3 != 0; Scene* s = i->scene; char error[256];
    #define MOVE(ax, ay) { ImVec2 pos_ = at(i, ax, ay); io->AddMousePosEvent(pos_.x, pos_.y); }
    #define DOWN io->AddMouseButtonEvent(0, true)
    #define UP io->AddMouseButtonEvent(0, false)
    #define KEY(k, d) io->AddKeyEvent(k, d)
    #define CHORD(start, k, sh) if (f == start) { KEY(ImGuiMod_Ctrl, true); if (sh) KEY(ImGuiMod_Shift, true); KEY(k, true); } if (f == start + 1) { KEY(k, false); KEY(ImGuiMod_Ctrl, false); KEY(ImGuiMod_Shift, false); }
    #define TAP(start, k) if (f == start) KEY(k, true); if (f == start + 1) KEY(k, false);
    static double anchor_x; static int shapes;
    // drag the ellipse
    if (f == 10) MOVE(0.5, -0.5); if (f == 12) DOWN; if (f == 14) MOVE(0.6, -0.45); if (f == 16) MOVE(0.7, -0.4); if (f == 18) UP;
    if (f == 21) { expect(i->selection == SELECTION_SHAPE && i->selected_index == 1, "click selects the ellipse");
        expect(fabs(s->curves[1].parameters[0] - 0.7) < 0.005 && fabs(s->curves[1].parameters[1] + 0.4) < 0.005, "drag moves it"); expect(i->history_count == 2, "one undo entry per drag"); }
    CHORD(22, ImGuiKey_Z, false) if (f == 26) expect(s->curves[1].parameters[0] == 0.5, "undo");
    CHORD(27, ImGuiKey_Z, true) if (f == 31) expect(fabs(s->curves[1].parameters[0] - 0.7) < 0.005, "redo");
    // radius handle, with rotation 34
    if (f == 32) MOVE(s->curves[1].parameters[0] + 0.25 * cos(34 * M_PI / 180), s->curves[1].parameters[1] + 0.25 * sin(34 * M_PI / 180));
    if (f == 34) DOWN; if (f == 36) MOVE(s->curves[1].parameters[0] + 0.1, s->curves[1].parameters[1]); if (f == 37) MOVE(s->curves[1].parameters[0] + 0.15, s->curves[1].parameters[1]); if (f == 39) UP;
    if (f == 42) expect(fabs(s->curves[1].parameters[2] - 0.15) < 0.005 && fabs(s->curves[1].parameters[4]) < 2, "radius handle changes radius and rotation");
    // blob: select by outline, drag an anchor
    if (f == 44) { Vector2 p = curveEvaluate(&s->curves[3], 0.5); MOVE(p.x, p.y); } if (f == 46) DOWN; if (f == 47) UP;
    if (f == 49) expect(i->selected_index == 2 && i->selected_curve == 1, "click on an outline selects the curve");
    if (f == 50) { anchor_x = s->curves[3].parameters[0]; MOVE(s->curves[3].parameters[0], s->curves[3].parameters[1]); } if (f == 52) DOWN; if (f == 54) MOVE(0.3, 0.45); if (f == 56) MOVE(0.35, 0.45); if (f == 58) UP;
    if (f == 61) { expect(fabs(s->curves[3].parameters[0] - 0.35) < 0.005 && anchor_x != 0.35, "anchor handle"); expect(sceneValidate(s, error, sizeof(error)), "the shape stays closed"); expect(!i->status.error[0] && i->status.is_valid, "it is simulated"); }
    // smooth joint
    if (f == 62) { sceneAddPulse(s, {-0.7, 0.7}, 0.08, 1); }
    if (f == 66) MOVE(-0.7, 0.7); if (f == 68) DOWN; if (f == 70) MOVE(-0.6, 0.6); if (f == 71) MOVE(-0.5, 0.6); if (f == 73) UP;
    if (f == 76) expect(i->selection == SELECTION_PULSE && fabs(s->pulses[0].center.x + 0.5) < 0.005, "pulses can be dragged");
    // draw tool
    if (f == 78) { i->tool = TOOL_DRAW; shapes = s->shape_count; }
    { const double p[4][2] = {{-0.9, 0.1}, {-0.6, 0.1}, {-0.75, 0.35}, {-0.9, 0.1}}; for (int k = 0; k < 4; k++) { if (f == 80 + 6 * k) MOVE(p[k][0], p[k][1]); if (f == 82 + 6 * k) DOWN; if (f == 84 + 6 * k) UP; } }
    if (f == 106) { expect(s->shape_count == shapes + 1 && s->shapes[shapes].curve_count == 3, "drawing a triangle"); expect(i->tool == TOOL_SELECT && i->selection == SELECTION_SHAPE, "it is selected"); }
    CHORD(107, ImGuiKey_D, false) if (f == 110) expect(s->shape_count == shapes + 2, "duplicate");
    TAP(111, ImGuiKey_Delete) if (f == 114) expect(s->shape_count == shapes + 1, "delete");
    // broken scene: message, and the program goes on
    if (f == 115) s->pulses[0].radius = -1; if (f == 119) { expect(i->status.error[0] && i->status.is_valid, "a wrong scene shows an error and keeps the simulation"); printf("       %s\n", i->status.error); }
    CHORD(120, ImGuiKey_Z, false) if (f == 124) expect(!i->status.error[0], "undo fixes it");
    // view
    if (f == 125) { MOVE(0.5, 0.5); io->AddMouseWheelEvent(0, 3); } if (f == 129) { ImVec2 p = at(i, 0.5, 0.5); printf("       zoom %.3f, point %.1f %.1f, mouse %.1f %.1f\n", i->settings.top_down_view.zoom, p.x, p.y, io->MousePos.x, io->MousePos.y); expect(i->settings.top_down_view.zoom > 1.4 && fabsf(p.x - io->MousePos.x) < 1.6f && fabsf(p.y - io->MousePos.y) < 1.6f, "zoom keeps the point under the mouse"); i->settings.top_down_view = {0, 0, 1}; }
    TAP(130, ImGuiKey_Tab) if (f == 133) expect(i->settings.view_mode == VIEW_MODE_3D && !i->is_editing && !io->WantTextInput, "Tab changes to 3D");
    TAP(134, ImGuiKey_Tab) if (f == 137) { expect(i->settings.view_mode == VIEW_MODE_2D && !io->WantTextInput, "Tab goes back"); i->is_editing = true; }
    // files
    if (f == 138) { remove("build/tools/checks.scene"); snprintf(i->path, sizeof(i->path), "build/tools/checks.scene"); }
    CHORD(139, ImGuiKey_S, false) if (f == 143) { static uint8_t memory[8 << 20]; MemoryArena a = {memory, sizeof(memory), 0}; Scene* l = memoryArenaPushArray<Scene>(&a, 1);
        expect(sceneFileLoad(l, "build/tools/checks.scene", &a, error, sizeof(error)) && l->shape_count == s->shape_count, "Ctrl+S saves the edited scene"); expect(!memcmp(s, i->saved_scene, sizeof(Scene)), "nothing left to save"); }
    if (f == 144) s->damping = 0.5; CHORD(147, ImGuiKey_Q, false)
    if (f == 151) { expect(!i->should_quit && ImGui::IsPopupOpen("Unsaved changes", ImGuiPopupFlags_AnyPopup), "quitting with changes asks first"); }
    TAP(152, ImGuiKey_Escape) if (f == 156) expect(!i->should_quit && i->pending_action == FILE_ACTION_NONE && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup), "Esc cancels");
    CHORD(157, ImGuiKey_O, false) if (f == 161) { expect(ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup) && i->files->count == 5, "open dialog lists the scenes"); } TAP(162, ImGuiKey_Escape)
    if (f == 166) { memcpy(i->saved_scene, s, sizeof(Scene)); } TAP(167, ImGuiKey_N) if (f == 171) expect(strstr(i->path, "/scenes/") != nullptr, "N opens the next scene");
    if (f == 172) { i->settings.grid_size = 256; i->cells_per_vertex = 2; i->should_restart = true; } if (f == 176) expect(i->status.cells_per_side == 512, "the resolution can change while running");
    CHORD(178, ImGuiKey_N, false) if (f == 182) expect(s->shape_count == 0 && !i->path[0] && i->status.is_valid && i->is_editing, "new scene");
    // buttons of the toolbar, by position
    if (f >= 184 && f < 184 + 40) { int k = (f - 184) / 8, r = (f - 184) % 8; static const float xs[5] = {165, 254, 340, 407, 481}; if (r == 0) io->AddMousePosEvent(i->settings.viewport_x / io->DisplayFramebufferScale.x + xs[k], i->settings.viewport_y / io->DisplayFramebufferScale.y - 23); if (r == 2) DOWN; if (r == 4) UP; }
    if (f == 226) { printf("       %d shapes, %d pulses\n", s->shape_count, s->pulse_count); expect(s->shape_count == 4 && s->pulse_count == 1, "toolbar buttons add shapes"); expect(!i->status.error[0], "the new shapes are valid"); }
    CHORD(228, ImGuiKey_Q, false) if (f == 232) memcpy(i->saved_scene, s, sizeof(Scene));
    if (f == 236) expect(false, "it should have quit");
    if (f == 231) { printf("%d failures, interface memory %zu KB\n", test_failures, i->allocator.region.used / 1024); fflush(stdout); }
}
// T2
static void testInput2(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame; static const int hold = getenv("HOLD") ? atoi(getenv("HOLD")) : 1 << 30;
    if (frame >= hold) return; int f = ++frame;
    float w = i->settings.viewport_width / io->DisplayFramebufferScale.x, h = i->settings.viewport_height / io->DisplayFramebufferScale.y;
    double k = topDownPixelsPerUnit(&i->settings.top_down_view, w, h), m = 16 / k;
    static double cx, cy, hx, hy, rx, x0, y0; static int n, curves, shapes; static Vector2 before;
    double* e = s->curves[1].parameters;
    #define BOX { double c = cos(e[4] * M_PI / 180), d = sin(e[4] * M_PI / 180); cx = e[0]; cy = e[1]; hx = hypot(e[2] * c, e[3] * d); hy = hypot(e[2] * d, e[3] * c); rx = e[2]; }
    #define DRAGFROM(start, ax, ay, bx, by) if (f == start) MOVE(ax, ay); if (f == start + 2) DOWN; if (f == start + 4) MOVE(0.5 * ((ax) + (bx)), 0.5 * ((ay) + (by))); if (f == start + 6) MOVE(bx, by); if (f == start + 9) UP;
    if (f == 5) i->is_editing = true;
    if (f == 8) MOVE(0.5, -0.5); if (f == 9) expect(true, "start"); if (f == 11) DOWN; if (f == 12) UP;
    if (f == 15) { expect(i->selection == SELECTION_SHAPE && i->selected_index == 1, "ellipse selected"); BOX n = i->history_count; }
    { double L = hy + 2 * m, a = (90 + 40) * M_PI / 180; DRAGFROM(16, cx, cy + L, cx + L * cos(a), cy + L * sin(a)) }
    if (f == 29) { printf("       rotation %.2f\n", e[4]); expect(fabs(e[4] - 74) < 1 && fabs(e[0] - cx) < 1e-9 && fabs(e[2] - rx) < 1e-9, "the round handle rotates"); expect(i->history_count == n + 1, "one undo entry"); BOX }
    if (f == 30) KEY(ImGuiMod_Shift, true);
    { double L = hy + 2 * m, a = (90 - 34) * M_PI / 180; DRAGFROM(31, cx, cy + L, cx + L * cos(a), cy + L * sin(a)) }
    if (f == 43) { KEY(ImGuiMod_Shift, false); printf("       rotation %.2f\n", e[4]); } if (f == 45) { expect(fabs(e[4] - 44) < 1, "Shift rotates in steps of 15 degrees"); BOX }
    { double px = cx + hx + m, py = cy - hy - m; DRAGFROM(46, px, py, cx + (px - cx) * 0.6, cy + (py - cy) * 0.6) }
    if (f == 59) { printf("       radius %.4f -> %.4f\n", rx, e[2]); expect(fabs(e[2] / rx - 0.6) < 0.02, "the square handle scales"); x0 = e[0]; n = i->history_count; }
    TAP(60, ImGuiKey_RightArrow) TAP(64, ImGuiKey_RightArrow) if (f == 68) { expect(fabs(e[0] - x0 - 0.01) < 1e-9, "arrows move the selection"); expect(i->history_count == n + 2, "each tap can be undone"); n = i->history_count; x0 = e[0]; }
    if (f > 69 && f < 129) usleep(16000);
    if (f == 69) KEY(ImGuiKey_UpArrow, true); if (f == 129) KEY(ImGuiKey_UpArrow, false); if (f == 128) y0 = e[1]; if (f == 133) { printf("       moved %.3f\n", e[1] - cy); expect(e[1] > cy + 0.02 && i->history_count == n + 1, "holding an arrow is a single change"); BOX }
    if (f == 134) KEY(ImGuiMod_Shift, true); DRAGFROM(135, cx, cy, cx - 0.2, cy + 0.05) if (f == 147) KEY(ImGuiMod_Shift, false);
    if (f == 149) expect(fabs(e[1] - cy) < 1e-9 && fabs(e[0] - cx + 0.2) < 0.01, "Shift moves in a straight line");
    // double click on the blob
    if (f == 150) { before = curveEvaluate(&s->curves[3], 0.3); curves = s->shapes[2].curve_count; MOVE(before.x, before.y); }
    if (f == 152) DOWN; if (f == 153) UP; if (f == 155) DOWN; if (f == 156) UP;
    if (f == 160) { expect(s->shapes[2].curve_count == curves + 1 && i->selection == SELECTION_SHAPE && i->selected_index == 2, "double click adds a point"); const Curve* c = &s->curves[s->shapes[2].first_curve + i->selected_curve + 1]; Vector2 p = curveEvaluate(c, 0); expect(hypot(p.x - before.x, p.y - before.y) < 0.01, "where the mouse was"); char error[256]; expect(sceneValidate(s, error, 256), "the scene is still valid"); }
    CHORD(161, ImGuiKey_Z, false) if (f == 165) expect(s->shapes[2].curve_count == curves, "undo removes it");
    TAP(166, ImGuiKey_Escape) TAP(170, ImGuiKey_Escape) TAP(174, ImGuiKey_Escape) if (f == 178) expect(!i->should_quit && i->selection == SELECTION_NONE && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup), "Esc never quits from the editor");
    TAP(179, ImGuiKey_Tab) if (f == 182) expect(i->settings.view_mode == VIEW_MODE_3D && !i->is_editing, "Tab to 3D"); TAP(183, ImGuiKey_Tab) if (f == 186) expect(i->settings.view_mode == VIEW_MODE_2D && i->is_editing, "Tab goes back to the editor");
    if (f == 187) { i->tool = TOOL_DRAW; shapes = s->shape_count; }
    { const double p[5][2] = {{-0.9, 0.1}, {-0.6, 0.1}, {-0.2, 0.9}, {-0.75, 0.35}, {-0.9, 0.3}}; for (int j = 0; j < 5; j++) { int t = 188 + 6 * j + (j > 2 ? 6 : 0); if (f == t) MOVE(p[j][0], p[j][1]); if (f == t + 2) DOWN; if (f == t + 4) UP; } }
    TAP(207, ImGuiKey_Backspace) if (f == 210) expect(i->drawn_point_count == 2, "Backspace removes the last point");
    TAP(226, ImGuiKey_Enter) if (f == 230) expect(s->shape_count == shapes + 1 && s->shapes[shapes].curve_count == 4, "Enter closes the contour");
    // a domain sized container: the handles stay in the view
    if (f == 231) { s->shapes[1].type = SHAPE_CONTAINER; e[0] = e[1] = e[4] = 0; e[2] = e[3] = 1.3; i->selection = SELECTION_SHAPE; i->selected_index = 1; i->selected_curve = 0; }
    { double top = (0.5 * h - 16) / k; DRAGFROM(236, 0.0, top, -top * 0.5, top * 0.8660254) } if (f == 249) { printf("       rotation %.2f\n", e[4]); expect(fabs(e[4] - 30) < 1.5, "handles of big shapes stay in the view"); }
    if (f == 250) { printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
