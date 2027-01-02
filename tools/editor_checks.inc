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
    static int frame; int f = ++frame; i->guides_enabled = false; i->thread_count = 1 + f % i->max_thread_count; i->pins_threads = f % 3 != 0; Scene* s = i->scene; char error[256];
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
    CHORD(157, ImGuiKey_O, false) if (f == 161) { expect(ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup) && i->files->count == 40, "open dialog lists the scenes"); } TAP(162, ImGuiKey_Escape)
    if (f == 166) { memcpy(i->saved_scene, s, sizeof(Scene)); } TAP(167, ImGuiKey_N) if (f == 171) expect(strstr(i->path, "/scenes/") != nullptr, "N opens the next scene");
    if (f == 172) { i->settings.grid_size = 256; i->cells_per_vertex = 2; i->should_restart = true; } if (f == 176) expect(i->status.cells_per_side == 512, "the resolution can change while running");
    CHORD(178, ImGuiKey_N, false) if (f == 182) expect(s->shape_count == 0 && !i->path[0] && i->status.is_valid && i->is_editing, "new scene");
    // buttons of the toolbar, by position, and a click in the view for each
    if (f >= 184 && f < 184 + 96) { int k = (f - 184) / 16, r = (f - 184) % 16; static const float xs[6] = {125, 183, 253, 317, 369, 601}; if (r == 0) io->AddMousePosEvent(i->settings.viewport_x / io->DisplayFramebufferScale.x + xs[k], i->settings.viewport_y / io->DisplayFramebufferScale.y - 23); if (r == 2 || r == 10) DOWN; if (r == 4 || r == 12) UP;
        if (r == 7) { expect(i->tool == (k == 5 ? TOOL_PULSE : TOOL_CIRCLE + k), "toolbar button chooses the tool"); expect(s->shape_count + s->pulse_count == k, "and adds nothing yet"); }
        if (r == 8) MOVE(-0.6 + 0.25 * k, 0.4 - 0.2 * k); if (r == 15) expect(s->shape_count + s->pulse_count == k + 1 && i->tool == TOOL_SELECT, "a click in the view places it"); }
    if (f == 282) { printf("       %d shapes, %d pulses\n", s->shape_count, s->pulse_count); expect(s->shape_count == 5 && s->pulse_count == 1, "toolbar tools add shapes"); expect(!i->status.error[0], "the new shapes are valid");
        expect(fabs(s->curves[0].parameters[0] + 0.6) < 0.005 && fabs(s->pulses[0].center.x - 0.65) < 0.005, "where the mouse was"); }
    CHORD(284, ImGuiKey_Q, false) if (f == 288) memcpy(i->saved_scene, s, sizeof(Scene));
    if (f == 292) expect(false, "it should have quit");
    if (f == 287) { printf("%d failures, interface memory %zu KB\n", test_failures, i->allocator.region.used / 1024); fflush(stdout); }
}
// T2
static void testInput2(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame; static const int hold = getenv("HOLD") ? atoi(getenv("HOLD")) : 1 << 30;
    if (frame >= hold) return; int f = ++frame; i->guides_enabled = false;
    float w = i->settings.viewport_width / io->DisplayFramebufferScale.x, h = i->settings.viewport_height / io->DisplayFramebufferScale.y;
    double k = topDownPixelsPerUnit(&i->settings.top_down_view, w, h), m = 16 / k;
    static double cx, cy, hx, hy, rx, x0, y0; static int n, curves, shapes; static Vector2 before;
    double* e = s->curves[1].parameters;
    #define BOX { double c = cos(e[4] * M_PI / 180), d = sin(e[4] * M_PI / 180); cx = e[0]; cy = e[1]; hx = hypot(e[2] * c, e[3] * d); hy = hypot(e[2] * d, e[3] * c); rx = e[2]; }
    #define DRAGFROM(start, ax, ay, bx, by) if (f == start) MOVE(ax, ay); if (f == start + 2) DOWN; if (f == start + 4) MOVE(0.5 * ((ax) + (bx)), 0.5 * ((ay) + (by))); if (f == start + 6) MOVE(bx, by); if (f == start + 9) UP;
    if (f == 5) i->is_editing = true;
    if (f == 8) MOVE(0.5, -0.5); if (f == 9) expect(true, "start"); if (f == 11) DOWN; if (f == 12) UP;
    if (f == 15) { expect(i->selection == SELECTION_SHAPE && i->selected_index == 1, "ellipse selected"); BOX n = i->history_count; }
    // the handles turn with the ellipse, at 34 and then at 74 degrees
    { double L = 0.12 + 2 * m, a = (90 + 34) * M_PI / 180, b = a + 40 * M_PI / 180; DRAGFROM(16, cx + L * cos(a), cy + L * sin(a), cx + L * cos(b), cy + L * sin(b)) }
    if (f == 29) { printf("       rotation %.2f\n", e[4]); expect(fabs(e[4] - 74) < 1 && fabs(e[0] - cx) < 1e-9 && fabs(e[2] - rx) < 1e-9, "the round handle rotates"); expect(i->history_count == n + 1, "one undo entry"); BOX }
    if (f == 30) KEY(ImGuiMod_Shift, true);
    { double L = 0.12 + 2 * m, a = (90 + 74) * M_PI / 180, b = a - 34 * M_PI / 180; DRAGFROM(31, cx + L * cos(a), cy + L * sin(a), cx + L * cos(b), cy + L * sin(b)) }
    if (f == 43) { KEY(ImGuiMod_Shift, false); printf("       rotation %.2f\n", e[4]); } if (f == 45) { expect(fabs(e[4] - 45) < 1e-9, "Shift rotates to multiples of 15 degrees"); BOX }
    { double r = sqrt(0.5), px = cx + r * (rx + m) + r * (0.12 + m), py = cy + r * (rx + m) - r * (0.12 + m); DRAGFROM(46, px, py, cx + (px - cx) * 0.6, cy + (py - cy) * 0.6) }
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
// T3: placing new shapes by dragging
static void testInput3(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; i->guides_enabled = false; char error[256];
    #define LAST (&s->curves[s->shapes[s->shape_count - 1].first_curve])
    #define NEAR(a, b) (fabs((a) - (b)) < 0.005)
    CHORD(5, ImGuiKey_N, false) if (f == 9) { expect(s->shape_count == 0 && i->is_editing, "new scene"); i->tool = TOOL_ELLIPSE; MOVE(0.1, 0.1); }
    if (f == 14) expect(s->shape_count == 0 && i->history_count == 1 && !memcmp(s, i->saved_scene, sizeof(Scene)), "the preview is not in the scene");
    DRAGFROM(16, -0.5, 0.5, 0.1, 0.1) if (f == 24) expect(s->shape_count == 1 && i->history_count == 1, "it is recorded when it is released");
    if (f == 29) { double* p = LAST->parameters; expect(NEAR(p[0], -0.2) && NEAR(p[1], 0.3) && NEAR(p[2], 0.3) && NEAR(p[3], 0.2), "ellipse from corner to corner");
        expect(i->history_count == 2 && i->tool == TOOL_SELECT && i->selection == SELECTION_SHAPE && i->selected_index == 0, "one undo entry, and it is selected"); }
    CHORD(30, ImGuiKey_Z, false) if (f == 34) expect(s->shape_count == 0 && i->selection == SELECTION_NONE, "undo removes it");
    if (f == 35) { i->tool = TOOL_RECTANGLE; KEY(ImGuiMod_Shift, true); } DRAGFROM(36, 0.5, 0.0, 0.1, 0.2) if (f == 47) KEY(ImGuiMod_Shift, false);
    if (f == 49) { double* p = LAST->parameters; expect(NEAR(p[0], 0.1) && NEAR(p[1], 0.0) && NEAR(p[2], 0.5) && NEAR(LAST[1].parameters[3], 0.4), "Shift makes a square"); expect(s->shapes[s->shape_count - 1].form == FORM_RECTANGLE, "that is a rectangle"); }
    // everything goes backwards here: the winding must not change
    if (f == 50) i->tool = TOOL_BLOB; DRAGFROM(51, -0.1, -0.1, -0.7, -0.5)
    if (f == 64) { Vector2 p = curveEvaluate(LAST, 0), q = curveEvaluate(LAST + 1, 0); expect(NEAR(p.x, -0.1) && NEAR(p.y, -0.3) && NEAR(q.x, -0.4) && NEAR(q.y, -0.1), "blob from corner to corner"); }
    if (f == 65) i->tool = TOOL_MIRROR; DRAGFROM(66, 0.3, -0.6, 0.3, -0.4)
    if (f == 79) { const Curve* c = LAST; Vector2 a = curveEvaluate(c, c->t_start), b = curveEvaluate(c, c->t_end); expect(NEAR(0.5 * (a.x + b.x), 0.3) && NEAR(0.5 * (a.y + b.y), -0.4) && NEAR(c->parameters[1], -0.6), "the mirror opens towards the mouse"); }
    if (f == 80) i->tool = TOOL_PULSE; DRAGFROM(81, -0.7, 0.7, -0.7, 0.55)
    if (f == 94) { expect(s->pulse_count == 1 && NEAR(s->pulses[0].center.y, 0.7) && NEAR(s->pulses[0].radius, 0.15), "dragging chooses the radius of a pulse"); expect(sceneValidate(s, error, sizeof(error)) && !i->status.error[0], "everything is valid"); }
    // Esc in the middle of a drag
    if (f == 95) { n = i->history_count; i->tool = TOOL_ELLIPSE; } if (f == 96) MOVE(0.7, 0.7); if (f == 98) DOWN; if (f == 100) MOVE(0.8, 0.8);
    if (f == 102) expect(s->shape_count == 4, "it is there while dragging"); TAP(103, ImGuiKey_Escape) if (f == 106) MOVE(0.9, 0.9); if (f == 108) UP;
    if (f == 111) expect(s->shape_count == 3 && i->history_count == n && i->tool == TOOL_SELECT && !i->should_quit, "Esc cancels it");
    // snap, and a change that was not recorded yet when the button goes down
    if (f == 112) { i->snap_enabled = true; i->tool = TOOL_ELLIPSE; MOVE(0.71, 0.69); } if (f == 114) { DOWN; s->damping = 0.25; } if (f == 115) UP;
    if (f == 118) { double* p = LAST->parameters; expect(s->shape_count == 4 && fabs(p[0] - 0.7) < 1e-9 && fabs(p[1] - 0.7) < 1e-9 && p[2] == 0.25, "a quick click with Snap"); expect(s->damping == 0.25, "keeps the change before it"); expect(i->history_count == n + 2, "which has its own undo entry"); }
    // no space left
    if (f == 119) { i->snap_enabled = false; while (s->pulse_count < MAX_PULSES) sceneAddPulse(s, {0, 0}, 0.1, 0.1); i->tool = TOOL_PULSE; } DRAGFROM(121, 0.0, 0.0, 0.2, 0.2)
    if (f == 134) expect(s->pulse_count == MAX_PULSES, "nothing happens without space for more");
    // the right button moves the view, the tool stays
    if (f == 135) { i->tool = TOOL_BLOB; n = s->shape_count; MOVE(0.0, 0.0); } if (f == 137) io->AddMouseButtonEvent(1, true); if (f == 139) MOVE(0.3, 0.0); if (f == 141) io->AddMouseButtonEvent(1, false);
    if (f == 144) expect(s->shape_count == n && i->tool == TOOL_BLOB && i->settings.top_down_view.center_x < -0.2f, "right drag moves the view");
    // rectangles stay rectangles
    static Rectangle r; static Vector2 corner; const int last = s->shape_count - 1;
    if (f == 145) { i->tool = TOOL_SELECT; i->settings.top_down_view = {0, 0, 1}; sceneAddRectangle(s, SHAPE_OBSTACLE, 0, {{0.1, -0.05}, 0.6, 0.3, 20}); i->selection = SELECTION_SHAPE; i->selected_index = s->shape_count - 1; i->selected_curve = 0; }
    if (f == 149) { r = sceneGetRectangle(s, last); corner = curveEvaluate(LAST, 0); }
    DRAGFROM(150, LAST[2].parameters[0], LAST[2].parameters[1], 0.6, 0.5)
    if (f == 163) { Rectangle q = sceneGetRectangle(s, last); const double* p = LAST[2].parameters; Vector2 a = curveEvaluate(LAST, 0); expect(NEAR(p[0], 0.6) && NEAR(p[1], 0.5), "a corner of a rectangle follows the mouse"); expect(fabs(a.x - corner.x) + fabs(a.y - corner.y) < 1e-9 && fabs(q.rotation - 20) < 1e-9, "the opposite one and the angle don't change"); expect(sceneValidate(s, error, sizeof(error)), "it is still a rectangle"); r = q; }
    if (f == 164) corner = curveEvaluate(LAST + 1, 0.5);
    DRAGFROM(165, corner.x, corner.y, corner.x + 0.1, corner.y)
    if (f == 178) { Rectangle q = sceneGetRectangle(s, last); expect(fabs(q.height - r.height) < 1e-9 && NEAR(q.width - r.width, 0.1 * cos(20 * M_PI / 180)), "a side only changes one size"); r = q; }
    // past the opposite corner
    if (f == 179) corner = curveEvaluate(LAST + 2, 0); DRAGFROM(180, corner.x, corner.y, -0.8, -0.8)
    if (f == 193) { Rectangle q = sceneGetRectangle(s, last); expect(fabs(q.width - 0.005) < 1e-9 && fabs(q.height - 0.005) < 1e-9 && sceneValidate(s, error, sizeof(error)), "it can't be turned inside out"); }
    CHORD(194, ImGuiKey_Z, false) CHORD(198, ImGuiKey_D, false) if (f == 202) expect(s->shapes[last].form == FORM_RECTANGLE && s->shape_count == n + 2, "its copy is a rectangle too");
    if (f == 203) { corner = curveEvaluate(LAST, 0.3); MOVE(corner.x, corner.y); } if (f == 205) DOWN; if (f == 206) UP; if (f == 208) DOWN; if (f == 209) UP;
    if (f == 212) expect(s->shapes[last].curve_count == 4 && s->shapes[last].form == FORM_RECTANGLE, "a double click doesn't break it");
    // circles stay circles
    #define FORM (s->shapes[s->shape_count - 1].form)
    static double radius; double* c = s->shape_count ? LAST->parameters : nullptr;
    if (f == 214) { n = i->history_count; i->tool = TOOL_CIRCLE; } DRAGFROM(215, -0.5, 0.3, -0.38, 0.46)
    if (f == 228) { expect(FORM == FORM_CIRCLE && NEAR(c[0], -0.5) && NEAR(c[1], 0.3) && NEAR(c[2], 0.2) && c[2] == c[3], "a circle from its center"); expect(i->history_count == n + 1 && i->selection == SELECTION_SHAPE, "one undo entry for it"); }
    DRAGFROM(229, -0.5, 0.3 + c[2], -0.4, 0.55) if (f == 242) { expect(NEAR(c[2], hypot(0.1, 0.25)) && c[2] == c[3] && NEAR(c[0], -0.5) && NEAR(c[1], 0.3), "its handles change the radius"); expect(sceneValidate(s, error, sizeof(error)), "it is still a circle"); }
    DRAGFROM(243, -0.5, 0.3, -0.3, 0.2) if (f == 256) expect(NEAR(c[0], -0.3) && NEAR(c[1], 0.2) && NEAR(c[2], hypot(0.1, 0.25)), "its center moves it");
    if (f == 257) { i->snap_enabled = true; radius = c[2]; } DRAGFROM(258, -0.3 + radius, 0.2, 0.02, 0.21) if (f == 271) { expect(fabs(c[2] - 0.3) < 1e-9 && c[2] == c[3], "Snap rounds the radius"); i->snap_enabled = false; }
    if (f == 272) { n = s->shapes[last].curve_count; Vector2 q = curveEvaluate(LAST, 130); MOVE(q.x, q.y); } if (f == 274) DOWN; if (f == 275) UP; if (f == 277) DOWN; if (f == 278) UP;
    if (f == 281) expect(s->shapes[last].curve_count == n && FORM == FORM_CIRCLE, "a double click doesn't break it");
    // the menu, with space for it below: its position comes from the style
    static ImVec2 menu;
    if (f == 282) { i->settings.top_down_view = {0, -0.4f, 1}; } if (f == 283) { n = i->history_count; menu = at(i, -0.2, 0.25); io->AddMousePosEvent(menu.x, menu.y); } if (f == 285) io->AddMouseButtonEvent(1, true); if (f == 287) io->AddMouseButtonEvent(1, false);
    if (f == 291) io->AddMousePosEvent(menu.x + 40, menu.y + 20 + 23 * 7 + 8); if (f == 293) DOWN; if (f == 295) UP;
    if (f == 299) { expect(FORM == FORM_FREE && i->history_count == n + 1, "the menu turns it into an ellipse"); c[2] = 0.4; c[3] = 0.1; }
    if (f == 303) { io->AddMousePosEvent(menu.x, menu.y); n = i->history_count; } if (f == 305) io->AddMouseButtonEvent(1, true); if (f == 307) io->AddMouseButtonEvent(1, false);
    if (f == 311) io->AddMousePosEvent(menu.x + 40, menu.y + 20 + 23 * 7 + 8); if (f == 313) DOWN; if (f == 315) UP;
    if (f == 319) { expect(FORM == FORM_CIRCLE && fabs(c[2] - 0.2) < 1e-9 && c[2] == c[3] && i->history_count == n + 1, "and back into a circle"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T4: groups, clipboard and the menu
static void testInput4(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; i->guides_enabled = false; char error[256];
    static Pulse pulse; static double x, y, w; static Rectangle r; static ImVec2 menu;
    #define CLICK(start, ax, ay) if (f == start) MOVE(ax, ay); if (f == start + 2) DOWN; if (f == start + 3) UP;
    #define RIGHTCLICK(start, ax, ay) if (f == start) { MOVE(ax, ay); menu = at(i, ax, ay); } if (f == start + 2) io->AddMouseButtonEvent(1, true); if (f == start + 4) io->AddMouseButtonEvent(1, false);
    #define MENU_IS_OPEN ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup)
    if (f == 5) { s->shape_count = s->curve_count = 0; sceneAddRectangle(s, SHAPE_OBSTACLE, 0, {{-0.5, 0.5}, 0.2, 0.1, 30}); sceneAddEllipse(s, SHAPE_OBSTACLE, 1, {0, 0.4}, 0.1, 0.05, 0); sceneAddEllipse(s, SHAPE_OBSTACLE, 1, {0.6, -0.6}, 0.1, 0.1, 0); sceneAddPulse(s, {-0.3, 0.2}, 0.05, 1); }
    DRAGFROM(10, -0.8, 0.8, 0.05, 0.1) if (f == 21) expect(i->selection == SELECTION_NONE || i->selection == SELECTION_GROUP, "an area can be dragged");
    if (f == 22) expect(i->selection == SELECTION_GROUP && i->group.shapes == 1 && i->group.pulses == 1 && i->settings.top_down_view.center_x == 0, "only selects what is completely inside, and doesn't move the view");
    DRAGFROM(23, -0.8, 0.8, 0.3, 0.05) if (f == 35) { expect(i->group.shapes == 3 && i->group.pulses == 1 && i->history_count == 2, "a bigger one selects more, without changes in the scene"); n = i->history_count; pulse = s->pulses[0]; r = sceneGetRectangle(s, 0); }
    // drag, from the ellipse
    DRAGFROM(36, 0.0, 0.4, 0.1, 0.3) if (f == 48) { expect(NEAR(s->pulses[0].center.x, -0.2) && NEAR(LAST[-1].parameters[0], 0.1) && NEAR(sceneGetRectangle(s, 0).center.y, 0.4) && s->curves[5].parameters[0] == 0.6, "the group moves, the rest doesn't"); expect(i->selection == SELECTION_GROUP && i->history_count == n + 1, "in one change, and it is still selected"); }
    TAP(49, ImGuiKey_LeftArrow) if (f == 52) expect(NEAR(s->pulses[0].center.x, -0.205) && NEAR(LAST[-1].parameters[0], 0.095), "arrows move the group");
    // scale with the green square, with its position from the bounds
    if (f == 53) { Vector2 a, b; sceneItemsBounds(s, i->group, &a, &b); float k = topDownPixelsPerUnit(&i->settings.top_down_view, i->settings.viewport_width / io->DisplayFramebufferScale.x, i->settings.viewport_height / io->DisplayFramebufferScale.y); x = b.x + 16 / k; y = a.y - 16 / k; r = sceneGetRectangle(s, 0); pulse = s->pulses[0]; w = i->drag_center.x; }
    DRAGFROM(54, x, y, x + 0.5 * (x - i->drag_center.x), y + 0.5 * (y - i->drag_center.y))
    if (f == 67) { Rectangle q = sceneGetRectangle(s, 0); double k = q.width / r.width; printf("       scale %.3f\n", k); expect(k > 1.2 && fabs(q.height / r.height - k) < 1e-9 && fabs(s->pulses[0].radius / pulse.radius - k) < 1e-9 && fabs((s->pulses[0].center.x - w) / (pulse.center.x - w) - k) < 1e-6, "the whole group is resized"); expect(fabs(q.rotation - 30) < 1e-9 && sceneValidate(s, error, sizeof(error)), "rectangles are still rectangles"); }
    CHORD(68, ImGuiKey_Z, false) if (f == 72) expect(fabs(sceneGetRectangle(s, 0).width - r.width) < 1e-12 && i->selection == SELECTION_GROUP, "undo keeps the group selected");
    // a click in the group selects one, Ctrl+click adds and removes
    CLICK(73, 0.095, 0.3) if (f == 79) expect(i->selection == SELECTION_SHAPE && i->selected_index == 1, "a click in a group selects one");
    if (f == 80) KEY(ImGuiMod_Ctrl, true); CLICK(81, 0.6, -0.6) if (f == 87) expect(i->selection == SELECTION_GROUP && i->group.shapes == 6, "Ctrl+click adds"); CLICK(88, 0.095, 0.3) if (f == 94) { KEY(ImGuiMod_Ctrl, false); expect(i->selection == SELECTION_SHAPE && i->selected_index == 2, "and removes"); }
    // clipboard
    CHORD(96, ImGuiKey_A, false) if (f == 100) { expect(i->selection == SELECTION_GROUP && i->group.shapes == 7 && i->group.pulses == 1, "select all"); n = i->history_count; }
    CHORD(101, ImGuiKey_X, false) if (f == 105) expect(s->shape_count == 0 && s->pulse_count == 0 && i->selection == SELECTION_NONE, "cut");
    CHORD(106, ImGuiKey_Z, false) if (f == 110) { expect(s->shape_count == 3, "undo"); memcpy(i->saved_scene, s, sizeof(Scene)); }
    CHORD(111, ImGuiKey_N, false) if (f == 115) { expect(s->shape_count == 0, "new scene"); n = s->boundary_condition_count; MOVE(0.2, 0.1); }
    CHORD(117, ImGuiKey_V, false) if (f == 121) { Vector2 a, b; sceneItemsBounds(s, i->group, &a, &b); expect(s->shape_count == 3 && s->pulse_count == 1 && i->selection == SELECTION_GROUP, "paste in another scene"); expect(NEAR(0.5 * (a.x + b.x), 0.2) && NEAR(0.5 * (a.y + b.y), 0.1), "where the mouse is"); expect(s->boundary_condition_count == n && !i->status.error[0] && s->shapes[0].form == FORM_RECTANGLE, "with its boundaries"); }
    CHORD(122, ImGuiKey_D, false) if (f == 126) { expect(s->shape_count == 6 && s->pulse_count == 2 && i->group.shapes == 56 && i->group.pulses == 2, "duplicate the group"); }
    TAP(127, ImGuiKey_Delete) if (f == 131) expect(s->shape_count == 3 && s->pulse_count == 1, "delete the group");
    // menu of a shape: the position of its lines comes from the style
    #define MENU_LINE(k) (menu.y + 20 + 23 * (k) + ((k) > 4 ? 8 : 0))
    if (f == 132) { x = s->curves[5].parameters[0]; y = s->curves[5].parameters[1]; n = i->history_count; i->settings.top_down_view = {0, (float)y - 0.6f, 1}; } RIGHTCLICK(133, x, y) // with space for the menu below
    if (f == 141) { expect(MENU_IS_OPEN && i->selection == SELECTION_SHAPE && i->selected_index == 2, "right click selects and opens the menu"); io->AddMousePosEvent(menu.x + 40, MENU_LINE(5)); } if (f == 143) DOWN; if (f == 145) UP;
    if (f == 149) { expect(s->shapes[2].type == SHAPE_CONTAINER && !MENU_IS_OPEN && i->history_count == n + 1, "Inside out"); expect(i->status.is_valid && !i->status.error[0], "it is simulated"); }
    // now from the inside, that a left click doesn't select
    CLICK(150, x + 0.05, y) if (f == 156) expect(i->selection == SELECTION_NONE, "the inside of an inside out shape is free"); RIGHTCLICK(157, x, y)
    if (f == 165) { expect(MENU_IS_OPEN && i->selection == SELECTION_SHAPE && i->selected_index == 2, "but it has a menu"); } TAP(166, ImGuiKey_Escape) if (f == 170) expect(!MENU_IS_OPEN && i->selection == SELECTION_SHAPE, "Esc closes it");
    // menu of a group, over one of its shapes: Duplicate
    CHORD(171, ImGuiKey_A, false) RIGHTCLICK(175, x, y) if (f == 183) { expect(MENU_IS_OPEN && i->selection == SELECTION_GROUP, "right click in a group keeps it"); io->AddMousePosEvent(menu.x + 40, MENU_LINE(5)); } if (f == 185) DOWN; if (f == 187) UP;
    if (f == 191) expect(s->shapes[0].type == SHAPE_CONTAINER && s->shapes[1].type == SHAPE_CONTAINER && s->shapes[2].type == SHAPE_CONTAINER && !i->status.error[0], "the whole group inside out");
    if (f == 191) i->settings.top_down_view = {-0.5f, -1.5f, 1}; RIGHTCLICK(192, -0.95, -0.95) if (f == 200) { expect(MENU_IS_OPEN && i->selection == SELECTION_NONE, "menu of an empty place"); n = s->shape_count; io->AddMousePosEvent(menu.x + 40, MENU_LINE(0)); } if (f == 202) DOWN; if (f == 204) UP;
    if (f == 208) { Vector2 a, b; sceneItemsBounds(s, i->group, &a, &b); expect(s->shape_count == n + 3 && NEAR(0.5 * (a.x + b.x), -0.95), "Paste here"); }
    // Esc in the middle of a drag of the group
    if (f == 209) { n = i->history_count; x = s->pulses[1].center.x; y = s->pulses[1].center.y; i->settings.top_down_view = {-0.5f, -0.5f, 1}; } if (f == 211) MOVE(x, y); if (f == 213) DOWN; if (f == 215) MOVE(x + 0.2, y + 0.2); if (f == 217) expect(NEAR(s->pulses[1].center.x, x + 0.2), "dragging"); TAP(218, ImGuiKey_Escape) if (f == 221) UP;
    if (f == 225) expect(s->pulses[1].center.x == x && i->history_count == n && i->selection == SELECTION_GROUP, "Esc puts it back");
    // too many
    if (f == 226) while (s->pulse_count < MAX_PULSES) sceneAddPulse(s, {0, 0}, 0.1, 0.1); if (f == 228) n = s->shape_count;
    CHORD(229, ImGuiKey_V, false) if (f == 234) { expect(s->shape_count == n && MENU_IS_OPEN, "a message without space for more"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T5: alignments
static void testInput5(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256];
    #define SHAPE(k) SceneItems{(uint64_t)1 << (k), 0}
    #define P(items, k) alignmentFrame(s, items).points[k]
    #define SAME(a, b) (hypot((a).x - (b).x, (a).y - (b).y) < 1e-9)
    const SceneItems pulse = {0, 1};
    // 0: circle  1: rectangle  2 and 3: mirrors  4: circle
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddCircle(s, SHAPE_OBSTACLE, 1, {-0.6, 0.6}, 0.1); sceneAddRectangle(s, SHAPE_OBSTACLE, 1, {{0.5, 0.5}, 0.3, 0.12, 20});
        for (int k = 0; k < 2; k++) { sceneBeginShape(s, SHAPE_OBSTACLE); sceneAddCurve(s, 1, curveParabolaArc({-0.7 + 1.2 * k, -0.4 - 0.2 * k}, -90 + 100 * k, 1.25, -0.2, 0.2)); Vector2 a = curveEvaluate(&s->curves[s->curve_count - 1], 0.2), b = curveEvaluate(&s->curves[s->curve_count - 1], -0.2); sceneAddCurve(s, 1, curveLine(a, b)); }
        sceneAddCircle(s, SHAPE_OBSTACLE, 1, {0.1, 0.8}, 0.06); sceneAddPulse(s, {-0.2, 0.1}, 0.05, 1); expect(sceneValidate(s, error, sizeof(error)), "scene to align"); }
    // guides without any key, from the center handle too
    DRAGFROM(10, -0.6, 0.6, 0.49, 0.51) if (f == 22) { expect(SAME(P(SHAPE(0), 0), P(SHAPE(1), 0)), "a circle in the center of a rectangle"); expect(i->reference_count == 0, "without references"); n = i->history_count; }
    CLICK(23, 0.8, -0.1) CLICK(27, 0.1, 0.8) DRAGFROM(31, 0.1, 0.8, 0.3, 0.435) if (f == 43) { Vector2 a = P(SHAPE(4), 0), b = P(SHAPE(1), 0); const double c = cos(20 * M_PI / 180), d = sin(20 * M_PI / 180); expect(fabs(c * (a.y - b.y) - d * (a.x - b.x)) < 1e-9 || fabs(d * (a.y - b.y) + c * (a.x - b.x)) < 1e-9, "a circle in an axis of a rectangle"); }
    if (f == 44) KEY(ImGuiMod_Alt, true); { static Vector2 a; if (f == 44) a = P(SHAPE(4), 0); DRAGFROM(45, a.x, a.y, -0.605, 0.008) } if (f == 57) { KEY(ImGuiMod_Alt, false); Vector2 a = P(SHAPE(4), 0); expect(NEAR(a.y, 0.008) && fabs(a.y) > 1e-6, "Alt moves it freely"); }
    // one reference: a mirror in front of the other
    if (f == 60) KEY(ImGuiKey_A, true); if (f == 61) n = i->history_count;
    { static Vector2 a, b; if (f == 61) { a = curveEvaluate(&s->curves[s->shapes[2].first_curve + 1], 0.7); b = curveEvaluate(&s->curves[s->shapes[3].first_curve + 1], 0.7); } CLICK(62, a.x, a.y)
      if (f == 68) expect(i->reference_count == 1 && i->references[0].shapes == 4 && i->selection != SELECTION_NONE && i->history_count == n, "A and a click choose a reference, without changes");
      DRAGFROM(70, b.x, b.y, b.x, b.y + 0.2 + 0.01) }
    if (f == 82) { AlignmentFrame a = alignmentFrame(s, SHAPE(2)), b = alignmentFrame(s, SHAPE(3)); printf("       heights %.17g %.17g, axes %.17g %.17g\n", a.points[0].y, b.points[0].y, a.axes[0], b.axes[0]); expect(fabs(a.points[0].y - b.points[0].y) < 1e-12 && fabs(fabs(remainder(a.axes[0] - b.axes[0], 360)) - 180) < 1e-9, "two mirrors face to face in the same axis"); expect(i->history_count == n + 1 && sceneValidate(s, error, sizeof(error)), "one undo entry"); }
    if (f == 83) KEY(ImGuiKey_A, false); if (f == 86) { expect(i->reference_count == 1 && i->selected_index == 3, "the panel stays after releasing the key"); }
    if (f == 87) i->selection = SELECTION_NONE; if (f == 90) expect(i->reference_count == 0, "until something else is selected");
    // a pulse in the focus
    if (f == 91) KEY(ImGuiKey_A, true); { static Vector2 a; if (f == 91) a = curveEvaluate(&s->curves[s->shapes[2].first_curve + 1], 0.7); CLICK(92, a.x, a.y) static Vector2 b; if (f == 97) b = P(SHAPE(2), 1); DRAGFROM(98, -0.2, 0.1, b.x + 0.012, b.y - 0.01) }
    if (f == 110) expect(SAME(P(pulse, 0), P(SHAPE(2), 1)), "a pulse in the focus of a mirror"); if (f == 111) KEY(ImGuiKey_A, false); TAP(113, ImGuiKey_Escape) if (f == 116) expect(i->reference_count == 0 && i->selection == SELECTION_PULSE, "Esc forgets the references first");
    // two references: rectangle between the circles
    if (f == 117) { s->curves[s->shapes[0].first_curve].parameters[0] = -0.5; s->curves[s->shapes[0].first_curve].parameters[1] = 0.8; double* c = s->curves[s->shapes[4].first_curve].parameters; c[0] = 0.5; c[1] = 0.8; sceneSetRectangle(s, 1, {{0.6, 0.2}, 0.3, 0.12, 20}); }
    if (f == 119) KEY(ImGuiKey_A, true); CLICK(120, -0.5, 0.8) CLICK(125, 0.5, 0.8) if (f == 131) { expect(i->reference_count == 2 && i->references[0].shapes == 1 && i->references[1].shapes == 16, "two references, in order"); n = i->history_count; }
    DRAGFROM(132, 0.6, 0.2, 0.012, 0.29) if (f == 144) { Rectangle r = sceneGetRectangle(s, 1); printf("       %.17g %.17g, %.17g deg\n", r.center.x, r.center.y, r.rotation); expect(fabs(r.center.x) < 1e-12 && fabs(r.center.y - 0.3) < 1e-12 && fabs(remainder(r.rotation, 180)) < 1e-9, "90 degrees at the same distance, facing both"); expect(i->history_count == n + 1, "in one change"); }
    if (f == 145) KEY(ImGuiKey_A, false);
    // the angle is typed in the panel: its position comes from the style
    #define PANEL_LINE(k) io->AddMousePosEvent(110, 168 + 33 * (k))
    if (f == 150) { n = i->history_count; PANEL_LINE(0); KEY(ImGuiMod_Ctrl, true); } if (f == 152) DOWN; if (f == 153) UP; if (f == 155) KEY(ImGuiMod_Ctrl, false); if (f == 157) io->AddInputCharactersUTF8("37.5"); TAP(159, ImGuiKey_Enter)
    if (f == 164) { double a = alignmentAngle(P(SHAPE(0), 0), P(SHAPE(4), 0), P(SHAPE(1), 0)); printf("       angle %.17g\n", a); expect(fabs(a - 37.5) < 1e-9 && fabs(P(SHAPE(1), 0).x) < 1e-9, "the angle can be typed, with the distances in proportion"); expect(i->history_count == n + 1 && i->reference_count == 2, "it can be undone"); }
    // now a distance, that keeps the angle
    if (f == 165) { PANEL_LINE(1); KEY(ImGuiMod_Ctrl, true); } if (f == 167) DOWN; if (f == 168) UP; if (f == 170) KEY(ImGuiMod_Ctrl, false); if (f == 172) io->AddInputCharactersUTF8("1.2"); TAP(174, ImGuiKey_Enter)
    if (f == 179) { Vector2 a = P(SHAPE(0), 0), p = P(SHAPE(1), 0); printf("       distance %.17g\n", hypot(p.x - a.x, p.y - a.y)); expect(fabs(alignmentAngle(a, P(SHAPE(4), 0), p) - 37.5) < 1e-7 && fabs(hypot(p.x - a.x, p.y - a.y) - 1.2) < 1e-9, "a distance keeps the angle"); }
    TAP(180, ImGuiKey_Delete) if (f == 184) expect(i->reference_count == 0 && s->shape_count == 4 && !i->status.error[0], "deleting something forgets them");
    // Esc in the middle, and a click again removes it
    if (f == 185) { n = i->history_count; KEY(ImGuiKey_A, true); } CLICK(187, -0.5, 0.8) CLICK(192, -0.5, 0.8) if (f == 198) expect(i->reference_count == 0, "another click removes a reference");
    CLICK(199, -0.5, 0.8) if (f == 205) MOVE(0.5, 0.8); if (f == 207) DOWN; if (f == 209) MOVE(0.2, 0.7); if (f == 211) expect(fabs(P(SHAPE(3), 0).x - 0.2) < 0.03, "dragging"); TAP(212, ImGuiKey_Escape) if (f == 215) UP; if (f == 217) KEY(ImGuiKey_A, false);
    if (f == 220) { expect(P(SHAPE(3), 0).x == 0.5 && i->history_count == n, "Esc puts it back"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T6: repeaters
static void testInput6(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256]; static ImVec2 menu;
    i->guides_enabled = false;
    const SceneItems shape = {1, 0}, first_pulse = {0, 1}; const Repeater r = s->shape_count ? s->shapes[0].repeater : Repeater{}; double* c = s->curves[0].parameters;
    #define TYPE(start, line, text) if (f == start) { PANEL_LINE(line); KEY(ImGuiMod_Ctrl, true); } if (f == start + 2) DOWN; if (f == start + 3) UP; if (f == start + 5) KEY(ImGuiMod_Ctrl, false); if (f == start + 7) io->AddInputCharactersUTF8(text); TAP(start + 9, ImGuiKey_Enter)
    #define CLICKMENU(start, line) if (f == start) io->AddMousePosEvent(menu.x + 40, MENU_LINE(line)); if (f == start + 2) DOWN; if (f == start + 4) UP;
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddCircle(s, SHAPE_OBSTACLE, 1, {0, 0.2}, 0.1); sceneAddCircle(s, SHAPE_OBSTACLE, 1, {-0.7, -0.7}, 0.05); sceneAddPulse(s, {0.4, -0.5}, 0.05, 1); }
    if (f == 8) n = i->history_count; RIGHTCLICK(9, 0.0, 0.2) CLICKMENU(17, 9)
    if (f == 25) { printf("       %d copies, step %g %g\n", (int)r.count, r.step.x, r.step.y); expect(r.count == 3 && NEAR(r.step.x, 0.3) && r.step.y == 0 && NEAR(c[0], -0.3), "the menu turns it into three, around where it was"); expect(i->history_count == n + 1 && s->shape_count == 2 && i->status.is_valid, "it is still one shape, and it is simulated"); }
    TYPE(26, 1, "4") if (f == 40) expect(r.count == 4 && NEAR(c[0], -0.45) && fabs(P(shape, 0).x) < 1e-12 && fabs(P(shape, 0).y - 0.2) < 1e-12, "the number of copies can be typed, with the same center");
    TYPE(41, 2, "0.25") if (f == 55) expect(fabs(r.step.x - 0.25) < 1e-12 && fabs(P(shape, 0).x) < 1e-12, "and the distance");
    TYPE(56, 3, "90") if (f == 70) expect(fabs(r.step.y - 0.25) < 1e-12 && fabs(r.step.x) < 1e-12 && fabs(alignmentFrame(s, shape).axes[0] - 90) < 1e-9, "and the direction"); if (f == 71) n = i->history_count;
    // the orange handle, at the last copy
    { static Vector2 a, first; if (f == 72) { a = {c[0] + 3 * r.step.x, c[1] + 3 * r.step.y}; first = {c[0], c[1]}; } DRAGFROM(73, a.x, a.y, first.x + 0.6, first.y + 0.3) if (f == 86) { expect(NEAR(r.step.x, 0.2) && NEAR(r.step.y, 0.1) && fabs(c[0] - first.x) + fabs(c[1] - first.y) < 1e-9, "the last copy can be dragged, the first one doesn't move"); expect(i->history_count == n + 1, "in one change"); } }
    // any copy selects it and moves all of them
    TAP(87, ImGuiKey_Escape) { static Vector2 a; if (f == 91) { expect(i->selection == SELECTION_NONE, "nothing selected"); a = {c[0] + 2 * r.step.x, c[1] + 2 * r.step.y}; } DRAGFROM(92, a.x + 0.03, a.y, a.x + 0.13, a.y - 0.1) if (f == 105) expect(i->selection == SELECTION_SHAPE && i->selected_index == 0 && NEAR(c[0] + 2 * r.step.x, a.x + 0.1) && NEAR(c[1] + 2 * r.step.y, a.y - 0.1), "dragging a copy moves all of them"); }
    // with 4 copies its center is an empty place between two of them
    if (f == 106) { KEY(ImGuiKey_A, true); } CLICK(107, c[0], c[1]) { static Vector2 a; if (f == 111) a = P(shape, 0); DRAGFROM(113, -0.7, -0.7, a.x + 0.01, a.y + 0.01) if (f == 126) { expect(i->reference_count == 1 && SAME(P(SHAPE(1), 0), a), "aligned with the center of an even repeater"); } }
    if (f == 127) KEY(ImGuiKey_A, false); if (f == 130) { s->curves[1].parameters[0] = 0.9; s->curves[1].parameters[1] = -0.9; }
    // copy, separate and undo
    TAP(152, ImGuiKey_Escape) TAP(156, ImGuiKey_Escape) CLICK(160, c[0], c[1]) if (f == 166) { expect(i->selection == SELECTION_SHAPE && i->selected_index == 0, "selected"); n = s->shape_count; }
    CHORD(167, ImGuiKey_D, false) if (f == 171) expect(s->shape_count == n + 1 && s->shapes[n].repeater.count == 4 && s->shapes[n].repeater.step.x == r.step.x, "its duplicate is a repeater"); CHORD(172, ImGuiKey_Z, false)
    if (f == 176) i->settings.top_down_view = {0, -0.6f, 1}; RIGHTCLICK(177, c[0], c[1]) CLICKMENU(185, 9) if (f == 193) { expect(s->shape_count == n + 3 && r.count == 1 && __builtin_popcountll(i->group.shapes) == 4 && i->selection == SELECTION_GROUP, "separated in 4 shapes"); expect(s->shapes[n].form == FORM_CIRCLE && sceneValidate(s, error, sizeof(error)) && !i->status.error[0], "that are valid"); }
    CHORD(194, ImGuiKey_Z, false) if (f == 198) { expect(r.count == 4 && s->shape_count == n, "undo joins them"); }
    TAP(199, ImGuiKey_Escape) RIGHTCLICK(203, c[0], c[1]) { static Vector2 a; if (f == 210) a = P(shape, 0); CLICKMENU(211, 10) if (f == 219) expect(r.count == 1 && hypot(c[0] - a.x, c[1] - a.y) < 1e-9, "Stop repeating leaves one in the center"); }
    // pulses, whose menu is shorter
    if (f == 220) i->settings.top_down_view = {0, -0.6f, 1}; RIGHTCLICK(221, 0.4, -0.5) CLICKMENU(229, 5) if (f == 237) { const Pulse* p = &s->pulses[0]; expect(p->repeater.count == 3 && NEAR(p->repeater.step.x, 0.15) && NEAR(P(first_pulse, 0).x, 0.4), "pulses can be repeated"); expect(i->status.is_valid && !i->status.error[0], "and simulated"); }
    // without space for so many
    if (f == 238) { s->pulses[0].repeater.count = 40; n = s->pulse_count; } if (f == 240) RIGHTCLICK(240, s->pulses[0].center.x, -0.5) if (f == 241) { i->selection = SELECTION_PULSE; i->selected_index = 0; }
    if (f == 242) io->AddMouseButtonEvent(1, true); if (f == 244) io->AddMouseButtonEvent(1, false); CLICKMENU(249, 5) if (f == 259) { expect(s->pulse_count == n && s->pulses[0].repeater.count == 40 && MENU_IS_OPEN && i->file_error[0], "a message without space to separate them"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T7: rotations with references
static void testInput7(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256]; i->guides_enabled = false;
    double* e = s->curves[4].parameters; const SceneItems ellipse = SHAPE(1);
    #define ELLIPSE_AXES(angle) (fabs(remainder(e[4] - (angle), 90)) < 1e-9)
    // The handle to rotate, over the box of the shape
    static Vector2 handle, pivot; const float k = topDownPixelsPerUnit(&i->settings.top_down_view, i->settings.viewport_width / io->DisplayFramebufferScale.x, i->settings.viewport_height / io->DisplayFramebufferScale.y);
    #define FIND_HANDLE { Vector2 a, b; const double turn = alignmentOrientation(s, selectedItems(i)), c = cos(turn * M_PI / 180), d = sin(turn * M_PI / 180); sceneItemsBounds(s, selectedItems(i), &a, &b, turn); const double x = 0.5 * (a.x + b.x), y = b.y + 32 / k; handle = {c * x - d * y, d * x + c * y}; pivot = P(selectedItems(i), 0); }
    #define ROTATE(start, angle) { const double c = cos((angle) * M_PI / 180), d = sin((angle) * M_PI / 180), x = handle.x - pivot.x, y = handle.y - pivot.y; DRAGFROM(start, handle.x, handle.y, pivot.x + c * x - d * y, pivot.y + d * x + c * y) }
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddRectangle(s, SHAPE_OBSTACLE, 1, {{-0.5, 0}, 0.3, 0.1, 0}); sceneAddEllipse(s, SHAPE_OBSTACLE, 1, {0.4, 0.2}, 0.3, 0.12, 34); sceneAddCircle(s, SHAPE_OBSTACLE, 1, {-0.5, 0.8}, 0.05); }
    // place it first
    if (f == 8) KEY(ImGuiKey_A, true); CLICK(10, -0.5, 0) if (f == 16) { expect(i->reference_count == 1, "one reference"); i->alignment_turns = false; } DRAGFROM(17, 0.4, 0.2, 0.42, 0.01)
    if (f == 30) { expect(fabs(e[1]) < 1e-12 && e[4] == 34, "placed on the axis, without turning"); n = i->history_count; FIND_HANDLE i->alignment_turns = true; }
    // then rotate it, with the key still down
    ROTATE(31, -33) if (f == 44) { printf("       rotation %.17g\n", e[4]); expect(ELLIPSE_AXES(0) && fabs(e[4]) < 1, "with the key down it is rotated into alignment"); expect(fabs(e[1]) < 1e-12 && NEAR(e[0], 0.42) && i->reference_count == 1, "in its place"); expect(i->history_count == n + 1, "in one change"); }
    if (f == 45) { KEY(ImGuiKey_A, false); FIND_HANDLE } ROTATE(46, 40) if (f == 59) expect(fabs(e[4] - 40) < 1 && !ELLIPSE_AXES(40) && i->reference_count == 1, "after releasing the key too, and freely far from the axes");
    if (f == 60) { FIND_HANDLE KEY(ImGuiMod_Shift, true); } ROTATE(61, 21) if (f == 73) KEY(ImGuiMod_Shift, false); if (f == 75) expect(fabs(e[4] - 60) < 1e-9, "Shift goes in steps from the axis of the reference");
    // the numbers: Direction to 0 turns it when the checkbox is on, and there is a rotation
    if (f == 76) { i->was_rotated = false; sceneTranslateItems(s, ellipse, {0, 0.2}); e[4] = 34; } TYPE(80, 1, "0") if (f == 94) { printf("       y %.3g, rotation %.17g\n", e[1], e[4]); expect(fabs(e[1]) < 1e-12 && ELLIPSE_AXES(0), "typing the direction turns it to be parallel"); }
    TYPE(95, 4, "12.5") if (f == 109) expect(fabs(remainder(e[4] - 12.5, 180)) < 1e-9 && fabs(e[1]) < 1e-12 && i->was_rotated, "the rotation can be typed"); TYPE(110, 0, "0.8") if (f == 124) expect(NEAR(e[0], 0.3) && fabs(remainder(e[4] - 12.5, 180)) < 1e-9, "changing the distance doesn't undo it");
    // two references
    if (f == 125) KEY(ImGuiKey_A, true); CLICK(127, -0.5, 0) CLICK(132, -0.5, 0.8) if (f == 138) { expect(i->reference_count == 2 && !i->was_rotated, "two references"); FIND_HANDLE }
    { static double middle; if (f == 139) middle = alignmentMiddleAngle({-0.5, 0}, {-0.5, 0.8}, pivot) - 90; static double turn; if (f == 139) turn = remainder(middle - e[4], 180) + 1.5; ROTATE(140, turn) if (f == 153) { printf("       rotation %.17g, halfway %.17g\n", e[4], middle); expect(ELLIPSE_AXES(middle), "it is rotated to face halfway between them"); } }
    if (f == 154) KEY(ImGuiKey_A, false); if (f == 156) expect(sceneValidate(s, error, sizeof(error)) && !i->status.error[0], "it is valid");
    // the slider moves in whole degrees
    TAP(157, ImGuiKey_Escape) CLICK(161, e[0], e[1]) if (f == 167) { expect(i->selected_index == 1 && i->reference_count == 0, "without references"); io->AddMousePosEvent(140, 494); } if (f == 169) DOWN; static bool was_zero; if (f > 170 && f <= 190) io->AddMousePosEvent(118.5f - (f - 170), 494); was_zero = was_zero || (f > 171 && e[4] == 0); if (f == 193) UP;
    if (f == 197) { printf("       rotation %g\n", e[4]); expect(remainder(e[4], 5) == 0 && was_zero, "the slider of an angle goes in steps and through 0"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T8: the handle to rotate keeps its place with respect to the shape
static void testInput8(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; if (f < 100) i->guides_enabled = false;
    static Vector2 handle, pivot, corner; const float k = topDownPixelsPerUnit(&i->settings.top_down_view, i->settings.viewport_width / io->DisplayFramebufferScale.x, i->settings.viewport_height / io->DisplayFramebufferScale.y);
    // a triangle drawn by hand, and a rectangle
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; const Vector2 p[3] = {{-0.6, 0}, {0, 0.1}, {-0.5, 0.4}}; sceneBeginShape(s, SHAPE_OBSTACLE); for (int j = 0; j < 3; j++) sceneAddCurve(s, 1, curveLine(p[j], p[(j + 1) % 3])); sceneAddRectangle(s, SHAPE_OBSTACLE, 1, {{0.4, -0.5}, 0.3, 0.1, 0}); }
    CLICK(8, -0.4, 0.15) if (f == 14) { expect(i->selection == SELECTION_SHAPE && i->selected_index == 0, "triangle selected"); FIND_HANDLE corner = curveEvaluate(s->curves, 0); expect(NEAR(handle.x, -0.3) && handle.y > 0.4 && handle.y < 0.6, "at first the handle is over it"); }
    ROTATE(15, 50) if (f == 28) expect(fabs(s->shapes[0].rotation - 50) < 1, "it rotates");
    // out of the selection and in again: before, the handle was over it again
    TAP(29, ImGuiKey_Escape) CLICK(33, pivot.x, pivot.y) if (f == 39) { FIND_HANDLE expect(i->selected_index == 0 && handle.x < pivot.x - 0.15, "the handle is in the same side of the shape"); }
    if (f == 40) KEY(ImGuiMod_Shift, true); ROTATE(41, -48) if (f == 53) KEY(ImGuiMod_Shift, false);
    if (f == 55) { Vector2 q = curveEvaluate(s->curves, 0); printf("       rotation %g, out of place %.1e\n", s->shapes[0].rotation, hypot(q.x - corner.x, q.y - corner.y)); expect(fabs(s->shapes[0].rotation) < 1e-9 && hypot(q.x - corner.x, q.y - corner.y) < 1e-9, "Shift takes it back to 0, exactly where it was"); }
    // its rotation in the panel, under the boundary
    #define TYPE8(start, y, text) if (f == start) { io->AddMousePosEvent(110, y); KEY(ImGuiMod_Ctrl, true); } if (f == start + 2) DOWN; if (f == start + 3) UP; if (f == start + 5) KEY(ImGuiMod_Ctrl, false); if (f == start + 7) io->AddInputCharactersUTF8(text); TAP(start + 9, ImGuiKey_Enter)
    TYPE8(56, 234, "33") if (f == 70) { FIND_HANDLE Vector2 q = pivot; expect(fabs(s->shapes[0].rotation - 33) < 1e-9 && NEAR(q.x, -0.3) && NEAR(q.y, 0.2), "it can be typed"); }
    TYPE8(71, 234, "0") if (f == 85) { Vector2 q = curveEvaluate(s->curves, 0); expect(hypot(q.x - corner.x, q.y - corner.y) < 1e-9, "0 is how it was drawn"); }
    // groups, while they are selected
    CHORD(86, ImGuiKey_A, false) static Vector2 low, high; if (f == 90) { n = i->history_count; sceneItemsBounds(s, i->group, &low, &high); pivot = {0.5 * (low.x + high.x), 0.5 * (low.y + high.y)}; handle = {pivot.x, high.y + 32 / k}; } ROTATE(91, 30)
    if (f == 104) { const double r = sceneGetRectangle(s, 1).rotation; expect(fabs(r - 30) < 1 && i->history_count == n + 1, "a group rotates"); const double x = handle.x - pivot.x, y = handle.y - pivot.y, c = cos(r * M_PI / 180), d = sin(r * M_PI / 180); handle = {pivot.x + c * x - d * y, pivot.y + d * x + c * y}; i->guides_enabled = true; }
    // the guides stop at 0 too, without any key
    ROTATE(105, -29.5) if (f == 118) { Vector2 q = curveEvaluate(s->curves, 0); Rectangle r = sceneGetRectangle(s, 1); printf("       rotation %g\n", r.rotation); expect(fabs(r.rotation) < 1e-9 && hypot(q.x - corner.x, q.y - corner.y) < 1e-9 && fabs(r.center.x - 0.4) < 1e-9, "and goes back from its handle, that turned with it"); }
    if (f == 120) { printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T9: editing a repeater with alignments
static void testInput9(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256];
    const SceneItems set = SHAPE(1), circle = SHAPE(0); const float k = topDownPixelsPerUnit(&i->settings.top_down_view, i->settings.viewport_width / io->DisplayFramebufferScale.x, i->settings.viewport_height / io->DisplayFramebufferScale.y);
    #define COPY(j) alignmentFrame(s, set, j).points[0]
    static Vector2 handle, pivot, before, a; static Repeater r;
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddCircle(s, SHAPE_OBSTACLE, 1, {0.4, 0.5}, 0.08); sceneAddRectangle(s, SHAPE_OBSTACLE, 1, {{-0.7, -0.4}, 0.16, 0.06, 0}); s->shapes[1].repeater = {{0.24, 0.13}, 3}; }
    CLICK(8, -0.7, -0.4) if (f == 14) { expect(i->selection == SELECTION_SHAPE && i->selected_index == 1, "repeater selected"); pivot = COPY(0); before = P(set, 0); r = s->shapes[1].repeater; handle = {-0.7, -0.4 + 0.03 + 32 / k}; n = i->history_count; }
    // the violet handle, over the first copy: freely, and along the line with the guides
    ROTATE(15, 60) if (f == 28) { expect(fabs(sceneGetRectangle(s, 1).rotation - 60) < 1, "the base can be rotated"); expect(s->shapes[1].repeater.step.x == r.step.x && s->shapes[1].repeater.step.y == r.step.y && hypot(P(set, 0).x - before.x, P(set, 0).y - before.y) < 1e-12, "the line doesn't change"); expect(i->history_count == n + 1 && !i->status.error[0], "in one change");
        const double t = sceneGetRectangle(s, 1).rotation * M_PI / 180, L = 0.03 + 32 / k; handle = {pivot.x - L * sin(t), pivot.y + L * cos(t)}; }
    { static double line, turn; if (f == 29) { line = alignmentFrame(s, set).axes[0]; turn = line + 1 - sceneGetRectangle(s, 1).rotation; } ROTATE(30, turn) if (f == 43) { printf("       base %.17g, line %.17g\n", sceneGetRectangle(s, 1).rotation, line); expect(fabs(sceneGetRectangle(s, 1).rotation - line) < 1e-9, "it stops parallel to its own line"); } }
    // the base from its center: along its own line, passing by the circle that is not marked
    static Vector2 u; if (f == 44) { a = COPY(0); const double L = hypot(r.step.x, r.step.y); u = {r.step.x / L, r.step.y / L}; } DRAGFROM(45, a.x, a.y, a.x + 0.45 * u.x - 0.012 * u.y, a.y + 0.45 * u.y + 0.012 * u.x)
    if (f == 58) { const Vector2 q = {COPY(0).x - a.x, COPY(0).y - a.y}; printf("       along %g, across %.1e\n", q.x * u.x + q.y * u.y, q.x * u.y - q.y * u.x); expect(fabs(q.x * u.y - q.y * u.x) < 1e-9 && fabs(q.x * u.x + q.y * u.y - 0.45) < 0.01, "the base stays on its own line"); }
    // from another copy it is the whole set, as any other thing
    if (f == 59) a = COPY(1); DRAGFROM(60, a.x + 0.025, a.y + 0.014, 0.408 + 0.025, 0.506 + 0.014) if (f == 73) expect(SAME(COPY(1), P(circle, 0)), "from another copy, its center is aligned");
    CHORD(74, ImGuiKey_Z, false) CHORD(78, ImGuiKey_Z, false)
    // with a reference, after releasing the key: the orange handle puts the center of the set on it
    if (f == 82) KEY(ImGuiKey_A, true); CLICK(83, 0.4, 0.5) if (f == 89) { KEY(ImGuiKey_A, false); expect(i->reference_count == 1, "reference"); a = COPY(2); before = COPY(0); }
    if (f == 91) i->guides_enabled = false; if (f == 91) i->settings.top_down_view = {0.6f, 0.4f, 0.6f}; if (f == 93) a = COPY(2); DRAGFROM(95, a.x, a.y, 2 * 0.4 - before.x + 0.01, 2 * 0.5 - before.y - 0.01)
    if (f == 108) { printf("       center %.17g %.17g\n", P(set, 0).x, P(set, 0).y); expect(SAME(P(set, 0), P(circle, 0)) && SAME(COPY(0), before), "changing the distance aligns the center, and the first copy stays"); expect(i->reference_count == 1 && sceneValidate(s, error, sizeof(error)), "the reference stays too"); }
    // the base with the reference and without guides
    if (f == 109) i->settings.top_down_view = {0, 0, 1}; if (f == 110) a = COPY(0); DRAGFROM(111, a.x, a.y, 0.41, 0.49) if (f == 124) { expect(SAME(COPY(0), P(circle, 0)), "handles are aligned with the references"); a = COPY(0); }
    DRAGFROM(125, a.x + 0.044, a.y + 0.024, 0.1 + 0.044, 0.51 + 0.024) if (f == 138) { expect(fabs(COPY(0).x - 0.1) < 0.005 && fabs(COPY(0).y - 0.5) < 1e-9, "from inside of the base too"); s->shapes[1].repeater.step = {-0.3, -0.3}; }
    // but not from another copy
    if (f == 141) { a = COPY(1); expect(i->reference_count == 1, "still marked"); } DRAGFROM(142, a.x + 0.044, a.y + 0.024, -0.1 + 0.044, 0.51 + 0.024)
    if (f == 155) { printf("       center %g %g\n", COPY(1).x, COPY(1).y); expect(fabs(COPY(1).x + 0.1) < 0.005 && fabs(COPY(1).y - 0.51) < 0.005, "from another copy it is dragged freely"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T10: mirrors keep their shape
static void testInput10(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256]; i->guides_enabled = false;
    static ImVec2 menu; Mirror m = {}; if (f > 5 && s->shape_count) m = sceneGetMirror(s, 0);
    #define IS_MIRROR (s->shapes[0].form == FORM_MIRROR && sceneIsMirror(s, 0) && sceneValidate(s, error, sizeof(error)))
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; i->tool = TOOL_MIRROR; }
    CLICK(6, -0.2, 0.0) if (f == 12) { expect(IS_MIRROR && NEAR(m.width, 1.0) && NEAR(m.thickness, 0.1) && i->selected_index == 0, "a new mirror"); n = i->history_count; }
    // the ends of the opening, that are at (0.1, +-0.5)
    DRAGFROM(13, 0.1, 0.5, 0.0, 0.4) if (f == 25) { Vector2 a = curveEvaluate(s->curves, s->curves[0].t_start), b = curveEvaluate(s->curves, s->curves[0].t_end); printf("       width %g, focus %g\n", m.width, m.focus); expect(IS_MIRROR && NEAR(a.x, 0.0) && NEAR(a.y, 0.4) && NEAR(b.x, 0.0) && NEAR(b.y, -0.4) && NEAR(m.vertex.x, -0.2), "the end follows the mouse, and the other one too"); expect(i->history_count == n + 1, "in one change"); }
    static double focus, width; if (f == 26) { focus = m.focus; KEY(ImGuiMod_Shift, true); } DRAGFROM(27, 0.0, -0.4, 0.1, -0.3) if (f == 38) KEY(ImGuiMod_Shift, false); if (f == 40) expect(IS_MIRROR && fabs(m.focus - focus) < 1e-12 && NEAR(m.width, 0.6), "Shift keeps the focus");
    DRAGFROM(41, -0.3, 0.0, -0.5, 0.1) if (f == 53) { expect(IS_MIRROR && NEAR(m.thickness, 0.3) && NEAR(m.width, 0.6) && NEAR(m.vertex.x, -0.2), "the back changes the thickness"); width = m.width; }
    DRAGFROM(54, m.vertex.x, m.vertex.y, 0.1, 0.2) if (f == 66) expect(IS_MIRROR && NEAR(m.vertex.x, 0.1) && NEAR(m.vertex.y, 0.2) && fabs(m.width - width) < 1e-12 && fabs(m.focus - focus) < 1e-12, "the vertex moves everything");
    // the back is at x = -0.2
    if (f == 67) MOVE(-0.2, 0.35); if (f == 69) DOWN; if (f == 70) UP; if (f == 72) DOWN; if (f == 73) UP; if (f == 76) expect(IS_MIRROR && s->shapes[0].curve_count == 4, "a double click doesn't break it");
    // free lines and back, from the menu
    RIGHTCLICK(100, 0.0, 0.3) CLICKMENU(108, 7) if (f == 116) expect(s->shapes[0].form == FORM_FREE, "free lines"); RIGHTCLICK(117, 0.0, 0.3) CLICKMENU(125, 7) if (f == 133) expect(IS_MIRROR, "and a mirror again");
    RIGHTCLICK(134, 0.0, 0.3) CLICKMENU(142, 7) DRAGFROM(150, -0.2, -0.1, -0.3, -0.3) if (f == 162) { expect(s->shapes[0].form == FORM_FREE && !sceneIsMirror(s, 0) && i->status.is_valid && !i->status.error[0], "free corners can be moved"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T11: lenses
static void testInput11(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256]; i->guides_enabled = false;
    static ImVec2 menu; Biconvex b = {}; const bool is_lens = s->shape_count && s->shapes[0].form == FORM_BICONVEX && sceneIsBiconvex(s, 0) && s->shapes[0].type == SHAPE_LENS; if (is_lens) b = sceneGetBiconvex(s, 0);
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; }
    if (f == 6) io->AddMousePosEvent(i->settings.viewport_x / io->DisplayFramebufferScale.x + 425, i->settings.viewport_y / io->DisplayFramebufferScale.y - 23); if (f == 8) DOWN; if (f == 10) UP; if (f == 13) expect(i->tool == TOOL_LENS, "its button");
    DRAGFROM(14, -0.5, 0.6, -0.2, -0.4) if (f == 27) { expect(is_lens && NEAR(b.height, 1.0) && NEAR(b.thickness, 0.3) && NEAR(b.center.x, -0.35) && b.rotation == 0, "a lens from corner to corner"); expect(i->status.is_valid && !i->status.error[0] && fabs(s->wave_speed / s->shapes[0].wave_speed - 1.5) < 1e-12, "it is simulated, with index 1.5"); n = i->history_count; }
    DRAGFROM(28, -0.35, 0.6, -0.3, 0.5) if (f == 40) expect(is_lens && NEAR(b.height, 0.8) && NEAR(b.thickness, 0.3) && NEAR(b.center.y, 0.1) && NEAR(b.center.x, -0.35), "its ends change the height");
    DRAGFROM(41, -0.2, 0.1, -0.15, 0.3) if (f == 53) expect(is_lens && NEAR(b.thickness, 0.4) && NEAR(b.height, 0.8), "its sides change the thickness");
    DRAGFROM(54, -0.35, 0.1, 0.0, 0.0) if (f == 66) expect(is_lens && NEAR(b.center.x, 0.0) && NEAR(b.center.y, 0.0) && i->history_count == n + 3, "its center moves it");
    // the panel: section, type, speed, index
    TYPE(67, 2, "2") if (f == 80) expect(is_lens && fabs(s->shapes[0].wave_speed - 0.5 * s->wave_speed) < 1e-12, "the index can be typed");
    TYPE(81, 1, "0.8") if (f == 94) expect(is_lens && fabs(s->shapes[0].wave_speed - 0.8) < 1e-12, "and the speed");
    // copy, undo, other shapes
    CHORD(95, ImGuiKey_D, false) if (f == 99) expect(s->shape_count == 2 && s->shapes[1].wave_speed == s->shapes[0].wave_speed && s->shapes[1].form == FORM_BICONVEX, "its copy has the same speed"); CHORD(100, ImGuiKey_Z, false)
    if (f == 104) { s->shape_count = s->curve_count = 0; sceneAddRectangle(s, SHAPE_OBSTACLE, 1, {{0, 0}, 0.4, 0.3, 0}); }
    RIGHTCLICK(107, 0.1, 0.1) CLICKMENU(115, 6) if (f == 123) expect(s->shapes[0].type == SHAPE_LENS && s->shapes[0].form == FORM_RECTANGLE && s->shapes[0].wave_speed > 0 && i->status.is_valid && !i->status.error[0], "the menu turns a rectangle into a lens");
    RIGHTCLICK(124, 0.1, 0.1) CLICKMENU(132, 6) if (f == 140) { expect(s->shapes[0].type == SHAPE_OBSTACLE && s->shapes[0].wave_speed == 0 && sceneValidate(s, error, sizeof(error)), "and back"); s->shape_count = s->curve_count = 0; sceneAddBiconvex(s, SHAPE_LENS, 1, {{0, 0}, 0.8, 0.4, 0}); }
    // the jump of the slope
    TYPE(143, 3, "3") if (f == 156) expect(is_lens && s->shapes[0].slope_ratio == 3.0 && i->status.is_valid && !i->status.error[0], "the slope ratio can be typed");
    CHORD(157, ImGuiKey_D, false) if (f == 161) { expect(s->shape_count == 2 && s->shapes[1].slope_ratio == 3.0, "its copy has the same slope ratio"); s->shape_count = s->curve_count = s->pulse_count = 0; i->selection = SELECTION_NONE; i->tool = TOOL_BEAM; }
    // beams
    const Pulse beam = s->pulses[0];
    DRAGFROM(163, -0.5, 0.0, -0.2, 0.3) if (f == 176) expect(s->pulse_count == 1 && beam.angular_frequency > 0 && NEAR(beam.center.x, -0.5) && fabs(beam.direction - 45.0) < 1.0 && i->status.is_valid && !i->status.error[0] && i->selection == SELECTION_PULSE, "dragging places a beam and chooses its direction");
    if (f == 177) s->pulses[0].direction = 0.0;
    DRAGFROM(179, -0.3, 0.0, -0.5, 0.2) if (f == 192) expect(fabs(beam.direction - 90.0) < 1.0 && NEAR(beam.center.x, -0.5) && NEAR(beam.radius, 0.15), "the tip of its arrow rotates it");
    DRAGFROM(193, -0.65, 0.0, -0.7, 0.0) if (f == 206) { expect(NEAR(beam.radius, 0.2) && fabs(beam.direction - 90.0) < 1.0, "its side changes its radius"); expect(sceneValidate(s, error, sizeof(error)) && i->status.is_valid, "and it is still valid");
        // several lenses at once, with other shape among them
        s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddCircle(s, SHAPE_LENS, 1, {-0.5, 0}, 0.2); sceneAddCircle(s, SHAPE_LENS, 1, {0, 0}, 0.2); s->shapes[0].wave_speed = 0.5; s->shapes[1].wave_speed = 0.8; s->shapes[1].slope_ratio = 4; }
    // the panel: section, count, type, speed, index, slope, conductivity, buttons
    #define LENSES(speed_0, speed_1, slope_0, slope_1) (fabs(s->shapes[0].wave_speed - (speed_0)) + fabs(s->shapes[1].wave_speed - (speed_1)) + fabs(s->shapes[0].slope_ratio - (slope_0)) + fabs(s->shapes[1].slope_ratio - (slope_1)) < 1e-9)
    CHORD(208, ImGuiKey_A, false) if (f == 213) { expect(i->selection == SELECTION_GROUP && LENSES(0.5, 0.8, 1, 4), "selecting lenses doesn't change them"); n = i->history_count; }
    TYPE8(214, 290, "2") if (f == 228) expect(LENSES(0.5, 0.8, 2, 2) && i->history_count == n + 1 && i->status.is_valid, "the slope ratio of several lenses, in one step of the history");
    if (f == 229) io->AddMousePosEvent(142, 356); if (f == 231) DOWN; if (f == 233) UP; if (f == 236) expect(LENSES(0.5, 0.8, 4, 1.5625), "each one with the square of its own index");
    if (f == 237) { s->shapes[0].wave_speed = 0.25 * s->wave_speed; s->shapes[1].wave_speed = s->wave_speed; } // the slider is in the middle, at an index of 2
    TYPE8(239, 257, "2") if (f == 253) expect(LENSES(0.5, 0.5, 4, 1.5625), "the index of several lenses, also the one that was in the middle");
    CHORD(254, ImGuiKey_Z, false) if (f == 258) expect(LENSES(0.25, 1, 4, 1.5625), "undo gives each one what it had");
    if (f == 259) { sceneAddCircle(s, SHAPE_OBSTACLE, 1, {0.5, 0}, 0.2); } CHORD(260, ImGuiKey_A, false)
    TYPE8(265, 257, "0.7") if (f == 279) { expect(LENSES(0.7, 0.7, 4, 1.5625) && s->shapes[2].type == SHAPE_OBSTACLE && s->shapes[2].wave_speed == 0 && sceneValidate(s, error, sizeof(error)), "with an obstacle among them, that does not change"); n = i->history_count; }
    TYPE8(280, 356, "5") if (f == 300) { expect(s->shapes[0].conductivity == 5.0 && s->shapes[1].conductivity == 5.0 && s->shapes[2].conductivity == 0.0 && i->history_count == n + 1 && i->simulation->has_conductors && i->status.is_valid, "the lenses conduct"); s->shape_count = s->curve_count = s->pulse_count = 0; i->selection = SELECTION_NONE; i->tool = TOOL_BATTERY; }
    // a battery: its voltage, and without conductivity it is not one
    DRAGFROM(303, -0.2, -0.05, 0.2, 0.05) if (f == 317) { expect(s->shape_count == 1 && fabs(s->shapes[0].electromotive_field - 2.5) < 0.05 && s->shapes[0].conductivity > 0 && i->simulation->has_batteries && i->status.is_valid, "the battery tool places one of voltage 1"); }
    TYPE8(318, 422, "3") if (f == 334) { printf("       field %g\n", s->shapes[0].electromotive_field); expect(fabs(s->shapes[0].electromotive_field - 7.5) < 0.15, "its voltage can be written"); }
    TYPE8(336, 300, "0") if (f == 352) { expect(s->shapes[0].conductivity == 0.0 && s->shapes[0].electromotive_field == 0.0 && i->status.is_valid && !i->simulation->has_batteries, "without conductivity it isn't a battery"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
// T12: repeaters with several rows
static void testInput12(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256]; static ImVec2 menu; i->guides_enabled = false;
    const Repeater r = s->shape_count ? s->shapes[0].repeater : Repeater{}; const double* c = s->curves[0].parameters; static Vector2 center, a; static Repeater before;
    const Vector2 regular = repeaterRegularRowStep(&r); const double length = hypot(r.step.x, r.step.y);
    #define IS_REGULAR (hypot(r.row_step.x - regular.x, r.row_step.y - regular.y) < 1e-9)
    #define IS_SIMULATED (i->status.is_valid && !i->status.error[0] && sceneValidate(s, error, sizeof(error)))
    #define COMBO(start, k) if (f == start) io->AddMousePosEvent(110, 300); if (f == start + 2) DOWN; if (f == start + 4) UP; if (f == start + 7) io->AddMousePosEvent(110, 300 + 32 + 25 * (k)); if (f == start + 9) DOWN; if (f == start + 11) UP;
    // the panel: center, copies, distance, direction, pattern, rows, row distance, row angle, disorder, shuffle
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddCircle(s, SHAPE_OBSTACLE, 1, {-0.2, 0}, 0.04); s->shapes[0].repeater = {{0.2, 0}, 4}; center = P(SHAPE(0), 0); i->selection = SELECTION_SHAPE; i->selected_index = 0; }
    if (f == 8) n = i->history_count;
    COMBO(9, 1) if (f == 24) { printf("       pattern %d, %d rows\n", (int)r.pattern, (int)r.row_count); expect(r.pattern == PATTERN_GRID && r.row_count == 4 && r.count == 4 && IS_REGULAR && NEAR(P(SHAPE(0), 0).x, center.x) && NEAR(P(SHAPE(0), 0).y, center.y), "a line becomes a square grid, with the same center"); expect(IS_SIMULATED && i->history_count == n + 1, "in one change, and it is simulated"); }
    COMBO(25, 2) if (f == 40) expect(r.pattern == PATTERN_TRIANGULAR && IS_REGULAR && NEAR(hypot(r.row_step.x, r.row_step.y), 0.2 * 0.8660254), "triangular");
    TYPE(41, 5, "5") if (f == 55) expect(r.row_count == 5 && SAME(P(SHAPE(0), 0), (Vector2{center.x, center.y})), "the rows can be typed, with the same center");
    TYPE(56, 2, "0.16") if (f == 70) expect(fabs(length - 0.16) < 1e-9 && IS_REGULAR, "the distance keeps the pattern");
    TYPE(71, 3, "30") if (f == 85) expect(fabs(atan2(r.step.y, r.step.x) * 180 / M_PI - 30) < 1e-9 && IS_REGULAR, "and so does the direction");
    TYPE(86, 7, "60") if (f == 100) expect(fabs(r.step.x * r.row_step.x + r.step.y * r.row_step.y - 0.5 * length * hypot(r.row_step.x, r.row_step.y)) < 1e-9 && !IS_REGULAR, "the angle between rows can be typed");
    COMBO(101, 3) if (f == 116) expect(r.pattern == PATTERN_HONEYCOMB && IS_REGULAR && repeaterCopyCount(&r) < 20 && IS_SIMULATED, "honeycomb, regular again");
    // the handle of the rows, at the first copy of the last one
    if (f == 117) { before = r; a = {c[0], c[1]}; } DRAGFROM(118, a.x + 4 * before.row_step.x, a.y + 4 * before.row_step.y, a.x - 0.4, a.y + 0.5)
    if (f == 131) expect(NEAR(r.row_step.x, -0.1) && NEAR(r.row_step.y, 0.125) && fabs(c[0] - a.x) + fabs(c[1] - a.y) < 1e-9 && SAME(r.step, before.step), "the last row can be dragged, the first one doesn't move");
    CHORD(132, ImGuiKey_Z, false) if (f == 136) { expect(IS_REGULAR && r.pattern == PATTERN_HONEYCOMB, "undo"); i->selection = SELECTION_SHAPE; i->selected_index = 0; }
    // random places
    TYPE(138, 8, "20") if (f == 152) { expect(fabs(r.disorder - 0.2) < 1e-9 && fabs(c[0] - a.x) + fabs(c[1] - a.y) < 1e-9 && IS_SIMULATED, "disorder, the first copy stays"); n = (int)r.seed; before = r; }
    if (f == 153) io->AddMousePosEvent(42, 465); if (f == 155) DOWN; if (f == 157) UP; if (f == 160) { Vector2 p, q; repeaterOffset(&r, 5, &p); repeaterOffset(&before, 5, &q); expect(r.seed == n + 1 && hypot(p.x - q.x, p.y - q.y) > 1e-6, "other random places"); }
    // a copy that is out of the line of the first row selects and moves everything
    TAP(161, ImGuiKey_Escape) if (f == 165) { Vector2 o; int k = repeaterPlaceCount(&r) - 1; while (!repeaterOffset(&r, k, &o)) k--; a = {c[0] + o.x, c[1] + o.y}; center = {c[0], c[1]}; }
    DRAGFROM(166, a.x + 0.02, a.y, a.x - 0.08, a.y - 0.1) if (f == 179) expect(i->selection == SELECTION_SHAPE && NEAR(c[0], center.x - 0.1) && NEAR(c[1], center.y - 0.1), "dragging any copy moves all of them");
    // separate and join
    if (f == 180) { n = repeaterCopyCount(&r); i->settings.top_down_view = {0, -0.6f, 1}; } RIGHTCLICK(181, c[0], c[1]) CLICKMENU(189, 9) if (f == 198) expect(s->shape_count == n && r.count == 1 && i->selection == SELECTION_GROUP && IS_SIMULATED, "separated, without the empty places"); CHORD(199, ImGuiKey_Z, false)
    if (f == 204) { expect(s->shape_count == 1 && r.pattern == PATTERN_HONEYCOMB, "undo joins them"); i->selection = SELECTION_SHAPE; i->selected_index = 0; }
    COMBO(206, 0) if (f == 221) { expect(r.row_count <= 1 && r.pattern == PATTERN_GRID && r.count == 4 && IS_SIMULATED, "and a line again"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// Measures and images of the view
static bool saved(Interface* i, const char* suffix) { const char* m = i->saved_message; size_t a = strlen(m), b = strlen(suffix); return !strncmp(m, "Saved /", 7) && a > b && !strcmp(m + a - b, suffix) && access(m + 6, F_OK) == 0; }
static void testInput13(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); static int frame; int f = ++frame; ProbeSamples* p = i->probe_samples; const Simulation* s = i->simulation;
    #define PRESS(start, k) if (f == start) KEY(k, true); if (f == start + 2) KEY(k, false);
    if (f == 1) { i->is_editing = false; }
    PRESS(4, ImGuiKey_C) if (f == 8) expect(i->settings.palette == 1, "C changes the palette");
    // probes
    if (f == 10) { i->measure_tool = MEASURE_PROBE; MOVE(-0.5, 0.1); } if (f == 12) DOWN; if (f == 14) UP;
    if (f == 40) { expect(i->probe_count == 1 && fabs(i->probes[0].x + 0.5) < 0.005 && i->measure_tool == MEASURE_NONE, "a click places a probe"); expect(p->count > 5, "it is sampled");
        int last = (p->count - 1) % MAX_PROBE_SAMPLES; expect(p->times[last] == (float)s->time && p->values[0][last] == shownValue(i, QUANTITY_WAVE, i->probes[0].x, i->probes[0].y) && isnan(p->values[1][last]), "with the waves in its place");
        MOVE(-0.5, 0.1); } if (f == 42) DOWN; if (f == 44) MOVE(-0.4, 0.2); if (f == 46) MOVE(-0.3, 0.2); if (f == 48) UP;
    if (f == 50) { expect(fabs(i->probes[0].x + 0.3) < 0.005 && i->settings.top_down_view.center_x == 0, "it can be dragged, and the view doesn't move"); expect(isnan(p->values[0][0]), "what it measured before is forgotten"); }
    if (f == 51) { i->measure_tool = MEASURE_PROBE; } PRESS(52, ImGuiKey_Escape) if (f == 56) expect(i->measure_tool == MEASURE_NONE && !i->should_quit, "Esc cancels the tool");
    // profile
    if (f == 58) { i->measure_tool = MEASURE_PROFILE; MOVE(-0.6, 0.7); } if (f == 60) DOWN; if (f == 62) MOVE(0.1, 0.7); if (f == 64) MOVE(0.4, 0.7); if (f == 66) UP;
    if (f == 68) expect(i->has_profile && fabs(i->profile_ends[0].x + 0.6) < 0.005 && fabs(i->profile_ends[1].x - 0.4) < 0.005, "a drag places a profile");
    // quantities
    PRESS(70, ImGuiKey_V) if (f == 76) { i->settings.amplitude_range = 7.0f; i->surface_range = 5.0f; } if (f == 78) i->should_restart = true;
    if (f == 90) { expect(i->settings.amplitude_range == 7.0f && i->surface_range == 5.0f, "the automatic range doesn't decrease, not even with a restart"); expect(i->quantity == QUANTITY_AVERAGE_AMPLITUDE && i->automatic_range, "V changes what is shown"); float highest = 0; for (int k = 0; k < 128 * 128; k++) highest = fmaxf(highest, isnan(shownValue(i, i->quantity, (k % 128 + 0.5) / 64 - 1, (k / 128 + 0.5) / 64 - 1)) ? 0 : shownValue(i, i->quantity, (k % 128 + 0.5) / 64 - 1, (k / 128 + 0.5) / 64 - 1));
        expect(highest == i->settings.max_amplitude && highest > 0 && i->settings.amplitude_range >= highest, "the automatic range follows the maximum"); }
    PRESS(91, ImGuiKey_V) PRESS(95, ImGuiKey_V) PRESS(99, ImGuiKey_V) if (f == 102) expect(i->quantity == QUANTITY_ENERGY_FLOW && i->has_flows, "V arrives at the energy flow"); PRESS(103, ImGuiKey_V) if (f == 106) expect(i->quantity == QUANTITY_ELECTRIC_FIELD && i->settings.max_amplitude > 0, "then the electric field"); PRESS(107, ImGuiKey_V) if (f == 109) { expect(i->quantity == QUANTITY_POTENTIAL && i->settings.max_amplitude == 0.0f, "then the potential, that is 0 without charges"); io->AddKeyEvent(ImGuiKey_V, true); } if (f == 110) io->AddKeyEvent(ImGuiKey_V, false); if (f == 111) { expect(i->quantity == QUANTITY_CURRENT && i->settings.max_amplitude == 0.0f, "then the current, that is 0 without charges or conductors"); io->AddKeyEvent(ImGuiKey_V, true); } if (f == 112) io->AddKeyEvent(ImGuiKey_V, false); if (f == 113) { expect(i->quantity == QUANTITY_WORK && i->settings.max_amplitude == 0.0f, "and the work"); io->AddKeyEvent(ImGuiKey_V, true); } if (f == 114) io->AddKeyEvent(ImGuiKey_V, false); if (f == 115) { expect(i->quantity == QUANTITY_CHARGE && i->settings.max_amplitude < 0.01f && i->settings.amplitude_range >= 0.05f, "and the charge, that only has the rounding"); io->AddKeyEvent(ImGuiKey_V, true); } if (f == 116) io->AddKeyEvent(ImGuiKey_V, false); if (f == 117) expect(i->quantity == QUANTITY_WAVE && i->settings.amplitude_range == 0.6f && !i->automatic_range, "each quantity keeps its range");
    // images
    PRESS(106, ImGuiKey_P) if (f == 116) { expect(saved(i, ".png"), "P saves an image"); rename(i->saved_message + 6, "build/tools/checks.png"); }
    if (f == 118) { ImVec2 b = ImVec2(20, 10); io->AddMousePosEvent(b.x, b.y); } if (f == 120) DOWN; if (f == 122) UP;
    if (f == 126) { ImGuiWindow* menu = nullptr; for (ImGuiPopupData& d : ImGui::GetCurrentContext()->OpenPopupStack) menu = d.Window; expect(menu, "the File menu opens"); if (menu) io->AddMousePosEvent(menu->Pos.x + 40, menu->Pos.y + menu->Size.y - 48); } if (f == 128) DOWN; if (f == 130) UP;
    static double recording_start; static int recorded_start; if (f == 134) { expect(i->is_recording, "recording starts"); recording_start = s->time; recorded_start = i->recorded_frame_count; }
    if (f == 164) { double frames = i->recorded_frame_count - recorded_start; expect(frames == 30 && fabs(s->time - recording_start - frames / 60 * i->simulation_speed) < 2 * s->time_step, "with the same time between images");
        i->is_recording = false; char path[MAX_PATH_LENGTH + 32]; bool all = true; for (int k = 0; k < i->recorded_frame_count; k++) { snprintf(path, sizeof(path), "%s/%05d.png", i->recording_path, k); all = remove(path) == 0 && all; } expect(all && rmdir(i->recording_path) == 0, "all of them are saved"); }
    if (f == 166) { printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// T14: gratings
static void testInput14(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; int f = ++frame; char error[256]; i->guides_enabled = false;
    static ImVec2 menu; Grating g = {}; const bool is_grating = s->shape_count && s->shapes[0].form == FORM_GRATING && sceneValidate(s, error, sizeof(error)); if (is_grating) g = sceneGetGrating(s, 0);
    #define IS_GRATING(slits, width, distance, total, depth) (is_grating && g.slit_count == (slits) && NEAR(g.slit_width, width) && NEAR(g.spacing, distance) && NEAR(g.length, total) && fabs(g.thickness - (depth)) < 0.01 && fabs(g.rotation) < 1e-9 && NEAR(g.center.y, 0.0))
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; }
    if (f == 6) io->AddMousePosEvent(i->settings.viewport_x / io->DisplayFramebufferScale.x + 478, i->settings.viewport_y / io->DisplayFramebufferScale.y - 23); if (f == 8) DOWN; if (f == 10) UP; if (f == 13) expect(i->tool == TOOL_GRATING, "its button");
    DRAGFROM(14, -0.5, -0.6, -0.5, 0.6) if (f == 26) { expect(IS_GRATING(3, 0.05, 0.15, 1.2, 0.04) && NEAR(g.center.x, -0.5) && i->selection == SELECTION_SHAPE, "a new grating, from end to end"); n = i->history_count; }
    DRAGFROM(27, -0.5, 0.6, -0.5, 0.8) if (f == 39) { expect(IS_GRATING(3, 0.05, 0.15, 1.6, 0.04), "its ends change the length"); expect(i->history_count == n + 1, "in one change"); }
    DRAGFROM(40, -0.5, -0.175, -0.5, -0.19) if (f == 52) expect(IS_GRATING(3, 0.08, 0.15, 1.6, 0.04), "the first slit changes the width of all");
    DRAGFROM(53, -0.5, 0.15, -0.5, 0.2) if (f == 65) expect(IS_GRATING(3, 0.08, 0.2, 1.6, 0.04), "the last one changes the spacing");
    DRAGFROM(66, -0.48, 0.52, -0.45, 0.52) if (f == 78) expect(IS_GRATING(3, 0.08, 0.2, 1.6, 0.1), "its sides change the thickness");
    DRAGFROM(79, -0.5, 0.0, 0.0, 0.0) if (f == 91) expect(IS_GRATING(3, 0.08, 0.2, 1.6, 0.1) && NEAR(g.center.x, 0.0), "the center moves it");
    // the number of slits in the panel
    TYPE8(92, 329, "1") if (f == 106) expect(is_grating && g.slit_count == 1 && NEAR(g.slit_width, 0.08) && NEAR(g.length, 1.6) && s->curve_count == 8 && i->status.is_valid && !i->status.error[0], "a single slit");
    TYPE8(107, 329, "2") if (f == 121) expect(IS_GRATING(2, 0.08, 0.2, 1.6, 0.1), "two have the spacing of before");
    TYPE8(122, 329, "999") if (f == 136) { printf("       %d slits\n", g.slit_count); expect(IS_GRATING(8, 0.08, 0.2, 1.6, 0.1) && !i->status.error[0], "only the ones that fit"); }
    if (f == 137) MOVE(0.05, 0.4); if (f == 139) DOWN; if (f == 140) UP; if (f == 142) DOWN; if (f == 143) UP; if (f == 147) expect(IS_GRATING(8, 0.08, 0.2, 1.6, 0.1), "a double click doesn't break it");
    // copy, and turn into a lens and back
    CHORD(148, ImGuiKey_D, false) if (f == 152) { expect(s->shape_count == 2 && sceneIsGrating(s, 1) && s->shapes[1].form == FORM_GRATING && s->shapes[1].first_curve == 36, "its copy is another grating"); } CHORD(153, ImGuiKey_Z, false) if (f == 157) { expect(s->shape_count == 1, "undone"); }
    RIGHTCLICK(158, 0.05, 0.4) CLICKMENU(166, 6) if (f == 176) expect(IS_GRATING(8, 0.08, 0.2, 1.6, 0.1) && s->shapes[0].type == SHAPE_LENS && !i->status.error[0], "a grating of lenses");
    RIGHTCLICK(177, 0.05, 0.4) CLICKMENU(185, 6) if (f == 195) expect(is_grating && s->shapes[0].type == SHAPE_OBSTACLE, "and of walls again");
    RIGHTCLICK(196, 0.05, 0.4) CLICKMENU(204, 7) if (f == 214) { bool all = s->shape_count == 9; for (int k = 0; k < s->shape_count; k++) all = all && s->shapes[k].form == FORM_RECTANGLE; expect(all && i->selection == SELECTION_GROUP && __builtin_popcountll(i->group.shapes) == 9 && sceneValidate(s, error, sizeof(error)) && !i->status.error[0], "separate walls"); }
    CHORD(215, ImGuiKey_Z, false) if (f == 219) { expect(IS_GRATING(8, 0.08, 0.2, 1.6, 0.1) && s->shape_count == 1, "that can be undone"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// T15: the first measure, that opens the window of the plots
static void testInput15(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); static int frame; int f = ++frame;
    if (f == 1) i->is_editing = false;
    for (int start = 10; start <= 40; start += 30) { // again after closing it
        if (f == start) i->measure_tool = MEASURE_PROFILE; DRAGFROM(start, -0.6, 0.7, 0.4, 0.5)
        if (f == start + 14) { expect(i->has_profile && NEAR(i->profile_ends[0].x, -0.6) && NEAR(i->profile_ends[1].x, 0.4) && NEAR(i->profile_ends[1].y, 0.5), "a profile without probes"); i->has_profile = false; }
    }
    if (f == 70) i->measure_tool = MEASURE_PROBE; DRAGFROM(70, -0.6, 0.7, 0.4, 0.5)
    if (f == 79) i->current_arrows_enabled = true; if (f == 82) { expect(i->has_current && !i->has_electric_field, "the arrows of the current have it"); i->current_arrows_enabled = false; }
    if (f == 85) i->has_profile = false; if (f == 83) i->field_arrows_enabled = true; if (f == 87) { expect(i->has_electric_field && !i->has_flows, "the arrows of the electric field only need it"); i->field_arrows_enabled = false; }
    if (f == 88) { expect(!i->has_flows, "the energy flow is not computed without a use"); i->flow_arrows_enabled = true; }
    if (f == 92) { expect(i->has_flows, "the arrows need the energy flow"); i->flow_arrows_enabled = false; i->has_profile = true; i->profile_ends[0] = {-0.3, 0.6}; i->profile_ends[1] = {0.3, 0.6}; }
    if (f == 96) { double power = powerAcrossProfile(i); Vector2 end = i->profile_ends[0]; i->profile_ends[0] = i->profile_ends[1]; i->profile_ends[1] = end;
        expect(i->has_flows && fabs(power + powerAcrossProfile(i)) <= 1e-9 * fabs(power), "a profile in the other direction measures the opposite");
        // The same in all the domain, up
        static float flows[2 * 128 * 128]; for (int k = 0; k < 128 * 128; k++) flows[2 * k + 1] = 3; const float* old = i->flows; i->flows = flows; i->profile_ends[0] = {0.5, 0.2}; i->profile_ends[1] = {-0.5, 0.7};
        expect(fabs(powerAcrossProfile(i) + 3) < 1e-6, "power of a uniform flow"); i->flows = old; i->has_profile = false; }
    // the focus of a beam
    Scene* s = i->scene; const Pulse beam = s->pulses[0]; const double max_focus = beamMaxFocusDistance(beam.radius, beam.angular_frequency / s->wave_speed); static double radius;
    if (f == 98) { i->is_editing = true; i->guides_enabled = false; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddBeam(s, {-0.5, 0.0}, 0.2, 1.0, 0.0, 80.0); s->pulses[0].focus_distance = 0.4; i->selection = SELECTION_PULSE; i->selected_index = 0; }
    DRAGFROM(102, -0.1, 0.0, 0.1, 0.1) if (f == 116) { expect(NEAR(beam.focus_distance, 0.6) && beam.direction == 0.0 && beam.center.x == -0.5 && i->status.is_valid && !i->status.error[0], "the focus of a beam can be dragged along its axis"); radius = beamFocusRadius(beam.radius, beam.focus_distance, 80.0 / s->wave_speed); expect(radius > 0 && radius < beam.radius, "it is narrower there"); }
    DRAGFROM(118, 0.1, 0.0, 0.9, 0.0) if (f == 132) expect(max_focus < 1.3 && fabs(beam.focus_distance - max_focus) < 1e-9, "but not further than possible");
    if (f == 133) s->pulses[0].focus_distance = 0.2;
    DRAGFROM(136, -0.24, 0.0, -0.5, 0.2) if (f == 150) { expect(fabs(beam.direction - 90.0) < 1.0 && beam.focus_distance == 0.2, "the arrow can be dragged with the focus next to it"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
    if (f == 84) { expect(i->probe_count == 1 && NEAR(i->probes[0].x, 0.4) && NEAR(i->probes[0].y, 0.5) && i->settings.top_down_view.center_x == 0, "the first probe can be dragged while it is placed"); }
}

// T16: motion
static void testInput16(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, n; static double cx, cy; int f = ++frame; i->guides_enabled = false;
    const Motion m = s->shape_count ? s->shapes[0].motion : Motion{}; const bool ok = i->status.is_valid && !i->status.error[0];
    if (f == 5) { i->is_editing = true; i->is_paused = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddRectangle(s, SHAPE_OBSTACLE, 0, {{0.0, 0.0}, 0.1, 0.6, 0.0}); sceneSetMotion(s, {1, 0}, {{0.3, 0.0}, 0.0, 0.0, {}}, {}); selectItems(i, {1, 0}); }
    if (f == 9) { expect(ok && i->simulation->preparation, "a moving shape is simulated"); n = i->history_count; }
    DRAGFROM(10, 0.3, 0.0, 0.0, 0.4) if (f == 23) { expect(NEAR(m.velocity.x, 0.0) && NEAR(m.velocity.y, 0.4) && ok && i->history_count == n + 1, "the arrow changes its velocity"); }
    DRAGFROM(24, 0.0, 0.4, 0.9, 0.0) if (f == 37) { printf("       %f %f\n", m.velocity.x, m.velocity.y); expect(NEAR(m.velocity.x, 0.5) && ok, "that has a maximum"); }
    CHORD(38, ImGuiKey_Z, false) if (f == 42) expect(NEAR(m.velocity.y, 0.4), "and can be undone");
    // back and forth: the handle is half of the way
    if (f == 43) sceneSetMotion(s, {1, 0}, {{0.2, 0.0}, 1.0, 0.0, {}}, {}); if (f == 47) n = i->history_count;
    DRAGFROM(48, 0.2, 0.0, 0.3, 0.0) if (f == 61) expect(NEAR(m.velocity.x, 0.3) && m.angular_frequency == 1.0 && ok, "the way of an oscillation, with the same period");
    // rotation, and the point it turns around
    if (f == 62) sceneSetMotion(s, {1, 0}, {{0.0, 0.0}, 0.0, 30.0, {}}, {0.0, -0.2});
    DRAGFROM(68, 0.0, -0.2, 0.2, 0.2) if (f == 81) expect(NEAR(m.center_offset.x, 0.2) && NEAR(m.center_offset.y, 0.2) && m.angular_velocity == 30.0 && ok, "the point it turns around");
    DRAGFROM(82, 0.2, 0.2, 0.005, 0.005) if (f == 95) expect(m.center_offset.x == 0.0 && m.center_offset.y == 0.0, "goes back to the center");
    // its motion goes with it
    if (f == 96) sceneSetMotion(s, {1, 0}, {{0.2, 0.0}, 0.0, 10.0, {}}, {0.0, -0.2});
    DRAGFROM(102, 0.0, 0.1, 0.3, 0.1) if (f == 115) expect(NEAR(sceneGetRectangle(s, 0).center.x, 0.3) && NEAR(m.center_offset.y, -0.2) && NEAR(m.center_offset.x, 0.0) && NEAR(m.velocity.x, 0.2), "a shape is moved with its motion");
    CHORD(116, ImGuiKey_D, false) if (f == 122) { expect(s->shape_count == 2 && s->shapes[1].motion.angular_velocity == 10.0 && NEAR(s->shapes[1].motion.center_offset.y, -0.2), "a copy has the same motion"); }
    // groups
    if (f == 123) { selectItems(i, {3, 0}); CommonMotion common = commonMotion(s, {3, 0}); expect(!common.is_common, "each one turns around its own point"); sceneSetMotion(s, {3, 0}, {{0.2, 0.0}, 0.0, 0.0, {}}, {}); }
    if (f == 127) { CommonMotion common = commonMotion(s, {3, 0}); expect(common.is_common, "a group with the same motion"); n = i->history_count; cx = common.center.x; cy = common.center.y; }
    DRAGFROM(128, cx + 0.2, cy, cx, cy + 0.1) if (f == 141) { expect(NEAR(m.velocity.y, 0.1) && NEAR(m.velocity.x, 0.0) && !memcmp(&s->shapes[0].motion, &s->shapes[1].motion, sizeof(Motion)) && ok && i->history_count == n + 1, "has a single arrow for all of it"); }
    // lenses
    if (f == 142) { selectItems(i, {1, 0}); sceneSetShapeType(s, 0, SHAPE_LENS); } if (f == 146) expect(!motionIsStill(&m) && ok && i->status.irregular_cell_count > 0, "lenses move too");
    // too fast
    if (f == 147) { sceneSetShapeType(s, 0, SHAPE_OBSTACLE); sceneSetMotion(s, {1, 0}, {{0.8, 0.0}, 0.0, 0.0, {}}, {}); } if (f == 151) { expect(!i->status.is_valid && strstr(i->status.error, "0.80 times"), "too fast shows an error"); printf("       %s\n", i->status.error); }
    if (f == 152) { sceneSetMotion(s, {1, 0}, {{0.3, 0.0}, 0.0, 0.0, {}}, {}); sceneSetMotion(s, {2, 0}, {}, {}); i->is_paused = false; }
    if (f == 156) { expect(ok, "slower fixes it"); } if (f == 220) { printf("       time %.2f, %d cells next to a boundary\n", i->status.time, i->status.irregular_cell_count); expect(i->status.time > 0.05 && i->status.irregular_cell_count < 2000, "it runs");
        const double x = sceneShapeCenter(s, 0).x + 0.3 * i->status.time, y = sceneShapeCenter(s, 0).y; const int k = simulationCell(i->simulation, (int)((x + 1) * 64), (int)((y + 1) * 64)); expect(i->simulation->center_is_solid[k], "and the solid is where it should");
        printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// T17: shapes dragged while the simulation runs
static void testInput17(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame, kept; static double time, step; static Vector2 last; int f = ++frame;
    Vector2 shift = {}, target = {}; if (i->status.is_valid && s->shape_count > 0) simulationShapeShifts(i->simulation, 0, &shift, &target);
    const bool ok = i->status.is_valid && !i->status.error[0]; const float view = i->settings.top_down_view.center_x;
    auto isSolid = [&](double x, double y) { const int n = i->simulation->cells_per_side; return i->simulation->center_is_solid[simulationCell(i->simulation, (int)((x + 1) * 0.5 * n), (int)((y + 1) * 0.5 * n))] != 0; };
    if (f == 5) { i->is_editing = true; i->is_paused = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddCircle(s, SHAPE_OBSTACLE, 0, {0.0, 0.0}, 0.2); sceneAddCircle(s, SHAPE_LENS, 0, {0.6, 0.6}, 0.2); sceneAddBeam(s, {-0.6, -0.2}, 0.15, 1.0, 0.0, 40.0); }
    if (f == 9) { i->is_editing = false; i->is_paused = false; i->simulation_speed = 1.0; i->settings.view_mode = VIEW_MODE_2D; } if (f == 30) { expect(ok && !i->simulation->preparation && i->status.time > 0.0, "a still scene runs"); time = i->status.time; step = i->status.time_step; kept = i->history_count; }
    if (f == 31) MOVE(0.05, 0.05); if (f == 33) DOWN; if (f == 34) MOVE(0.1, 0.1); if (f == 36) MOVE(0.35, -0.05);
    if (f == 40) { expect(ok && i->drag == DRAG_SHAPE && simulationIsMovable(i->simulation, 0) && !simulationIsMovable(i->simulation, 1), "a shape can be dragged"); expect(i->status.time > time && i->status.time < time + 1.0, "without starting again"); expect(NEAR(target.x, 0.3) && NEAR(target.y, -0.1), "it goes where the mouse is");
        expect(view == 0.0f, "the view does not move"); expect(shift.x > 0.0 && shift.x < 0.3, "but not at once"); }
    if (f == 41) UP; if (f == 43) time = i->status.time;
    if (f > 43 && f < 1990 && shift.x == target.x && shift.y == target.y && kept >= 0) { printf("       arrived %.2f later\n", i->status.time - time); expect(NEAR(shift.x, 0.3), "it arrives after it is released"); last = shift; kept = -kept; frame = 1999; }
    if (f == 1990) expect(false, "it arrives after it is released");
    if (f == 2006) { expect(isSolid(0.3, -0.1) && isSolid(0.45, -0.1) && !isSolid(-0.05, 0.1), "the solid is where it was taken"); expect(i->history_count == -kept && s->curves[0].parameters[0] == 0.0, "the scene is the same"); }
    // the other one, without losing the first
    if (f == 2007) MOVE(0.6, 0.6); if (f == 2009) DOWN; if (f == 2010) MOVE(0.5, 0.6); if (f == 2012) MOVE(0.4, 0.5); if (f == 2015) { expect(ok && simulationIsMovable(i->simulation, 0) && simulationIsMovable(i->simulation, 1) && shift.x == last.x && shift.y == last.y, "another one can be dragged later"); }
    if (f == 2016) UP; if (f == 2018) { Vector2 a, b; simulationShapeShifts(i->simulation, 1, &a, &b); expect(NEAR(b.x, -0.2) && NEAR(b.y, -0.1) && a.x < 0.0, "a lens too"); }
    // where it is now is where it can be taken from
    if (f == 2019) MOVE(-0.1, 0.0); if (f == 2021) DOWN; if (f == 2022) MOVE(-0.2, 0.0); if (f == 2024) MOVE(-0.3, 0.0); if (f == 2026) { expect(i->drag == DRAG_VIEW && view != 0.0f, "where it was, the view is moved"); } if (f == 2027) { UP; } if (f == 2029) i->settings.top_down_view = {0.0f, 0.0f, 1.0f};
    if (f == 2030) MOVE(0.3, -0.1); if (f == 2032) { i->is_paused = true; DOWN; } if (f == 2033) MOVE(0.3, 0.1); if (f == 2035) MOVE(0.3, 0.3); if (f == 2038) { expect(NEAR(target.y, 0.3) && shift.y == last.y, "paused, it waits"); UP; }
    if (f == 2041) i->is_paused = false; if (f == 2060) expect(shift.y > last.y, "and then it goes");
    // off, and restart
    if (f == 2061) { i->shape_drag_enabled = false; MOVE(shift.x, shift.y); } if (f == 2063) DOWN; if (f == 2064) MOVE(0.0, 0.0); if (f == 2067) { expect(i->drag == DRAG_VIEW, "it can be turned off"); UP; } if (f == 2069) i->settings.top_down_view = {0.0f, 0.0f, 1.0f};
    if (f == 2070) i->should_restart = true; if (f == 2075) { expect(ok && !i->simulation->preparation && isSolid(0.0, 0.0) && !isSolid(0.4, -0.1) && i->status.time < time && i->status.time_step == step, "restart takes everything back"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// T18: shapes that the waves push, chosen in the panel and thrown with the mouse
static void testInput18(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame; static double last_time, last_y, released_y, thrown; int f = ++frame;
    Vector2 shift = {}, target = {}; if (i->status.is_valid && s->shape_count > 0) simulationShapeShifts(i->simulation, 0, &shift, &target);
    const bool ok = i->status.is_valid && !i->status.error[0];
    if (f == 5) { i->is_editing = true; i->is_paused = true; s->shape_count = s->curve_count = s->pulse_count = 0; sceneAddCircle(s, SHAPE_OBSTACLE, 0, {0.0, 0.0}, 0.2); sceneAddBeam(s, {-0.6, 0.0}, 0.2, 1.0, 0.0, 40.0);
        Motion m = {}; m.free_density = 1.25; sceneSetMotion(s, {1, 0}, m, {}); expect(s->shapes[0].motion.free_density == 1.25 && !motionIsStill(&s->shapes[0].motion), "a shape can be pushed by the waves"); }
    if (f == 9) { i->is_editing = false; i->is_paused = false; i->simulation_speed = 1.0; i->settings.view_mode = VIEW_MODE_2D; }
    if (f == 12) expect(ok && simulationIsMovable(i->simulation, 0), "the simulation accepts it");
    if (f > 12 && f < 1990 && i->status.time > 1.2) { printf("       pushed to %.4f, %.4f\n", shift.x, shift.y); expect(shift.x > 0.002 && fabs(shift.y) < 0.1 * shift.x, "the beam pushes it forward"); last_y = shift.x; frame = 1999; }
    if (f == 1990) expect(false, "the time goes on");
    if (f == 2000) { expect(shift.x > last_y, "and it goes on"); MOVE(shift.x, shift.y); } if (f == 2002) DOWN; if (f == 2003) MOVE(0.05, 0.1); if (f == 2005) MOVE(0.1, 0.4);
    if (f == 2008) expect(i->drag == DRAG_SHAPE && target.y > shift.y, "it can be held with the mouse");
    if (f == 2009) UP; if (f == 2012) { expect(target.x == shift.x && target.y == shift.y, "and released"); released_y = last_y = shift.y; last_time = i->status.time; }
    if (f == 2017) { thrown = (shift.y - last_y) / (i->status.time - last_time); expect(thrown > 0.05, "it keeps the velocity it had"); last_y = shift.y; last_time = i->status.time; }
    if (f == 2030) { const double speed = (shift.y - last_y) / (i->status.time - last_time); printf("       thrown at %.3f, later %.3f\n", thrown, speed); expect(shift.y > released_y && fabs(speed / thrown - 1.0) < 0.3, "that only the waves change"); }
    if (f == 2031) i->should_restart = true; if (f == 2036) { expect(ok && hypot(shift.x, shift.y) < 0.01, "restart takes it back"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// T19: electric charges
static void testInput19(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); Scene* s = i->scene; static int frame; static float highest; static double step; static Vector2 before; int f = ++frame;
    const bool ok = i->status.is_valid && !i->status.error[0]; Pulse* c = &s->pulses[0];
    if (f == 5) { i->is_editing = true; i->is_paused = true; s->shape_count = s->curve_count = s->pulse_count = 0; i->snap_enabled = false; i->tool = TOOL_CHARGE; } if (f == 8) MOVE(-0.4, 0.1);
    if (f == 10) DOWN; if (f == 11) MOVE(-0.2, 0.1); if (f == 13) MOVE(0.1, 0.1); if (f == 15) UP;
    if (f == 18) { expect(s->pulse_count == 1 && c->is_charge && NEAR(c->center.x, -0.4), "a charge is placed"); expect(NEAR(c->motion.velocity.x, 0.5) && NEAR(c->motion.velocity.y, 0.0), "with the speed of the drag"); expect(i->selection == SELECTION_PULSE && i->tool == TOOL_SELECT && ok, "and it stays selected"); }
    // its arrow
    if (f == 20) MOVE(0.1, 0.1); if (f == 22) DOWN; if (f == 23) MOVE(0.0, 0.3); if (f == 25) MOVE(-0.4, 1.0 - 0.2); if (f == 27) UP;
    if (f == 29) { expect(NEAR(c->motion.velocity.x, 0.0) && NEAR(c->motion.velocity.y, 0.7), "its arrow changes the velocity"); expect(c->center.x == s->pulses[0].center.x && NEAR(c->center.x, -0.4), "not its place"); }
    CHORD(31, ImGuiKey_Z, false) if (f == 35) expect(NEAR(c->motion.velocity.x, 0.5), "and it can be undone");
    // moved from its center
    if (f == 37) { selectItems(i, {0, 1}); MOVE(-0.4, 0.1); } if (f == 39) DOWN; if (f == 40) MOVE(-0.4, 0.0); if (f == 42) MOVE(-0.5, -0.2); if (f == 44) UP; if (f == 46) expect(NEAR(c->center.x, -0.5) && NEAR(c->center.y, -0.2) && NEAR(c->motion.velocity.x, 0.5), "it can be moved, with the same velocity");
    // turns, alone and with a shape
    if (f == 47) { sceneSetMotion(s, {0, 1}, {{}, 0.0, 90.0, {}}, {-0.3, -0.2}); expect(NEAR(c->motion.center_offset.x, 0.2), "it can turn around a point"); }
    if (f == 51) { sceneAddCircle(s, SHAPE_OBSTACLE, 0, {0.5, 0.5}, 0.1); sceneSetMotion(s, {1, 1}, {{0.1, 0.0}, 0.0, 0.0, {}, 50.0}, {}); CommonMotion common = commonMotion(s, {1, 1}); expect(common.has_items && !common.is_common && c->motion.free_density == 0.0, "the waves don't push charges"); sceneSetMotion(s, {1, 1}, {{0.1, 0.0}, 0.0, 0.0, {}}, {}); expect(commonMotion(s, {1, 1}).is_common, "a charge and a shape can move together"); }
    if (f == 55) { expect(ok, "that is valid"); sceneRemoveShape(s, 0); c->motion = {{0.0, 11.0}, 0.0, 0.0, {}}; } if (f == 59) { expect(strstr(i->status.error, "11 times") != nullptr, "too fast is explained"); }
    // copy, and separate a repeater
    if (f == 60) { c->motion = {{}, 5.0, 0.0, {}}; c->motion.velocity.y = 0.5; selectItems(i, {0, 1}); before = c->center; } CHORD(62, ImGuiKey_D, false) if (f == 66) { expect(s->pulse_count == 2 && s->pulses[1].is_charge && s->pulses[1].motion.velocity.y == 0.5, "its copy moves too"); sceneRemoveItems(s, {0, 2}); selectItems(i, {0, 1}); }
    // the simulation
    if (f == 70) { i->is_editing = false; i->is_paused = false; i->simulation_speed = 1.0; i->should_restart = true; i->settings.view_mode = VIEW_MODE_2D; }
    if (f > 75 && f < 1990 && i->status.time > 0.6) { for (int k = 0; k < 40; k++) { const float value = shownValue(i, QUANTITY_WAVE, -0.8 + 0.02 * k, -0.2); highest = fmaxf(highest, isnan(value) ? 0.0f : fabsf(value)); } printf("       height %.3f\n", highest); expect(ok && highest > 0.02f && highest < 10.0f, "it makes waves"); frame = 1999; }
    if (f == 1990) expect(false, "the time goes on");
    if (f == 2000) { i->is_editing = true; c->motion = {}; i->should_restart = true; } if (f == 2006) { i->is_editing = false; }
    if (f == 2060) { highest = 0.0f; for (int k = 0; k < 40; k++) highest = fmaxf(highest, fabsf(shownValue(i, QUANTITY_WAVE, -0.8 + 0.02 * k, -0.2))); expect(ok && i->status.time > 0.0 && highest == 0.0f, "at rest it makes none"); }
    // pushed by the fields: a heavy one attracts it
    if (f == 2062) { Motion motion = {{0.2, 0.0}, 3.0, 50.0, {}}; motion.free_mass = 0.1; sceneSetMotion(s, {0, 1}, motion, c->center); expect(c->motion.free_mass == 0.1 && c->motion.angular_frequency == 0.0 && c->motion.angular_velocity == 0.0, "a dynamic charge only has its first velocity"); c->motion.velocity = {}; before = c->center; sceneAddCharge(s, {before.x + 0.4, before.y}, 0.03, -c->height, {}); i->should_restart = true; }
    if (f > 2066 && f < 3990 && i->status.time > 0.5) { Vector2 position = {}, velocity = {}; expect(ok && simulationFreeCharge(i->simulation, 0, 0, &position, &velocity) && position.x > before.x + 0.005 && velocity.x > 0.0 && fabs(position.y - before.y) < 0.01, "the other charge attracts it"); expect(!simulationFreeCharge(i->simulation, 1, 0, &position, &velocity), "the other one doesn't move"); frame = 4000; }
    if (f == 3990) { expect(false, "the time goes on"); _exit(0); }
    // the two sliders of the speed: the one of the steps to its left end, and the one of the time to the right one
    if (f == 4003) { step = i->status.time_step; io->AddMousePosEvent(100, 201); } if (f == 4005) DOWN; if (f == 4007) io->AddMousePosEvent(5, 201); if (f == 4010) UP;
    if (f == 4012) { printf("       speed %.5f, time step %.5f\n", i->simulation_speed, step); expect(i->simulation_speed >= 0.01 && i->simulation_speed < 0.01 + step, "the slider of the steps changes the speed"); io->AddMousePosEvent(100, 168); } if (f == 4014) DOWN; if (f == 4016) io->AddMousePosEvent(230, 168); if (f == 4019) UP;
    if (f == 4021) { expect(fabs(i->simulation_speed - 3.0) < 1e-6, "and the one of the time too"); expect(step > 0.0 && i->status.time_step == step, "the time step stays the same"); }
    // the switch of their dots
    if (f == 4022) { expect(i->charges_are_shown, "the charges are shown"); io->AddMousePosEvent(25, 638); } if (f == 4023) DOWN; if (f == 4024) UP;
    // the option of relativity
    if (f == 4025) { i->settings.field_lines_enabled = i->settings.equipotentials_enabled = true; i->quantity = QUANTITY_POTENTIAL; }
    if (f == 4028) expect(!i->charges_are_shown, "and they can be hidden");
    if (f == 4028) { expect(!i->line_notice && i->settings.max_amplitude > 0.0f, "the lines and the potential of the charges are shown"); i->settings.field_lines_enabled = i->settings.equipotentials_enabled = false; i->quantity = QUANTITY_WAVE; }
    // the statistics, only while they are shown
    if (f == 4022) expect(i->statistics->sample_count == 0, "without showing them there are no statistics");
    if (f == 4023) i->statistics_are_shown = true;
    if (f == 4028) { const ChargeStatistics* t = i->statistics; ImGuiWindow* window = ImGui::FindWindowByName("Statistics"); expect(window && window->Active && t->sample_count > 0 && t->species_count == 1 && t->species[0].count == 1 && t->point_count == 1, "the statistics of the charges are shown"); expect(t->has_energies && t->energies[ENERGY_ELECTRIC] > 0.0 && fabs(t->energies[ENERGY_TOTAL] - t->energies[ENERGY_KINETIC] - t->energies[ENERGY_ELECTRIC] - t->energies[ENERGY_MAGNETIC]) < 1e-9, "with their energy"); expect(window->Active && i->spectrum_is_shown && !t->has_plane_waves && t->mode_count == 0, "the spectrum is only for periodic scenes"); }
    if (f == 4029) { i->is_editing = true; selectItems(i, {}); } if (f == 4030) io->AddMousePosEvent(25, 235); if (f == 4032) DOWN; if (f == 4034) UP;
    if (f == 4040) { ImGuiWindow* window = ImGui::FindWindowByName("Statistics"); expect(window && !window->Active, "but not in the editor"); }
    if (f == 4036) io->AddMousePosEvent(16, 268); if (f == 4038) DOWN; if (f == 4040) UP;
    if (f == 4045) expect(s->collision_core == MIN_COLLISION_CORE && ok, "the collision core can be chosen");
    if (f == 4045) { expect(s->charges_are_relativistic == 1 && ok && i->simulation->has_relativistic_charges, "the charges can be relativistic"); }
    // the arrow that resets a slider, in the editor and in the simulation
    if (f == 4046) io->AddMousePosEvent(334, 268); if (f == 4048) DOWN; if (f == 4050) UP;
    if (f == 4055) { expect(s->collision_core == 0.0 && ok, "a slider goes back to its default"); } CHORD(4056, ImGuiKey_Z, false)
    if (f == 4060) { expect(s->collision_core == MIN_COLLISION_CORE, "that can be undone"); i->is_editing = false; i->simulation_speed = 1.0; } if (f == 4062) io->AddMousePosEvent(334, 168); if (f == 4064) DOWN; if (f == 4066) UP;
    if (f == 4070) { expect(i->simulation_speed == DEFAULT_SIMULATION_SPEED, "also the ones of the simulation"); i->is_editing = true; c->motion.velocity = {1.5, 0.0}; }
    if (f == 4080) { expect(strstr(i->status.error, "relativistic") != nullptr, "then they can't start faster than light"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// T20: the scene browser
static void testInput20(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); static int frame; int f = ++frame; const SceneFileList* l = i->files;
    #define BROWSER_IS_OPEN ImGui::IsPopupOpen("Open scene", ImGuiPopupFlags_AnyPopup)
    #define HIGHLIGHTED (i->highlighted_file < 0 ? "" : l->entries[i->highlighted_file].name)
    if (f == 5) i->is_editing = false; CHORD(6, ImGuiKey_O, false)
    if (f == 12) { expect(BROWSER_IS_OPEN && l->count == 40 && !strcmp(HIGHLIGHTED, "obstacles"), "it opens at the current scene"); expect(!strcmp(l->entries[0].category, "basics") && i->preview->shape_count == i->scene->shape_count && l->entries[0].description[0], "with its preview"); }
    TAP(14, ImGuiKey_DownArrow) if (f == 18) expect(!strcmp(HIGHLIGHTED, "parabola"), "the arrows choose another");
    TAP(19, ImGuiKey_UpArrow) TAP(23, ImGuiKey_UpArrow) if (f == 27) expect(!strcmp(HIGHLIGHTED, "heart") && i->preview->shapes[0].type == SHAPE_CONTAINER, "in both directions");
    if (f == 28) io->AddInputCharactersUTF8("SMITH pur"); if (f == 34) expect(!strcmp(HIGHLIGHTED, "smith_purcell") && i->preview->pulse_count == 1 && i->preview->pulses[0].is_charge, "it finds words of the name");
    if (f == 35) { io->AddKeyEvent(ImGuiMod_Ctrl, true); io->AddKeyEvent(ImGuiKey_A, true); } if (f == 37) { io->AddKeyEvent(ImGuiKey_A, false); io->AddKeyEvent(ImGuiMod_Ctrl, false); } if (f == 39) io->AddInputCharactersUTF8("tuning"); if (f == 45) expect(!strcmp(HIGHLIGHTED, "beats"), "and of the description");
    if (f == 46) io->AddInputCharactersUTF8(" zzz"); if (f == 52) expect(i->highlighted_file < 0 && BROWSER_IS_OPEN, "or nothing"); TAP(53, ImGuiKey_Enter) if (f == 57) expect(BROWSER_IS_OPEN && strstr(i->path, "/basics/obstacles.scene"), "then Enter does nothing");
    if (f == 58) { io->AddKeyEvent(ImGuiMod_Ctrl, true); io->AddKeyEvent(ImGuiKey_A, true); } if (f == 60) { io->AddKeyEvent(ImGuiKey_A, false); io->AddKeyEvent(ImGuiMod_Ctrl, false); } if (f == 62) io->AddInputCharactersUTF8("lens"); if (f == 68) expect(!strcmp(HIGHLIGHTED, "lens"), "a name is better than a mention");
    TAP(69, ImGuiKey_Enter) if (f == 75) expect(!BROWSER_IS_OPEN && strstr(i->path, "/lenses_and_beams/lens.scene") && i->scene->shapes[0].type == SHAPE_LENS && i->status.is_valid, "Enter opens it");
    TAP(77, ImGuiKey_N) if (f == 83) expect(strstr(i->path, "/moving_charges/antenna.scene"), "N goes on to the next category");
    // with the mouse
    static ImVec2 point; CHORD(85, ImGuiKey_O, false) if (f == 91) { ImGuiWindow* files = nullptr; for (ImGuiWindow* w : ImGui::GetCurrentContext()->Windows) if (w->Active && strstr(w->Name, "/files_")) files = w; expect(files, "the list is there"); if (files) { point = ImVec2(files->Pos.x + 60, files->Pos.y + 0.5f * files->Size.y); io->AddMousePosEvent(point.x, point.y); } }
    if (f == 93) io->AddMousePosEvent(point.x + 2, point.y + 40); static int hovered; if (f == 97) { hovered = i->highlighted_file; expect(strcmp(HIGHLIGHTED, "antenna") != 0 && i->previewed_file == hovered, "the mouse shows another"); printf("       %s\n", HIGHLIGHTED); }
    if (f == 98) DOWN; if (f == 100) UP; if (f == 106) { char path[MAX_PATH_LENGTH]; sceneEntryPath(&l->entries[hovered], path, sizeof(path)); expect(!BROWSER_IS_OPEN && !strcmp(path, i->path), "and a click opens it"); }
    CHORD(108, ImGuiKey_O, false) TAP(116, ImGuiKey_Escape) if (f == 121) { char path[MAX_PATH_LENGTH]; sceneEntryPath(&l->entries[hovered], path, sizeof(path)); expect(!BROWSER_IS_OPEN && !i->should_quit && !strcmp(path, i->path), "Esc closes it"); }
    if (f == 122) i->scene->damping += 0.1; CHORD(126, ImGuiKey_O, false) if (f == 132) io->AddInputCharactersUTF8("heart"); TAP(138, ImGuiKey_Enter) if (f == 144) expect(ImGui::IsPopupOpen("Unsaved changes", ImGuiPopupFlags_AnyPopup), "changes are not lost without asking");
    if (f == 145) { printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}

// T21: the meters of voltage and of current
static void testInput21(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); static int frame; int f = ++frame; const MeterSamples* m = i->meter_samples; const Simulation* s = i->simulation; static int64_t count; double total;
    if (f == 1) i->is_editing = false;
    if (f == 5) i->measure_tool = MEASURE_VOLTAGE; DRAGFROM(5, -0.6, 0.7, 0.4, 0.5)
    if (f == 20) { expect(i->meter_count == 1 && i->meters[0].type == METER_VOLTAGE && NEAR(i->meters[0].ends[0].x, -0.6) && NEAR(i->meters[0].ends[0].y, 0.7) && NEAR(i->meters[0].ends[1].x, 0.4) && NEAR(i->meters[0].ends[1].y, 0.5) && i->measure_tool == MEASURE_NONE, "a drag places a meter of voltage"); i->measure_tool = MEASURE_CURRENT; }
    DRAGFROM(20, 0.5, -0.2, 0.5, -0.7) if (f == 36) { expect(i->meter_count == 2 && i->meters[1].type == METER_CURRENT && NEAR(i->meters[1].ends[1].y, -0.7), "and one of current"); char a[8], b[8]; meterName(i, 0, a, 8); meterName(i, 1, b, 8); expect(!strcmp(a, "V1") && !strcmp(b, "A1"), "each kind has its numbers"); count = m->count; }
    if (f == 50) { int last = (m->count - 1) % MAX_PROBE_SAMPLES; expect(m->count > count && m->times[last] == (float)s->time && m->values[0][last] == (float)simulationVoltage(s, i->meters[0].ends[0], i->meters[0].ends[1]), "they are sampled");
        expect(m->values[1][last] == (float)simulationLineCurrent(s, i->meters[1].ends[0], i->meters[1].ends[1], &total) && m->totals[1][last] == (float)total && isnan(m->totals[0][last]) && isnan(m->values[2][last]), "the current with the displacement too"); }
    DRAGFROM(52, 0.4, 0.5, 0.3, 0.2) if (f == 64) { expect(i->meter_count == 2 && NEAR(i->meters[0].ends[1].x, 0.3) && NEAR(i->meters[0].ends[1].y, 0.2) && NEAR(i->meters[0].ends[0].x, -0.6) && i->settings.top_down_view.center_x == 0, "an end can be dragged, and the view doesn't move"); expect(isnan(m->values[0][0]) && !isnan(m->values[1][(m->count - 1) % MAX_PROBE_SAMPLES]), "only what that one measured is forgotten"); }
    if (f == 66) { i->measure_tool = MEASURE_VOLTAGE; MOVE(0.2, -0.5); } if (f == 68) DOWN; if (f == 70) UP; if (f == 73) { expect(i->meter_count == 3 && i->is_placing_measure && i->end_follows_mouse, "a click only places the first end"); KEY(ImGuiKey_Escape, true); } if (f == 74) KEY(ImGuiKey_Escape, false);
    if (f == 77) expect(i->meter_count == 2 && i->drag == DRAG_NONE && !i->is_placing_measure && !i->should_quit, "Esc takes it away");
    if (f == 202) { expect(i->meter_count == 1, "ready for the clicks"); i->measure_tool = MEASURE_VOLTAGE; } CLICK(203, 0.2, -0.5) if (f == 209) MOVE(0.0, 0.3); if (f == 212) expect(i->end_follows_mouse && NEAR(i->meters[1].ends[1].x, 0.0) && NEAR(i->meters[1].ends[1].y, 0.3), "the other end follows the mouse");
    CLICK(213, 0.3, -0.4) if (f == 220) MOVE(0.6, 0.6); if (f == 223) { const Meter* v = &i->meters[1]; expect(i->meter_count == 2 && v->type == METER_VOLTAGE && !i->is_placing_measure && i->drag == DRAG_NONE && NEAR(v->ends[0].x, 0.2) && NEAR(v->ends[0].y, -0.5) && NEAR(v->ends[1].x, 0.3) && NEAR(v->ends[1].y, -0.4), "until the second click"); expect(!isnan(m->values[1][(m->count - 1) % MAX_PROBE_SAMPLES]), "and it measures"); i->measure_tool = MEASURE_PROFILE; }
    CLICK(224, 0.0, 0.75) CLICK(230, 0.7, 0.2) if (f == 238) { expect(i->has_profile && NEAR(i->profile_ends[0].x, 0.0) && NEAR(i->profile_ends[1].x, 0.7) && i->drag == DRAG_NONE, "the same for a profile"); printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
    DRAGFROM(80, 0.3, 0.2, -0.6, 0.7) if (f == 92) expect(i->meter_count == 1 && i->meters[0].type == METER_CURRENT && NEAR(i->meters[0].ends[1].y, -0.7) && !isnan(m->totals[0][(m->count - 1) % MAX_PROBE_SAMPLES]), "one is taken away with its ends together, and the others keep what they measured");
    if (f == 94) { count = m->count; i->should_restart = true; } if (f == 100) { expect(m->count < count && i->meter_count == 1, "a restart keeps them and starts again"); }
    if (f == 102) test_saves_data = true; if (f == 106) { expect(saved(i, "_meters.csv"), "their data is saved");
        char line[512] = "", values[512] = ""; FILE* file = fopen(i->saved_message + 6, "r"); if (file) { fgets(line, 512, file); fgets(values, 512, file); fclose(file); } float a, b, c; expect(!strncmp(line, "time,A1 (", 9) && strstr(line, ",A1 with displacement") && sscanf(values, "%f,%f,%f", &a, &b, &c) == 3, "with a column for each value"); remove(i->saved_message + 6); }
}

// T22: switches, the power of the elements, and the meters of charge and flux
static void testInput22(Interface* i) {
    ImGuiIO* io = &ImGui::GetIO(); static int frame; int f = ++frame; Scene* s = i->scene; const Simulation* m = i->simulation; const Shape* shape = &s->shapes[1];
    if (f == 5) { i->is_editing = true; s->shape_count = s->curve_count = s->pulse_count = 0; for (int k = 0; k < 2; k++) { sceneAddRectangle(s, SHAPE_LENS, 0, {{k ? 0.5 : -0.5, 0.2}, 0.3, 0.2, 0.0}); s->shapes[k].wave_speed = s->wave_speed; s->shapes[k].slope_ratio = 1.0; s->shapes[k].conductivity = 50.0; }
        s->shapes[0].electromotive_field = 2.0; s->shapes[1].is_switch = s->shapes[1].starts_open = 1; i->should_restart = true; selectItems(i, {2, 0}); }
    CHORD(8, ImGuiKey_D, false) if (f == 12) expect(s->shape_count == 3 && s->shapes[2].is_switch && s->shapes[2].starts_open, "the copy of a switch is one"); CHORD(13, ImGuiKey_Z, false)
    if (f == 18) { i->is_editing = false; expect(i->status.is_valid && m->switches == 2 && m->closed_switches == 0, "a switch starts open"); }
    CLICK(20, 0.5, 0.2) if (f == 26) { expect(m->closed_switches == 2 && i->settings.top_down_view.center_x == 0, "a click closes it"); expect(shape->starts_open && i->history_count > 0, "without changing the scene"); }
    CLICK(28, 0.5, 0.2) if (f == 34) expect(m->closed_switches == 0, "and another one opens it"); CLICK(36, -0.5, 0.2) if (f == 42) { expect(m->closed_switches == 0, "nothing happens in other places"); i->toggled_switches = 2; }
    if (f == 45) { expect(m->closed_switches == 2, "the panel does the same"); i->should_restart = true; } if (f == 50) { expect(m->closed_switches == 0, "a restart leaves it as it starts"); i->powers_are_shown = true; }
    if (f == 60) { const PowerSamples* p = i->power_samples; int last = (p->count - 1) % MAX_PROBE_SAMPLES; expect(p->count > 3 && p->element_heats[0] > 0.0 && p->element_heats[1] < 1e-15 && p->batteries[last] == (float)p->element_batteries[0], "the power of each element is measured");
        char a[8], b[8]; elementName(s, 0, a, 8); elementName(s, 1, b, 8); expect(!strcmp(a, "B1") && !strcmp(b, "S1") && NEAR(round(i->element_places[1].x * 10), 5) && i->element_cell_counts[0] > 0, "with their names and places"); i->powers_are_shown = false; i->measure_tool = MEASURE_CHARGE; }
    DRAGFROM(61, -0.9, 0.5, -0.5, -0.1) if (f == 76) { expect(i->meter_count == 1 && i->meters[0].type == METER_CHARGE && m->closed_switches == 0, "a meter of charge"); i->measure_tool = MEASURE_FLUX; }
    DRAGFROM(77, 0.2, -0.2, 0.5, 0.2) if (f == 92) { expect(i->meter_count == 2 && i->meters[1].type == METER_FLUX && m->closed_switches == 0, "one of flux, also over a switch"); double total; expect(meterValue(i, 0, &total) < 0.0 && meterValue(i, 0, &total) == simulationAreaCharge(m, i->meters[0].ends[0], i->meters[0].ends[1]), "the charge goes to the ends of a battery"); char a[8]; meterName(i, 1, a, 8); expect(!strcmp(a, "F1"), "with its name"); }
    if (f == 93) { static float times[1000], values[1000], others[1000]; for (int k = 0; k < 1000; k++) { times[k] = 0.02f * k; values[k] = 0.5f + 3.0f * cosf(2.0f * times[k] + 0.3f); others[k] = k < 300 ? NAN : 0.01f * times[k]; }
        Oscillation o = findOscillation(times, values, 1000); printf("       %f %f %f\n", o.frequency, o.effective, o.mean); expect(o.is_periodic && fabs(o.frequency - 2.0) < 1e-3 && fabs(o.effective - sqrt(4.75)) < 3e-3 && fabs(o.mean - 0.5) < 2e-3 && fabs(atan2(-o.sine, o.cosine) - 0.3) < 1e-2, "an oscillation is measured"); expect(!findOscillation(times, others, 1000).is_periodic && !findOscillation(times, others, 200).is_periodic && !findOscillation(times, values, 300).is_periodic, "only if it is one"); }
    if (f == 94) { i->is_editing = true; selectItems(i, {2, 0}); s->shapes[1].conductivity = 0.0; } if (f == 97) { s->shapes[1].is_switch = s->shapes[1].starts_open = 0; } if (f == 100) { printf("%d failures\n", test_failures); fflush(stdout); _exit(0); }
}
