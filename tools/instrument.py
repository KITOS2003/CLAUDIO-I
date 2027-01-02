"""Makes a copy of the program with timings, image capture or editor checks.

Usage: instrument.py SOURCE_DIRECTORY OUTPUT_DIRECTORY [--editor-checks]

Writes main.cpp, interface.cpp and renderer.cpp, the rest is included from the
source directory. The edits look for exact pieces of the code, each has to be
there once: if the program changes and one is not found, update it here.
"""
import os, sys

source, output = sys.argv[1:3]
adds_checks = "--editor-checks" in sys.argv
tools = os.path.dirname(os.path.abspath(__file__))
os.makedirs(output, exist_ok=True)

def read(path):
    with open(path) as file: return file.read()

def write(name, text):
    with open(os.path.join(output, name), "w") as file: file.write(text)

def once(s, a, b):
    if s.count(a) != 1: sys.exit(f"instrument.py: found {s.count(a)} times instead of once:\n{a}")
    return s.replace(a, b)

r = read(source + "/renderer.cpp").replace("VK_PRESENT_MODE_FIFO_KHR", "VK_PRESENT_MODE_MAILBOX_KHR") # no waiting for the screen
u = read(source + "/interface.cpp").replace("../vendor/imgui", os.path.join(os.path.dirname(tools), "vendor/imgui"))
m = read(source + "/main.cpp")
# The program sleeps when it is paused and nothing changes, here only with WAITS=1. Older versions didn't
m = m.replace("        const bool is_still = ", '        const bool is_still = getenv("WAITS") && ')
capture_outdates = "outdated_frame_count = MAX_FRAMES_IN_FLIGHT; " if "outdated_frame_count" in m else ""
if "boundary_is_outdated" in m: capture_outdates += "boundary_is_outdated = true; "

if adds_checks:
    a = "void interfaceUpdate(Interface* interface, MemoryArena* scratch, GLFWwindow* window) {\n"
    u = once(u, a, "static void testInput(Interface*, GLFWwindow*);\nstatic void testInput2(Interface*);\nstatic void testInput3(Interface*);\nstatic void testInput4(Interface*);\nstatic void testInput5(Interface*);\nstatic void testInput6(Interface*);\nstatic void testInput7(Interface*);\nstatic void testInput8(Interface*);\nstatic void testInput9(Interface*);\nstatic void testInput10(Interface*);\nstatic void testInput11(Interface*);\nstatic void testInput12(Interface*);\nstatic void testInput13(Interface*);\nstatic void testInput14(Interface*);\nstatic void testInput15(Interface*);\nstatic void testInput16(Interface*);\nstatic void testInput17(Interface*);\nstatic void testInput18(Interface*);\nstatic void testInput19(Interface*);\nstatic void testInput20(Interface*);\nstatic void testInput21(Interface*);\nstatic void testInput22(Interface*);\nstatic bool test_saves_data;\n" + a)
    a = "    ImGui_ImplGlfw_NewFrame();\n"
    u = once(u, a, a + '    if (getenv("T2")) testInput2(interface); else if (getenv("T3")) testInput3(interface); else if (getenv("T4")) testInput4(interface); else if (getenv("T5")) testInput5(interface); else if (getenv("T6")) testInput6(interface); else if (getenv("T7")) testInput7(interface); else if (getenv("T8")) testInput8(interface); else if (getenv("T9")) testInput9(interface); else if (getenv("T10")) testInput10(interface); else if (getenv("T11")) testInput11(interface); else if (getenv("T12")) testInput12(interface); else if (getenv("T13")) testInput13(interface); else if (getenv("T14")) testInput14(interface); else if (getenv("T15")) testInput15(interface); else if (getenv("T16")) testInput16(interface); else if (getenv("T17")) testInput17(interface); else if (getenv("T18")) testInput18(interface); else if (getenv("T19")) testInput19(interface); else if (getenv("T20")) testInput20(interface); else if (getenv("T21")) testInput21(interface); else if (getenv("T22")) testInput22(interface); else testInput(interface, window);\n')
    u = once(u, "saves_data = false;", "saves_data = test_saves_data; test_saves_data = false;")
    u = "#include <stdlib.h>\n" + u + "\n" + read(tools + "/editor_checks.inc")
    write("renderer.cpp", r); write("interface.cpp", u); write("main.cpp", m)
    sys.exit()

# Renderer: time of the graphics device, and capture of a frame to a file
helpers = r'''static VkQueryPool gpu_queries; static bool gpu_used[2]; static double gpu_grid, gpu_ui, gpu_occlusion; static long gpu_frames;
static double gpuPeriod(Renderer* renderer) { static double period; if (!period) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(renderer->physical_device, &p); period = p.limits.timestampPeriod * 1e-6; } return period; }
'''
queries = r'''    if (!gpu_queries) { VkQueryPoolCreateInfo q = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; q.queryType = VK_QUERY_TYPE_TIMESTAMP; q.queryCount = 8; vkCreateQueryPool(renderer->device, &q, nullptr, &gpu_queries); }
    if (gpu_used[renderer->frame_index]) { uint64_t t[4]; if (vkGetQueryPoolResults(renderer->device, gpu_queries, renderer->frame_index * 4, 4, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) { double p = gpuPeriod(renderer); gpu_grid += (t[1] - t[3]) * p; gpu_occlusion += (t[3] - t[0]) * p; gpu_ui += (t[2] - t[1]) * p; gpu_frames++; } }
'''
r = once(r, "float* rendererBeginFrame(Renderer* renderer) {", "static bool capture_now; static const char* capture_path;\n" + helpers + "float* rendererBeginFrame(Renderer* renderer) {")
r = once(r, "    // Some window systems never report the swapchain", queries + "    // Some window systems never report the swapchain")
a='    vulkanCheck(vkBeginCommandBuffer(commands, &begin_info), "vkBeginCommandBuffer");\n'
r=once(r,a,a+'    vkCmdResetQueryPool(commands, gpu_queries, renderer->frame_index * 4, 4); vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, gpu_queries, renderer->frame_index * 4); gpu_used[renderer->frame_index] = true;\n')
r=once(r,'        ImGui_ImplVulkan_RenderDrawData(','        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, gpu_queries, renderer->frame_index * 4 + 1);\n        if (!capture_now || getenv("CAPTURE_UI")) ImGui_ImplVulkan_RenderDrawData(')
r=once(r,'    vulkanCheck(vkEndCommandBuffer(commands)','''    vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, gpu_queries, renderer->frame_index * 4 + 2);
    static VkBuffer cb; static VkDeviceMemory cm;
    if (capture_now) {
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = extent.width * extent.height * 4; bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(renderer->device, &bi, nullptr, &cb); VkMemoryRequirements q; vkGetBufferMemoryRequirements(renderer->device, cb, &q);
        cm = allocateGpuMemory(renderer, q.size, q.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0); vkBindBufferMemory(renderer->device, cb, cm, 0);
        VkImageMemoryBarrier2 b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2}; b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT; b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT; b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.image = renderer->swapchain_images[renderer->image_index]; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo d = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO}; d.imageMemoryBarrierCount = 1; d.pImageMemoryBarriers = &b; vkCmdPipelineBarrier2(commands, &d);
        VkBufferImageCopy c = {}; c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(commands, b.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cb, 1, &c);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR; vkCmdPipelineBarrier2(commands, &d);
    }
    vulkanCheck(vkEndCommandBuffer(commands)''')
r=once(r,'    renderer->frame_index = (renderer->frame_index + 1)','''    if (capture_now) {
        vkDeviceWaitIdle(renderer->device); void* p; vkMapMemory(renderer->device, cm, 0, VK_WHOLE_SIZE, 0, &p);
        FILE* f = fopen(capture_path, "wb"); fprintf(f, "%u %u %d %d %d %d %d\\n", extent.width, extent.height, (int)left_, (int)top_, (int)width_, (int)height_, (int)renderer->surface_format.format); fwrite(p, 4, extent.width * extent.height, f); fclose(f); _exit(0);
    }
    renderer->frame_index = (renderer->frame_index + 1)''')
for k in ('left','top','width','height'): r=r.replace(f'(int){k}_',f'(int)settings->viewport_{"x" if k=="left" else "y" if k=="top" else k}')
i=r.index('swapchain_info.imageUsage = ')+len('swapchain_info.imageUsage = '); r=r[:i]+'VK_IMAGE_USAGE_TRANSFER_SRC_BIT | '+r[i:]
r=r.replace('                levels[row + 1][column + 1] = (uint8_t)level;','                { static const char* f = getenv("FORCE"); if (f) level = *f > 57 ? (row * 7 + column * 13 + row * column) % 4 : atoi(f); }                levels[row + 1][column + 1] = (uint8_t)level;')
r=once(r,'    // Transition the attachments, discarding','    vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, gpu_queries, renderer->frame_index * 4 + 3);\n    // Transition the attachments, discarding')
r = "#include <stdlib.h>\n#include <unistd.h>\n" + r

# The capture and what is shown. Older versions only had waves
visualization = quantities = ""
m = once(m, "glfwCreateWindow(1280, 800,", 'glfwCreateWindow(1280, getenv("WINDOW_HEIGHT") ? atoi(getenv("WINDOW_HEIGHT")) : 800,')
advance = "while (simulation->time < until) simulationAdvance(simulation, pool, interface->thread_count, simulation->time_step, 50, INFINITY);"
if "simulationWriteQuantity" in m:
    visualization = r'''            if (getenv("PALETTE")) interface->settings.palette = atoi(getenv("PALETTE"));
            if (getenv("POWERS")) interface->powers_are_shown = true;
            if (getenv("METERS") && frame == 0) { double x[4]; int used = 0; char kind; const char* text = getenv("METERS"); while (interface->meter_count < MAX_METERS && sscanf(text, " %c%lf,%lf,%lf,%lf%n", &kind, x, x + 1, x + 2, x + 3, &used) == 5) { interface->meters[interface->meter_count++] = {(MeterType)(kind == 'V' ? 0 : kind == 'A' ? 1 : kind == 'Q' ? 2 : 3), {{x[0], x[1]}, {x[2], x[3]}}}; text += used; } interface->shown_probe_time = 50.0f; }
            if (getenv("MEASURES") && frame == 0) { interface->probe_count = 2; interface->probes[0] = {-0.3, 0.2}; interface->probes[1] = {0.2, -0.6}; interface->has_profile = true; interface->profile_ends[0] = {-0.9, 0.6}; interface->profile_ends[1] = {0.9, -0.1}; }
            if (getenv("PROFILE") && frame == 0) { Vector2* ends = interface->profile_ends; interface->has_profile = sscanf(getenv("PROFILE"), "%lf,%lf,%lf,%lf", &ends[0].x, &ends[0].y, &ends[1].x, &ends[1].y) == 4; }
            if (getenv("LENSES")) interface->lens_display = (LensDisplay)atoi(getenv("LENSES"));
            if (getenv("ARROWS")) (atoi(getenv("ARROWS")) == 3 ? interface->current_arrows_enabled : atoi(getenv("ARROWS")) == 2 ? interface->field_arrows_enabled : interface->flow_arrows_enabled) = true;
            int dragged; Vector2 drag; if (frame == 0 && getenv("DRAG") && sscanf(getenv("DRAG"), "%d,%lf,%lf", &dragged, &drag.x, &drag.y) == 3) {
                if (!simulationMakeMovable(simulation, &arena, simulation_arena_start, &scratch, simulation_scratch_start, pool, interface->thread_count, &interface->history[interface->history_position], 1ull << dragged, status->error, sizeof(status->error))) fatalError("%s", status->error);
                simulationDragShape(simulation, dragged, drag); }
            if (getenv("BOOST")) interface->weak_wave_boost = atof(getenv("BOOST"));
            if (getenv("AUTOMATIC")) interface->automatic_range = true;
'''
    quantities = r'''          { static bool is_set; if (getenv("QUANTITY") && !is_set) { is_set = true; interface->quantity = (Quantity)atoi(getenv("QUANTITY")); interface->automatic_range = true; interface->settings.amplitude_range = 0; } }
'''
    if "statistics_are_shown" in m:
        quantities += r'''          if (getenv("STATISTICS")) interface->statistics_are_shown = interface->energies_are_shown = true;
'''
    if "field_lines_enabled" in m:
        quantities += r'''          if (getenv("FIELD_LINES")) interface->settings.field_lines_enabled = true;
          if (getenv("EQUIPOTENTIALS")) interface->settings.equipotentials_enabled = true;
'''
    advance = r'''while (simulation->time < until) { simulationAdvance(simulation, pool, interface->thread_count, simulation->time_step, getenv("QUANTITY") || getenv("ARROWS") || getenv("PROFILE") || getenv("MEASURES") ? 6 : 50, INFINITY); interfaceSampleProbes(interface, pool); STATISTICS static float weight_start = simulation->time, last = simulation->time; FLOW if (getenv("QUANTITY") && atoi(getenv("QUANTITY")) < 4) { simulationWriteQuantity(simulation, pool, interface->thread_count, interface->quantity, averages, fminf(1.0f, last > weight_start ? (simulation->time - last) / fminf(simulation->time - weight_start, 1.0f) : 1.0f), renderer->frames[0].amplitudes, interface->settings.grid_size, SOLID_AMPLITUDE); last = average_last_time = simulation->time; } }'''

flow = r'''{ static double flow_start = simulation->time; if (simulation->time == flow_start || !interface->has_flows) flow_start = simulation->time; float weight = simulation->time > flow_start ? fminf(1.0f, (simulation->time - flow_last_time) / fmin(simulation->time - flow_start, interface->averaging_time)) : 1.0f;
            if (getenv("ARROWS") || getenv("PROFILE") || getenv("MEASURES") || getenv("QUANTITY")) { simulationAverageFlow(simulation, pool, interface->thread_count, flows, weight, nullptr, interface->settings.grid_size, 0.0f); interface->has_flows = true; flow_start_time = flow_start; flow_last_time = simulation->time; } }'''
advance = advance.replace("STATISTICS", 'if (getenv("STATISTICS")) { simulationUpdateStaticField(simulation, pool, interface->thread_count, false); chargeStatisticsUpdate(statistics, pool, interface->thread_count, simulation, true, true); chargeStatisticsUpdateSpectrum(statistics, pool, interface->thread_count, simulation, interface->spectrum_averaging_time, true); }' if "statistics_are_shown" in m else "")
advance = advance.replace("FLOW", flow if "simulationAverageFlow" in m else "")

# Main loop: time of each part of the frame. See frame_times.sh for the variables
i = m.index("\n", m.rindex("#include")) + 1
m = m[:i] + '''#include <time.h>
static double nowS() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double parts[8], part_last; static long steps_total, frames_total; static bool measuring;
#define PART(k) { double t_ = nowS(); parts[k] += t_ - part_last; part_last = t_; }
''' + m[i:]
m = once(m, "        glfwPollEvents();\n", '''        { static double start = nowS(), next = nowS(), t0; static double pace = getenv("PACE") ? atof(getenv("PACE")) : 0, sim0;
          if (!measuring && nowS() - start > 2.5) { measuring = true; t0 = nowS(); sim0 = simulation->time; memset(parts, 0, sizeof(parts)); steps_total = 0; frames_total = 0; gpu_grid = gpu_ui = gpu_occlusion = 0; gpu_frames = 0; }
          if (measuring && nowS() - t0 > 3 && !getenv("CAPTURE")) { double all = nowS() - t0, k = 1e3 / frames_total;
            printf("%5.1f fps | steps %.2f (%.2f x %.3f) vertices %.2f interface %.2f events %.2f wait gpu %.2f submit %.2f idle %.2f | gpu occlusion %.2f grid %.2f ui %.2f | speed %.0f%%\\n", frames_total / all, parts[2] * k, (double)steps_total / frames_total, steps_total ? parts[2] * 1e3 / steps_total : 0.0, parts[4] * k, parts[1] * k, parts[0] * k, parts[3] * k, parts[5] * k, parts[6] * k, gpu_occlusion / gpu_frames, gpu_grid / gpu_frames, gpu_ui / gpu_frames, 100 * (simulation->time - sim0) / all / interface->simulation_speed); fflush(stdout); _exit(0); }
          part_last = nowS();
          Camera* c = &interface->settings.camera; TopDownView* view = &interface->settings.top_down_view;
          if (getenv("CAMERA")) { interface->orbit_enabled = false; sscanf(getenv("CAMERA"), "%f,%f,%f,%f,%f", &c->position.x, &c->position.y, &c->position.z, &c->yaw, &c->pitch); }
          if (getenv("ZOOM")) sscanf(getenv("ZOOM"), "%f,%f,%f", &view->zoom, &view->center_x, &view->center_y);
          if (getenv("PAUSE")) interface->is_paused = true;
QUANTITIES          if (pace) { double t = nowS(); if (t < next) { struct timespec z = {0, (long)((next - t) * 1e9)}; nanosleep(&z, nullptr); next += pace; } else next = t - fmod(t - next, pace) + pace; }
          PART(6) frames_total++; }
        glfwPollEvents();
        PART(0)
'''.replace("QUANTITIES", quantities))
m = once(m, "        pool->pins_threads = interface->pins_threads;\n", "        pool->pins_threads = interface->pins_threads;\n        PART(1)\n")
m = once(m, "                pending_time -= wanted_steps", "                steps_total += step_count;\n                pending_time -= wanted_steps")
# When the graphics device has the simulation, its steps go in the frames before the second one. As many as the processor does
graphics = "{ const int64_t left = 50 * (int64_t)ceil(until / (50 * simulation->time_step)) - gpu->step_count; if (frame == 1 && gpu->has_started && left > 0) { gpuSimulationRequest(gpu, left > 12 ? 12 : (int)left); frame--; } } " if "gpu->has_started" in m else ""
if graphics: advance = "if (!gpu->has_started) { " + advance + " } "
m = once(m, "        float* amplitudes = rendererBeginFrame(renderer);\n", '''        { static const char* path = getenv("CAPTURE"); static int frame; if (path) {
            double until = atof(getenv("UNTIL")); interface->is_paused = true; interface->orbit_enabled = false;
VISUALIZATION            if (getenv("BROWSER")) { static int frame; ImGuiIO* io = &ImGui::GetIO(); frame++; if (frame == 2 || frame == 3) { io->AddKeyEvent(ImGuiMod_Ctrl, frame == 2); io->AddKeyEvent(ImGuiKey_O, frame == 2); } if (frame == 6) io->AddInputCharactersUTF8(getenv("BROWSER")); }
            if (getenv("SELECT_PULSE")) selectItems(interface, {0, 1ull << atoi(getenv("SELECT_PULSE"))});
            if (getenv("SELECT")) { bool all = !strcmp(getenv("SELECT"), "all"); interface->selection = all ? SELECTION_GROUP : SELECTION_SHAPE; interface->selected_index = all ? 0 : atoi(getenv("SELECT")); interface->group = {~0ull >> (64 - interface->scene->shape_count), 0}; }
            if (getenv("REFERENCES")) { int first, second; int count = sscanf(getenv("REFERENCES"), "%d,%d", &first, &second); interface->references[0] = {1ull << first, 0}; if (count == 2) interface->references[1] = {1ull << second, 0}; interface->reference_count = count;
                interface->aligned_items = {1ull << interface->selected_index, 0}; interface->aligned_shape_count = interface->scene->shape_count; interface->aligned_pulse_count = interface->scene->pulse_count; }
            float menu_x, menu_y; bool has_menu = getenv("MENU") && sscanf(getenv("MENU"), "%f,%f", &menu_x, &menu_y) == 2; ImGuiIO* io = &ImGui::GetIO();
            if (has_menu && frame == 2) io->AddMousePosEvent(menu_x, menu_y); if (has_menu && frame == 4) io->AddMouseButtonEvent(1, true); if (has_menu && frame == 6) io->AddMouseButtonEvent(1, false);
            GRAPHICS++frame; if (frame == 2) { ADVANCE OUTDATES} // the interface of the next frames shows the result
            if (frame == (getenv("FRAMES") ? atoi(getenv("FRAMES")) : has_menu || getenv("BROWSER") ? 14 : 5)) { capture_now = true; capture_path = path; OUTDATES} } }
        PART(2)
        float* amplitudes = rendererBeginFrame(renderer);
        PART(3)
'''.replace("OUTDATES", capture_outdates).replace("VISUALIZATION", visualization).replace("ADVANCE", advance).replace("GRAPHICS", graphics))
end_frame = "        rendererEndFrame(renderer, &interface->settings, captures ? &image : nullptr);\n" if "CapturedImage" in m else "        rendererEndFrame(renderer, &interface->settings);\n"
m = once(m, end_frame, "        PART(4)\n" + end_frame + "        PART(5)\n")
write("renderer.cpp", r); write("interface.cpp", u); write("main.cpp", m)
