# Handoff, 2026-12-29

2D wave simulator (cut cells, Runge-Kutta 4) with a Vulkan renderer, an ImGui
interface, scene files and a scene editor. The rules of the code are in `bible`,
which only the user changes.

## State

Everything asked for so far is finished. All tests passed in the four builds, on the
current source. The git repository starts here: earlier versions are not in it.
`vendor` and `build` are not in it either, `./vendor.sh` and `./build.sh` make them.

    ./build.sh                    # debug and release
    ./build.sh double             # the same with double instead of float
    build/ondas_release --edit    # --help lists the options
    build/tests_release

## Now: polishing the editor and the usability at 1024

The user chose this over more optimization. First round, done:

- Rotate and resize whole shapes (green circle and green square)
- Double click on a curve to add a point there
- Arrows to move the selection, Shift to drag in a straight line or rotate by 15 degrees
- Grid when Snap is on, mouse coordinates, highlight of what a click would select
- Backspace while drawing, Esc doesn't quit from the editor, Tab goes back to the editor
- The program starts at 1024 x 1024 instead of 256 x 256

Proposed next, waiting for an answer from the user:

1. Place new shapes with the mouse. The "+" buttons put them all in the center of the view.
2. Copy and paste, also between scenes. Boundaries would need to be matched, for
   example by name, because shapes refer to them by index.
3. Select several shapes at once. The biggest change: the selection is a single index now.

Small thing to fix: the Help menu doesn't say that Snap also affects rotations.

## Speed

Ryzen 7 5700U, 8 threads, obstacles scene, 60 fps target, window of 1280 x 800:

| Vertices | 2D | 3D |
|---|---|---|
| 1024 | 60 fps, full speed | 60 fps, full speed |
| 2048 | 54 fps, 23% of the speed | 53 fps, 24% of the speed |

"Speed" is simulated time against the requested 0.3 per second.

At 2048 the processor is the limit: the steps average almost 14 ms per frame with a
budget of 12 (`max_seconds_per_frame` in `src/main.cpp`), because the last one starts
inside of the budget and ends after it, and copying to the vertices adds 4 ms. Not
starting a step that doesn't fit was proposed and the user said no for now.

Tried and rejected: two time steps per pass (no useful gain) and sharing vertices
between triangles with indices (slower).

## Where things are

- `src/interface.cpp`: panels, editor, shortcuts, files. `interfaceUpdate` is one long function.
- `src/scene.cpp`, `src/scene_file.cpp`: shapes and their transformations, file format
- `src/cut_cells.cpp`, `src/simulation.cpp`: preparation (multithreaded) and time steps
- `src/renderer.cpp`, `shaders/`: mesh in blocks of 64 x 64 with levels of detail;
  ambient occlusion in `occlusion_heights.comp` and then `occlusion.comp`
- `src/tests.cpp`: exact solutions, same result with any number of threads, stability

Results must be identical with any number of threads; the tests check it.

## Check scripts, in `tools`

- `editor_checks.sh`: the editor with scripted mouse and keyboard, 50 checks
- `frame_times.sh [COMMIT]`: time of each part of a frame at 1024 and 2048, 2D and 3D
- `compare_images.sh COMMIT`: same moments drawn by a commit and by the current source
- `bench_simulation.sh [COMMIT]`: preparation and steps, and hashes of the results

They work on a copy of the current source, edited by `instrument.py`. If a change in
the program makes it fail to find a piece of code, that is where to update it.

They need Weston, which they get with nix if it is not installed (or set `WESTON`).
Vulkan validation is only active if its layers are found (`VK_ADD_LAYER_PATH`).
Benchmarks need the computer to be free of other work.
