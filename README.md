# ondas

A simulator of electromagnetic waves in two dimensions, in real time, with an editor to draw what they
run into: obstacles, mirrors, lenses, gratings, cavities, crystals.

![Waves around obstacles, in 3D](images/simulation.png)
![A lens in the scene editor](images/editor.png)
![Cherenkov radiation of a charge that is faster than light in glass](images/cherenkov.png)
![Two streams of 3600 electrons and positrons, close to the speed of light, that separate in filaments](images/filaments.png)

- Maxwell's equations, with the magnetic field out of the plane and the electric field in it, are solved with a leapfrog and the cut cell method, so curved
  boundaries are followed exactly instead of as a staircase of cells. It is second order accurate
- Shapes are made of lines, circles, ellipses, parabolas and Bezier curves
- Boundaries can be conductors, have a fixed magnetic field (also oscillating), be absorbing or periodic
- Obstacles and lenses can move at a constant speed, back and forth or turning, and the waves are reflected with
  the Doppler effect. They can also be dragged with the mouse while the waves go on,
  or be pushed by the waves. **Disabled for now**, while the way to compute the waves changes
- Lenses can also conduct electricity, with any conductivity: waves get into them as far as the skin depth, the charge of their surface appears by itself, and the energy
  that they take is measured as heat
- Batteries, that are conductors with an electromotive field, to simulate circuits with resistors, capacitors and inductors. They can
  alternate and start little by little, there are switches, and meters of voltage, current, charge, magnetic flux and power
- Electric charges that move and radiate, along a path or pushed by the fields with the Lorentz force, also their own. Up to
  10000 of them, for plasmas and beams, and with relativity if the scene asks for it. Their collisions can be as hard as the ones of smaller charges
- Lenses with their own permittivity and permeability, pulses, laser-like beams, and shapes repeated in patterns
- It can show the magnetic field, its average amplitude, the electric field, also with arrows, the electric potential, the energy, its average and
  where it flows, with several palettes. Over any of them, also in 3D, the electric field lines and the equipotential ones
- Probes and profiles plot the magnetic field, and the data, images and frames for videos can be saved
- It uses all the cores, and AVX2 if the processor has it. With a Ryzen 7 5700U a grid of
  1024 x 1024 runs at 60 fps, and one of 512 x 512 with 3600 charges too

## Requirements

Linux with Wayland on x86-64, and a graphics driver with Vulkan 1.3.

To compile it:

- **GCC 15 or newer.** Older versions don't have `#embed`, which includes the font. Debian 13,
  for instance, has GCC 14 and can't compile it
- `glslang`, for the shaders
- `git`, `wayland-scanner` and an internet connection, only to prepare the dependencies

The code only uses the C standard library. The dependencies (GLFW, Dear ImGui and the Vulkan
loader) are downloaded by a script and linked statically. Only the Wayland and xkbcommon
libraries, which every Wayland desktop has, are loaded from the system.

**NixOS**, or any system with Nix: only `git` and GCC are needed, the script gets the rest.

**Debian and derivatives**, if their GCC is new enough (`gcc --version`):

    sudo apt install git gcc g++ glslang-tools libwayland-bin libwayland-client0 libwayland-cursor0 libxkbcommon0

The driver is in `mesa-vulkan-drivers` for AMD and Intel. In other distributions the packages
have similar names.

## Compilation

    ./vendor.sh     # only once: downloads and compiles the dependencies in vendor/
    ./build.sh      # makes build/ondas_release and build/ondas_debug

Together they take about a minute. `./build.sh release` makes only the fast version, and
`./build.sh release double` one that computes with `double` instead of `float`, slower and only
useful for very big grids. To check that everything works:

    build/tests_release

## Use

    build/ondas_release                         # a scene with some obstacles
    build/ondas_release --3d
    build/ondas_release --scene laser
    build/ondas_release --scene lens --edit     # in the scene editor

| Option | |
|---|---|
| `--scene NAME_OR_FILE` | One of the included scenes, or the path of a file |
| `--edit` | Start in the scene editor |
| `--3d` | Start in 3D |
| `--grid SIZE` | Vertices per side, 1024 by default |
| `--cells-per-vertex COUNT` | More cells for each vertex, for more precision |
| `--damping VALUE` | Instead of the one of the scene |
| `--threads COUNT` | One for each physical core by default |
| `--device NAME` | Where the fields are computed: `processor` (by default), `graphics` or `automatic`. The graphics card is disabled for now |
| `--no-ao` | Without ambient occlusion, faster in 3D |
| `--no-pinning` | Let the system move the threads between cores |
| `--help` | List the options and the scenes |

"Scenes" in the menu bar (Ctrl+O) shows all of them, with a drawing and a description of each one. Type to search
in their names and descriptions, choose with the arrows and open with Enter, or with a click.

![The menu of scenes](images/scenes.png)

### Keys

| | |
|---|---|
| Space | Pause |
| R | Restart |
| Ctrl+O | Choose a scene |
| N | Next scene |
| Tab | Change between 2D and 3D |
| V | Show the magnetic field, its average amplitude, the energy, its average, its flow, the electric field, its potential, the current, its work and heat (E * J), or the charge |
| C | Next palette |
| P | Save an image of the view |
| Wheel, drag | Zoom and move the view in 2D |
| Drag a shape | In 2D, move it while the waves go on (Shift: in a straight line). Restart takes it back |
| Drag, W A S D Q E | Look around and move in 3D (Shift: faster) |
| O | Orbit around the grid in 3D |
| F | Ambient occlusion in 3D |
| Esc | Cancel, deselect, or quit if not in the editor |

### Measuring and saving

The speed of the simulation can be chosen in units of time or in time steps for each second. Charges are dots, red the
positive ones and blue the negative ones, and "Charges" hides them.

In 2D, "Probe" plots the magnetic field at a point, and "Profile" what is shown along a line. Both can be
dragged later. To place a line click its two ends, or drag it. "Voltage" measures the one between the two ends of a line, and "Current" all the current that
crosses it. "Charge" and "Flux" measure the charge and the magnetic flux in a rectangle. All are plotted in time: put the ends
of a meter together to take it away. If they alternate there are also their effective value and frequency, and "Compare" gives the
impedance, the capacitance or the inductance from two of them. "Power of each element" shows what each battery gives and what each
conductor turns into heat. A click on a switch opens or closes it. "Save data" writes them as text files. "Weak fields" makes the scale of the colors
logarithmic for the strong ones, to see both at the same time.

In scenes with charges that the fields push, "Statistics of the charges" shows how many go at each speed, next to the
distribution of Maxwell (or of Maxwell-Jüttner, with relativity) of the same temperature; the phase space, with a dot
for each charge at its place and velocity along x; the temperature along x and y; and how the energy goes from the charges to the
electric and magnetic fields and back. In periodic scenes without obstacles, "Temperature of the waves" compares the one of each
wavelength of the magnetic field with the one of the charges: in `filaments` the long waves get to it in some minutes. `two_streams` and `filaments` are good ones to start with.

The charges are wide, so they go through each other with soft collisions. "Collision core", in "Medium" of the editor, makes the ones that
the fields push attract and repel each other as if their radius was only that part of it, down to 1/8. The plasmas get to equilibrium sooner, and it
costs much less than smaller charges. See `collision`. The force of the core is instantaneous and only electric, so close to the speed of light it is not exact.

"Record images for a video", in the File menu, saves each frame until it is stopped, always with the
same simulated time between them. Everything is saved in `captures`. To make a video with ffmpeg:

    ffmpeg -framerate 60 -i captures/obstacles_1_frames/%05d.png -vf "crop=trunc(iw/2)*2:trunc(ih/2)*2" -pix_fmt yuv420p video.mp4

### Editor

The "+" buttons place a new shape: click in the view, or drag to choose its size. "Draw" makes
one point by point, and Enter closes it. Click a shape to select it, drag it to move it, and use its handles to
change it: white squares are its points, the green circle rotates it and the green square
resizes it. The right click menu has the rest, like turning a shape into a lens or repeating it
in a pattern. The panel on the left has the exact values, and Ctrl+click on a slider lets you
type them. The round arrow next to a slider, only there
when it has been changed, takes it back to its default.

To make a shape or a group move, use "Motion" at the end of its panel: at a constant speed, back and forth,
turning, or pushed by the waves. Drag the red circle to change its speed and direction, or how far it goes, and
the red square to change the point it turns around. "+ Charge" places an electric charge: drag towards where it
goes. It moves in the same ways, or it can be "Dynamic": with a mass and an initial speed, the electric and magnetic
fields push it with the Lorentz force. With "Relativistic charges", in "Medium", the dynamic ones get heavier as they get
close to the speed of light and never reach it. For precise results a charge needs a radius of some 4 cells, and 6 or more in
dense beams close to the speed of light.

Undo, copy, paste and save have the usual shortcuts. The Help menu has the complete list,
including how to align things with each other.

Scenes are text files that can also be written by hand. The format is described in
[`src/scene_file.h`](src/scene_file.h), and [`scenes`](scenes) has examples. The directories inside of it are the
categories of the menu, and the comment at the start of a file is its description. New directories and files appear there too.

## License

[MIT](LICENSE). The dependencies that `vendor.sh` downloads have their own licenses.
