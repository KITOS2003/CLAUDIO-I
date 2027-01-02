# Handoff, 2027-01-02

2D wave simulator (cut cells, leapfrog) with a Vulkan renderer, an ImGui
interface, scene files and a scene editor. The rules of the code are in `bible`,
which only the user changes.

## State

The main loop is new, see below. The tests passed in release, debug and release_double, without the ones of the graphics
card. The rest of what was asked for is finished, except the TODOs. The git repository starts here: earlier versions are not in it.
`vendor` and `build` are not in it either, `./vendor.sh` and `./build.sh` make them.

    ./build.sh                    # debug and release
    ./build.sh double             # the same with double instead of float
    build/ondas_release --edit    # --help lists the options
    build/tests_release
    build/gpu_tests_release       # the graphics card against the processor

Lenses that conduct (`ohmic-conductors`), the absorbing edges without a static field left (`absorbing-layers`), the maps of the current and of its work (`work-and-heat`) and the one of the charge (`charge-density`) were merged into `main` on 2027-01-02. `main` has everything, `maxwell-prototype` was merged on 2027-01-01. The images of the README are made with `tools/screenshot.sh`. The user decides when to push to GitHub (`origin`).

## The main loop, a leapfrog (2026-12-31)

**What this section says replaces what the others say about Runge-Kutta, the trail, the folds and the passes of two steps.** Agreed with
the user: first everything with still shapes, then the graphics card, and shapes that move at the end.

- Disabled for now: shapes that move (`MOVING_SHAPES_ENABLED` in `simulation.h`; a scene that has them explains it) and the graphics card
  (`GRAPHICS_DEVICE_ENABLED` in `gpu_simulation.h`; its shaders still have the Runge-Kutta). Their tests are kept, and skipped or not run
- The wave H is in the centers of the cells, and the slopes in their faces, half of a step later: the electric displacement D turned by 90
  degrees. `slope_t = grad(H) + p`, `density H_t = div(stiffness slope)`. There is no trail: the current of the charges and their static field go
  straight into the slopes (`slopes`), that are all the electric field
- Only D, agreed with the user on 2026-12-31: there was a version with w, the integral of H, for scenes without charges. It was faster in big grids,
  but D has much less rounding, and one loop is easier to extend. `fields.displacement` is w only next to walls with a fixed value and in
  the layers. Tests that need it everywhere add it up (exact solutions) or write the slopes with `setSlopes`
- What this leaves for later: the code of shapes that move still takes the slope as grad(w) + the trail, and the tables of the graphics card
  read w in all the cells. Both need the slopes when they come back
- What is shown takes the slopes back to the instant of H (`readSlopes`). `simulationSynchronize` does it in the simulation, for tests
- Passes of up to 16 steps over the grid, fewer when they don't fit in the cache, see the audit below (the table is from when they were 8). In a frame, another pass only starts if it fits in the time left. The bands of the threads have the shape of trapezoids, drawn in `simulation.cpp`. The result is the same
  to the last bit with any number of threads, steps for each pass or steps asked for each time
- Each cell of a layer has what is added to its lower face and to its upper one, so its rows don't need the ones of others
- Errors at 400 cells against three times more, before and after: focus 0.27 and 0.18, smith_purcell 0.067 and 0.045, cherenkov 0.064 and 0.057
- ms for each 0.01 of time, 8 threads: before, with w (not in the code anymore), and with D

| Scene | 512 | 1024 | 2048 (now) |
|---|---|---|---|
| ellipse | 0.20, 0.08, 0.11 | 1.7, 0.7, 1.0 | 8.7, 15.2 |
| lens | 0.52, 0.19, 0.23 | 4.2, 0.8, 2.1 | 11.6, 17.2 |
| crystal | 0.81, 0.21, 0.25 | 6.2, 1.6, 2.8 | 11.8, 18.0 |
| cherenkov (charges) | 2.5, -, 0.35 | 15.2, -, 2.3 | |
| smith_purcell (charges) | 2.2, -, 0.26 | 16.6, -, 2.2 | |

- Optimizing D: it is limited by reading and writing memory, 3 numbers for each cell against 2. With 16 steps in each pass, `lens` at 1024 takes
  1.3 to 1.7 with D and 0.9 to 1.1 with w, and at 2048 10.6 and 7.2; `ellipse` at 2048 takes 9.0 and 5.1. No gain: steps one row behind the
  previous one and not two, more than 16 steps, separating the arrays in memory
- What the old solver had, checked on 2026-12-31 by turning each thing off, 8 threads, `lens`: threads (3.6 to 5.2 times faster than 1; 16 are 2 or 3 times slower at 2048), AVX2 (20 to 35% less than SSE2),
  pages of 2 MB (14% less at 1024, 6% at 2048, 28% at 4096), pinning (2 to 4%, in the noise), denormals (no effect). Streaming stores are not there and don't belong: what is written is read again in the next step of the pass
- `steps_per_pass` is chosen in `simulationInitialize`: two rows of the three arrays for each step, and the tables of the charges counted twice, in 7/8 of the last level cache of a core. 4096: 4.6 to 2.9 ms per
  step with 9 steps. At 2048 with charges: plasma 7.5 to 1.8 with 5, two_streams 2.7 to 1.6, recombination 2.7 to 1.6, plasma_mirror 2.3 to 1.3. Without charges nothing changes up to 2048. Between two pushes the passes are similar
  (7 + 7 and not 9 + 5). The results are the same, bit by bit
- Profile of `lens` with 8 threads, in % of the time at 1024 and 2048: wave 27 and 32, slopes 29 and 33, layers 19 and 13, waits 15 and 14, irregular cells 4 and 3, the rest 3. The two loops alone, in a synthetic copy with the data in
  the L2 or the L3, would take 0.072 and 0.30 ms of the 0.155 and 0.61: they are at some 80% of their limit. What is left to gain is in the layers (4.5% of the cells at 1024) and in the waits
- The left and right layers have a formula of their own (`leapfrogSideCells`), since the general one was slow with 12 cells at a time: they went from 14% of the time at 1024 to 7%, and a step takes 6 to 13%
  less. The results are the same, bit by bit. It needs the `ivdep`, or the compiler doesn't use vectors. The lower and upper layers are 4%
- The threads waited 15% of the time. Three changes, and the results are the same bit by bit, with 1 to 16 threads: each thread only waits for the ones of the bands at its sides (`PassProgress`), and all of them only
  when thread 0 looks at the clock, after each half of the passes that fit in the time left (with charges, in every pass); the first and the last band are smaller, because they only share one side; and the work of a
  band counts the beams and the real cost of the layers at the sides. 3 to 9% less at 512 and 1024, 7% in `lens` and 13% in `crystal` at 2048, nothing clear in `crystal` at 1024. Now they work 85 to 90% of the time. Of the rest, some
  2 or 3% can't be avoided: the first thread has no edge below. The remainder is mostly some thread that is late in a pass, a different one each time
- To compare versions, with 9 rounds there are still differences of 5% between equal programs
- **Up to 10000 charges** (`MAX_CHARGES`, the same as the copies of all the repeaters; it was 256). Also limited by their width, `CHARGE_VALUES_PER_SIDE`. 8 threads, periodic, ms per step:

  | Charges (radius) | 512 | 1024 | 2048 |
  |---|---|---|---|
  | 256 (0.03) | 0.24 | 0.55 | 1.7 |
  | 968 (0.02) | 0.93 | 1.3 | 3.4 |
  | 5000 (0.015) | 5.4 | 7.1 | 16 |
  | 9604 (0.012) | 10 | 15 | 28 |

  - Almost all of it is the currents and forces in the cells of each charge: charges x (7 radii in cells)^2. The start takes the same as with few, 1.3 s at 2048
  - `choosePushInterval` only compares the ones that are close, `findRowCharges` is shared by the threads, `simulationFreeCharge` searches in order, and what each thread has for each charge is in the arena, its
    stack is small
  - `many_electrons` is `two_streams` with 5000: the same instability with less noise, the energy stays within 4e-5. At 512 the program has 60 fps and 72% of the speed
- The start with many charges in periodic domains took 9 s at 2048 in `plasma` and `two_streams`, and now 1.1 (`addBoxCharges`). Adding the field of each charge in each cell was almost all of it. With more than 16, the
  solver starts from a very simple field with the right charge in each square, first in empty space and then with what there is in the scene. Against the one in `double` the result has the same errors as before, also
  with glass and walls. With edges that are not periodic it is still the field of each charge, 0.7 s for 276 at 2048 in `plasma_mirror`: there the field is not 0 at the edges
- The static field pushes the waves now, so its precision matters. In closed boxes the conjugate gradients were spoiled by rounding (errors of
  1e-3 in `float`): they stop when only the constant is left. Now 1e-5 to 5e-5, and up to 3e-4 with walls with a fixed value at 1536 cells
- `tools/maxwell_prototype.cpp` has the leapfrog with light drag and shapes that move, needed at the end. It only compiles with the
  `src` of the commit a901d26. Not solved there: ripples in the thin cells next to walls that move, and in `push` w drifts at long times

## The analogy with electromagnetism

- The interface uses its names since 2026-12-31, asked by the user: magnetic field in place of waves, speed of light, permittivity (the slope ratio),
  conductor (Neumann) and fixed field (Dirichlet). "Wave" stays for what is one: beams, wavelengths. The files keep their words (`wave_speed`, `slope`,
  `neumann`, `dirichlet`)
- "Average energy" replaces the intensity, that was only the square of the amplitude. New lenses in the editor are dielectrics (permittivity =
  index^2) and stay like that if their index changes. In the files a lens without `slope` still has a permittivity of 1
- The wave H is the magnetic field out of the plane. What evolves is w, its integral in time (`fields.displacement`), and H is w_t
  (`fields.velocity`, what is shown, see `simulationWave`). Glass is epsilon = slope ratio = n^2, with the speed 1/n. A Neumann wall is a
  perfect conductor, a Dirichlet one a perfect magnetic conductor
- With w the walls and the lenses that move have simple conditions: c^2 w_n + V_n w_t = 0 in a conductor
- The electric field comes from the slope: epsilon E = D(0) + c (w_y, -w_x) - (the integral of the current). "Electric field" in
  "Show" (V) is how strong it is. "Electric field arrows" show the vector at that moment over any quantity
  (`simulationElectricField`, 1.6 ms per frame at 1024 and 7 at 2048), in place of the ones of the energy flow. Against the exact one of a charge in a periodic domain, slower and faster than the waves: order 2
- D(0), the static field of the charges at the start (`staticFieldTask`): the exact one of Gaussians in empty space, with its periodic copies,
  and a slope that compensates its forces next to glass and conductors: conjugate gradients with a multigrid cycle and the same
  coefficients of the simulation. So nothing moves until the charges do: 3e-9 in double. The charges that don't move have it too
- In still scenes it is apart (`static_slopes`), only to show it, and the steps cost the same. If something can move it goes to the trail
  (`includeStaticField`), and then it pushes free shapes: a charge attracts conductors and glass with the exact force
- For the potential the boundary conditions are the other way around: Neumann is a neutral conductor (E along it is 0) and a fixed value is
  a perfect magnetic conductor (nothing crosses it). For the second one, `staticFieldTask` first solves for the displacement of the cells of the
  wall that takes away the slope along it, and then each wall has an unknown constant. A charge with one all around: what has to
  cross it is spread by least squares. It pushes free shapes with the right force, but where such a wall moves to, the slope along it is not
  corrected
- A charge that fades at an absorbing edge leaves an opposite one, or itself, there. `updateStaticField` solves for the static field of
  what changes, so the magnetic field doesn't notice. Where nothing moves it is only done when something shows it
  (`simulationUpdateStaticField`), else in each fold. While a charge fades it takes 0.1 s per frame at 1024 with the energy or the electric field
- The layers can't have static fields, so they don't see it (`edge_slopes`). Next to open edges the field that conductors and glass
  add is wrong: 2% for a conductor that is a quarter of the way to them. In the cells at the edges the layers changed little by
  little the field of what faded, up to 0.8 after a long time. With the frequency shift (see "Absorbing edges") it stays at 0.012 at the edge and 0.001 in the rest, after a charge of 1 left
- Computing it takes longer the start of scenes with charges: at 1024 from 0.07 to 0.3 seconds in total, the most in `smith_purcell` (0.03 before)
- Sources are integrated too. In a closed box w grows like the average of H by the time, the same everywhere: it changes nothing

## Electric field lines and potential (2027-01-01)

Asked by the user as the first visual improvements. Chosen without asking, open to their review: everything under "Choices".

- `src/electric_lines.*`: the field lines are where the stream function of D has a constant value, the sum of the slopes along any path through the fluid.
  Without charges it is the integral of H. Each column is added up in parallel, and `SectionLink` joins the columns and what obstacles
  separate. It is the exact field, also with waves: the kinks that charges send when they accelerate are there
- Around a charge the sum changes by its charge, and the lines only match if that is a whole number of them: `electricLinesSpacing` looks for a number of lines
  that is good for all the charges. Inside of the Gaussian it depends on the path, so there it is replaced by the field of a point (`pointChargeDifference`).
  In plasmas with wide ions the lines are the ones of point charges in the same places. Errors against the exact ones: 2e-4 of the distance between lines at 256 cells
- `src/potential.*`: div(epsilon grad phi) = -rho with the charges where they are now (Coulomb gauge), in up to 512 x 512 points. Conjugate gradients with the multigrid
  cycle of the static field, now `fieldLevelsPrepare` and `fieldLevelsCycle`, and the previous solution as the start: 3 to 12 iterations per frame. It doesn't read the fields
- Both go to the graphics card as phases of 16 bits for each vertex (`linePhase`), and `shaders/grid.frag` draws the lines, in 2D and 3D. Where they are too close they fade away
- `simulation->charges` only has the ones that move, `simulationShownCharges` gives all of them
- Near a charge the phase turns too fast to be interpolated, and the lines were broken there. After the phases go the charges that are close to each tile (`LineTile`, up to 4,
  128 x 128 tiles): the shader adds their exact turns and only interpolates the rest, so the lines arrive at the center. If one is missing in a tile only the interpolation is worse
- A charge that fades at an absorbing edge leaves a static field that has to be taken away, and with the lines on it was solved in every frame: 24 ms at 1024 and 90 at 2048.
  Now `updateStaticField` only adds the field of empty space (`STATIC_FIELD_EMPTY_SPACE`, 1 to 3 ms at 1024, 5 to 11 at 2048), that is exact if there are no obstacles or lenses (`is_uniform`).
  With them `STATIC_FIELD_CORRECTION` solves the rest when nothing is fading, or if it takes little of the time: a stop of 0.1 s at 1024 and 0.5 s at 2048 for each charge that leaves.
  To remove it, it would have to be solved in several frames, with its own memory. Paused, it is exact. With free charges the steps do it, as before, but without solving if it is uniform
- Choices: Coulomb gauge, so waves alone have no potential and the equipotential lines are only perpendicular to the field lines without waves. The same flux between lines of both
  kinds, so they make squares. 16 lines for the strongest charge, and less if all of them have more than 1500
- Not exact: what charges induce in glass and conductors is not seen by the potential at absorbing edges (1% next to a round conductor of radius 0.1). While a charge fades at an absorbing edge, or
  enters a conductor, its lines are not a whole number and there is a seam up or down from it. In periodic domains that are not neutral, what is spread everywhere also leaves seams
- Shapes that move: both are prepared when the simulation starts (`electricLinesStart`, `potentialStart`), with them it would have to be done as they move
- ms per frame, 8 threads, with both: 1024, 8 with few charges, 11 in `smith_purcell`, 18 to 28 with thousands; 2048, 18 and up to 53. In the program `bound_pair` has 60 fps at 1024 and 26 at 2048.
  To gain time at 2048: half of the vertices for the lines, that is more than the pixels of most screens

## Ohmic conductors (2027-01-01)

Asked by the user after going over the physics: J = sigma E in a linear medium, and the charge of the surface from the slopes, without a boundary condition of its own.
It is `Shape.conductivity` of a lens (`conductivity` in the files). Branch `ohmic-conductors`.

- Inside, the slopes decay at a rate of sigma / epsilon. Before the normal loop they are multiplied by one number and after it by another
  (`ConductingRun`), so that the loop doesn't change and the decay is the exact exponential, stable with any conductivity
- At the surface E along it is continuous and D across it is not, and the slopes between the centers can't say it. Each square between four centers that the
  surface crosses (`ConductingSquare`) has its own state: D across it at each side, and E along it. `W x' = -R x + B^T H`, with the matrix exponential. W and R
  are sums of a positive part for each side, so the energy can't grow
- Tried in a prototype before: the mean conductivity in the cut faces is only of first order, the exact (not symmetric) R is a bit more accurate but unstable with a lot of conductivity,
  and a term against the hourglass mode makes it of first order
- Squares with three media, or that touch a wall, use the mean of each face: stable, of first order
- Checked in `tests.cpp`: uniform decay, round conductors against a radial solution (order 2.0 to 2.3, and 0.9 if the skin depth is much less than a cell), a charge next to one, the energy with
  dynamic charges, 24 random scenes up to 1e6, threads, the charge between two conductors with a constant current, lines, potential and heat. Scenes without conductors give the same results, bit by bit
- Speed: nothing changes without conductors. `skin_depth` at 1024, 0.20 ms per step, and 0.12 with its lenses not conducting
- The static field at the start has the charge already in the surface, E = 0 inside. With `unscreened` ("Conductors start without charge") the field goes through them like in glass, and the charge
  moves then. **This default was chosen without an answer of the user.** What changes later (charges that fade at an edge) is always with the charge in place
- The potential has the charge of the conductors as it is at that moment (`simulationConductorCharges`, the turn of the slopes around each corner), also at the absorbing edges. With
  waves it is not 0 anymore if something conducts. The field lines have a stream function in each conductor, that is why they are not the same ones at both sides of a surface
- "Heat" in the energy of the statistics is the sum of the power at each frame (trapezoids): not exact if something decays in less than a frame, and then the total changes a little
- Not done: conductors that move (moving shapes are off), and in the graphics card (off). A charge inside of a conductor leaves a seam in the lines
- Next to a wall with a fixed field, what is between the wall and the cell also decays (`wall_rate`). An obstacle of that type that crosses the surface of a conductor sends a weak wave at the start if there are
  charges (1e-2 with a charge of 1): the static field doesn't have both things exactly. Not done either: that decay in the corners where a fixed edge meets an absorbing one
- Known limit, from before: absorbing edges don't see the static field of what is inside. A conductor that starts without charge ended 3.5% away from the static field of a start with it, and 0.3% with other edges. With the
  frequency shift of the layers it doesn't go away with time: 1.5% of the field of a domain 4 times as wide, before 3.9% at t = 160
- Scenes: `skin_depth`, `charging`, `resistive_drag` and `shield`

### Current, work and heat in the map (branch `work-and-heat`)

- `QUANTITY_CURRENT` is how strong J is, sigma E in the centers that conduct and the one of the moving charges, and "Current arrows" has its direction (`simulationCurrent`). `QUANTITY_WORK` is E * J, with sign
- The heat has the same sums as `simulationHeatPower`, and the map adds up to it (1e-8). The charges have the current that they give to the slopes, at the instant of the wave (`WORK_MOMENTS`). The work is what
  dynamic charges gain: -0.00583 both, at 128 cells
- The work leaves out the field that each charge carries with it, asked by the user (for a point it diverges, and the energy of assembling charges doesn't have it either). It is the one of a Gaussian that always had that
  velocity, in the medium of its center (`OwnField`), checked against its Fourier integral. Its work adds up to 0, so the sum of the map doesn't change. Next to another charge the map is 1% away from the exact work of its field
- What stays of the own field is what the charge radiates and how its field adapts when it starts or turns: that is a real loss. After a sudden start it goes down as radius / time: at 0.9 c it is 20% of the
  highest value of the own field after 31 radii / c and 11% after 61, at 0.4 c it is 2% after 34. Charges faster than the waves of their medium (`cherenkov`) have all their field, since they carry none. "Electric field" and the energies have it all, as before
- Not there: the force of `ChargeCores`, that is not a field, the currents of beams and pulses, and the damping
- ms per frame with 8 threads, only while it is shown, at 1024 and 2048: current 1.8 and 6.8, work 3.5 and 13 in `plasma` (168 charges). With 5000 charges current 8 and 21, work 19 and 58. The electric field has 2.3 and 9.6

### Charge in the map (branch `charge-density`)

- `QUANTITY_CHARGE` is the free charge for each unit of area, div D. It is read from the slopes around each corner of the cells, not from the charges of the scene, so it also shows what is inside of conductors and what other
  initial conditions leave (the user asked not to discard that, see the TODO list). Bound charge, of the dielectrics, is not there
- The charge in the surface of a conductor has no thickness, in the map it would be sigma / cell size and depend on the resolution. So the corners with a surface or a solid don't count, and in 2D there is a band over the outlines
  (`drawSurfaceCharges`) with its own range and color bar, for each unit of length: conductors, holes in them, obstacles and edges that reflect with `neumann`. In 3D there is no band
- In conductors (`simulationConductorSurfaceCharge`) it is the charge in the `ConductingSquare`s divided by the length of surface in them, both with the same Gaussian weights along it (2 cells), without the charge for each unit of
  area that is there. It was the jump of D, but next to a surface D has an error with the size of the cells (1 or 2% at 2 cells, nothing at 6), and that was noise before the charge arrives: 0.065 in `charging`, now 3e-8.
  Where there are three media or a solid in a square there is none
- In obstacles and edges (`simulationSolidSurfaceCharge`) it is D across the surface, extrapolated with a parabola from 2, 4 and 6 vertices
- Round conductor next to a charge against the exact one: error 3% of the highest value at 256 cells and from 6 to 8% at 128, with both
- Charge inside of a conductor goes to its surface as exp(-sigma t / epsilon): 0.2466 left at 1.4 time constants, exact 0.2466, and 0.7535 in the surface
- "Lenses" in the view draws them with fill and outline, only one of them, or not at all (`LensDisplay`), asked by the user because the outline was confusing over the map. The editor always draws them
- **Automatic range, of all the quantities and of the band** (agreed with the user on 2027-01-02): it only grows, and a restart keeps it, so that a second run shows how everything grows and decays. Before, it followed the
  strongest value of the moment, and that hid it. Opening a scene forgets it, and "Fit range now" too. Something relative to the energy or the charge of the scene was discarded: the energy also changes, and the total charge is
  often 0. The one of the band is never less than 0.1 of the strongest D of the scene
- The rounding of div D in scenes without charges is up to 1e-3, and grows with the resolution. So the automatic range doesn't go below 0.05 (`lowestRange`): charges weaker than that need the range by hand
- ms per frame with 8 threads, only while it is shown: 3.4 at 1024 and 14 at 2048 for the map, and about the same as the electric field for the band (1.2 and 5)

## Statistics of the charges (2027-01-01)

Asked by the user: first these three, that what comes later is based on. The other ideas were the pair correlation g(r), maps of density, temperature and mean velocity,
the entropy or how fast two copies of the system separate, and the Debye length, plasma frequency and coupling.

- `src/charge_statistics.*`, updated by the main program once per frame after the steps, only while the window is shown. Without it only `chargeStatisticsStart` runs, in each start
- A species is the same charge and mass, also from different pulses, so two beams become one distribution. Only dynamic charges, and only the ones inside of the domain
- The temperature is from the velocities minus the mean one. With relativity they are seen from the frame of the mean velocity and each charge counts by the ratio of its energies in
  both frames, because what is simultaneous changes. The tests check it with exact distributions, one of them with a drift of 0.8 c
- The velocity of a charge is half of an interval away from its position: `simulationProperVelocity` gives the one of the instant of the wave, from the last force
- `simulationFieldEnergy` adds the whole grid, and needs `simulationUpdateStaticField` before. The total energy of the scenes changes by 0.01 to 0.3% of what is exchanged, until time 1.5
- The static part of the electric energy includes the field of each charge alone, a big constant. That is why the plot has the changes since the first measure
- Cost in ms per frame with 8 threads and 5000 charges: 0.5, and with "Energy" open 3.3 at 1024 and 8.3 at 2048, plus the static field. Closing that part avoids it
- Temperature of the waves (`chargeStatisticsUpdateSpectrum`): in classical equilibrium the magnetic energy of each mode is T / 2, also with charges, so it is twice that energy. The electric field also has
  the attraction of the charges, it is not used. The field is averaged in blocks up to 256 x 256, transformed, and corrected by what the average takes from each wave.
  Against the transform of the whole grid, in `filaments` at 1024, the difference is less than 1e-6 up to mode 72, and beyond there is nothing to see
- Only in periodic domains without obstacles or lenses, where the modes are plane waves. Every 8 updates: 0.8 ms each time at 1024 and 1.4 at 2048, with 8 threads
- Measured in long runs, temperature of the waves divided by the one of the charges: `filaments` at time 110 has 1 up to mode 11 and 0.3 in 24 to 31; `plasma` and `two_streams` need a time of 1000 to have
  some 0.5 in modes 12 to 15; `recombination` is slower. The limit goes slowly to shorter waves and the charges cool down (the ultraviolet catastrophe),
  but the Gaussians don't reach waves much shorter than their radius. The total energy changed by less than 0.1%
- All the plots, also the ones of "Measures", have their axes from `plotBegin`, linear or logarithmic, and `plotPoint` says where each value goes. `drawPlot` is for lines.
- Later, from the same spectrum: the curve of Rayleigh-Jeans, the entropy of the field (the sum of ln T) and the pressure of the radiation
- Wide Gaussians collide softly, so there are scenes that will take very long to get to the distribution of Maxwell

## Collision core (2027-01-01)

Idea of the user. Gaussians of radius a collide softly. `Scene.collision_core` (k, from 1/8 to 1; `collision_core` in the files, "Collision core" in "Medium" of the editor) adds to each pair of dynamic charges
the force between two Gaussians of radius k a minus the one of their own radius: q1 q2 / (2 pi r) (exp(-r^2 / S^2) - exp(-r^2 / (k S)^2)), with S^2 = a1^2 + a2^2.
Its energy is q1 q2 / (4 pi) (E1(r^2 / S^2) - E1(r^2 / (k S)^2)), and is in the electric one of the statistics (`simulationCoreEnergy`).

- `ChargeCores` in `src/simulation.cpp`. The fields push each `push_interval` steps as always, so the long passes stay. Between two pushes `advanceCores` evolves the pairs in each step, or in up to 16 parts of it, before the
  pass, and the currents follow those paths. Cells with the charges are made in each push, by one thread. Each thread adds the whole force on its own charges, so the results don't depend on the threads
- The force and the energy come from a table with Taylor terms, up to r^2 / S^2 = 10
- Scene `collision`: a beam against a heavy charge. With the core some turn back, without it all pass
- Tests: force and energy against the exact ones, energy and momentum of a collision, the same as charges that are really small, threads and parts of the steps, and the file
- It has no magnetic part: at 0.5 c it misses 17% of what small charges turn more, and 5% at 0.25 c, like (v / c)^2
- Long runs with it (`recombination` at 256 until time 80, two starts): with 1/2 the modes warm up like with charges of half the radius, they arrive at 1 and stay. The total energy changes by 0.03 to 0.08% with 1/2
  and 0.2 to 0.4% with 1/4. `two_streams` with 1/4: less than 0.01%
- ms per step at 1024, 8 threads, with a core of 1, 1/2 and 1/4. `recombination` (256 charges): 0.45 to 0.51, 0.47, 0.47. `many_electrons`: 5.6, 6.4, 6.6. `filaments`: 4.8, 5.1, 5.3. `two_streams`: 0.48, 0.48, 0.49.
  At 2048 `recombination` doesn't notice it: 1.5 to 1.65 always. With 1 nothing is calculated
- CHARGES_SINGLE_STEPS, the reference of the tests, doesn't have it. Inside of a lens the force is the one of empty space

What was found before, with a prototype (`build/tools/proto`, not in git):

- In 2D a fast charge turns the same angle whatever the distance it passes at, by erf(b / S) for Gaussians. So softness only takes away the encounters closer than 0.8 S of the ones within a Debye
  length: 27% in `two_streams`, 25% in `filaments`, 9% in `many_electrons`, and almost all in `plasma` and `recombination`. That is where it matters
- A prototype (`build/tools/proto`, not in git) gives the same as charges that really have the smaller radius in a finer grid. `two_streams` with other velocities along x and y: they become equal 1.25 times faster with a core of a / 2
  and 1.4 with a / 4 (1.21 and 1.32 in theory). `recombination`: mode 6 has 0.12 of the temperature at time 120 without it, 0.12 at 7.5 with a / 2 (0.13 with the real radius) and at 2 with a / 4
- It doesn't break the equilibrium: the force comes from a potential that only depends on the positions, so each mode still has T / 2 of magnetic energy. Until time 160 the modes arrive at 1 and stay
- Short waves have two limits: the Gaussian of the current, that takes exp(-k^2 a^2 / 2) of the power, and that the collisions have to be fast enough to have the frequency c k. The equilibrium is the same with any radius, T in
  all the modes of the grid: the radius and the core only change how fast each one gets there
- Test of the radius (two starts of each, until time 80, 7.7 cells per radius, `build/tools/proto/rates*.cpp`). How much the temperature of the waves grows per unit of time, relative to the one of the charges:

  | `recombination` | grid | 7-9 | 10-12 | 13-16 | 17-22 | 23-30 | 31-42 |
  |---|---|---|---|---|---|---|---|
  | radius 0.03 | 256 | 1.6e-4 | 2e-6 | 0 | 0 | 0 | 0 |
  | 0.03, core 1/4 | 256 | 1.1e-2 | 5.9e-3 | 1.8e-3 | 2.3e-4 | 7.7e-6 | 8e-8 |
  | 0.015 | 512 | 4.6e-3 | 8.3e-4 | 1.2e-4 | 9e-6 | 1e-7 | 0 |
  | 0.015, core 1/2 | 512 | 1.3e-2 | 8.4e-3 | 3.7e-3 | 7.4e-4 | 6.6e-5 | 3.2e-6 |
  | 0.0075 | 1024 | 1.2e-2 | 9.2e-3 | 3.8e-3 | 8.6e-4 | 1.0e-4 | 7.3e-6 |

  Slow charges only heat up the short waves in hard collisions, so there the core does almost everything until the Gaussian takes away a good part
- `two_streams` is different: up to mode 12 the radius hardly matters. Some 0.3% of its charges are faster than light, that is possible without relativity, and they radiate without collisions. With
  `relativistic` modes 10 to 22 heat up 14 to 46 times slower with a radius of 0.03, and 7 to 18 with 0.015. So to study the temperature of the waves the scenes of fast charges should be relativistic
- Smaller charges in the program, 8 threads at 1024, units of time per second with 0.03, 0.015 and 0.0075: 2.4, 1.7 and 1.1 (the pushes go from each 5 steps to each one). At 2048 with 0.0075, 0.24
- Pairs with a list of cells: 0.01 ms with 256 charges, 0.6 with 5000, 2.2 with 10000 of radius 0.015 and 7.4 of 0.03, with one thread, for each time that the forces are calculated
- Between two pushes the pairs have to be evolved in each step: with a / 4 at 512 in `two_streams`, pushing them only each 2, 4 and 8 steps the energy changes by 0.2, 0.8 and 3% of what is exchanged
- The wide ions that don't move have to stay out of it. With relativity it has no magnetic part nor delay: two charges side by side at gamma = 3 would feel a correction gamma^2 times too strong
- With opposite charges and q^2 / (2 pi T) over 2 the pairs collapse until the core stops them, so the final temperature depends on it (`recombination` has some 4)

## Scene browser

- "Scenes" in the menu bar, Ctrl+O. The directories in `scenes` are its categories, and the comments at the start of each file its
  description, which is kept when saving over the file. "Save as" to a new file has none
- The list is read again each time it opens (`sceneDirectoryList`). `--scene` and the tests find scenes by name in any category
  (`sceneDirectoryFind`), so names should not be repeated
- The drawing (`drawPreview`) is made from the scene file with the draw list of ImGui, not from an image: shapes, sources in red, and
  arrows for beams and for what moves. It has no waves

## Moving charges

- A charge is a kind of `Pulse` (`is_charge`), so selecting, copying and repeating it already worked. In the files, `charge`
  followed by `moves` or `turns`. It is a Gaussian, without cut cells: at 1024 the four scenes run at full speed
- The source is the curl of the current J. In w it is its integral in time, the trail P (`trail`): what each charge has left where
  it passed. Being p = (J_y, -J_x) / c, P is the integral of p, and it is added to the slope of w between two cells, with the coefficients
  that they already have. Cut cells, conductors and glass need nothing special, and the average of H never changes. Don't
  call it Q, that is a charge
- Everything that reads the slope of w has to add the trail: fluxes, corners, drag, momentum, uncovered cells, push on free shapes,
  energy and flow
- `foldTrailTask`, every 64 steps: only the slope of w plus P matters, so what w has over a limit goes to P, and none of them loses
  precision. With other limits the wave changes 1e-13 in double, also with things that move. Not with Dirichlet walls that move
- A pass of two steps does the same sums as two passes, in the same order (`addCurrents`), so the result is still the same to the last bit
- Against the previous equation, that evolved H: 2e-5 to 3e-4 after 12 units of time with 256 cells. At 1024, in ms per step, before and
  after: antenna 0.9 and 1.2, cherenkov 1.7 and 2.6, smith_purcell 1.5 and 2.5, synchrotron 0.9 and 1.1
- Exact against the Fourier modes in a periodic domain: order 2.0, slower and faster than the waves. Order 1.98 through glass and
  against a conductor, compared with finer grids
- Scenes: `antenna`, `synchrotron`, `cherenkov` and `smith_purcell`. In the last one the waves go in the directions that the
  formula says, 122.4 and 69.1 degrees
- **Absorbing edges**: a charge that goes through one acts as if it stopped there, because the layer absorbs its field at once.
  It is made to disappear in the last 0.25 (`CHARGE_FADE_DISTANCE`), and appear in the same way. What this sends is 4% of the height of its field at
  0.7 c and 2% at 1.6 c, two units of time after leaving. The field that it would still have outside is missing
- It comes back through periodic edges. A charge that starts moving at t = 0 sends a ring: the field starts at zero. In `cherenkov` they
  start out of the domain to avoid it
- Dirichlet walls do nothing special to the current that touches them, nor to the trail that is left there
- They follow their path: they don't lose energy, nor feel the waves. The dynamic ones do, see below
- With the speed over what the time step allows, it gets shorter so that they advance half of their radius at most

## Dynamic charges (2026-12-31)

Asked by the user: "Dynamic" in the motion of a charge, with a mass and an initial velocity. `dynamic <mass>` in the files, `Motion.free_mass`.

- Newton with the Lorentz force, m a = q (E + v x H / c), and without the option of relativity they can be faster than light. What limits them is that they radiate then
- Each one is a dot, red and bigger if it is positive, blue and smaller if not (`drawCharge`). "Charges" in the 2D view hides them in the simulation, not in the editor
- `relativistic` in the files, "Relativistic charges" in the editor, `Scene.charges_are_relativistic` (2027-01-01): the same push with the momentum, `Charge.proper_velocity`. c is the speed
  outside of the lenses, so in glass they can still be faster than light there. Only for dynamic charges, that have to start under 0.9999 c
  - The Gaussians don't contract, agreed with the user. Charge and energy are kept anyway (4e-5 when 0.41 are exchanged), only the field closer than gamma radii and the inertia of its own field
    are not the ones of relativity. That inertia is some q^2 / (4 pi m c^2) of the mass: 0.4 in `plasma_mirror`, 0.2 in `scattering`, 0.05 in `plasma`, under 0.02 in the rest
  - The grid makes the short waves slower, and a charge close to c radiates some that should not exist. Measured with a radius of 1/16 against 48 cells per radius: what it slows down of more, relative to the
    largest force of its own static field, doesn't grow over gamma = 7. 3% with 2 cells per radius, 1.3% with 3, 0.6% with 4, 0.1% with 8, along the grid, and half in diagonal. So there is no limit nor warning.
  - In a dense beam those waves do grow (numerical Cherenkov instability). Measured in `fast_beam`, neutral, gamma = 10, plasma frequency 10 at rest, 3200 charges: the energy of the fields, that should stay close
    to 0, relative to the one of the charges at t = 20 is 28% with 2 cells per radius, 1.3% with 4 (still growing) and 0.1% with 6. With gamma = 3 nothing grows from 3 cells on, with 2 a bit. So close to c a dense beam needs 6 or more
  - Scenes: `filaments` (two neutral streams at gamma = 3, the same with 256 and 512 cells until t = 8), `laser_acceleration` (0.92 c, and 2 c without relativity) and `fast_beam`
  - Decided with the user: the solver is not rewritten for this. A higher c as input doesn't solve it, because the error depends on the frequency and the direction: along the axes waves of 20 cells are 0.22% slower,
    of 10 cells 0.9% and of 5 cells 3.7%, and in diagonal some 17 times less. Long waves are already right and would be too fast. It would need a wider stencil or a spectral solver
- E and H are averages with the Gaussian of the charge. `electricForce` weighs each face as the current of the charge does, with the fluxes of the energy, so
  the energy that a charge gets is the one that the waves lose, also in glass and cut cells: total changes of 1e-5 when 0.04 are exchanged, order 1.8 to 2
- It feels its own field too: it loses what it radiates, and its field adds inertia. A charge that starts with some speed slows down a bit while its magnetic field appears
- Boris push (`pushCharge`): the velocity at the times of H, the position at the ones of the slopes. The time step has into account the plasma frequency of the
  charges, q^2 / (2 pi radius^2 m), so tiny masses are stable but slower
- Their current uses averages in the faces (`computeChargeMoments`), that keep the charge exactly. With the values in the centers of the faces each turn left
  0.1% of the charge around (radius of 7.7 cells)
- They go through conductors and other charges, and out of the domain. Inside of a conductor there is no electric field
- Absorbing edges: what fades there has to be taken away for the force too. `writeFadedCharges` adds it up and each 1/16 of a charge the static field is
  solved, at most some 16 times for each one that leaves, 0.1 s each at 1024. Always at the same steps, so nothing depends on the threads or the calls
- **Single steps are slow at big grids**: the current of a step needs its wave, so the grid is read once for each step (`advanceChargesTask`), and at 1024 it doesn't fit in the cache
- Two ways of advancing them (`charge_method` in `Simulation`). The user chose the second one, that is the default, after comparing them:
  - `CHARGES_SINGLE_STEPS`: the reference, for tests
  - `CHARGES_CONSTANT_VELOCITY`, the idea of the user: pushed each `push_interval` steps, in a straight line between them. A leapfrog of order 2 in the interval. The magnetic field has to
    be read where the charge was at the time of the wave, else there is an error that doesn't go away with shorter intervals. The interval is automatic: the light goes through
    0.25 radii at most, and 0.5 / the plasma frequency of the density where the charges are (`choosePushInterval`, see below). Then, at 512, the error in the positions is from 0.03 to 1.2 times the one of the grid (a quarter of the difference between 256 and 512), 3 times with many light charges and 7 at 0.9 c past a conductor and glass
  - ms per step at 1024 with 8 threads, radius 0.03. The last one every 8 steps:

    | Charges | Single steps | Patches | Constant velocity | That follow a path |
    |---|---|---|---|---|
    | 1 | 1.72 | 0.33 | 0.24 | 0.20 |
    | 16 | 2.20 | 0.98 | 0.37 | 0.34 |
    | 64 | 3.36 | 5.24 | 0.71 | 0.78 |
    | 256 | 6.79 | 20.2 | 2.49 | 3.65 |

  - Patches, tried and deleted: each charge went 16 steps ahead in a copy of what is around it. The same result as single steps to the last bit, but from 32 charges they were slower
  - Many charges, 2026-12-31: each one signs up in the rows that it touches once per pass (`findRowCharges`), so the rows don't look for them; the Gaussians and
    their integrals come from a table (now `ChargeWeights`, see below); and the bands of the threads count the work of the charges. The table above is from before.
    After it, 250 charges at 1024: from 10.4 to 5.4 ms per step with 1 thread, and from 2.4 to 1.4 with 8. With a path, from 5.6 to 2.9 and from 2.8 to 1.0
  - What is left there with 1 thread, in ms per step: currents 2.0, forces 1.7, tables 0.7, and about 1 of the grid. Not done, to decide with the user: `CHARGE_REACH` of 3.5
    radii in place of 4.5, 40% fewer cells. It changes the precision
- If shapes that move come back: `simulationMakeMovable` prepares everything again and would send them back to their start
- Scenes: `bound_pair` and `scattering`
- Scenes with many charges, measured at 256 cells per side (512 the mirror):
  - `plasma`: a standing wave of 168 electrons. Frequency of 4.97, and 5 with sqrt(n q^2 / m). With ions as narrow as the electrons it was 6.5 in place of 5.3, because then each electron is
    in the well of its own ion: the ions have to be wider than the distance between them
  - `plasma_mirror`: 138 electrons, plasma frequency 34. A beam of 18 comes back, 4e-5 of its energy goes through; with 45 it is 58%, in the axis
  - `two_streams`: 256 electrons. The first mode grows as exp(1.1 t), and 1.09 in theory. With shorter bunches the collisions hide it: what matters is the wavelength and the density
  - `recombination`: 256 charges. The distance to the closest opposite one goes from 0.106 to 0.045, and to the closest equal one it stays in 0.09 to 0.1
- Forces, 2026-12-31: `sumOfProducts` with vectors of gcc, that doesn't find them by itself (SSE2 and AVX2 give the same bits), each side between two rows is added once,
  `static_slopes` is only read if there is something (`has_static_slopes`), and the magnetic field uses the tables of the last current (`last_slot`). ms per step with 8 threads
  at 1024: plasma from 2.24 to 1.32, plasma_mirror from 3.38 to 2.42, two_streams from 1.48 to 1.16, recombination from 1.96 to 1.48
- After that, the same day, in this order:
  - `choosePushInterval`: the plasma frequency was the one of all the charges in the same place, 10 times too high in plasma_mirror. Now each charge only counts the ones that overlap it, a bound of
    the eigenvalues too, and it is calculated again when something can have gone through a radius. plasma_mirror goes from 1 step to 7 at 1024. The time step still uses all of them, so
    an interval of 1 is always stable; in coarse grids with many charges it is smaller than it needs to be. Error in the positions: 8 to 300 times less than between 256 and 512
  - `ChargeWeights`: the weights of the cells for some places inside of a cell, and a Taylor series for the rest. 5 times faster than one by one
  - `computeForcesOfRow`: the forces are added up in the sweep, when it leaves each row in the last step before a push. The same bits as `electricForce` and `magneticFieldOnCharge`, that
    are still used when something changes the fields in between (`has_row_forces`) and with single steps
  - ms per step with 8 threads, before the three and after them. At 512: plasma 0.63 and 0.23, plasma_mirror 0.36 and 0.17, two_streams 0.43 and 0.28, recombination 0.69 and 0.29. At 1024:
    1.34 and 0.60, 2.36 and 0.45, 1.17 and 0.68, 1.38 and 0.66
  - What is left at 1024: more than half is the sweep, with the currents of the charges. The forces are 10 to 19%, the weights 4 to 6%
- The time step, measured against 1024 in 12 scenes with 1/2, 1/4 and 1/8 of it:
  - With less, the fields are worse in all of them: at 256 with half the step, 6 to 23% more error in most, 1.4 times in bound_pair, 1.6 in antenna, 2 in two_streams and 2.6 in plasma. The errors of the grid and of the time step have opposite signs and take away part of each
    other, the most near the stability limit. The positions of the charges hardly change, and the time is proportional to the steps. Only what stays where a charge starts gets better
  - With more: using the local density as in `choosePushInterval` would only give 2% at 1024, 7% at 512 and 27% at 256 in plasma_mirror, and 0 to 4% from 256 up in the others. It was stable in all of them, but it
    isn't worth losing the guarantee. Not done
- `CHARGE_REACH` of 3.5 radii, chosen by the user after comparing 4.5, 4, 3.5 and 3 with 6: 23% less time at 1024, and it changes the paths as much as the rounding of floats. With 3 it is 30 times more,
  and a charge starts to leave something behind. It is the same for any number of charges, so that adding one doesn't change the others
- The static field is the average in the sides of the squares between centers of cells (`side_points`), the same charge that the currents move. Before, each charge left 0.5% of it at 256 where it
  started, with a total of 0. What is left is of the time step, (v dt)^2: 0.01% for 0.36 c and 0.2% for 0.82 c, 4 times less with half the step. The start takes some 1.5 times longer
- The charges with a path had the values in the centers of the faces in their weights, and left a trail that grew: at 0.82 c in diagonal, 41% of the charge in 10 units of time at 256. Now all the charges
  have the same weights, with averages, and it is 0.2% and doesn't grow
- The start with periodic edges was slow, 24 s at 1024 with 256 charges: `stillChargeField` calculated 11 images in each cell. `addPeriodicField` has the functions of columns and rows
  apart, 1 s, the same field up to rounding. And 256 charges of radius 0.03 now also fit in small grids (`CHARGE_EXTRA_VALUES`)

## Moving shapes, finished

The stages agreed with the user: (1) the physics and the local rebuild, without interface; (2) motion in the
editor: constant speed, oscillation along a line or rotation, saved in the scene, with the path drawn;
(3) moving lenses; (4) dragging shapes while the simulation runs; (5) maybe, shapes pushed by the waves.
Shapes go through each other. The five stages are written and tested.
The physics and the local rebuild:

- `Shape.motion`. Neumann boundaries that move are the conserving ones: c^2 u_n + V_n u_t = 0, without
  pushing the medium. Dirichlet ones have u = 0 at the moving wall. Both reflect with the Doppler effect
- Shapes are placed every two steps, or in each one from 0.2 times the speed of the waves. During
  them the geometry is still, at the middle. The maximum speed is 0.5
- Only the tiles of 8 x 8 cells near moving shapes are computed again. The result is exactly the same as
  computing everything
- The part swept by a Neumann wall goes to the damping of its cell. The cells that get covered must not
  give their content to others: it is already counted there
- What the layers of the absorbing edges add to the fluxes has to follow the open part of each face
  when a shape goes through them. Without that, closed faces push their cells forever and it explodes
- Errors with 128 cells against exact solutions are from 0.0006 to 0.005 for waves of height 1. Order 2
  with Dirichlet. Neumann has a small part of first order, seen in a moving round cavity: 0.0011 at 256 cells

Lenses (stage 3):

- What is conserved in each place when a lens moves is density * u_t (`changeDensityTask`): u and
  stiffness * du/dn + V_n * density * u_t are continuous in its boundary. The heights of what is reflected and
  transmitted are the ones of a still lens, and the lengths change. Order 1.9 against that exact solution
- **Light drag, decided by the user on 2026-12-31**, in the branch `potential-prototype`. The waves inside of a moving lens go at
  (1/n + V) / (1 + V/n), like light in glass (Fizeau). The Lagrangian is s/2 (u_t^2 - |grad u|^2) + k/2 (u_t + V . grad u)^2
  with k = (density - s) / (1 - V^2) and c = 1. The usual equations are the case of V only in the shape, and `addDrag`
  adds the rest in the rows that have moving lenses. When they move, density * u_t + k V . grad u is conserved
  (`measureDragTask` before anything changes, `updateDragTask` after). Only lenses slower than what is outside drag
- The surface of the lenses that can move is 4 cells wide (`blendMovingLensesTask`). A sharp one sends ripples each time that it
  crosses a cell, that in the velocity (the wave that is shown) are 0.08 with any number of cells. Now they are 0.002 with 512.
  Still lenses and walls are sharp. If the slope jumps, the width leaves a small error of first order: 7e-4 with 512
- A free lens has part of the momentum of the waves that are inside (`lens_momenta`): the rest is s * u_t * grad u
- Not done: the layers behind the absorbing edges have no drag, so a moving lens that touches one may reflect a bit.
  It is stable, the reflection has not been measured
- The speed limits are relative to the slowest lens of the scene, even if it does not move
- At 1024 `scan` takes 3.5 ms per step with drag, 2.4 without it. `push` 1.3 and 1.2. In still scenes nothing changes

Dragging in the simulation (stage 4), in 2D, with "Drag shapes":

- It is a displacement added to the motion of the shape (`shifts` and `target_shifts`). The mouse only says where it has to
  go: it follows at up to 0.5 times the speed of the slowest waves, minus its own motion, and it gets there after it is released
- The scene does not change, and Restart takes everything back
- In a still scene the first time that a shape is dragged everything is prepared again in the same place, without losing
  the waves (`simulationMakeMovable`): 60 ms at 1024, 250 ms at 2048
- Shapes that are not moving cost nothing (`is_resting`, and `still_shapes` in `placeMovingEdges`), but until Restart
  the time step is the one of moving shapes, almost half in simple scenes
- A repeater is dragged with all its copies: the whole `crystal` takes 16 ms per step at 1024 while it moves

Pushed by the waves (stage 5), `free_density` and `floats` in the files. The choices were made without asking the user:

- The mass is the density by the area of the shape, relative to the medium. They only move along the plane, they
  don't turn. The maximum speed is still 0.5 times the one of the slowest waves, there it stops accelerating
- They go through everything and there is no friction, and they can leave the domain. Dragging one holds it, and it keeps
  its velocity when it is released
- The force (`computeFreeAccelerations`) comes from the Lagrangian of the waves, so what they lose is what the shape
  gets. In walls it is the flux of momentum through a contour 2 cells away. Measuring it in the wall itself fails at
  corners, where the slope is infinite: up to 18% of the momentum of the waves was missing. In lenses it is the
  jump of the Lagrangian in the boundary
- Where that contour touches another shape that part is skipped, so the force is not exact when two are nearer than
  about 3 cells. It is not exact either in the part of a shape that is out of the domain
- A free slab ends with the exact speed to 0.2% at 256 cells, with Neumann and with Dirichlet. In 2D the momentum that shapes
  get and the one that waves lose differ in less than 3% of the total at 192 cells
- The push is proportional to the square of the height and of the frequency. At 1024 the force takes 0.08 to 0.23 ms per
  movement. While there is a free shape the simulation never rests, even without waves

The editor:

- "Motion" at the end of the panel of a shape or a group: along a line at constant speed or back and forth,
  and a turning speed around any point. The red circle and the red square do the same in the view
- In the files, `moves` and `turns`. The point it turns around is stored relative to the center of the shape
  (`sceneShapeCenter`), so it follows any way of editing it. A group moves together because all its shapes
  have the same motion around the same point (`sceneSetMotion`)
- In the editor shapes are drawn where they start, and the simulation shows the solid where it is now
- The averages count as no waves the time while something covers a place
- Too fast is an error of `simulationInitialize`, so there is no simulation until it is changed
- In the program at 1024: eight bars that move at 96% of the requested speed, and the scene `doppler` at 100%.
  Over 0.2 c the work is double: with its mirror at 0.24 c it was 65%

ms per step with 8 threads and closed edges. The time step is also a bit smaller than in most still scenes:

| Cells | Scene | Still | Up to 0.2 c | At 0.4 c |
|---|---|---|---|---|
| 1024 | a circle of radius 0.1 | 0.41 | 0.84 | 1.52 |
| 1024 | a long bar that turns and a circle | 0.44 | 1.70 | 3.25 |
| 1024 | eight bars | 0.57 | 2.83 | 5.44 |
| 2048 | a circle of radius 0.1 | 1.66 | 2.85 | 4.95 |
| 2048 | a long bar that turns and a circle | 1.67 | 4.86 | 9.01 |
| 2048 | eight bars | 1.97 | 7.53 | 14.43 |

## Circuits (branch `circuits`, merged into main on 2027-01-02)

Agreed with the user. Steps: 1. batteries, 2. scenes, 3. AC (`E0 cos wt`) and a smooth start as an option, and meters of voltage and of current. All done. And then, also
asked for by the user: switches, the power of each element, readings of AC, and meters of charge and of magnetic flux. All done too, in the same branch.

- A battery is a conductor with an electromotive field: `J = sigma (E + E0)` (`Shape.electromotive_field` and `electromotive_direction`, relative to the rotation of the shape; `electromotive` in the files). Plates with a fixed
  potential were discarded: this way the voltage of the terminals isn't fixed, and there is an internal resistance. It is there at t = 0, suddenly
- The field is what is stored. For rectangles with the direction along a side the panel has the voltage, `E0 L`, that can be written, and the internal resistance, `L / (sigma w)`. Resizing one changes its voltage
- In the solver the slopes decay to a target and not to 0 (`ConductingRun.target`), and in the squares R acts on the states plus `pushes`. The loop without batteries is the same, bit by bit
- `battery_force`: in squares with three media, or in the corners of a battery, the path of E around a corner had a part of a side missing or twice. E0 in that part was a small battery in short circuit in one cell, with up
  to half of `sigma E0`, forever. A constant force takes it away: in a battery without a circuit the current goes from 9e-2 to some 1e-6 of `sigma E0`. What that force gives is in `simulationBatteryPower`
- Heat is `J^2 / sigma`. The map of work is `E * J`: negative in a battery that gives energy. The statistics have "Batteries", the opposite of what they gave, so that the total is constant
- Checked in `tests.cpp`: E = -E0 without a circuit, with any angle; a ring with a battery and a resistor: final current 60.00 (exact 60), the rise `1 - exp(-t R / L)` and the energy (1e-4). The work of each half in the
  map is 1.5% away at 128 cells and 2.7% at 64, from the cells between both
- The field lines and the equipotential ones disappeared after some time in `battery_and_resistor`, found by the user. What conductors enclose has a stream function of its own, whose origin follows the magnetic field: with a
  constant current it grew forever, and the distance between lines (of both kinds, without charges) came from it. Now the distance comes from the region (`LineRegion`) with the longest range, and with batteries the origin follows
  what the magnetic field has more than its mean in the region. So with a constant current the lines are still
- In 2D wires can't cross, and a loop is a slice of a solenoid: the magnetic field inside is the current for each unit of depth
- The random scenes of the stability test don't have batteries. They only add constants to a linear system, so they can't make it unstable
- The cell at the other side of the surface needs the opposite of `battery_force`: without it the capacitor ended with 0.475 and not with the 0.48 of its battery
- AC and smooth start: each battery has its frequency (rad/s, 0 is constant), phase and rise time. `electromotive field direction [frequency phase rise_time]` in the files. The factor of each medium is
  `g^2 (3 - 2g) cos(wt + phase)`, with `g = t / rise_time`, in `BatteryFactors`. Each step needs three: at the start of the step of the wave, in its middle and at its end. Batteries with different waves are
  different media. Against the exact solution it is of second order (errors 1.6e-2 and 4.2e-3)
- Meters: `simulationVoltage` and `simulationLineCurrent` read the faces and the squares of the solver and not the map, that is wrong by half of a cell next to a metal. They go in steps along the cells, so the ends move up
  to half of a cell. In a ring: 59.9996 (exact 60) and 1.80001 (exact 1.8). The voltage depends on the path while the magnetic field changes. The current is positive towards the left of who goes from the first end to
  the second one. "total" has the displacement current and is the difference of the magnetic field between the ends, wrong if the line crosses an obstacle. Up to 6 meters, they aren't saved in the scene
- "Batteries" in the energy of the statistics can't be seen in circuits: that window is only for scenes with charges that the fields push. "Power of each element" is the one for circuits
- The scenes of circuits are made in vacuum with conductors that touch each other, without any lens on top of another: asked for by the user. New ones too
- Meters and profiles are placed with a drag or with a click for each end (`is_placing_measure`, `end_follows_mouse`). With only clicks they used to disappear. Esc takes away one that is not finished
- Switches: `switch closed|open [time]` in the files. Each one is a medium of its own (`Medium.switch_shape`), and open it conducts `OPEN_SWITCH_SHARE`, 1e-20, so that nothing is divided by 0. `simulationSetSwitch` only asks
  for it: `applySwitches` changes the rates of the runs and the squares before the next step, and the steps are calculated again. The ones with a time change between the two closest steps. No energy is lost when one opens.
  An open one still has some capacitance, so while the voltage across it changes a small current goes on. The field lines have a cut in its sides, as if it was still a conductor
- Power of each element: `simulationElementPowers`, with the shape of each cell (`conductor_shapes`). The sum is the same as `simulationHeatPower` and `simulationBatteryPower`. It takes three times what the energy takes, in each
  frame, only while it is shown
- Charge in a rectangle: what comes out of it of D. It is the sum of the current that got in, 1e-3 away. Flux: what it decreases is the voltage around the rectangle, 2e-4 away
- Readings of AC (`findOscillation` in `interface.cpp`): from the samples of each frame in the time shown, at least two periods with 12 samples in each. So with a lot of speed they can be missing. "Compare" gives the
  impedance, the capacitance or the inductance: 1.008 in `resonance`, and its area is 0.99
- "total" of the currents was wrong if the speed of light is not 1, fixed: the wave has to be multiplied by it to be H
- Scenes in `scenes/circuits`: `battery_and_resistor`, `capacitor`, `oscillator`, `switches` (the capacitor charges, keeps it and loses it through the resistor), `resonance` (0.3 in the battery and up to 2.2 in the capacitor, the highest at a frequency of 0.39 with 128 cells) and `induction`. The
  magnetic field inside of the first one is 1.914, 1.916 and 1.917 at 128, 256 and 512 cells

## TODO

1. **Permanent alignment links. For later, the user wants it.** Now an alignment is done once
   (fifth round): moving the reference later doesn't move what was aligned with it. With a link it
   would follow. Nothing is designed or written yet. What to know before starting:
   - The alignments are in `src/alignment.cpp`. The references of the editor (`references` and
     `aligned_items` in `src/interface.h`) are only for the current drag, not part of the scene
   - `SceneItems` refers to shapes and pulses by their index, which changes when others are deleted.
     Links have to survive that, and copy and paste, undo, "Separate" and the files
   - `Scene` is compared and stored in the history with `memcmp` and `memcpy`: no padding, no pointers
   - To decide with the user: which alignments can be linked (center, focus, axis, angle with two
     references, equal distances), what happens when dragging something that is linked (break it, or
     move only in what is left free), what to do with cycles and with deleted references, and
     how links are created, shown and removed
2. **Physics of moving shapes. The user has not decided yet**, ask before writing anything. Details in
   "Moving shapes, finished":
   - Shapes pushed by the waves: the rules now are no turning, no friction, and going through each other and through
     everything else. They were chosen without the user, who may want to change any of them
3. **Port to Windows. For later.** Studied on 2026-12-30 by reading the code, nothing is written or compiled. It
   needs no redesign, a few hundred lines. A real Windows machine is needed at the end, the user has not said if there is one.
   - Compiler: GCC 15 with MinGW-w64, from Linux. It keeps `#embed`, `__builtin_` and the AVX2 function. The one of
     Visual Studio doesn't
   - Threads (`src/thread_pool.*`), the biggest part: pthreads, affinity, and the cores and caches that are read from `/sys`.
     The stacks of the threads come from the arena, Windows threads don't allow that directly
   - Files (`src/scene_file.cpp`, `src/interface.cpp`): `opendir`, `/proc/self/exe`, `mkdir`, and `\` in the paths, that are
     split at `/`. `rename` doesn't replace a file that exists, so saving over a scene would fail
   - Also: `sysconf` for the memory, `clock_gettime`, `/tmp` in the tests, and a message box for `fatalError` without console
   - `windows.h` can define `interface` as a macro, a name used everywhere here (`WIN32_LEAN_AND_MEAN` or `#undef`)
   - Build: GLFW with its Win32 files, that are already in `vendor`, and the `vulkan-1.dll` of the driver as the loader
   - To check early: the alignment of the stack with AVX in GCC for Windows (it can crash), the big `malloc` of the start
     (Windows counts all of it from the start, Linux only what is used), and paths with accents (UTF-8 in the manifest)
   - Results may differ from Linux in the last digits (`sin` and `cos` of another library), but not with the threads
   - Steps: (1) the system calls in one small file per system, with Linux as now; (2) compile the tests and run them
     with Wine; (3) the window and Vulkan; (4) a real machine, for drivers, speed and affinity. The scripts in
     `tools` need Weston and stay in Linux

Ideas proposed, the user has not answered: removing single copies of a repeater (defects and
waveguides in crystals), and cutting a pattern with an outline.

Optimization of the steps in the processor is finished, the user said to stop there. The graphics card
is for later, and the version for the processor stays. See Speed.
4. **An odd number of steps per frame in the graphics card. For later, the user wants it.** `gpuStepsPerFrame` rounds down to whole
   passes, of 2 steps with 16 bits. In `crystal` at 2048 in 3D about 3 fit and it does 2: 28% of the requested speed, that could be
   roughly 40%. The shaders can already do passes of 1 step. To measure before: a step alone takes more than half of a
   pass of 2, so the third one may not fit in the frame. The main loop also rounds `wanted_steps` to whole passes, and
   `gpuSimulationIsSlow` uses the same count to decide if it goes to the processor
5. **Beams in the graphics card. For later, the user has seen that `crystal` is very slow there and that `grating` is no faster than the
   processor.** ms per step at 2048 with 16 bits, alone, with the beam and with a pulse instead of it:

   | | with | without | processor, with |
   |---|---|---|---|
   | crystal | 2.45 | 1.65 | 2.73 |
   | focus | 1.58 | 1.20 | 2.32 |
   | grating | 1.57 | 1.34 | 2.24 |
   | laser | 1.38 | 1.29 | 2.27 |

   - The cost grows with the area of the source: in `crystal` it covers 684 of the plain tiles, with 14 MB of values. The beam explains most of it there
   - In `grating` the rounding of TODO 4 probably matters more: in the program about 4.9 steps fit in a frame and it does 4. Do that one first
   - Already tried without gain: a shader only for tiles with beams (4% in `crystal`), and also reading the values once per pass
   - Not tried: values with 16 bits and a scale for each block (half of the memory), a smaller source when the fields have 16 bits
     (`max_exponent` in `src/simulation.cpp` goes down to 1.5e-8 of the center), or computing the values in the shader instead of reading them
6. **Many charges with absorbing edges. The user left it for later: most simulations with really many charges will be periodic.** Each time that some charge has faded 1/16 at an edge the static field is solved again (`takeFadedChargesAway`), and with many of them that is almost at every push.
   In streams of 968 charges at 512 it is some 85% of the time (54 ms each solve, 8.9 ms per step), and with 5000 at 1024 each one takes 1 s, more than a frame. Not tried: a limit that looks at all the charge
   that has faded together, or the exact field only at the edges and the rest as with periodic ones (`addBoxCharges`)

7. **The rest of the statistics. For later, asked by the user on 2027-01-01.** What there is now is in "Statistics of the charges":
   - From the spectrum that is already there: the curve of Rayleigh-Jeans (energy against k), the entropy of the field (the sum of ln T over the modes, up to a constant) and the pressure of the radiation
     (half of the energy density of the waves). With the entropy of the charges, the total one while the beams mix
   - Pair correlation g(r), by kind of charge: the screening in `plasma`, the pairs in `recombination`. It needs the same search of neighbors as TODO 8
   - Maps over the view: density, temperature and mean velocity of the charges
   - How fast two copies of the system that are almost the same separate (Lyapunov)
   - Debye length, plasma frequency and coupling, as numbers
8. **A more realistic collision core with relativity.** Asked for by the user on 2027-01-01. Now its force is the one between charges at rest: instantaneous and only electric. It misses 17% of what small charges turn more at
   0.5 c, and side by side at the same speed it is gamma^2 times too strong. Ideas, nothing is tried yet:
   - The field of a charge with a constant velocity is known exactly, with its magnetic part: the force of that one with the smaller radius minus the one with its own. It is enough while they hardly accelerate in the time that light
     takes to go from one to the other. The simpler step is only the first order in (v / c)^2 (Darwin)
   - Those charges are rigid circles also when they move, so the difference between both fields has a quadrupole and doesn't end at a few radii like now: it decreases like 1 / r^3. See how much the cutoff takes away, or choose a
     core with another shape
   - The force depends on the velocity, so the leapfrog of the pairs needs something like Boris, and neither the energy nor the momentum of the particles alone are kept: part of them is in the fields. Look for what has to be in the plot of the energy
   - It doesn't radiate what a hard collision should: the currents follow the real paths, but with the Gaussian of the wide charge
   - Check it as now, against charges that are really small in a finer grid (the test of the collisions in `src/tests.cpp`, with higher speeds), and the cost in `filaments`
9. Try `two_streams` with relativity, proposed and not answered yet. First check that its instability still grows like in theory (1.1, and 1.09 in theory, without it)
10. `tools/screenshot.sh` crashes with scenes of moving shapes (`scan`), that are disabled. The program doesn't
11. **Make the map of "Work and heat" faster. Asked by the user on 2027-01-01.** With 5000 charges it takes 19 ms per frame at 1024 and 58 at 2048, and the electric field 2.3 and 9.6. It is done in `writeQuantityTask`, `computeOwnFields`
   and `computeChargeMoments`. Ideas, none of them measured:
   - Each row looks at all the charges, and the current has it too (8 and 21 ms). A list by rows, like `findRowCharges`, that can't be used as it is: its table is the one of `SHOWN_MOMENTS`, and is empty before the first step
   - `computeChargeMoments` and `computeOwnFields` use a single thread
   - The own field takes more than half. Its exponentials are computed again in each row, the cells in the corners of its square don't matter, and slow charges could share a table of the field of Coulomb for each radius
12. **More general initial conditions of the fields. A TODO of the user, told on 2027-01-01, still without details: ask before starting.** What is known: div D doesn't have to be 0 at the start, so conductors can have charge inside, that goes to the
   surface at a rate of sigma / epsilon, and in the rest of places it stays. What shows the charge has to read it from the field (div D), not from the charges of the scene
13. **Make the electric field lines and the equipotential lines faster. Asked by the user on 2027-01-02.** They drop the frames per second massively, even when the simulation has time left. With both, on
    2027-01-01: from 8 to 28 ms per frame at 1024 and from 18 to 53 at 2048, see "Electric field lines and potential". Scenes with conductors came later and weren't measured. First find which part it is. Where to look: in `main.cpp`, each frame with a change does `simulationUpdateStaticField`, `electricLinesUpdate`, `electricLinesWritePhases`, `potentialUpdate` and `potentialWritePhases`, and then the
    shader draws the lines from the phases. Without charges the equipotential lines also need `electricLinesUpdate`, only for the distance between them
14. **Investigate the charge noise that appears in between the plates of a capacitor. Asked by the user on 2027-01-02.** There is only vacuum there, so there should be no charge. Not looked at yet, the cause is not known. To
    see it: the scenes with a capacitor in `scenes/circuits` (`capacitor`, `oscillator`, `resonance`, `switches`) with "Charge" in "Show"

The user has more minor fixes, for a new session.

## Now: polishing the editor and the usability at 1024

The user chose this over more optimization. First round, done:

- Rotate and resize whole shapes (green circle and green square)
- Double click on a curve to add a point there
- Arrows to move the selection, Shift to drag in a straight line or rotate by 15 degrees
- Grid when Snap is on, mouse coordinates, highlight of what a click would select
- Backspace while drawing, Esc doesn't quit from the editor, Tab goes back to the editor
- The program starts at 1024 x 1024 instead of 256 x 256

Second round, done:

- The "+" buttons are tools: an outline follows the mouse, a click places the shape
  and a drag chooses its size (Shift: square, or mirrors in steps of 15 degrees).
  Esc cancels. After placing one the tool goes back to Select
- A click in the view records in the history what was being changed before it,
  so that dragging doesn't lose it
- The Help menu explains Snap
- The numbers of the editor are real sliders. Ctrl+click to type values, also out of their range
- A round arrow at the end of the row takes a slider back to its default (2027-01-01, `resetButton`). It is only there with another value. Objects go back to what the tools place
  (`NEW_...` in `src/interface.cpp`), and the simulation to `DEFAULT_...` of `src/interface.h`. Positions, sizes of shapes, copies and alignment have no default, so no arrow
- Rectangles stay rectangles (`form` of `Shape`, `shape obstacle rectangle` in the files),
  with handles in corners, sides and center. "Turn into free lines" gives the old behavior

Third round, done:

- Several things can be selected: dragging from an empty place, Ctrl+click, Ctrl+A.
  Groups (`SELECTION_GROUP`, a bit for each index in `SceneItems`) are moved, rotated,
  resized, copied and deleted together. The view is moved with the right button
- Copy, cut and paste, also between scenes: boundaries are matched by name
  (`scenePasteItems`). The clipboard is only inside of the program
- Right click menu of a shape, a group or an empty place
- "Inside out" is the new name of the containers ("Solid outside"). With several, the inside
  of any of them is free. Before it was only where all of them overlapped

Fourth round, done:

- Circles (`FORM_CIRCLE`, `shape obstacle circle` in the files), with their own button and a
  single radius. Dragging places them from the center. An ellipse can be turned into a
  circle with the same area and back, from the panel or the right click menu

Fifth round, done (`src/alignment.cpp`):

- Holding A, clicks choose one or two references, and dragging something aligns it with
  them. With one: centers, foci and axes (mirrors turn to face it). With two: the angle at
  what is dragged, in steps of 15 degrees, and equal distances. The panel has the exact numbers
- Without the key, "Guides" aligns with everything else while moving. Not with Snap, Alt or Shift
- It is only done once: moving a reference later doesn't move the rest. Permanent
  links are the next TODO

Sixth round, done:

- Repeaters: equidistant copies of a shape or a pulse along a line, from the right click
  menu. It is still one object with a `Repeater` (step and count, `repeat` in the files),
  expanded when the curves are flattened, drawn and picked. Changing the number, distance
  or direction keeps the center of the set. For alignments it has two axes, along the
  copies and across, through that center
- Only one object for now. Several rows came in the fourteenth round

Seventh round, done:

- With references chosen (A), the green circle rotates the selection around its center or
  vertex, so it keeps its place, until an axis is parallel to one of the references, points to
  it or is halfway between two (`alignmentRotation`). Alt: freely, Shift: steps of 15 degrees
  from the reference. The panel has the rotation too. After rotating by hand
  "Turn to be parallel" is off until other references are chosen (`was_rotated`)
- Setting "Direction" in the panel turns the shape too when that checkbox is on. Before, it was
  only while dragging, and an ellipse at 0 degrees from the reference stayed tilted
- The sliders of angles go in steps of 5 degrees with the mouse, typed values are exact

Eighth round, done:

- The handles to rotate and resize, and the center of the rotation, belong to a box that turns
  with the shape (`alignmentOrientation`). Before, the handle went back over the shape every time.
  Drawn shapes, blobs and mirrors remember their angle (`rotation` of `Shape`, `rotated` in the
  files) and have it in the panel. Groups only while they are selected
- Shift goes to multiples of 15 degrees of the whole angle, and the guides stop at every 90

Ninth round, done:

- Repeaters have a violet handle over the first copy that rotates every copy in its place
  (`sceneRotateCopies`), and stops along or across their line
- Editing a repeater without A only aligns it with itself and with what was marked with A, nothing
  else (the user found the other options confusing). The first copy: its previous line, along and
  across (`alignmentSnapBase`). The orange handle: the previous direction and the axes of the first
  copy, and the last copy and the center go to the reference (`alignmentSnapStep`)
- Dragged from another copy, or with A, a repeater is aligned by its center like any other thing

Tenth round, done:

- Mirrors keep their shape (`FORM_MIRROR`, `shape obstacle mirror` in the files, `Mirror` in
  `scene.h`). The ends of the opening change its width and depth (Shift: keeps the focus), the
  back its thickness. Mirrors of older files are free lines, "Turn into a mirror" is offered for
  them while they are not deformed (`sceneIsMirror`)

Eleventh round, done: lenses

- `SHAPE_LENS`: any shape can have other wave speed inside (`wave_speed` of `Shape`, `shape lens`
  and `speed` in the files). Obstacles are over them, and where lenses overlap the last one counts
- There is no boundary condition in their boundary: u and its slope are continuous there. The
  cells it crosses have the exact mass of each side (`mass` of `CutCells`), and the fluxes don't
  change. Second order, checked with exact solutions. With the speed of whole cells the
  error at 256 cells was from 1.9 to 23 times bigger
- The fastest lens limits the time step of everything, slow ones don't change it
- "+ Lens" is a biconvex one that keeps its shape (`FORM_BICONVEX`, `Biconvex`), with its focus
  in the panel and in the alignments. Turned into free lines, its arcs are Bezier curves
- Lenses are filled by `fillPath`, with the same rule of the inside as the simulation. The concave
  fill of ImGui was wrong for contours that are counterclockwise or cross themselves
- `scenes/lenses_and_beams/lens.scene` is an example
- With several lenses selected, the panel changes the speed, index and slope ratio of all of them
  (`lensSliders`). "different" means that they don't have the same value

Twelfth round, in the branch `lens-slope-jump`: lenses where the slope jumps

- `slope_ratio` of `Shape` (`slope` in the files, "Slope ratio" in the panel): slope inside divided
  by outside. 1 is what lenses were before, and gives the same results bit by bit. The square of
  the index is light with its magnetic field out of the plane, the density is sound. The buttons
  "Continuous", "Magnetic" and "Matched" (no reflection head-on) set it once from the current index
- Second order also in the maximum error, checked with exact modes with ratios from 0.01 to 100.
  The matrix is symmetric and positive, so the energy can't grow. See `computeKinkedSquare`: cells
  next to the boundary also have forces with their diagonal neighbors (`corner_coefficients`)
- Tried and rejected: averaging the stiffness as a tensor (the usual subpixel smoothing). It is
  first order with big jumps: at 256 cells, 7 times more error with a ratio of 10 and 100 with 0.1
- Less exact only in the few cells where the boundary of a lens touches a wall or an edge of the domain
- `scenes/lenses_and_beams/brewster.scene` is an example: no reflection at Brewster's angle

Thirteenth round, in the branch `laser-beam` (it starts from `lens-slope-jump`): beams

- A beam is a `Pulse` with a frequency and a direction (`beam` in the files, "+ Beam"), so it is moved,
  copied, grouped, repeated and aligned like them. With A it points to the references, like mirrors
- It comes from a small Gaussian region that pushes the cells with the phase of the wave
  (`beam_runs` in `simulation.h`). Its Fourier transform says what it sends in each direction: a
  Gaussian profile forwards and 3e-5 or less backwards. Other waves go through it
- Checked with the exact integral of plane waves, phase included: second order, also in a lens
- The radius is the one at the source, where it is narrowest unless it converges
- `focus_distance` (last value of `beam` in the files, optional) makes it converge like after a lens. The curvature of
  the wavefronts is chosen so that the narrowest place is at that distance: within 2% in most beams, up
  to 8% to 14% nearer when it is few wavelengths wide or close to the limit. That limit is k R^2 / 4, further
  distances count as it. In a lens it uses the wavelength of the lens, but the drawing in the editor the one
  outside. Its focus is a point for the alignments, like the one of mirrors. Example: `scenes/lenses_and_beams/focus.scene`
- The arrow of a repeated beam can't be dragged, its direction is in the panel
- `scenes/lenses_and_beams/laser.scene` is an example: total reflection inside of a prism

Fourteenth round, in the branch `repeaters-2d` (it starts from `laser-beam`): repeaters with rows

- "Pattern" in the panel of a repeater: line, grid, triangular, honeycomb or kagome. Choosing one makes
  it regular, and then the distance and angle between rows can be anything (rectangular, oblique...).
  A second orange handle, in the last row, changes the step between rows
- "Disorder" moves each copy at random, up to that fraction of the distance. It depends only on the seed,
  the column and the row, so adding copies doesn't move the others. "Shuffle" changes the seed. The first
  copy never moves, because it is the object itself
- `rows` and `disorder` in the files, after `repeat`. Lines are saved as before
- Everything asks `repeaterOffset` where each copy is. Other patterns only need a case there, if
  they come from removing places of a triangular lattice or a grid
- Up to 2500 places in a repeater and 10000 in a scene. With 2500 lenses at 1024: 60 fps in the
  editor, 52 in the simulation
- Honeycomb and kagome end in a parallel border, with the holes where they fall: there is no
  choice of the outline (a hexagon, a circle...), and copies can't be removed one by one
- `scenes/interference/crystal.scene` is an example: a photonic crystal that reflects a beam
- `screenshot.sh` shows the fps of the first frames, it is not a measure. Use `frame_times.sh`

Visualization update, 2026-12-30

- Palettes in `src/palettes.h`, included by the shader and by the color bar. "Weak waves" is an asinh
  scale whose slope at 0 is the number of the slider. The automatic range grows at once and
  decreases slowly
- `Quantity` in `src/simulation.h`: waves, average amplitude, average intensity and energy. The averages are
  taken once per frame and only while they are shown, the steps don't change. Each quantity keeps
  its own color range. The energy is the discrete one of the tests, half of each flux for each cell
- Energy flow (`simulationAverageFlow`): what each cell gives to its neighbors in the discrete equations, so the
  power is conserved also through lenses and around walls: within 0.3% in the tests, once the average is
  steady. It has its own average and is only computed while something uses it: the quantity, the
  arrows or a profile, that shows the power that crosses it. Arrows and power only in 2D. The length of the arrows is
  the square root of the flow, relative to the strongest one in view. 1.3 ms per frame at 1024 and 5 to 8 at
  2048 (42 fps). Moving particles were an idea for later
- Obstacles have exact edges: the vertices of the cells that the boundary crosses are moved to it
  (`BoundaryPoint`), and the distance goes in the mantissa of `SOLID_AMPLITUDE`. In 3D they are
  raised ("Obstacle height"), and the next vertices go to the base of the wall. With 256
  vertices the base is still a bit rough
- Light in 3D (`grid.frag`). Flat surfaces keep the color of the palette. The obstacles don't count for the
  ambient occlusion: with its few directions and distances they had rings around them
- Lenses in 3D follow the waves, and are weaker where something hides them (only with up to 24)
- Probes, profile, value under the mouse, and `captures/` with images, frames and data. The PNG writer is
  ours (`src/image_file.cpp`). While recording, the time between frames is fixed and all steps are done
- The stacks of the threads have 256 KB and nothing warns when they overflow: no big arrays there
- Cost at 1024 in 3D: 0.8 ms of the graphics card. At 2048: 2 ms, 1 fps less. Averages: 0.2 ms at 1024 and
  1.1 to 1.4 at 2048, 3 fps less
- `scenes/interference/beats.scene`: two sources of similar frequencies, for the probes
- "+ Grating" is a wall with slits (`FORM_GRATING`, `Grating`, `shape obstacle grating` in the files), with their
  number, width and spacing in the panel. It is the only shape with several contours, 4 lines each one:
  use `shapeNextCurve` and not the next index. The solver counts them as a single contour because they don't
  overlap. It can't be free lines, "Separate the walls" turns it into rectangles
- With a single slit the lines don't have the spacing, the interface remembers it (`slit_spacing`)
- `scenes/interference/grating.scene`: the average intensity at x = 0.8 agrees with the sum of the waves of all the slits
  within 3% of the maximum (rms), also with 1 and 2 slits

## Absorbing edges

- Behind each absorbing edge there is a perfectly matched layer of 12 hidden cells, explained at the start of
  `src/simulation.cpp`. The previous condition reflected 7% of the waves at 30 degrees from the perpendicular, 33% at
  60 and 58% at 75. Now the tests measure less than 0.2% up to 60 degrees and 1.2% at 75. Grazing waves still
  reflect some: about 4% at 80
- The grid is no longer square: it has `columns` x `rows` cells and the domain starts at `first_column`, `first_row`.
  Use `simulationCell` to find a cell of the domain. `CutCells` only has the domain, with its own stride
- The layers repeat the last cells of the domain, so lenses and walls that cross an edge go on in them. The
  absorption of each edge follows its fastest medium
- The stretch has a frequency shift, absorption / (shift + i w), since 2027-01-01 (`LAYER_SHIFT`). Without it a static electric field stayed after the waves left and entered slowly from the edges, seen by the user in
  `shield`. At 256, maximum of the electric field at t = 20 and 40, before -> now: 1.2e-4 and 1.1e-4 -> 9e-6 and 1.9e-6 in `shield`, 9.8e-5 and 8.3e-5 -> 2e-6 and 8e-7 without lenses. The reflections are the same
- What is left is a constant magnetic field, 2e-5 after a pulse of 2, that takes some 100 units of time to go away. It was 3e-6 at t = 40. For that the layers end in a wall that absorbs (`layer_end_factor`), with a closed one it
  stayed forever. Shifts of 0.3 to 1 are similar, with 2 both fields are 10 times bigger
- The integrals of the wave for the shift (`LAYER_VALUES`) need the same means in time as the ones of the fluxes, that makes them implicit. With the simple way cut cells at the edges made the waves grow, after hundreds of units of time
- It costs nothing that can be measured from 512 up, and some 20% at 256 (0.024 -> 0.029 ms per step). The shaders of the graphics card (off) don't have the shift
- Absorbing boundaries of shapes are still the simple condition, and reflect as before
- Rejected: gradual damping, it needs layers longer than the wave (80 cells still reflect 25% at 75 degrees), and
  stretching the coordinates too, that doesn't help
- Cost with 8 threads, milliseconds for each unit of simulated time. Each step takes longer, but time steps
  are 30% to 70% bigger. Scenes without absorbing edges give the same results, bit by bit

| Scene | 1024 before | 1024 now | 2048 before | 2048 now |
|---|---|---|---|---|
| obstacles | 498 | 566 | 3802 | 3519 |
| lens | 494 | 436 | 3873 | 2834 |
| grating | 543 | 697 | 4277 | 3610 |

## Speed

Ryzen 7 5700U, 8 threads, obstacles scene, 60 fps target, window of 1280 x 800:

| Vertices | 2D | 3D |
|---|---|---|
| 1024 | 60 fps, full speed | 60 fps, full speed |
| 2048 | 53 fps, 54% of the speed | 53 fps, 55% of the speed |

"Speed" is simulated time against the requested 0.3 per second.

At 2048 the processor is the limit: the steps average 15 ms per frame with a
budget of 12 (`max_seconds_per_frame` in `src/main.cpp`), because the last pass
starts inside of the budget and ends after it, and copying to the vertices adds 3 ms. Not
starting a step that doesn't fit was proposed and the user said no for now.

Tried and rejected: sharing vertices between triangles with indices (slower).

ms per step without graphics, 8 threads, obstacles scene, medians. Nested is Runge-Kutta 4 without
sums of the slopes, explained in `src/simulation.cpp` like the passes of two steps. The last column
is the current version, with better bands and the end of each run of cells done with a whole vector.
It was measured apart: the version before it took 0.463 at 1024 and 1.68 at 2048 that time

| Cells | Original | Nested | With passes of two steps | Now |
|---|---|---|---|---|
| 256 | 0.0344 | 0.0286 | 0.0266 (one step) | 0.0244 |
| 512 | 0.1165 | 0.0905 | 0.0899 (one step) | 0.0817 |
| 1024 | 0.853 | 0.830 | 0.488 | 0.419 |
| 2048 | 3.23 | 3.10 | 1.75 | 1.57 |
| 4096 | 11.63 | 11.05 | 7.30 | 7.11 |

- Two steps per pass from about 760 cells here, when the fields don't fit in the cache
  (`steps_per_pass`). They are bit by bit the same as one at a time
- Each thread computes again a few rows of its neighbors. Storing them to share them, as before,
  took 4.5 MB at 1024 with two steps and that lost most of the gain
- The time limit is checked after each pass, so at 2048 a frame can go over by one more step
- The nested formula differs from commits before it by rounding only (2000 steps at 256 with
  double: 1e-14 in u), so `bench_simulation.sh` prints other hashes for them
- Pages of 2 MB (`memoryArenaCreateFromSystem` asks for them): up to 10% less at 1024, 7% to 17% at 2048, nothing clear at 512 and 4096
- Results over the start (`updates_in_place`), when two grids don't fit in the cache but one does: here from 742 to 1072
  cells, and only if the fluid and the layers fill up to 98% of it. With more it depends on the scene. The results are the same, bit by bit. It is slower with 16 threads
  here, two in each core. In grids that don't fit it is up to 35% slower than streaming
- With both, 8 threads, ms per step, before -> now. The table above is older, `obstacles` has layers since then.
  At 896: obstacles 0.548 -> 0.437, heart 0.222 -> 0.135, periodic 0.357 -> 0.226. At 1024: 0.70 -> 0.67,
  0.29 -> 0.18, 0.43 -> 0.36. At 2048, only the pages: obstacles 2.33 -> 2.16. In the program with `obstacles` at 2048: 58% -> 61% of the speed
- Tried and rejected on 2026-12-30: rows of u and v interleaved (no gain), fields in 16 bits with a scale for each 16 cells
  (error under 1e-4, but the conversion takes most of the gain), and computing only where there are waves (in
  all the scenes almost everything has them after 2 units of time)
- Limits measured again on 2026-12-30 with a full box and closed edges, ms per step, program and limit: 512: 0.086 and 0.056, 896: 0.26
  and 0.17, 1024: 0.48 and 0.24, 2048: 1.85 and 1.5, 4096: 9.0 and 5.7. Up to 1024 the limit is the vector loop alone, and in
  the big ones moving the fields once every two steps, at 22 to 24 GB/s. They replace the next ones
- At 2048 and speed 0.1 the program reports 100% but some frames last two refreshes of the screen: from 45 to 58 fps with
  `obstacles` in full screen, very variable. The steps, the copy to the vertices and the graphics card, that shares the memory, hardly fit in 16.7 ms.
  A step alone costs almost as much as a pass of two, so after whole passes it waits for the next frame: about 2 fps more, less than
  the noise. Limiting the steps after a late frame was worse. `frame_times.sh` doesn't show this, it doesn't wait for the screen
- Measured limits: about 2.8 GHz with all the cores and 25 GB/s reading and writing. One step per
  pass can't take less than 0.66 ms at 1024 and 2.6 at 2048
- Three steps per pass, in a prototype: 8% less at 1024 and 4096, 5% more at 2048. Not done
- Bands are divided by the span of each row, from its first to its last cell with fluid: solid cells
  between others take almost as long as them. Counting only the fluid, threads took from 644 to
  913 us per pass at 1024
- The vector loops alone, in a synthetic copy, take 0.050 ms at 512 and 0.011 at 256
- No measurable gain: fused multiply-add, streaming 32 bytes at a time, aligned rows, narrower
  blocks of columns that fit in the L1. Differences under 5% need more than 10 alternated runs

While paused the program doesn't use the processor or the graphics card (before, 9.4% of the
processor at 2048). The amplitudes are only written when the simulation changes
(`outdated_frame_count` in `src/main.cpp`), and when nothing moves it waits for input
(`interfaceWaitForChange`). Anything new that moves by itself while paused has to set `is_moving`
of `Interface`, or it stops 0.25 s after the last input. The tools don't wait, except with `WAITS=1`.

## Simulation in the graphics card

"Device" in the panel, or `--device automatic|processor|graphics`. **The processor is the default** until the user has tried the other one for a
while. In `src/gpu_simulation.cpp`, `src/gpu_tables.cpp` and `shaders/simulation_*.comp`, whose variants are in `tools/compile_shaders.sh`.

- It can start from any moment of the simulation of the processor and go back to it, so changing the device doesn't restart the scene
- It does all the scenes but the ones with charges or shapes that move, only with one cell per vertex and from 64 cells per side. It only shows
  the wave: dragging, probes, averages, profile and flow move the simulation to the processor when they are asked for, until the next restart
- **When something new changes how the waves are computed, `gpuBuildTables` has to return false for the scenes that use it** until the shaders
  have it. Without that the graphics card ignores it and shows wrong waves without saying it. Add a scene that uses it too, and what
  `can_be_done` in `src/gpu_tests.cpp` expects, so that the tests cover it. What is only measured or shown goes in `needs_processor` of `src/main.cpp`
- "Automatic" also goes to the processor if the graphics card is clearly slower (`gpuSimulationIsSlow`). "Graphics card" never does it for that
- The program uses 16 bits for the fields, and 32 when it is compiled with double
- Without the limits that the shaders need (`gpuSimulationInitialize`) the option is not shown, and without memory the processor does it
- `build/gpu_tests_release` compares it with the processor in all the scenes and with other edges, starting in the middle and going back, without a
  window. If there is no graphics device it says that nothing was tested. `--time CELLS [SCENES]` measures the ms per step of both
- `tools/compare_devices.sh` compares the pixels
- Dedicated cards have not been tested. The processor writes the tables and the vertices directly in the memory of the card, and to be fast there they may need copies

How it got here, and why it is like this. The first versions, with other tile sizes and formats, are in `prototypes/gpu` of commit 54a9759:

- Memory of this one (shared with the processor): reads 39 GB/s, writes 12, both 21.5 with two grids. One dispatch for each stage
  would be about 17 ms per step at 2048, so each group does several steps of a tile in its shared memory
- Tiles of 64 x 64 cells with their border, 16 KB of shared memory. Each invocation has 4 x 4 cells, and only shares u. From 72 up it is slower
- Tiles without fluid are skipped, and the ones with boundaries have another shader. Those take about 3 times as long, 6 with slopes
- Relative difference with the processor after 240 steps at 512, in 8 scenes: u 1e-6 to 3e-6. With 16 bits 2e-5 to 4e-5, and 6e-4 in v
- Keeping the coefficients of the boundary cells in registers is not faster than reading them in every stage, and slower with slopes

ms per step at 2048 with nothing else running, without the absorbing edges, beams and motions of the scenes. 32 bits do 3 steps per pass and 16 bits do 2:

| Scene | Processor | 32 bits | 16 bits |
|---|---|---|---|
| box | 1.8 | 1.13 | 0.84 |
| heart | 1.05 | 0.81 | 0.64 |
| obstacles | 1.75 | 1.21 | 0.91 |
| lens | 1.7 | 1.36 | 1.00 |
| brewster (slopes) | 1.75 | 1.49 | 1.09 |
| grating | 1.7 | 1.33 | 0.95 |
| crystal | 1.85 | 1.73 | 1.30 |

At 1024 it goes from 0.75 to 1.5 times the speed of the processor with 32 bits.

### In the program

The commands go before the drawing ones of each frame (`record_start` of the renderer), and
`shaders/simulation_vertices.comp` writes the amplitudes. How many steps fit in a frame comes from the times of the previous ones.

The next numbers are from before the absorbing edges, that were closed. At 2048 in full screen with vsync, 60 Hz, `obstacles`. Frames per second and percentage of the requested speed:

| | Processor | 32 bits | 16 bits |
|---|---|---|---|
| speed 0.3, 2D | 43, 72% | 60, 79% | 60, 100% |
| speed 0.3, 3D | 46, 73% | 60, 79% | 60, 100% |
| speed 0.1, 2D and 3D | 60, 100% | 60, 100% | 60, 100% |

At 0.3 in 3D, processor against 16 bits: `heart` 52 fps 99% / 60 100%, `lens` 47 90% / 60 100%, `crystal` 45 87% / 60 100%.
A step takes the same as alone, 1.2 and 0.9 ms. The last pass of each frame writes the vertices, 0.9 ms more, and with `simulation_vertices.comp`, that
is only for the frames without steps, 3.2. The rest of the frame is 4 ms in 2D and 6 in 3D.

With the absorbing edges, 3D at speed 0.3, processor against 16 bits: `obstacles` 43 fps 53% / 60 73%, `lens` 43 61% / 60 85%, `crystal` 42 52% / 60 28%,
`brewster` 43 61% / 60 56%. `laser` 41 57% / 60 56%, `focus` 43 58% / 60 56%, `beats` 43 53% / 60 73%, `periodic` 45 79% / 60 100%.
With 32 bits `obstacles` has 60 37%. ms per step alone: `obstacles` 1.25 (processor 2.1, 32 bits 1.62), `crystal` 2.5 (2.6, 3.2).

- The 12 cells of a layer are 3 blocks, so the grid of the shaders has the layers too, and the values that they add to the fluxes are in other buffers
- The tiles with layers of a single medium without walls have their own shader (`LAYERS` 1). The general one (2) takes all the registers and is 3 or 4 times slower
- Nothing comes from the end of a layer, and next to a layer the cells of a closed edge don't use mirror images: those would need the ones of the layer
- The tiles are centered, or with 16 bits the ones that touch the edges are 255 instead of 172
- The cells that a beam pushes are in a list for each block, that only the shaders with boundaries read. A wide beam is slow: the one of `crystal`
  has 14 MB, and without it a step would take 1.6 ms instead of 2.5. A shader only for beams and reading them once per pass were not faster
- "Automatic" compares with the time of the processor, measured when it starts: 0.17 s in big grids, because with the governor `powersave` the
  cores need 0.13 to go at full speed and before it a step seems to take 4 ms instead of 2.6. Starting at 2048 takes 0.27 s, after the 0.4 of the simulation.
  There `crystal` goes to the processor, and `obstacles`, `laser` and `grating` stay
- With periodic edges the border of a tile is read from the other side, so the grid has to be bigger than a tile
- `RADV_DEBUG=shaderstats,nocache` shows registers and instructions of each shader

**The buffers have to be in the memory of the graphics device**, 1 GB here that is shared with the browser and the rest. When they don't fit
the driver moves them to the one of the system without saying it, and a step goes from 1.2 to 3.0 (one of the fields) or 4.4 ms
(both), also when it is asked for explicitly, cached or not. `drm-memory-gtt` in `/proc/PID/fdinfo` shows it.
So the start measures the processor with the same scene, and `gpuSimulationIsSlow` compares: if the steps and vertices take longer than there,
or a lot fewer steps fit in a frame, the processor continues from the same time until the next restart, with a notice in the panel. It takes
20 to 40 ms. `crystal` with 32 bits moves too, with its buffers in the right place. It was tested asking for memory of the system, not filling the one of the device.

## Where things are

- `src/interface.cpp`: panels, editor, shortcuts, files. `interfaceUpdate` is one long function.
- `src/scene.cpp`, `src/scene_file.cpp`: shapes and their transformations, file format
- `src/cut_cells.cpp`, `src/simulation.cpp`: preparation (multithreaded) and time steps
- `src/renderer.cpp`, `shaders/`: mesh in blocks of 64 x 64 with levels of detail;
  ambient occlusion in `occlusion_heights.comp` and then `occlusion.comp`
- `src/tests.cpp`: exact solutions, same result with any number of threads, stability

Results must be identical with any number of threads; the tests check it.

## Check scripts, in `tools`

- `editor_checks.sh`: the editor with scripted mouse and keyboard, 407 checks. Some 30 of moving shapes fail while they are disabled
- `screenshot.sh NAME [options]`: image of the window with the interface
- `frame_times.sh [COMMIT]`: time of each part of a frame at 1024 and 2048, 2D and 3D
- `compare_images.sh COMMIT`: same moments drawn by a commit and by the current source
- `bench_simulation.sh [COMMIT]`: preparation and steps, and hashes of the results
- `image_checks.sh`: the PNG writer against zlib

They work on a copy of the current source, edited by `instrument.py`. If a change in
the program makes it fail to find a piece of code, that is where to update it.

They need Weston, which they get with nix if it is not installed (or set `WESTON`).
Vulkan validation is only active if its layers are found (`VK_ADD_LAYER_PATH`). They are not installed in the system, `nix build nixpkgs#vulkan-validation-layers
--no-link --print-out-paths` gives a directory and the variable is its `share/vulkan/explicit_layer.d`. The synchronization is only checked with a file `vk_layer_settings.txt`
in the directory of `VK_LAYER_SETTINGS_PATH` that has `khronos_validation.validate_sync = true` and `khronos_validation.syncval_shader_accesses_heuristic = true`.
Benchmarks need the computer to be free of other work.
