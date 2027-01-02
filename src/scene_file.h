#pragma once

#include "memory_arena.h"
#include "scene.h"

// Text format, one statement per line. # starts a comment. Angles in degrees.
//
//   wave_speed <value>
//   damping <value>
//   relativistic                                         the dynamic charges can't reach the speed of light
//   unscreened                                           the charges of the conductors only start to move at the start, see conductors_start_unscreened in scene.h
//   collision_core <ratio>                               the dynamic charges collide as if their radius was this part of it
//   boundary <name> dirichlet|neumann|absorbing|periodic [offset amplitude angular_frequency phase]
//   edges <left> <right> <bottom> <top>                  names of boundaries
//   pulse <x> <y> <radius> <height>
//   beam <x> <y> <radius> <height> <direction> <angular_frequency> [focus_distance]   see Pulse in scene.h
//   charge <x> <y> <radius> <charge>                     an electric charge, see Pulse in scene.h. Followed by how it moves
//   repeat <copies> <step_x> <step_y>                    of the previous pulse, beam, charge or shape
//   rows grid|triangular|honeycomb|kagome <rows> <step_x> <step_y>   after "repeat", that is each row of it. See Repeater in scene.h
//   disorder <fraction> <seed>                           after "repeat"
//   rotated <degrees>                                    of the previous shape, for the editor. The curves already are
//   speed <value>                                        of the waves inside of the previous lens
//   slope <ratio>                                        inside divided by outside, in the boundary of the previous lens
//   conductivity <value>                                 of the previous lens, that is then a conductor. See Shape in scene.h
//   electromotive <field> <direction> [<angular_frequency> <phase> <rise_time>]   of the previous lens, after its conductivity: a battery. See Shape in scene.h
//   switch closed|open [<time>]                          of the previous lens, after its conductivity: how it starts, and when it changes by itself
//   moves <velocity_x> <velocity_y> [angular_frequency]  the previous shape or charge. With a frequency it goes back and forth, and this is its velocity at the start
//   floats <density>                                     the previous shape is pushed by the waves. Its velocity is the first one, and it can't turn
//   dynamic <mass>                                       the previous charge is pushed by the electric and magnetic fields. Its velocity is the first one, and it can't turn
//   turns <degrees_per_time> [<offset_x> <offset_y>]     the previous shape or charge, counterclockwise. The offset is from its center to the point it turns around
//   shape obstacle|container|lens [rectangle|circle|mirror|biconvex]   followed by its curves:
//     line      <boundary> <x0> <y0> <x1> <y1>
//     quadratic <boundary> <x0> <y0> ... <x2> <y2>       Bezier control points
//     cubic     <boundary> <x0> <y0> ... <x3> <y3>       Bezier control points
//     ellipse   <boundary> <center_x> <center_y> <radius_x> <radius_y> <rotation> [start_angle end_angle]
//     parabola  <boundary> <vertex_x> <vertex_y> <curvature> <rotation> <x_start> <x_end>
//
// Boundaries must appear before being used. Every curve of a shape has to start
// where the previous one ends, and the last one has to end where the first starts.
// Inside of an obstacle there is no wave, and outside of the containers neither.
// With "rectangle" they are four lines that the editor keeps as a rectangle, and
// with "circle" a whole ellipse with equal radii that it keeps as a circle. With
// "mirror", a symmetric parabola with positive curvature and the three lines of its back.
// With "biconvex", two equal circular arcs.
// The boundaries of the curves of a lens are not used. Without "speed", it is the
// one outside divided by 1.5, and without "slope" the slope is continuous. Where lenses overlap only the last one counts.

const int MAX_PATH_LENGTH = 1024;
const int MAX_LISTED_SCENES = 256;

struct SceneFileEntry {
    char category[64]; // directory inside of the one of the scenes. Empty for the ones that are not in any
    char name[64];     // without extension
    char description[1024];
};

// Sorted by category and name, the ones without category at the end
struct SceneFileList {
    SceneFileEntry entries[MAX_LISTED_SCENES];
    int count;
};

// The comments at the start of a file are its description. The lines of a paragraph are
// joined, except the ones with more space at their left. Saving over a file keeps them.
//
// On failure they return false and write a message to error. scene is only
// modified on success. scratch is restored.
bool sceneFileLoad(Scene* scene, const char* path, MemoryArena* scratch, char* error, size_t error_size);
bool sceneFileSave(const Scene* scene, const char* path, char* error, size_t error_size);

// The scenes directory of the project, found from the path of the executable.
void sceneDirectoryPath(char* path, size_t path_size);
void sceneDirectoryList(SceneFileList* list);
void sceneEntryPath(const SceneFileEntry* entry, char* path, size_t path_size);
// Finds a scene of the project by its name, in any category
bool sceneDirectoryFind(const char* name, char* path, size_t path_size);
