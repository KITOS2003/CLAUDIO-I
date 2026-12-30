// Linear colors of the palettes, in the order of PALETTE_NAMES in src/interface.cpp. Each
// one has the color of the solid, and then the ones from the most negative amplitude to the
// most positive one, at the same distance. Also included by shaders/grid.vert, so this
// can only have commas and PALETTE_COLOR, and no comma after the last one.
#define PALETTE_COLOR_COUNT 6

// Blue and red
PALETTE_COLOR(0.10, 0.11, 0.12),
PALETTE_COLOR(0.01, 0.05, 0.28),
PALETTE_COLOR(0.12, 0.38, 0.75),
PALETTE_COLOR(0.88, 0.88, 0.86),
PALETTE_COLOR(0.86, 0.25, 0.10),
PALETTE_COLOR(0.28, 0.01, 0.02),
// Ice and fire
PALETTE_COLOR(0.10, 0.11, 0.13),
PALETTE_COLOR(0.55, 0.90, 1.00),
PALETTE_COLOR(0.02, 0.20, 0.80),
PALETTE_COLOR(0.006, 0.007, 0.011),
PALETTE_COLOR(0.80, 0.10, 0.02),
PALETTE_COLOR(1.00, 0.85, 0.35),
// Purple and green
PALETTE_COLOR(0.10, 0.11, 0.12),
PALETTE_COLOR(0.05, 0.005, 0.12),
PALETTE_COLOR(0.34, 0.14, 0.55),
PALETTE_COLOR(0.88, 0.88, 0.86),
PALETTE_COLOR(0.09, 0.42, 0.15),
PALETTE_COLOR(0.005, 0.08, 0.025),
// Gray
PALETTE_COLOR(0.03, 0.09, 0.20),
PALETTE_COLOR(0.00, 0.00, 0.00),
PALETTE_COLOR(0.05, 0.05, 0.05),
PALETTE_COLOR(0.21, 0.21, 0.21),
PALETTE_COLOR(0.52, 0.52, 0.52),
PALETTE_COLOR(1.00, 1.00, 1.00)
