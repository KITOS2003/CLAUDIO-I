#pragma once

#include <stddef.h>
#include <stdint.h>

#define ARRAY_COUNT(array) (sizeof(array) / sizeof((array)[0]))

// Prints the message to stderr and terminates the program.
[[noreturn]] void fatalError(const char* format, ...) __attribute__((format(printf, 1, 2)));
