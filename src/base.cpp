#include "base.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

void fatalError(const char* format, ...) {
    va_list arguments;
    va_start(arguments, format);
    fputs("fatal error: ", stderr);
    vfprintf(stderr, format, arguments);
    fputc('\n', stderr);
    va_end(arguments);
    exit(1);
}
