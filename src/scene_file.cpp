#include "scene_file.h"
#include "base.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static const char* const BOUNDARY_TYPE_KEYWORDS[] = {"dirichlet", "neumann", "absorbing", "periodic"}; // indexed by BoundaryType
static const char* const SHAPE_TYPE_KEYWORDS[] = {"obstacle", "container", "lens"};                           // indexed by ShapeType
static const char* const SHAPE_FORM_KEYWORDS[] = {"", "rectangle", "circle", "mirror", "biconvex", "grating"}; // by ShapeForm
static const char* const PATTERN_KEYWORDS[] = {"grid", "triangular", "honeycomb", "kagome"}; // indexed by RepeaterPattern

// The numbers of a curve are its parameters and then, if it has one, its range
struct CurveFormat {
    const char* keyword;
    int parameter_count;
    bool has_range, range_is_optional;
};
static const CurveFormat CURVE_FORMATS[] = { // indexed by CurveType
    {"line", 4, false, false}, {"quadratic", 6, false, false}, {"cubic", 8, false, false},
    {"ellipse", 5, true, true}, {"parabola", 4, true, false},
};

static const char* const FORMAT_COMMENT = "# The format is described in src/scene_file.h";

bool sceneFileLoad(Scene* scene, const char* path, MemoryArena* scratch, char* error, size_t error_size) {
    const size_t scratch_start = scratch->used;
    const long max_file_size = 4 * 1024 * 1024;
    char* text = nullptr;

    // Read the whole file
    {
        FILE* file = fopen(path, "rb");
        if (!file) {
            snprintf(error, error_size, "%s: %s", path, strerror(errno));
            return false;
        }
        text = (char*)memoryArenaPush(scratch, max_file_size + 1, 1);
        size_t size = fread(text, 1, max_file_size + 1, file);
        bool failed = ferror(file) || size > (size_t)max_file_size;
        fclose(file);
        if (failed) {
            snprintf(error, error_size, "%s: it can't be read or is too big", path);
            scratch->used = scratch_start;
            return false;
        }
        text[size] = '\0';
    }

    Scene* loaded = memoryArenaPushArray<Scene>(scratch, 1);
    loaded->wave_speed = 1.0;
    char message[256] = "";
    bool has_edges = false;
    Repeater* repeater = nullptr; // of the last pulse or shape
    Motion* motion = nullptr;     // of the last charge or shape
    int line_number = 0;
    char* line = text;
    while (line && !message[0]) {
        line_number++;
        char* next_line = strchr(line, '\n');
        if (next_line) *next_line++ = '\0';
        char* comment = strchr(line, '#');
        if (comment) *comment = '\0';

        char* words[16];
        int word_count = 0;
        char* position = line;
        while (true) {
            position += strspn(position, " \t\r");
            if (!*position) break;
            if (word_count == (int)ARRAY_COUNT(words)) {
                snprintf(message, sizeof(message), "the line has too many words");
                break;
            }
            words[word_count++] = position;
            position += strcspn(position, " \t\r");
            if (*position) *position++ = '\0';
        }
        line = next_line;
        if (word_count == 0 || message[0]) continue;

        const char* keyword = words[0];
        int curve_type = -1;
        for (int i = 0; i < (int)ARRAY_COUNT(CURVE_FORMATS); i++) {
            if (strcmp(keyword, CURVE_FORMATS[i].keyword) == 0) curve_type = i;
        }

        // Which words are numbers, and which names of boundaries
        int first_number = word_count, min_numbers = 0, max_numbers = 0;
        int first_name = 1, name_count = 0;
        if (curve_type >= 0) {
            const CurveFormat* format = &CURVE_FORMATS[curve_type];
            name_count = 1;
            first_number = 2;
            max_numbers = format->parameter_count + (format->has_range ? 2 : 0);
            min_numbers = format->range_is_optional ? format->parameter_count : max_numbers;
        } else if (strcmp(keyword, "wave_speed") == 0 || strcmp(keyword, "damping") == 0 || strcmp(keyword, "collision_core") == 0 || strcmp(keyword, "rotated") == 0 || strcmp(keyword, "speed") == 0 || strcmp(keyword, "slope") == 0 || strcmp(keyword, "conductivity") == 0) {
            first_number = 1;
            min_numbers = max_numbers = 1;
        } else if (strcmp(keyword, "electromotive") == 0) {
            first_number = 1;
            min_numbers = 2;
            max_numbers = 5;
        } else if (strcmp(keyword, "relativistic") == 0 || strcmp(keyword, "unscreened") == 0) {
            first_number = 1;
        } else if (strcmp(keyword, "repeat") == 0) {
            first_number = 1;
            min_numbers = max_numbers = 3;
        } else if (strcmp(keyword, "moves") == 0) {
            first_number = 1;
            min_numbers = 2;
            max_numbers = 3;
        } else if (strcmp(keyword, "turns") == 0) {
            first_number = 1;
            min_numbers = 1;
            max_numbers = 3;
        } else if (strcmp(keyword, "floats") == 0 || strcmp(keyword, "dynamic") == 0) {
            first_number = 1;
            min_numbers = max_numbers = 1;
        } else if (strcmp(keyword, "rows") == 0) {
            first_number = 2;
            min_numbers = max_numbers = 3;
        } else if (strcmp(keyword, "switch") == 0) {
            first_number = 2;
            max_numbers = 1;
        } else if (strcmp(keyword, "disorder") == 0) {
            first_number = 1;
            min_numbers = max_numbers = 2;
        } else if (strcmp(keyword, "pulse") == 0 || strcmp(keyword, "charge") == 0) {
            first_number = 1;
            min_numbers = max_numbers = 4;
        } else if (strcmp(keyword, "beam") == 0) {
            first_number = 1;
            min_numbers = 6;
            max_numbers = 7;
        } else if (strcmp(keyword, "boundary") == 0) {
            first_number = 3;
            max_numbers = 4;
        } else if (strcmp(keyword, "edges") == 0) {
            name_count = 4;
            first_number = 5;
        } else if (strcmp(keyword, "shape") == 0) {
            first_number = word_count == 3 ? 3 : 2;
        } else {
            snprintf(message, sizeof(message), "unknown statement '%.60s'", keyword);
            continue;
        }

        int number_count = word_count - first_number;
        bool is_optional_group = number_count == min_numbers || number_count == max_numbers;
        if (number_count < 0 || !is_optional_group) {
            if (min_numbers == max_numbers) {
                snprintf(message, sizeof(message), "'%s' needs %d values, but there are %d", keyword, first_number - 1 + max_numbers, word_count - 1);
            } else {
                snprintf(message, sizeof(message), "'%s' needs %d or %d values, but there are %d", keyword, first_number - 1 + min_numbers,
                         first_number - 1 + max_numbers, word_count - 1);
            }
            continue;
        }
        double numbers[16] = {};
        for (int i = 0; i < number_count && !message[0]; i++) {
            char* end;
            numbers[i] = strtod(words[first_number + i], &end);
            if (*end || !isfinite(numbers[i])) snprintf(message, sizeof(message), "'%.60s' is not a number", words[first_number + i]);
        }
        int boundaries[4] = {};
        for (int i = 0; i < name_count && !message[0]; i++) {
            boundaries[i] = -1;
            for (int j = 0; j < loaded->boundary_condition_count; j++) {
                if (strcmp(loaded->boundary_conditions[j].name, words[first_name + i]) == 0) boundaries[i] = j;
            }
            if (boundaries[i] < 0) snprintf(message, sizeof(message), "there is no boundary called '%.60s' before this line", words[first_name + i]);
        }
        if (message[0]) continue;

        if (curve_type >= 0) {
            const CurveFormat* format = &CURVE_FORMATS[curve_type];
            if (loaded->shape_count == 0) {
                snprintf(message, sizeof(message), "curves must come after a 'shape'");
            } else if (loaded->curve_count == MAX_CURVES) {
                snprintf(message, sizeof(message), "there are more than %d curves", MAX_CURVES);
            } else {
                Curve curve = {};
                curve.type = (CurveType)curve_type;
                memcpy(curve.parameters, numbers, format->parameter_count * sizeof(double));
                curve.t_start = 0.0;
                curve.t_end = format->has_range ? 360.0 : 1.0;
                if (format->has_range && number_count == max_numbers) {
                    curve.t_start = numbers[format->parameter_count];
                    curve.t_end = numbers[format->parameter_count + 1];
                }
                sceneAddCurve(loaded, boundaries[0], curve);
            }
        } else if (strcmp(keyword, "wave_speed") == 0) {
            loaded->wave_speed = numbers[0];
        } else if (strcmp(keyword, "speed") == 0) {
            if (loaded->shape_count == 0 || loaded->shapes[loaded->shape_count - 1].type != SHAPE_LENS) snprintf(message, sizeof(message), "'speed' must come after a lens");
            else loaded->shapes[loaded->shape_count - 1].wave_speed = numbers[0];
        } else if (strcmp(keyword, "slope") == 0) {
            if (loaded->shape_count == 0 || loaded->shapes[loaded->shape_count - 1].type != SHAPE_LENS) snprintf(message, sizeof(message), "'slope' must come after a lens");
            else loaded->shapes[loaded->shape_count - 1].slope_ratio = numbers[0];
        } else if (strcmp(keyword, "conductivity") == 0) {
            if (loaded->shape_count == 0 || loaded->shapes[loaded->shape_count - 1].type != SHAPE_LENS) snprintf(message, sizeof(message), "'conductivity' must come after a lens");
            else loaded->shapes[loaded->shape_count - 1].conductivity = numbers[0];
        } else if (strcmp(keyword, "electromotive") == 0) {
            if (loaded->shape_count == 0 || loaded->shapes[loaded->shape_count - 1].type != SHAPE_LENS) snprintf(message, sizeof(message), "'electromotive' must come after a lens");
            else {
                Shape* shape = &loaded->shapes[loaded->shape_count - 1];
                shape->electromotive_field = numbers[0];
                shape->electromotive_direction = numbers[1];
                shape->electromotive_frequency = number_count > 2 ? numbers[2] : 0.0;
                shape->electromotive_phase = number_count > 3 ? numbers[3] : 0.0;
                shape->electromotive_rise_time = number_count > 4 ? numbers[4] : 0.0;
            }
        } else if (strcmp(keyword, "switch") == 0) {
            if (loaded->shape_count == 0 || loaded->shapes[loaded->shape_count - 1].type != SHAPE_LENS) snprintf(message, sizeof(message), "'switch' must come after a lens");
            else if (word_count < 2 || (strcmp(words[1], "closed") != 0 && strcmp(words[1], "open") != 0)) snprintf(message, sizeof(message), "'switch' needs how it starts, closed or open");
            else {
                Shape* shape = &loaded->shapes[loaded->shape_count - 1];
                shape->is_switch = 1;
                shape->starts_open = strcmp(words[1], "open") == 0;
                shape->switch_time = number_count > 0 ? numbers[0] : 0.0;
            }
        } else if (strcmp(keyword, "rotated") == 0) {
            if (loaded->shape_count == 0) snprintf(message, sizeof(message), "'rotated' must come after a shape");
            else loaded->shapes[loaded->shape_count - 1].rotation = numbers[0];
        } else if (strcmp(keyword, "moves") == 0 || strcmp(keyword, "turns") == 0 || strcmp(keyword, "floats") == 0 || strcmp(keyword, "dynamic") == 0) {
            if (!motion) snprintf(message, sizeof(message), "'%s' must come after a shape or a charge", keyword);
            else if (strcmp(keyword, "moves") == 0) {
                motion->velocity = {numbers[0], numbers[1]};
                motion->angular_frequency = numbers[2];
            } else if (strcmp(keyword, "floats") == 0) {
                motion->free_density = numbers[0];
            } else if (strcmp(keyword, "dynamic") == 0) {
                if (loaded->pulse_count == 0 || motion != &loaded->pulses[loaded->pulse_count - 1].motion) snprintf(message, sizeof(message), "'dynamic' must come after a charge");
                else motion->free_mass = numbers[0];
            } else {
                motion->angular_velocity = numbers[0];
                motion->center_offset = {numbers[1], numbers[2]};
            }
        } else if (strcmp(keyword, "damping") == 0) {
            loaded->damping = numbers[0];
        } else if (strcmp(keyword, "collision_core") == 0) {
            loaded->collision_core = numbers[0];
        } else if (strcmp(keyword, "relativistic") == 0) {
            loaded->charges_are_relativistic = 1;
        } else if (strcmp(keyword, "unscreened") == 0) {
            loaded->conductors_start_unscreened = 1;
        } else if (strcmp(keyword, "pulse") == 0 || strcmp(keyword, "beam") == 0 || strcmp(keyword, "charge") == 0) {
            const bool is_beam = strcmp(keyword, "beam") == 0;
            if (loaded->pulse_count == MAX_PULSES) snprintf(message, sizeof(message), "there are more than %d pulses, beams and charges", MAX_PULSES);
            else if (is_beam && !(numbers[5] > 0.0)) snprintf(message, sizeof(message), "a beam needs a positive frequency");
            else if (is_beam) sceneAddBeam(loaded, {numbers[0], numbers[1]}, numbers[2], numbers[3], numbers[4], numbers[5]);
            else sceneAddPulse(loaded, {numbers[0], numbers[1]}, numbers[2], numbers[3]);
            if (!message[0] && is_beam) loaded->pulses[loaded->pulse_count - 1].focus_distance = numbers[6];
            if (!message[0]) {
                Pulse* pulse = &loaded->pulses[loaded->pulse_count - 1];
                pulse->is_charge = strcmp(keyword, "charge") == 0;
                repeater = &pulse->repeater;
                motion = pulse->is_charge ? &pulse->motion : nullptr;
            }
        } else if (strcmp(keyword, "repeat") == 0) {
            if (!repeater) snprintf(message, sizeof(message), "'repeat' must come after a pulse or a shape");
            else if (!(numbers[0] >= 1.0 && numbers[0] <= MAX_COPIES) || numbers[0] != floor(numbers[0])) snprintf(message, sizeof(message), "there can be from 1 to %d copies", MAX_COPIES);
            else *repeater = {{numbers[1], numbers[2]}, (int64_t)numbers[0]};
        } else if (strcmp(keyword, "rows") == 0) {
            int pattern = -1;
            for (int i = 0; i < (int)ARRAY_COUNT(PATTERN_KEYWORDS); i++) {
                if (strcmp(words[1], PATTERN_KEYWORDS[i]) == 0) pattern = i;
            }
            if (!repeater || repeater->count < 2) snprintf(message, sizeof(message), "'rows' must come after a 'repeat' with several copies");
            else if (pattern < 0) snprintf(message, sizeof(message), "'%.60s' is not a pattern", words[1]);
            else if (!(numbers[0] >= 2.0 && numbers[0] <= MAX_COPIES) || numbers[0] != floor(numbers[0])) snprintf(message, sizeof(message), "there can be from 2 to %d rows", MAX_COPIES);
            else {
                repeater->row_step = {numbers[1], numbers[2]};
                repeater->row_count = (int64_t)numbers[0];
                repeater->pattern = pattern;
            }
        } else if (strcmp(keyword, "disorder") == 0) {
            if (!repeater || repeater->count < 2) snprintf(message, sizeof(message), "'disorder' must come after a 'repeat' with several copies");
            else if (!(fabs(numbers[1]) <= 1e9) || numbers[1] != floor(numbers[1])) snprintf(message, sizeof(message), "the seed must be a whole number");
            else {
                repeater->disorder = numbers[0];
                repeater->seed = (int64_t)numbers[1];
            }
        } else if (strcmp(keyword, "edges") == 0) {
            memcpy(loaded->edge_conditions, boundaries, sizeof(boundaries));
            has_edges = true;
        } else if (strcmp(keyword, "boundary") == 0) {
            int type = -1;
            for (int i = 0; i < (int)ARRAY_COUNT(BOUNDARY_TYPE_KEYWORDS); i++) {
                if (strcmp(words[2], BOUNDARY_TYPE_KEYWORDS[i]) == 0) type = i;
            }
            bool is_repeated = false;
            for (int i = 0; i < loaded->boundary_condition_count; i++) {
                if (strcmp(loaded->boundary_conditions[i].name, words[1]) == 0) is_repeated = true;
            }
            BoundaryCondition condition = {(BoundaryType)type, numbers[0], numbers[1], numbers[2], numbers[3], {}};
            if (type < 0) {
                snprintf(message, sizeof(message), "'%.60s' is not a type of boundary", words[2]);
            } else if (is_repeated) {
                snprintf(message, sizeof(message), "there are two boundaries called '%.60s'", words[1]);
            } else if (strlen(words[1]) >= sizeof(condition.name)) {
                snprintf(message, sizeof(message), "names can't have more than %d characters", (int)sizeof(condition.name) - 1);
            } else if (loaded->boundary_condition_count == MAX_BOUNDARY_CONDITIONS) {
                snprintf(message, sizeof(message), "there are more than %d boundaries", MAX_BOUNDARY_CONDITIONS);
            } else {
                strcpy(condition.name, words[1]);
                sceneAddBoundaryCondition(loaded, condition);
            }
        } else if (strcmp(keyword, "shape") == 0) {
            int type = -1;
            for (int i = 0; i < (int)ARRAY_COUNT(SHAPE_TYPE_KEYWORDS); i++) {
                if (strcmp(words[1], SHAPE_TYPE_KEYWORDS[i]) == 0) type = i;
            }
            int form = FORM_FREE;
            for (int i = FORM_RECTANGLE; i < (int)ARRAY_COUNT(SHAPE_FORM_KEYWORDS) && word_count == 3; i++) {
                if (strcmp(words[2], SHAPE_FORM_KEYWORDS[i]) == 0) form = i;
            }
            if (type < 0) snprintf(message, sizeof(message), "'%.60s' is not a type of shape", words[1]);
            else if (word_count == 3 && form == FORM_FREE) snprintf(message, sizeof(message), "'%.60s' is not a form of shape", words[2]);
            else if (loaded->shape_count == MAX_SHAPES) snprintf(message, sizeof(message), "there are more than %d shapes", MAX_SHAPES);
            else sceneBeginShape(loaded, (ShapeType)type);
            if (!message[0]) {
                loaded->shapes[loaded->shape_count - 1].form = (ShapeForm)form;
                repeater = &loaded->shapes[loaded->shape_count - 1].repeater;
                motion = &loaded->shapes[loaded->shape_count - 1].motion;
            }
        }
    }

    bool is_valid = false;
    if (message[0]) {
        snprintf(error, error_size, "line %d: %s", line_number, message);
    } else if (!has_edges) {
        snprintf(error, error_size, "the 'edges' statement is missing");
    } else {
        is_valid = sceneValidate(loaded, error, error_size);
    }
    if (is_valid) memcpy(scene, loaded, sizeof(Scene));
    scratch->used = scratch_start;
    return is_valid;
}

// Shortest text that is read back as the same number
static void writeNumber(FILE* file, double number) {
    char text[40];
    for (int precision = 6; precision <= 17; precision++) {
        snprintf(text, sizeof(text), "%.*g", precision, number);
        if (strtod(text, nullptr) == number) break;
    }
    fprintf(file, " %s", text);
}

static void writeRepeater(FILE* file, const char* indentation, const Repeater* repeater) {
    if (repeater->count <= 1) return;
    fprintf(file, "%srepeat %d", indentation, (int)repeater->count);
    writeNumber(file, repeater->step.x);
    writeNumber(file, repeater->step.y);
    fputc('\n', file);
    if (repeater->row_count > 1) {
        fprintf(file, "%srows %s %d", indentation, PATTERN_KEYWORDS[repeater->pattern], (int)repeater->row_count);
        writeNumber(file, repeater->row_step.x);
        writeNumber(file, repeater->row_step.y);
        fputc('\n', file);
    }
    if (repeater->disorder > 0.0) {
        fprintf(file, "%sdisorder", indentation);
        writeNumber(file, repeater->disorder);
        fprintf(file, " %lld\n", (long long)repeater->seed);
    }
}

static void writeMotion(FILE* file, const char* indentation, const Motion* motion) {
    if (motion->velocity.x != 0.0 || motion->velocity.y != 0.0) {
        fprintf(file, "%smoves", indentation);
        writeNumber(file, motion->velocity.x);
        writeNumber(file, motion->velocity.y);
        if (motion->angular_frequency > 0.0) writeNumber(file, motion->angular_frequency);
        fputc('\n', file);
    }
    if (motion->free_density > 0.0) {
        fprintf(file, "%sfloats", indentation);
        writeNumber(file, motion->free_density);
        fputc('\n', file);
    }
    if (motion->free_mass > 0.0) {
        fprintf(file, "%sdynamic", indentation);
        writeNumber(file, motion->free_mass);
        fputc('\n', file);
    }
    if (motion->angular_velocity != 0.0) {
        fprintf(file, "%sturns", indentation);
        writeNumber(file, motion->angular_velocity);
        if (motion->center_offset.x != 0.0 || motion->center_offset.y != 0.0) {
            writeNumber(file, motion->center_offset.x);
            writeNumber(file, motion->center_offset.y);
        }
        fputc('\n', file);
    }
}

bool sceneFileSave(const Scene* scene, const char* path, char* error, size_t error_size) {
    if (!sceneValidate(scene, error, error_size)) return false;
    for (int i = 0; i < scene->curve_count; i++) {
        if (scene->curves[i].type != CURVE_CUSTOM) continue;
        snprintf(error, error_size, "curves defined in the code can't be saved");
        return false;
    }

    // Write to another file first, an error can't damage the previous version
    char temporary_path[MAX_PATH_LENGTH + 8];
    snprintf(temporary_path, sizeof(temporary_path), "%s.tmp", path);
    FILE* file = fopen(temporary_path, "wb");
    if (!file) {
        snprintf(error, error_size, "%s: %s", path, strerror(errno));
        return false;
    }

    // The description that the file already has
    if (FILE* previous = fopen(path, "rb")) {
        char part[256];
        bool is_start = true, is_format = false; // of a line, that can have several parts
        while (fgets(part, sizeof(part), previous) && (!is_start || part[0] == '#')) {
            if (is_start) is_format = strncmp(part, FORMAT_COMMENT, strlen(FORMAT_COMMENT)) == 0;
            if (!is_format) fputs(part, file);
            is_start = part[strlen(part) - 1] == '\n';
        }
        if (!is_start && !is_format) fputc('\n', file);
        fclose(previous);
    }
    fprintf(file, "%s\nwave_speed", FORMAT_COMMENT);
    writeNumber(file, scene->wave_speed);
    fputs("\ndamping", file);
    writeNumber(file, scene->damping);
    if (scene->charges_are_relativistic) fputs("\nrelativistic", file);
    if (scene->conductors_start_unscreened) fputs("\nunscreened", file);
    if (scene->collision_core != 0.0 && scene->collision_core != 1.0) {
        fputs("\ncollision_core", file);
        writeNumber(file, scene->collision_core);
    }
    fputs("\n\n# boundary <name> <type> [offset amplitude angular_frequency phase]\n", file);
    for (int i = 0; i < scene->boundary_condition_count; i++) {
        const BoundaryCondition* condition = &scene->boundary_conditions[i];
        fprintf(file, "boundary %s %s", condition->name, BOUNDARY_TYPE_KEYWORDS[condition->type]);
        const double values[4] = {condition->offset, condition->amplitude, condition->angular_frequency, condition->phase};
        if (values[0] != 0.0 || values[1] != 0.0 || values[2] != 0.0 || values[3] != 0.0) {
            for (double value : values) writeNumber(file, value);
        }
        fputc('\n', file);
    }
    fputs("\n# edges <left> <right> <bottom> <top>\nedges", file);
    for (int edge : scene->edge_conditions) fprintf(file, " %s", scene->boundary_conditions[edge].name);
    fputc('\n', file);
    if (scene->pulse_count > 0) fputs("\n# pulse <x> <y> <radius> <height>\n# beam <x> <y> <radius> <height> <direction> <angular_frequency> [focus_distance]\n# charge <x> <y> <radius> <charge>\n", file);
    for (int i = 0; i < scene->pulse_count; i++) {
        const Pulse* pulse = &scene->pulses[i];
        const bool is_beam = pulse->angular_frequency > 0.0;
        const double values[7] = {pulse->center.x, pulse->center.y, pulse->radius, pulse->height, pulse->direction, pulse->angular_frequency, pulse->focus_distance};
        fputs(pulse->is_charge ? "charge" : is_beam ? "beam" : "pulse", file);
        for (int j = 0; j < (!is_beam ? 4 : pulse->focus_distance > 0.0 ? 7 : 6); j++) writeNumber(file, values[j]);
        fputc('\n', file);
        writeRepeater(file, "", &pulse->repeater);
        writeMotion(file, "", &pulse->motion);
    }
    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        fprintf(file, "\nshape %s%s%s\n", SHAPE_TYPE_KEYWORDS[shape->type], shape->form == FORM_FREE ? "" : " ", SHAPE_FORM_KEYWORDS[shape->form]);
        if (shape->type == SHAPE_LENS) {
            fputs("    speed", file);
            writeNumber(file, shape->wave_speed);
            fputc('\n', file);
            if (shape->slope_ratio != 1.0) {
                fputs("    slope", file);
                writeNumber(file, shape->slope_ratio);
                fputc('\n', file);
            }
            if (shape->conductivity != 0.0) {
                fputs("    conductivity", file);
                writeNumber(file, shape->conductivity);
                fputc('\n', file);
            }
            if (shape->electromotive_field != 0.0) {
                fputs("    electromotive", file);
                writeNumber(file, shape->electromotive_field);
                writeNumber(file, shape->electromotive_direction);
                if (shape->electromotive_frequency != 0.0 || shape->electromotive_phase != 0.0 || shape->electromotive_rise_time != 0.0) {
                    writeNumber(file, shape->electromotive_frequency);
                    writeNumber(file, shape->electromotive_phase);
                    writeNumber(file, shape->electromotive_rise_time);
                }
                fputc('\n', file);
            }
            if (shape->is_switch) {
                fputs(shape->starts_open ? "    switch open" : "    switch closed", file);
                if (shape->switch_time > 0.0) writeNumber(file, shape->switch_time);
                fputc('\n', file);
            }
        }
        writeRepeater(file, "    ", &shape->repeater);
        if (shape->rotation != 0.0) {
            fputs("    rotated", file);
            writeNumber(file, shape->rotation);
            fputc('\n', file);
        }
        writeMotion(file, "    ", &shape->motion);
        for (int j = 0; j < shape->curve_count; j++) {
            const Curve* curve = &scene->curves[shape->first_curve + j];
            const CurveFormat* format = &CURVE_FORMATS[curve->type];
            fprintf(file, "    %s %s", format->keyword, scene->boundary_conditions[curve->boundary_condition].name);
            for (int k = 0; k < format->parameter_count; k++) writeNumber(file, curve->parameters[k]);
            if (format->has_range && !(format->range_is_optional && curve->t_start == 0.0 && curve->t_end == 360.0)) {
                writeNumber(file, curve->t_start);
                writeNumber(file, curve->t_end);
            }
            fputc('\n', file);
        }
    }

    bool failed = ferror(file) != 0;
    failed = fclose(file) != 0 || failed;
    if (failed || rename(temporary_path, path) != 0) {
        snprintf(error, error_size, "%s: %s", path, strerror(errno));
        remove(temporary_path);
        return false;
    }
    return true;
}

void sceneDirectoryPath(char* path, size_t path_size) {
    char executable[MAX_PATH_LENGTH - 96];
    ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    executable[length > 0 ? length : 0] = '\0';
    // <project>/build/<executable> -> <project>/scenes
    for (int i = 0; i < 2; i++) {
        char* slash = strrchr(executable, '/');
        if (slash) *slash = '\0';
    }
    snprintf(path, path_size, "%s/scenes", executable);
}

static void readDescription(const char* path, char* description, size_t description_size) {
    description[0] = '\0';
    FILE* file = fopen(path, "rb");
    if (!file) return;
    char line[512];
    size_t length = 0;
    bool was_indented = false;
    while (fgets(line, sizeof(line), file) && line[0] == '#') {
        if (strncmp(line, FORMAT_COMMENT, strlen(FORMAT_COMMENT)) == 0) continue;
        char* text = line + 1;
        const size_t spaces = strspn(text, " \t");
        text += spaces;
        size_t text_length = strlen(text);
        while (text_length > 0 && isspace((unsigned char)text[text_length - 1])) text[--text_length] = '\0';
        const bool is_indented = spaces > 2;
        const char* const separator = length == 0 ? "" : text_length == 0 || is_indented || was_indented || description[length - 1] == '\n' ? "\n" : " ";
        const int written = snprintf(description + length, description_size - length, "%s%s%s", separator, is_indented ? "    " : "", text);
        length = length + written < description_size - 1 ? length + written : description_size - 1;
        was_indented = is_indented;
    }
    fclose(file);
}

void sceneDirectoryList(SceneFileList* list) {
    list->count = 0;
    char root[MAX_PATH_LENGTH - 80];
    sceneDirectoryPath(root, sizeof(root));
    // First its directories, and it is the last one
    char categories[64][64];
    int category_count = 0;
    DIR* directory = opendir(root);
    if (!directory) return;
    while (struct dirent* entry = readdir(directory)) {
        char path[MAX_PATH_LENGTH + 256];
        struct stat status;
        snprintf(path, sizeof(path), "%s/%s", root, entry->d_name);
        if (entry->d_name[0] == '.' || strlen(entry->d_name) >= sizeof(categories[0]) || category_count == (int)ARRAY_COUNT(categories) - 1) continue;
        if (stat(path, &status) == 0 && S_ISDIR(status.st_mode)) strcpy(categories[category_count++], entry->d_name);
    }
    closedir(directory);
    categories[category_count++][0] = '\0';
    for (int i = 0; i < category_count; i++) {
        char path[MAX_PATH_LENGTH + 256];
        snprintf(path, sizeof(path), "%s/%.63s", root, categories[i]);
        directory = opendir(path);
        if (!directory) continue;
        while (struct dirent* entry = readdir(directory)) {
            const char* extension = strrchr(entry->d_name, '.');
            if (!extension || extension == entry->d_name || strcmp(extension, ".scene") != 0) continue;
            const size_t length = (size_t)(extension - entry->d_name);
            if (length >= sizeof(list->entries[0].name) || list->count == MAX_LISTED_SCENES) continue;
            char name[64];
            memcpy(name, entry->d_name, length);
            name[length] = '\0';
            int j = list->count++;
            for (; j > 0; j--) {
                const SceneFileEntry* previous = &list->entries[j - 1];
                const bool has_category = categories[i][0], previous_has_category = previous->category[0];
                const int order = has_category != previous_has_category ? (has_category ? 1 : -1) : strcmp(previous->category, categories[i]);
                if (order < 0 || (order == 0 && strcmp(previous->name, name) < 0)) break;
                memcpy(&list->entries[j], previous, sizeof(SceneFileEntry));
            }
            strcpy(list->entries[j].category, categories[i]);
            strcpy(list->entries[j].name, name);
        }
        closedir(directory);
    }
    for (int i = 0; i < list->count; i++) {
        char path[MAX_PATH_LENGTH + 256];
        sceneEntryPath(&list->entries[i], path, sizeof(path));
        readDescription(path, list->entries[i].description, sizeof(list->entries[i].description));
    }
}

void sceneEntryPath(const SceneFileEntry* entry, char* path, size_t path_size) {
    char directory[MAX_PATH_LENGTH - 80];
    sceneDirectoryPath(directory, sizeof(directory));
    snprintf(path, path_size, "%.850s/%s%s%s.scene", directory, entry->category, entry->category[0] ? "/" : "", entry->name);
}

bool sceneDirectoryFind(const char* name, char* path, size_t path_size) {
    static SceneFileList list;
    sceneDirectoryList(&list);
    for (int i = 0; i < list.count; i++) {
        if (strcmp(list.entries[i].name, name) != 0) continue;
        sceneEntryPath(&list.entries[i], path, path_size);
        return true;
    }
    return false;
}
