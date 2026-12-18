#include <time.h>

enum {
    STARTUP, SETUP, INIT, STENCIL, DOT, UPDATE, DIRECTION, CHECK,
    HALO, COLLECTIVE, H2D, D2H, FINISH, PHASES
};

double wall_time(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9*t.tv_nsec;
}

void print_profile(double total, const double *times, double solution_norm,
                   size_t device_bytes, size_t device_total)
{
    printf(",%.9g",total);
    for (int i=0; i<PHASES; ++i) printf(",%.9g",times[i]);
    printf(",%.17g,%zu,%zu\n",solution_norm,device_bytes,device_total);
}
