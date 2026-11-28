/* All-H sampler for the Wing temperature scan. Compile as C99, without fast-math. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t state;
    int has_spare;
    double spare;
} Generator;

/* PCG-XSH-RR 64/32 with a fixed odd stream increment. */
static uint32_t random32(Generator *rng) {
    uint64_t old = rng->state;
    rng->state = old * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    uint32_t x = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = (uint32_t)(old >> 59u);
    return (x >> rot) | (x << ((-rot) & 31));
}

static double uniform01(Generator *rng) {
    return ((double)random32(rng) + 0.5) * 0x1p-32;
}

static double normal01(Generator *rng) {
    if (rng->has_spare) {
        rng->has_spare = 0;
        return rng->spare;
    }
    double x, y, r2;
    do {
        x = 2.0 * uniform01(rng) - 1.0;
        y = 2.0 * uniform01(rng) - 1.0;
        r2 = x*x + y*y;
    } while (r2 >= 1.0 || r2 == 0.0);
    double scale = sqrt(-2.0 * log(r2) / r2);
    rng->spare = y * scale;
    rng->has_spare = 1;
    return x * scale;
}

static double pair_energy(const double *a, const double *b, int bonded) {
    double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    double r2 = dx*dx + dy*dy + dz*dz;
    if (bonded) {
        double dr = sqrt(r2) - 1.0;
        return 50.0 * dr * dr;
    }
    if (r2 == 0.0) return INFINITY;
    double inv6 = 1.0 / (r2*r2*r2);
    return 4.0 * inv6 * (inv6 - 1.0);
}

/* Update only interactions incident on i. Keep old pair energies until acceptance. */
static double trial_delta(const double *x, int n, int i, const double *trial,
                          const double *old, double *proposed) {
    double delta = 0.0;
    for (int j = 0; j < n; ++j) {
        proposed[j] = (i == j) ? 0.0 : pair_energy(trial, x + 3*j, abs(i-j) == 1);
        delta += proposed[j] - old[j];
    }
    return delta;
}

/* Validation entry point invoking exactly the production trial calculation. */
double wing_delta(const double *x, int n, int i, const double *trial) {
    double old[n], proposed[n];
    for (int j = 0; j < n; ++j) {
        old[j] = (i == j) ? 0.0 : pair_energy(x + 3*i, x + 3*j, abs(i-j) == 1);
    }
    return trial_delta(x, n, i, trial, old, proposed);
}

static double radius_sq(const double *x, int n) {
    double center[3] = {0.0, 0.0, 0.0}, rg2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) center[d] += x[3*i+d];
    for (int d = 0; d < 3; ++d) center[d] /= n;
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) {
            double u = x[3*i+d] - center[d];
            rg2 += u*u;
        }
    return rg2 / n;
}

int wing_run(double *x, int n, double temperature, int64_t sweeps, double step,
             uint64_t seed, int stride, double *energy, double *rg2,
             int64_t *accepted, double *coordinates) {
    Generator rng = {0, 0, 0.0};
    random32(&rng);
    rng.state += seed;
    random32(&rng);
    uint32_t threshold = (0u - (uint32_t)n) % (uint32_t)n;
    double *pairs = calloc((size_t)n*n, sizeof(*pairs));
    double *proposed = malloc((size_t)n * sizeof(*proposed));
    if (!pairs || !proposed) {
        free(pairs);
        free(proposed);
        return -1;
    }
    for (int i = 0; i < n; ++i)
        for (int j = i+1; j < n; ++j)
            pairs[(size_t)i*n+j] = pairs[(size_t)j*n+i] =
                pair_energy(x + 3*i, x + 3*j, j == i+1);

    int64_t count = 0;
    for (int64_t sweep = 1; sweep <= sweeps; ++sweep) {
        for (int move = 0; move < n; ++move) {
            uint32_t pick;
            do { pick = random32(&rng); } while (pick < threshold);
            int i = (int)(pick % (uint32_t)n);
            double trial[3];
            for (int d = 0; d < 3; ++d) trial[d] = x[3*i+d] + step * normal01(&rng);
            double *row = pairs + (size_t)i*n;
            double delta = trial_delta(x, n, i, trial, row, proposed);
            if (delta <= 0.0 || uniform01(&rng) < exp(-delta / temperature)) {
                memcpy(x + 3*i, trial, sizeof(trial));
                memcpy(row, proposed, (size_t)n * sizeof(*row));
                for (int j = 0; j < n; ++j) pairs[(size_t)j*n+i] = proposed[j];
                ++count;
            }
        }
        if (sweep % stride == 0) {
            int64_t t = sweep / stride - 1;
            double total = 0.0;
            for (int i = 0; i < n; ++i)
                for (int j = i+1; j < n; ++j) total += pairs[(size_t)i*n+j];
            energy[t] = total;
            rg2[t] = radius_sq(x, n);
            accepted[t] = count;
            count = 0;
            if (coordinates) memcpy(coordinates + t*n*3, x, (size_t)n*3*sizeof(*x));
        }
    }
    free(proposed);
    free(pairs);
    return 0;
}
