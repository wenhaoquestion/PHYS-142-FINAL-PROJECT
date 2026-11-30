// Metropolis sampler for all-H chains. Keep the PCG stream and the order of
// floating-point operations so the published runs can be reproduced by seed.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <vector>

namespace {

class Generator {
public:
    explicit Generator(std::uint64_t seed) {
        random32();
        state_ += seed;
        random32();
    }

    // PCG-XSH-RR 64/32 with a fixed odd stream increment.
    std::uint32_t random32() {
        const auto old = state_;
        state_ = old * 6364136223846793005ULL + 1442695040888963407ULL;
        const auto x = static_cast<std::uint32_t>(((old >> 18u) ^ old) >> 27u);
        const auto rot = static_cast<std::uint32_t>(old >> 59u);
        return (x >> rot) | (x << ((-rot) & 31));
    }

    double uniform01() {
        return (static_cast<double>(random32()) + 0.5) * 0x1p-32;
    }

    double normal01() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        double x, y, r2;
        do {
            x = 2.0 * uniform01() - 1.0;
            y = 2.0 * uniform01() - 1.0;
            r2 = x*x + y*y;
        } while (r2 >= 1.0 || r2 == 0.0);
        const double scale = std::sqrt(-2.0 * std::log(r2) / r2);
        spare_ = y * scale;
        has_spare_ = true;
        return x * scale;
    }

private:
    std::uint64_t state_ = 0;
    bool has_spare_ = false;
    double spare_ = 0.0;
};

double pair_energy(const double* a, const double* b, bool bonded) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    const double r2 = dx*dx + dy*dy + dz*dz;
    if (bonded) {
        const double dr = std::sqrt(r2) - 1.0;
        return 50.0 * dr * dr;
    }
    if (r2 == 0.0) return std::numeric_limits<double>::infinity();
    const double inv6 = 1.0 / (r2*r2*r2);
    return 4.0 * inv6 * (inv6 - 1.0);
}

// Only pairs involving the displaced bead contribute to the energy change.
double trial_delta(const double* x, int n, int i, const double* trial,
                   const double* old, double* proposed) {
    double delta = 0.0;
    for (int j = 0; j < n; ++j) {
        proposed[j] = (i == j) ? 0.0 : pair_energy(trial, x + 3*j, std::abs(i-j) == 1);
        delta += proposed[j] - old[j];
    }
    return delta;
}

double radius_sq(const double* x, int n) {
    double center[3] = {};
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) center[d] += x[3*i+d];
    for (double& component : center) component /= n;
    double rg2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) {
            const double offset = x[3*i+d] - center[d];
            rg2 += offset * offset;
        }
    return rg2 / n;
}

} // namespace

// sampler.py passes NumPy buffers through ctypes and checks the return code.
extern "C" int wing_run(double* x, int n, double temperature, std::int64_t sweeps,
                        double step, std::uint64_t seed, int stride, double* energy,
                        double* rg2, std::int64_t* accepted, double* coordinates) noexcept {
    Generator rng(seed);
    const auto beads = static_cast<std::size_t>(n);
    const auto bound = static_cast<std::uint32_t>(n);
    const std::uint32_t threshold = (0u - bound) % bound;
    std::vector<double> pairs, proposed;
    try {
        pairs.resize(beads * beads);
        proposed.resize(beads);
    } catch (const std::exception&) {
        return -1;  // Report allocation failure to Python.
    }
    for (int i = 0; i < n; ++i)
        for (int j = i+1; j < n; ++j)
            pairs[i*beads+j] = pairs[j*beads+i] = pair_energy(x + 3*i, x + 3*j, j == i+1);

    std::int64_t count = 0;
    for (std::int64_t sweep = 1; sweep <= sweeps; ++sweep) {
        for (int move = 0; move < n; ++move) {
            std::uint32_t pick;
            do { pick = rng.random32(); } while (pick < threshold);
            const int i = static_cast<int>(pick % bound);
            double trial[3];
            for (int d = 0; d < 3; ++d) trial[d] = x[3*i+d] + step * rng.normal01();
            double* row = pairs.data() + i*beads;
            const double delta = trial_delta(x, n, i, trial, row, proposed.data());
            if (delta <= 0.0 || rng.uniform01() < std::exp(-delta / temperature)) {
                std::copy_n(trial, 3, x + 3*i);
                std::copy(proposed.begin(), proposed.end(), row);
                for (int j = 0; j < n; ++j) pairs[j*beads+i] = proposed[j];
                ++count;
            }
        }
        if (sweep % stride == 0) {
            const std::int64_t t = sweep / stride - 1;
            double total = 0.0;
            for (int i = 0; i < n; ++i)
                for (int j = i+1; j < n; ++j) total += pairs[i*beads+j];
            energy[t] = total;
            rg2[t] = radius_sq(x, n);
            accepted[t] = count;
            count = 0;
            if (coordinates) std::copy_n(x, 3*beads, coordinates + t*3*beads);
        }
    }
    return 0;
}
