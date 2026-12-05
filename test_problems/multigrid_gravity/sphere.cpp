// Isolated smooth sphere. Compare point fields and the integrated physical face flux.
#include "octotiger/gravity/multigrid.hpp"
#include "polytrope.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace mg = octotiger::multigrid;
namespace {
constexpr double radius = 0.6, four_pi = 12.56637061435917295385;
using point = std::array<double, 3>;

struct Sphere {
    int power; // rho=(1-r²/R²)^power inside R, zero outside
    double coeff[5]{};
    double mass;
    explicit Sphere(int p) : power(p) {
        coeff[0] = 1;
        for (int i = 1; i <= p; ++i)
            coeff[i] = -coeff[i - 1] * (p - i + 1) / i;
        mass = -radial_force_over_r(1) * radius * radius * radius;
    }
    double radial_force_over_r(double s) const {
        double enclosed = 0;
        for (int j = power; j >= 0; --j)
            enclosed = enclosed * s + coeff[j] / (2 * j + 3);
        return -four_pi * enclosed;
    }
    double inner_phi(double s) const {
        double integral = 0;
        for (int j = power; j >= 0; --j)
            integral = integral * s + coeff[j] / ((2 * j + 2) * (2 * j + 3));
        return four_pi * radius * radius * (s * integral - 0.5 / (power + 1));
    }
    double length_scale() const { return radius; }
    double density(double r2) const {
        double t = std::max(0., 1 - r2 / (radius * radius));
        t *= t;
        return power == 2 ? t : t * t;
    }
    std::array<double, 2> field(double r2) const {
        const double s = r2 / (radius * radius);
        if (s < 1)
            return {inner_phi(s), radial_force_over_r(s)};
        const double r = std::sqrt(r2);
        return {-mass / r, -mass / (r2 * r)};
    }
};

template <class Profile> double average(const Profile& profile, const mg::cell& c, int subdivisions) {
    // Five-point Gauss integrates both compact polynomial interiors exactly.
    // Subdivide cut cells when requested for the original C1 profile.
    const double half = c.dx / 2;
    double near2 = 0, far2 = 0;
    for (double v : {c.x, c.y, c.z}) {
        const double near = std::max(0., std::abs(v) - half), far = std::abs(v) + half;
        near2 += near * near;
        far2 += far * far;
    }
    if (near2 >= radius * radius)
        return 0.;
    if (far2 > radius * radius && subdivisions) {
        double sum = 0;
        for (int z : {-1, 1})
            for (int y : {-1, 1})
                for (int x : {-1, 1})
                    sum += average(profile,
                                   {c.x + x * half / 2, c.y + y * half / 2, c.z + z * half / 2, half},
                                   subdivisions - 1);
        return sum / 8;
    }
    constexpr double q[] = {-0.906179845938664, -0.538469310105683, 0, 0.538469310105683,
                            0.906179845938664};
    constexpr double w[] = {0.118463442528095, 0.239314335249683, 0.284444444444444, 0.239314335249683,
                            0.118463442528095};
    double sum = 0;
    for (int k = 0; k < 5; ++k)
        for (int j = 0; j < 5; ++j)
            for (int i = 0; i < 5; ++i) {
                const double x = c.x + half * q[i], y = c.y + half * q[j], z = c.z + half * q[k];
                sum += w[i] * w[j] * w[k] * profile.density(x * x + y * y + z * z);
            }
    return sum;
}

double flux(const mg::cell& face, int axis, double mass) {
    // Exterior field is -M r/r^3. Its outward integral is -M times
    // the exact solid angle of this rectangular face as seen from the origin.
    const point c{face.x, face.y, face.z};
    const double d = std::abs(c[axis]), h = face.dx;
    double angle = 0;
    for (int a : {-1, 1})
        for (int b : {-1, 1}) {
            const double u = c[(axis + 1) % 3] + a * h / 2, v = c[(axis + 2) % 3] + b * h / 2;
            angle += a * b * std::atan2(u * v, d * std::sqrt(d * d + u * u + v * v));
        }
    return -mass * angle;
}

struct Errors {
    double phi, g, flux, dx;
    bool passed;
};

struct Layout {
    bool nodal = false, volume = false, cuda = false;
};
template <class Profile>
std::array<double, 4> reference(const Profile& profile, const mg::cell& c, bool volume) {
    auto sample = [&](double x, double y, double z) {
        const auto [phi, g] = profile.field(x * x + y * y + z * z);
        return std::array<double, 4>{phi, g * x, g * y, g * z};
    };
    if (!volume)
        return sample(c.x, c.y, c.z);
    const double a = c.dx * std::sqrt(3. / 5) / 2;
    constexpr double w[] = {5. / 18, 4. / 9, 5. / 18};
    std::array<double, 4> mean{};
    for (int k = -1; k <= 1; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const auto u = sample(c.x + a * i, c.y + a * j, c.z + a * k);
                for (int d = 0; d < 4; ++d)
                    mean[d] += w[i + 1] * w[j + 1] * w[k + 1] * u[d];
            }
    return mean;
}

template <class Profile>
Errors run(int level, int rank, int order, const Profile& profile, int max_cycles, int quadrature_depth,
           Layout layout) {
    mg::solve_options options;
    options.max_level = level;
    options.max_cycles = max_cycles;
    options.spatial_order = order;
    options.hanawa_mullen = layout.volume;
    options.cuda = layout.cuda;
    if (layout.nodal) {
        // N interior vertices at -1+i*h (i=1..N), h=2/(N+1). The outer
        // dual faces lie half a spacing inside the physical boundary nodes.
        const double n = std::ldexp(double(OCTOTIGER_GRIDDIM), level);
        options.half_width = n / (n + 1);
    }
    if (order == 4) {
        options.relative_tolerance = 1.e-11;
        options.absolute_tolerance = 1.e-13;
    }
    mg::problem sphere;
    std::array<double, 9> sums{};
    sphere.density = [&](const mg::cell& c) {
        const double rho = quadrature_depth >= 0 ? average(profile, c, quadrature_depth)
                                                 : profile.density(c.x * c.x + c.y * c.y + c.z * c.z);
        sums[8] += rho * c.dx * c.dx * c.dx;
        return rho;
    };
    sphere.boundary_flux = [&](const mg::cell& c, int face, double numerical) {
        const double exact = flux(c, face / 2, profile.mass);
        const double area = c.dx * c.dx, error = numerical - exact;
        sums[4] += error * error / area;
        sums[5] += exact * exact / area;
        sums[6] += exact;
        sums[7] += numerical;
    };
    double dx = 0;
    const auto result =
        mg::solve(MPI_COMM_WORLD, options, sphere, [&](const mg::cell& c, double phi, const point& g) {
            dx = c.dx;
            const auto ref_field = reference(profile, c, layout.volume);
            const double exact = ref_field[0];
            const double dv = dx * dx * dx;
            sums[0] += (phi - exact) * (phi - exact) * dv;
            sums[1] += exact * exact * dv;
            for (int d = 0; d < 3; ++d) {
                const double ref = ref_field[d + 1], diff = g[d] - ref;
                sums[2] += diff * diff * dv;
                sums[3] += ref * ref * dv;
            }
        });
    MPI_Allreduce(MPI_IN_PLACE, sums.data(), sums.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &dx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    Errors e{std::sqrt(sums[0] / sums[1]), std::sqrt(sums[2] / sums[3]), std::sqrt(sums[4] / sums[5]),
             dx, false};
    // The n=3 density varies on the Lane-Emden length scale in the core.
    const double spacing = dx / profile.length_scale();
    const double reference_roundoff = 1.e-11 * four_pi * profile.mass;
    const double balance = std::abs(sums[7] + four_pi * sums[8]);
    e.passed = result.converged && e.phi <= spacing * spacing && e.g <= 3 * spacing * spacing &&
               std::isfinite(e.flux) &&
               std::abs(sums[6] + four_pi * profile.mass) < reference_roundoff &&
               balance <= result.residual + reference_roundoff;
    if (rank == 0)
        std::cout << std::setprecision(9)
                  << (layout.volume  ? "Cell-volume-average "
                      : layout.nodal ? "Vertex-centered "
                                     : "Cell-centered ")
                  << "dx " << dx << ", V-cycles " << result.cycles << ", integrated residual "
                  << result.residual << "\nRelative L2 errors: potential " << e.phi << ", acceleration "
                  << e.g << ", boundary flux " << e.flux << "\nTotal outward acceleration flux "
                  << sums[7] << " (analytic " << sums[6] << "), discrete Gauss-law defect " << balance
                  << '\n';
    return e;
}

template <class Profile>
bool check(const Profile& profile, bool study, int level, int rank, int order, int depth,
           double expected_g, Layout layout) {
    if (!study)
        return run(level, rank, order, profile, mg::solve_options{}.max_cycles, depth, layout).passed;
    const auto a = run(3, rank, order, profile, 150, depth, layout);
    const auto b = run(4, rank, order, profile, 150, depth, layout);
    const double refinement = std::log(a.dx / b.dx);
    const double p = std::log(a.phi / b.phi) / refinement, g = std::log(a.g / b.g) / refinement,
                 f = std::log(a.flux / b.flux) / refinement;
    if (rank == 0)
        std::cout << "Observed order: potential " << p << ", acceleration " << g << ", boundary flux "
                  << f << '\n';
    return a.passed && b.passed && std::abs(p - order) < 0.3 && std::abs(g - expected_g) < 0.3 &&
           std::abs(f - order) < 0.3;
}
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, status = 0, level = 1, order = 2, power = 2;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    bool study = false, have_level = false, polytrope = false;
    Layout layout;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--check-order") {
            if (study || have_level)
                status = 2;
            study = true;
        } else if (arg == "--multigrid_order=4")
            order = 4;
        else if (arg == "--multigrid_order=2")
            order = 2;
        else if (arg == "--smooth")
            power = 4;
        else if (arg == "--polytrope=3")
            polytrope = true;
        else if (arg == "--nodal")
            layout.nodal = true;
        else if (arg == "--hanawa_mullen")
            layout.volume = true;
        else if (arg == "--cuda")
            layout.cuda = true;
        else {
            if (study || have_level)
                status = 2;
            have_level = true;
            const auto v = std::from_chars(arg.data(), arg.data() + arg.size(), level);
            if (v.ec != std::errc{} || v.ptr != arg.data() + arg.size() || level < 0)
                status = 2;
        }
    }
    if (layout.volume)
        order = 4;
    if ((layout.cuda && !layout.volume) || (layout.volume && layout.nodal) || (polytrope && power == 4))
        status = 2;
    if (status) {
        if (rank == 0)
            std::cerr << "Usage: multigrid_gravity_sphere [level | --check-order] "
                         "[--multigrid_order=2|4] [--smooth | --polytrope=3] [--nodal | "
                         "--hanawa_mullen [--cuda]]\n";
    } else
        try {
            if (polytrope) {
                status = !check(Polytrope3(radius), study, level, rank, order, 0, order, layout);
            } else {
                // The original sphere's O(h^3) gradient error in an O(h) surface layer gives O(h^3.5)
                // in L2.
                const double expected_g = (order == 4 && power == 2) ? 3.5 : order;
                status = !check(Sphere(power), study, level, rank, order,
                                order == 2 ? -1 : int(power == 2), expected_g, layout);
            }
        } catch (const std::exception& e) {
            if (rank == 0)
                std::cerr << e.what() << '\n';
            status = 1;
        }
    MPI_Finalize();
    return status;
}
