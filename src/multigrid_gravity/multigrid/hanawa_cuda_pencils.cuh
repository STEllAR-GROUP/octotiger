// Compact axial-halo layouts and native kernels for the H&M volume operator.
// Included inside the CUDA translation unit's anonymous namespace.
constexpr int pencil_slab = n * w + 4 * n;
static_assert(4 * plane + n * pencil_slab == packed);

// The outer four z planes contain interior x/y coordinates. An interior z
// plane stores two short y ghost rows, n full x pencils, then two ghost rows.
// The complete set of n pencils is one contiguous copy from the native cube.
void pack_pencils(const HanawaBlock& b, double* dst) {
    auto pack_z = [&](int k) {
        for (int j = 0; j < n; ++j) {
            std::copy_n(b.phi + wide_index(0, j, k), n, dst);
            dst += n;
        }
    };
    pack_z(-2);
    pack_z(-1);
    for (int k = 0; k < n; ++k) {
        for (int j : {-2, -1}) {
            std::copy_n(b.phi + wide_index(0, j, k), n, dst);
            dst += n;
        }
        std::copy_n(b.phi + wide_index(-2, 0, k), n * w, dst);
        dst += n * w;
        for (int j : {n, n + 1}) {
            std::copy_n(b.phi + wide_index(0, j, k), n, dst);
            dst += n;
        }
    }
    pack_z(n);
    pack_z(n + 1);
}

__device__ inline int pencil_index(int i, int j, int k) {
    return 2 * plane + k * pencil_slab + 2 * n + j * w + 2 + i;
}
// Only the chosen axis may be outside the interior, even on an outer face.
template <int axis> __device__ inline double pencil(const double* a, int i, int j, int k, int offset) {
    if constexpr (axis == 0)
        return a[pencil_index(i + offset, j, k)];
    if constexpr (axis == 1) {
        j += offset;
        const int slab = 2 * plane + k * pencil_slab;
        if (j < 0)
            return a[slab + (j + 2) * n + i];
        if (j >= n)
            return a[slab + 2 * n + n * w + (j - n) * n + i];
    }
    if constexpr (axis == 2) {
        k += offset;
        if (k < 0)
            return a[(k + 2) * plane + j * n + i];
        if (k >= n)
            return a[2 * plane + n * pencil_slab + (k - n) * plane + j * n + i];
    }
    return a[pencil_index(i, j, k)];
}

__device__ inline double lap_axis(double m2, double m1, double c, double p1, double p2) {
    return 16 * ((p1 - c) + (m1 - c)) - ((p2 - c) + (m2 - c));
}
__device__ inline double face_value(double m2, double m1, double c, double p1) {
    return (p1 - m2) - 15 * (c - m1);
}
template <int axis> __device__ inline double pencil_second(const double* a, int i, int j, int k, double c) {
    return lap_axis(pencil<axis>(a, i, j, k, -2), pencil<axis>(a, i, j, k, -1), c,
                    pencil<axis>(a, i, j, k, 1), pencil<axis>(a, i, j, k, 2));
}
template <int axis> __device__ inline double pencil_face(const double* a, int q) {
    constexpr int nx = n + (axis == 0), ny = n + (axis == 1);
    const int i = q % nx, j = (q / nx) % ny, k = q / (nx * ny);
    return face_value(pencil<axis>(a, i, j, k, -2), pencil<axis>(a, i, j, k, -1), pencil<axis>(a, i, j, k, 0),
                      pencil<axis>(a, i, j, k, 1));
}

// The direct version gives each output to one thread. Each stencil reads
// straight from the compact pencils through the GPU's load caches.
template <bool Faces> __global__ void evaluate_direct(const double* input, double* output) {
    constexpr int count = Faces ? 3 * faces : cells;
    const int q = blockIdx.y * blockDim.x + threadIdx.x;
    if (q >= count)
        return;
    const int b = blockIdx.x;
    const double* a = input + b * packed;
    const double inv = input[gridDim.x * packed + b];
    double value;
    if constexpr (Faces) {
        value = q < faces       ? pencil_face<0>(a, q)
                : q < 2 * faces ? pencil_face<1>(a, q - faces)
                                : pencil_face<2>(a, q - 2 * faces);
    } else {
        const int i = q % n, j = q / n % n, k = q / plane;
        const double c = a[pencil_index(i, j, k)];
        value = pencil_second<0>(a, i, j, k, c) + pencil_second<1>(a, i, j, k, c) +
                pencil_second<2>(a, i, j, k, c);
    }
    output[b * count + q] = ((Faces ? inv : inv * inv) / 12) * value;
}

// One thread owns the three preceding faces of its cell, plus any terminal
// faces. Adjacent threads can thus reuse the same center for all directions.
template <int axis>
__device__ inline void write_faces(double* out, int i, int j, int k, double scale, double m2, double m1,
                                   double c, double p1, double p2) {
    constexpr int nx = n + (axis == 0), ny = n + (axis == 1);
    constexpr int stride = axis == 0 ? 1 : axis == 1 ? nx : nx * ny;
    const int q = axis * faces + i + nx * (j + ny * k);
    out[q] = scale * face_value(m2, m1, c, p1);
    if ((axis == 0 ? i : axis == 1 ? j : k) == n - 1)
        out[q + stride] = scale * face_value(m1, c, p1, p2);
}
template <int axis>
__device__ inline void write_pencil_faces(const double* a, double* out, int i, int j, int k, double scale,
                                          double c) {
    const bool last = (axis == 0 ? i : axis == 1 ? j : k) == n - 1;
    write_faces<axis>(out, i, j, k, scale, pencil<axis>(a, i, j, k, -2), pencil<axis>(a, i, j, k, -1), c,
                      pencil<axis>(a, i, j, k, 1), last ? pencil<axis>(a, i, j, k, 2) : 0.);
}

// Cells exchange their x neighbors with warp shuffles. Only neighbors across
// an x-pencil or warp boundary require an additional global load.
template <bool Faces> __global__ void evaluate_shuffle(const double* input, double* output) {
    const int q = blockIdx.y * blockDim.x + threadIdx.x;
    if (q >= cells)
        return;
    const int i = q % n, j = q / n % n, k = q / plane, lane = threadIdx.x % warpSize;
    const int b = blockIdx.x;
    const double* a = input + b * packed;
    double* out = output + b * (Faces ? 3 * faces : cells);
    const double inv = input[gridDim.x * packed + b];
    const double scale = (Faces ? inv : inv * inv) / 12;
    const double* center = a + pencil_index(i, j, k);
    const double c = *center;
    const unsigned mask = __activemask();
    const double left1 = __shfl_up_sync(mask, c, 1), left2 = __shfl_up_sync(mask, c, 2);
    const double right1 = __shfl_down_sync(mask, c, 1);
    const double m1 = i >= 1 && lane >= 1 ? left1 : center[-1];
    const double m2 = i >= 2 && lane >= 2 ? left2 : center[-2];
    const double p1 = i + 1 < n && lane + 1 < warpSize ? right1 : center[1];
    if constexpr (Faces) {
        write_faces<0>(out, i, j, k, scale, m2, m1, c, p1, i == n - 1 ? center[2] : 0.);
        write_pencil_faces<1>(a, out, i, j, k, scale, c);
        write_pencil_faces<2>(a, out, i, j, k, scale, c);
    } else {
        const double right2 = __shfl_down_sync(mask, c, 2);
        const double p2 = i + 2 < n && lane + 2 < warpSize ? right2 : center[2];
        out[q] = scale * (lap_axis(m2, m1, c, p1, p2) + pencil_second<1>(a, i, j, k, c) +
                          pencil_second<2>(a, i, j, k, c));
    }
}

// Each thread moves along a short z column with a five-value register window.
// Consecutive threads read neighboring x values and store neighboring outputs.
constexpr int sweep_depth = 4;
template <bool Faces> __global__ void evaluate_z_sweep(const double* input, double* output) {
    const int q = blockIdx.y * blockDim.x + threadIdx.x;
    if (q >= plane)
        return;
    const int i = q % n, j = q / n, k0 = blockIdx.z * sweep_depth;
    const int b = blockIdx.x;
    const double* a = input + b * packed;
    double* out = output + b * (Faces ? 3 * faces : cells);
    const double inv = input[gridDim.x * packed + b];
    const double scale = (Faces ? inv : inv * inv) / 12;
    double m2 = pencil<2>(a, i, j, k0, -2), m1 = pencil<2>(a, i, j, k0, -1);
    double c = pencil<2>(a, i, j, k0, 0), p1 = pencil<2>(a, i, j, k0, 1);
#pragma unroll
    for (int t = 0; t < sweep_depth; ++t) {
        const int k = k0 + t;
        if (k >= n)
            break;
        const double p2 = pencil<2>(a, i, j, k, 2);
        if constexpr (Faces) {
            write_pencil_faces<0>(a, out, i, j, k, scale, c);
            write_pencil_faces<1>(a, out, i, j, k, scale, c);
            write_faces<2>(out, i, j, k, scale, m2, m1, c, p1, p2);
        } else {
            out[q + k * plane] = scale * (pencil_second<0>(a, i, j, k, c) + pencil_second<1>(a, i, j, k, c) +
                                          lap_axis(m2, m1, c, p1, p2));
        }
        m2 = m1;
        m1 = c;
        c = p1;
        p1 = p2;
    }
}
