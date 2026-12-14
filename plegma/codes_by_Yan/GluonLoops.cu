/*
Compute the ten clover components of the gluon energy-momentum tensor (EMT)
at selected 4D stout levels. Each ILDG gauge configuration gives one HDF5 file.

Run
    ./GluonLoops MAX_N2 RHO STOUT_STEPS GAUGE OUT.h5 [GAUGE OUT.h5 ...]
    mpirun -np 2 ./GluonLoops 64 0.129 5,7,10,13,15,20,25,30 conf.0500 conf.0500.h5

    MAX_N2       Include nx^2 + ny^2 + nz^2 <= MAX_N2 below the Nyquist mode.
    RHO          Stout coefficient in [0, 0.15].
    STOUT_STEPS  Increasing cumulative steps separated by commas. 0 is unsmeared.
    GAUGE        ILDG input. All inputs in one run must have the same dimensions.
    OUT.h5       New output path. Existing files are never overwritten.

HDF5 output
    Dataset       Shape                        Type         Meaning
    loops         (Ns, 10, T, Np)              complex128   Stout, operator, time, momentum
    stout_steps   (Ns,)                        int32        Measured steps
    operators     (10,)                        string       Fixed component names
    mvec          (Np, 3)                      int32        Integer modes (nx, ny, nz)

    loops[s, j, t, p] is the spatial Fourier transform of operators[j] at
    stout_steps[s], time t and momentum mvec[p]. T is the temporal extent.
    Clv_EMT_ij = sum_k Tr(F_ik F_jk), without a coupling factor or trace subtraction.
    The indices 0, 1, 2, 3 mean x, y, z, t. The fixed order is
        00  01  02  03  11  12  13  22  23  33
        xx  xy  xz  xt  yy  yz  yt  zz  zt  tt

    The transform uses exp(-i p.x) without volume normalization. Store zero
    and the member of each +/- pair whose first nonzero mode is positive.
    Recover the other member with G(-p,t) = conj(G(p,t)).
    The average plaquette at each level is printed only in the run log.

Build and launch
    Compile for the target NVIDIA GPU with CUDA C++17, cuFFT, MPI and the
    HDF5 C library. The standalone program uses no PLEGMA or QUDA routines.
    Use one MPI rank per GPU. Each rank reads its time slices from shared
    storage. Rank 0 writes the file and prints FINISHED after closing it.
    FINISHED times one configuration, including gauge input and file output.
    TOTAL covers the whole invocation from MPI startup through finalization.
    Bind one GPU to each rank or expose all local GPUs in the same order.

    Example using the configured PLEGMA build on Aphroditi (B200)
        source ~/code/PLEGMA/scripts/env-b200.sh
        make -C ~/code/PLEGMA/build/plegma-hip_compile_Yan-b200 -j1 GluonLoops
        cd ~/code/PLEGMA/plegma/plegma/codes_by_Yan
        bash GluonLoops_aphroditi_b200.sbatch --test
*/

#include <cuda_runtime.h>
#include <cufft.h>
#include <cub/block/block_reduce.cuh>
#include <numeric>
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#include <hdf5.h>
#include <optional>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int block_size = 128;
constexpr int num_operators = 10;
constexpr char operators[num_operators][32] = {
    "Clv_EMT_00", "Clv_EMT_01", "Clv_EMT_02", "Clv_EMT_03", "Clv_EMT_11",
    "Clv_EMT_12", "Clv_EMT_13", "Clv_EMT_22", "Clv_EMT_23", "Clv_EMT_33"
};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cufftResult status) {
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT error " + std::to_string(status));
}

double elapsed_seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void report(const std::string& phase, Clock::time_point start) {
    std::cout << phase << ' ' << elapsed_seconds(start) << " s\n";
}

struct Complex {
    double x, y;

    __host__ __device__ Complex operator+(Complex b) const { return {x + b.x, y + b.y}; }
    __host__ __device__ Complex operator-(Complex b) const { return {x - b.x, y - b.y}; }
    __host__ __device__ Complex operator*(Complex b) const {
        return {x * b.x - y * b.y, x * b.y + y * b.x};
    }
    __host__ __device__ Complex operator*(double scale) const { return {x * scale, y * scale}; }
    __host__ __device__ Complex conj() const { return {x, -y}; }
};

struct Matrix {
    Complex value[3][3];

    __host__ __device__ static Matrix unit() {
        Matrix identity{};
        for (int c = 0; c < 3; ++c) identity.value[c][c].x = 1.0;
        return identity;
    }

    __host__ __device__ Matrix dagger() const {
        Matrix result;
        #pragma unroll
        for (int row = 0; row < 3; ++row)
            #pragma unroll
            for (int col = 0; col < 3; ++col)
                result.value[row][col] = value[col][row].conj();
        return result;
    }

    __host__ __device__ Matrix operator*(const Matrix& b) const {
        Matrix result;
        #pragma unroll
        for (int row = 0; row < 3; ++row)
            #pragma unroll
            for (int col = 0; col < 3; ++col) {
                result.value[row][col] = value[row][0] * b.value[0][col]
                                       + value[row][1] * b.value[1][col]
                                       + value[row][2] * b.value[2][col];
            }
        return result;
    }

    __host__ __device__ void add(const Matrix& b) {
        #pragma unroll
        for (int row = 0; row < 3; ++row)
            #pragma unroll
            for (int col = 0; col < 3; ++col)
                value[row][col] = value[row][col] + b.value[row][col];
    }

    __host__ __device__ Complex trace() const {
        return value[0][0] + value[1][1] + value[2][2];
    }

    __host__ __device__ Complex determinant() const {
        return value[0][0] * (value[1][1] * value[2][2] - value[1][2] * value[2][1])
             - value[0][1] * (value[1][0] * value[2][2] - value[1][2] * value[2][0])
             + value[0][2] * (value[1][0] * value[2][1] - value[1][1] * value[2][0]);
    }
};

static_assert(sizeof(Matrix) == 18 * sizeof(double));
static_assert(sizeof(cufftDoubleComplex) == 2 * sizeof(double));

struct Lattice {
    std::array<int, 4> shape;
    size_t stride[4], spatial, volume;

    explicit Lattice(std::array<int, 4> dims) : shape(dims) {
        volume = 1;
        for (int mu = 0; mu < 4; ++mu) {
            if (shape[mu] <= 0) throw std::runtime_error("Invalid ILDG lattice dimensions");
            stride[mu] = volume;
            volume *= shape[mu];
        }
        spatial = stride[3];
    }

    __host__ __device__ size_t shift(size_t site, int mu, int sign) const {
        // Use the strides to obtain the axis length uniformly on host and device.
        size_t step = stride[mu];
        size_t axis = (mu == 3 ? volume : stride[mu + 1]) / step;
        size_t coordinate = (site / step) % axis;
        if (sign > 0) return coordinate + 1 == axis ? site - (axis - 1) * step : site + step;
        return coordinate == 0 ? site + (axis - 1) * step : site - step;
    }
};

__host__ __device__ Matrix stout_link(const Matrix* field, Lattice lattice,
                                      size_t site, int mu, double rho) {
    Matrix staples{};
    size_t plus_mu = lattice.shift(site, mu, 1);
    for (int nu = 0; nu < 4; ++nu) {
        if (nu == mu) continue;
        size_t plus_nu = lattice.shift(site, nu, 1);
        size_t minus_nu = lattice.shift(site, nu, -1);
        size_t minus_nu_plus_mu = lattice.shift(minus_nu, mu, 1);
        staples.add(field[4 * site + nu] * field[4 * plus_nu + mu]
                    * field[4 * plus_mu + nu].dagger());
        staples.add(field[4 * minus_nu + nu].dagger() * field[4 * minus_nu + mu]
                    * field[4 * minus_nu_plus_mu + nu]);
    }
    const Matrix& link = field[4 * site + mu];
    Matrix omega = staples * link.dagger();
    Complex trace_antihermitian{0.0, rho * omega.trace().y / 3.0};
    Matrix a;
    #pragma unroll
    for (int row = 0; row < 3; ++row) {
        #pragma unroll
        for (int col = 0; col < 3; ++col)
            a.value[row][col] = (omega.value[row][col] - omega.value[col][row].conj()) * (rho / 2);
        a.value[row][row] = a.value[row][row] - trace_antihermitian;
    }

    // Reduce the Taylor polynomial to I, A, A^2 using A^3 = tr(A^2) A/2 + det(A) I.
    // For SU(3) links and rho <= 0.15, ||A|| <= 12 rho, and order 24 suffices in FP64.
    Matrix a2 = a * a;
    double quadratic = a2.trace().x / 2;
    Complex determinant{0.0, a.determinant().y};
    Complex coefficient[3] = {{1, 0}, {0, 0}, {0, 0}};
    Complex term[3] = {{1, 0}, {0, 0}, {0, 0}};
    for (int k = 1; k <= 24; ++k) {
        double inverse_order = 1.0 / k;
        Complex term0 = term[2] * determinant * inverse_order;
        Complex term1 = (term[0] + term[2] * quadratic) * inverse_order;
        term[2] = term[1] * inverse_order;
        term[1] = term1;
        term[0] = term0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) coefficient[i] = coefficient[i] + term[i];
    }
    Matrix rotation;
    #pragma unroll
    for (int row = 0; row < 3; ++row) {
        #pragma unroll
        for (int col = 0; col < 3; ++col)
            rotation.value[row][col] = coefficient[1] * a.value[row][col]
                                      + coefficient[2] * a2.value[row][col];
        rotation.value[row][row] = rotation.value[row][row] + coefficient[0];
    }
    return rotation * link;
}

__global__ void stout_step(const Matrix* field, Matrix* next, Lattice lattice, double rho,
                           size_t first_link, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    i += first_link;
    next[i] = stout_link(field, lattice, i / 4, i % 4, rho);
}

__host__ __device__ Matrix oriented_link(const Matrix* field, Lattice lattice,
                                         size_t& site, int mu, int orientation) {
    size_t next = lattice.shift(site, mu, orientation);
    Matrix result = orientation > 0 ? field[4 * site + mu] : field[4 * next + mu].dagger();
    site = next;
    return result;
}

__host__ __device__ Matrix plaquette(const Matrix* field, Lattice lattice, size_t site,
                                     int mu, int nu, int sign_mu, int sign_nu) {
    Matrix first = oriented_link(field, lattice, site, mu, sign_mu);
    Matrix second = oriented_link(field, lattice, site, nu, sign_nu);
    Matrix third = oriented_link(field, lattice, site, mu, -sign_mu);
    Matrix fourth = oriented_link(field, lattice, site, nu, -sign_nu);
    return first * second * third * fourth;
}

__host__ __device__ double real_trace_product(const Matrix& a, const Matrix& b) {
    double sum = 0;
    #pragma unroll
    for (int row = 0; row < 3; ++row)
        #pragma unroll
        for (int col = 0; col < 3; ++col)
            sum += (a.value[row][col] * b.value[col][row]).x;
    return sum;
}

__host__ __device__ int pair_index(int mu, int nu) {
    int first = mu < nu ? mu : nu;
    int second = mu < nu ? nu : mu;
    return first * (7 - first) / 2 + second - first - 1;
}

__host__ __device__ double local_loops(const Matrix* field, Lattice lattice, size_t site,
                                       double (&loops)[num_operators]) {
    double plaq = 0;
    Matrix clover[6];
    for (int mu = 0; mu < 4; ++mu)
        for (int nu = mu + 1; nu < 4; ++nu) {
            Matrix leaves = plaquette(field, lattice, site, mu, nu, 1, 1);
            plaq += leaves.trace().x;

            leaves.add(plaquette(field, lattice, site, nu, mu, 1, -1));
            leaves.add(plaquette(field, lattice, site, mu, nu, -1, -1));
            leaves.add(plaquette(field, lattice, site, nu, mu, -1, 1));
            // Form the anti-Hermitian part. Its overall normalization is applied below.
            Matrix& f = clover[pair_index(mu, nu)];
            #pragma unroll
            for (int row = 0; row < 3; ++row)
                #pragma unroll
                for (int col = 0; col < 3; ++col)
                    f.value[row][col] = leaves.value[row][col] - leaves.value[col][row].conj();
        }

    int op = 0;
    for (int mu = 0; mu < 4; ++mu)
        for (int nu = mu; nu < 4; ++nu) {
            for (int rho = 0; rho < 4; ++rho) {
                if (rho == mu || rho == nu) continue;
                double sign = (mu < rho) == (nu < rho) ? 1.0 : -1.0;
                loops[op] += sign * real_trace_product(clover[pair_index(mu, rho)],
                                                       clover[pair_index(nu, rho)]);
            }
            // Each F contributes a factor -i/8 to the real trace.
            loops[op] *= -1.0 / 64.0;
            ++op;
        }
    return plaq;
}

__global__ void measure(const Matrix* gauge, Lattice lattice, size_t start, size_t count,
                        size_t batch_volume, double* fields, double* plaquette_sums) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    double values[num_operators]{};
    double plaq = 0;
    if (i < count) plaq = local_loops(gauge, lattice, start + i, values);
    if (i < batch_volume)
        for (int op = 0; op < num_operators; ++op)
            fields[op * batch_volume + i] = values[op];

    // Keep only the average plaquette diagnostic. Padded threads contribute zero.
    using Sum = cub::BlockReduce<double, block_size>;
    __shared__ Sum::TempStorage storage;
    double total = Sum(storage).Sum(plaq);
    if (threadIdx.x == 0) plaquette_sums[blockIdx.x] = total;
}

__global__ void select_modes(const cufftDoubleComplex* spectrum, size_t spectrum_size, const int* modes,
                             int nmom, int batch, cufftDoubleComplex* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_operators * batch * nmom)
        output[i] = spectrum[size_t(i / nmom) * spectrum_size + modes[i % nmom]];
}

struct IldgHeader {
    Lattice lattice;
    std::streamoff offset;
    int precision;
};

std::uint64_t big_endian(const unsigned char* data, int bytes) {
    std::uint64_t value = 0;
    for (int i = 0; i < bytes; ++i) value = (value << 8) | data[i];
    return value;
}

IldgHeader read_header(std::ifstream& input) {
    std::array<unsigned char, 144> header;
    std::string metadata;
    while (input.read(reinterpret_cast<char*>(header.data()), header.size())) {
        if (big_endian(header.data(), 4) != 0x456789ab)
            throw std::runtime_error("Invalid LIME header");
        auto bytes = big_endian(header.data() + 8, 8);
        const char* type = reinterpret_cast<const char*>(header.data() + 16);
        std::string record(type, strnlen(type, 128));
        if (record == "ildg-format" && bytes < 65536) {
            metadata.resize(bytes);
            input.read(metadata.data(), bytes);
            input.seekg((8 - bytes % 8) % 8, std::ios::cur);
        } else if (record == "ildg-binary-data") {
            auto number = [&](const std::string& tag) {
                size_t start = metadata.find("<" + tag + ">");
                if (start == std::string::npos)
                    throw std::runtime_error("Missing ILDG field " + tag);
                return std::stoi(metadata.substr(start + tag.size() + 2));
            };
            Lattice lattice({number("lx"), number("ly"), number("lz"), number("lt")});
            int precision = number("precision");
            if ((precision != 32 && precision != 64) ||
                bytes != lattice.volume * 4 * 18 * (precision / 8))
                throw std::runtime_error("Invalid ILDG gauge precision or payload size");
            return {lattice, input.tellg(), precision};
        } else {
            input.seekg(bytes + (8 - bytes % 8) % 8, std::ios::cur);
        }
    }
    throw std::runtime_error("Missing ILDG gauge field");
}

template<class Scalar, class Bits>
void load_gauge(std::ifstream& input, const IldgHeader& header, Matrix* gauge,
                size_t first_link, size_t num_links) {
    constexpr size_t chunk_links = 1 << 17;
    std::vector<Bits> raw(chunk_links * 18);
    std::vector<Matrix> links(chunk_links);
    input.seekg(header.offset + first_link * 18 * sizeof(Scalar));
    double read_seconds = 0, decode_seconds = 0, upload_seconds = 0;
    for (size_t start = 0; start < num_links; start += chunk_links) {
        size_t count = std::min(chunk_links, num_links - start);
        auto phase = Clock::now();
        if (!input.read(reinterpret_cast<char*>(raw.data()), count * 18 * sizeof(Scalar)))
            throw std::runtime_error("Truncated ILDG gauge field");
        read_seconds += elapsed_seconds(phase);
        phase = Clock::now();
        for (size_t link = 0; link < count; ++link) {
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col) {
                    Scalar value[2];
                    for (int part = 0; part < 2; ++part) {
                        Bits bits = raw[18 * link + 6 * row + 2 * col + part];
                        if constexpr (sizeof(Bits) == 8) bits = __builtin_bswap64(bits);
                        else bits = __builtin_bswap32(bits);
                        std::memcpy(&value[part], &bits, sizeof(Scalar));
                    }
                    links[link].value[row][col] = {value[0], value[1]};
                }
        }
        decode_seconds += elapsed_seconds(phase);
        phase = Clock::now();
        check(cudaMemcpy(gauge + start, links.data(), count * sizeof(Matrix), cudaMemcpyHostToDevice));
        upload_seconds += elapsed_seconds(phase);
    }
    std::cout << "Gauge read " << read_seconds << " s, decode " << decode_seconds
              << " s, upload " << upload_seconds << " s\n";
}

template<class Value>
struct DeviceBuffer {
    Value* ptr = nullptr;
    explicit DeviceBuffer(size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(Value)));
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct FFTPlan {
    cufftHandle handle;
    size_t workspace_bytes;

    FFTPlan(Lattice lattice, int batch) {
        int fft_shape[] = {lattice.shape[2], lattice.shape[1], lattice.shape[0]};
        check(cufftCreate(&handle));
        check(cufftMakePlanMany(handle, 3, fft_shape, nullptr, 1, 0, nullptr, 1, 0,
                                CUFFT_D2Z, num_operators * batch, &workspace_bytes));
    }
    ~FFTPlan() { cufftDestroy(handle); }
};

struct Momenta {
    std::vector<std::array<int, 3>> xyz;
    std::vector<int> fft_index;
    size_t spectrum_size;

    Momenta(Lattice lattice, int max_n2) {
        int limit = std::sqrt(max_n2);
        for (int mu = 0; mu < 3; ++mu)
            if (2 * limit >= lattice.shape[mu])
                throw std::runtime_error("Momentum cutoff reaches the lattice Nyquist mode");
        // cuFFT D2Z packs the fastest (x) axis, with y and z periodic.
        int nx = lattice.shape[0] / 2 + 1;
        int ny = lattice.shape[1], nz = lattice.shape[2];
        spectrum_size = size_t(nx) * ny * nz;
        for (int z = -limit; z <= limit; ++z)
            for (int y = -limit; y <= limit; ++y)
                for (int x = 0; x <= limit; ++x) {
                    if (x*x + y*y + z*z > max_n2) continue;
                    if (x == 0 && (y < 0 || (y == 0 && z < 0))) continue;
                    xyz.push_back({x, y, z});
                    fft_index.push_back(x + nx * ((y + ny) % ny + ny * ((z + nz) % nz)));
                }
    }
};

void h5check(herr_t status, const char* what) {
    if (status < 0) throw std::runtime_error(what);
}

struct H5File {
    hid_t id;
    explicit H5File(const std::string& path) : id(H5Fcreate(path.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT)) {
        if (id < 0) throw std::runtime_error("Cannot create " + path);
    }
    ~H5File() { if (id >= 0) H5Fclose(id); }

    void close() {
        h5check(H5Fflush(id, H5F_SCOPE_LOCAL), "Flush output");
        h5check(H5Fclose(id), "Close output");
        id = -1;
    }

    hid_t dataset(const char* name, hid_t type, std::initializer_list<hsize_t> shape) const {
        hid_t space = H5Screate_simple(shape.size(), shape.begin(), nullptr);
        hid_t result = H5Dcreate2(id, name, type, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        H5Sclose(space);
        if (result < 0) throw std::runtime_error(std::string("Cannot create dataset ") + name);
        return result;
    }

    void write(const char* name, hid_t type, std::initializer_list<hsize_t> shape,
               const void* values) const {
        hid_t data = dataset(name, type, shape);
        h5check(H5Dwrite(data, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values), name);
        h5check(H5Dclose(data), "Close dataset");
    }
};

void self_test() {
    Lattice lattice({2, 3, 4, 5});
    for (size_t i = 0; i < lattice.volume; ++i)
        for (int mu = 0; mu < 4; ++mu)
            if (lattice.shift(lattice.shift(i, mu, 1), mu, -1) != i)
                throw std::runtime_error("Periodic shift self-test failed");
    std::vector<Matrix> gauge(4 * lattice.volume, Matrix::unit());
    auto smeared = stout_link(gauge.data(), lattice, 0, 2, 0.129);
    if (smeared.trace().x != 3.0) throw std::runtime_error("Unit stout self-test failed");
    // A single diagonal phase changes three plaquettes at the origin.
    double theta = 0.2;
    gauge[0].value[0][0] = {std::cos(theta), std::sin(theta)};
    gauge[0].value[1][1] = {std::cos(theta), -std::sin(theta)};
    double loops[num_operators]{};
    double plaq = local_loops(gauge.data(), lattice, 0, loops);
    if (std::abs(plaq - (12.0 + 6.0 * std::cos(theta))) > 1e-14)
        throw std::runtime_error("Local plaquette self-test failed");
    for (double v : loops)
        if (std::abs(v) > 1e-14) throw std::runtime_error("Local loop self-test failed");

    // The xy clover adjacent to the link contributes to xx and yy.
    double adjacent[num_operators]{};
    local_loops(gauge.data(), lattice, lattice.stride[1], adjacent);
    double trace_f_squared = std::pow(std::sin(theta), 2) / 8;
    for (int op = 0; op < num_operators; ++op) {
        double expected = (op == 0 || op == 4) ? trace_f_squared : 0.0;
        if (std::abs(adjacent[op] - expected) > 1e-14)
            throw std::runtime_error("Clover normalization self-test failed");
    }
    if (Momenta(Lattice({64, 64, 64, 128}), 64).xyz.size() != 1055)
        throw std::runtime_error("Momentum count self-test failed");
    std::cout << "Host self-tests passed\n";
}

// Slurm may expose one GPU per rank or all allocated GPUs on a node.
void select_gpu() {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int local_rank, local_size, visible;
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_size(node, &local_size);
    check(cudaGetDeviceCount(&visible));
    int device = visible == 1 ? 0 : local_rank;
    check(cudaSetDevice(device));
    cudaDeviceProp hardware;
    check(cudaGetDeviceProperties(&hardware, device));
    std::vector<cudaUUID_t> ids(local_size);
    MPI_Allgather(&hardware.uuid, sizeof(cudaUUID_t), MPI_BYTE,
                  ids.data(), sizeof(cudaUUID_t), MPI_BYTE, node);
    MPI_Comm_free(&node);
    for (int i = 0; i < local_rank; ++i)
        if (std::memcmp(&ids[i], &hardware.uuid, sizeof(cudaUUID_t)) == 0)
            throw std::runtime_error("Two ranks share a GPU. Check the launcher GPU binding.");
}

// Each rank owns [begin, end) in global time. One extra slice at each end
// supplies the neighbors needed by both stout staples and clover leaves.
struct TimeSlab {
    int rank, ranks, nt, begin, end, halo;
    Lattice lattice;
    std::vector<Matrix> send, receive;

    explicit TimeSlab(Lattice full) : nt(full.shape[3]), lattice(full) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        if (ranks > nt) throw std::runtime_error("More MPI ranks than time slices");
        begin = nt * rank / ranks;
        end = nt * (rank + 1) / ranks;
        halo = ranks > 1 ? 1 : 0;
        auto dims = full.shape;
        dims[3] = end - begin + 2 * halo;
        lattice = Lattice(dims);
        if (halo) {
            if (4 * lattice.spatial * sizeof(Matrix) > std::numeric_limits<int>::max())
                throw std::runtime_error("One gauge slice exceeds MPI byte count");
            send.resize(4 * lattice.spatial);
            receive.resize(send.size());
        }
    }

    // Stage one slice at a time in host memory so MPI need not be CUDA-aware.
    void exchange(Matrix* field) {
        if (!halo) return;
        int left = (rank + ranks - 1) % ranks;
        int right = (rank + 1) % ranks;
        int last = end - begin;
        int bytes = send.size() * sizeof(Matrix);
        auto transfer = [&](int from, int to, int dest, int source) {
            check(cudaMemcpy(send.data(), field + from * send.size(), bytes, cudaMemcpyDeviceToHost));
            MPI_Sendrecv(send.data(), bytes, MPI_BYTE, dest, 0,
                         receive.data(), bytes, MPI_BYTE, source, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            check(cudaMemcpy(field + to * send.size(), receive.data(), bytes, cudaMemcpyHostToDevice));
        };
        transfer(1, last + 1, left, right);
        transfer(last, 0, right, left);
    }

    // Gather only the selected momenta, in [operator, global t, momentum] order.
    void gather(const std::vector<cufftDoubleComplex>& local,
                std::vector<cufftDoubleComplex>& global, int nmom) const {
        if (ranks == 1) return;
        std::vector<int> counts(ranks), offsets(ranks);
        for (int r = 0; r < ranks; ++r) {
            offsets[r] = (nt * r / ranks) * nmom * 2;
            counts[r] = (nt * (r + 1) / ranks) * nmom * 2 - offsets[r];
        }
        for (int op = 0; op < num_operators; ++op) {
            auto* target = rank == 0 ? global.data() + size_t(op) * nt * nmom : nullptr;
            MPI_Gatherv(local.data() + size_t(op) * (end - begin) * nmom, counts[rank], MPI_DOUBLE,
                        target, counts.data(), offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }
};


void run(int max_n2, double rho, const std::vector<int>& stouts, char** files, int num_files) {
    std::ifstream first(files[0], std::ios::binary);
    Lattice full = read_header(first).lattice;
    TimeSlab slab(full);
    Lattice lattice = slab.lattice;
    size_t nt = slab.end - slab.begin;
    size_t first_site = slab.halo * lattice.spatial;
    size_t num_links = 4 * nt * lattice.spatial;
    size_t file_start = 4 * slab.begin * lattice.spatial;
    first.close();
    if (lattice.spatial > std::numeric_limits<int>::max())
        throw std::runtime_error("Spatial volume exceeds cuFFT 32-bit shape support");

    auto setup_start = Clock::now();
    cudaDeviceProp hardware;
    select_gpu();
    int device;
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&hardware, device));
    std::cout << slab.ranks << " GPU(s), global T = " << slab.nt << ", rank 0 owns "
              << nt << " slices\n";
    int batch = std::min(4, int(nt));
    size_t batch_volume = lattice.spatial * batch;
    Momenta momenta(lattice, max_n2);
    int nmom = momenta.xyz.size();
    if (2LL * slab.nt * nmom > std::numeric_limits<int>::max() ||
        1LL * num_operators * batch * nmom > std::numeric_limits<int>::max())
        throw std::runtime_error("Too many momentum modes for MPI or GPU indexing");
    size_t blocks_per_batch = (batch_volume + block_size - 1) / block_size;
    size_t num_sums = ((nt + batch - 1) / batch) * blocks_per_batch;
    size_t spectrum_count = num_operators * batch * momenta.spectrum_size;
    size_t selected_count = size_t(num_operators) * batch * nmom;
    size_t bytes_free, bytes_total;
    check(cudaMemGetInfo(&bytes_free, &bytes_total));
    size_t buffers = 2 * 4 * lattice.volume * sizeof(Matrix)
                   + (num_operators * batch_volume + num_sums) * sizeof(double)
                   + (spectrum_count + selected_count) * sizeof(cufftDoubleComplex)
                   + nmom * sizeof(int);
    std::cout << "GPU " << hardware.name << ", fixed buffers " << buffers
              << " bytes, initially free " << bytes_free << " of " << bytes_total << " bytes\n";
    if (buffers > bytes_free) throw std::runtime_error("Fixed buffers exceed available GPU memory");

    FFTPlan fft(lattice, batch);
    DeviceBuffer<Matrix> gauge(4 * lattice.volume), next(4 * lattice.volume);
    DeviceBuffer<double> fields(num_operators * batch_volume), plaquette_sums(num_sums);
    std::vector<double> host_sums(num_sums);
    DeviceBuffer<cufftDoubleComplex> spectrum(spectrum_count), selected(selected_count);
    DeviceBuffer<int> mode_indices(nmom);
    check(cudaMemcpy(mode_indices.ptr, momenta.fft_index.data(), nmom * sizeof(int),
                     cudaMemcpyHostToDevice));
    std::vector<cufftDoubleComplex> host_selected(selected_count);
    std::vector<cufftDoubleComplex> local_loops_host(num_operators * nt * nmom);
    std::vector<cufftDoubleComplex> gathered;
    if (slab.rank == 0 && slab.ranks > 1)
        gathered.resize(size_t(num_operators) * slab.nt * nmom);
    const auto& host_loops = slab.ranks == 1 ? local_loops_host : gathered;
    std::cout << "CUDA FFT workspace " << fft.workspace_bytes << " bytes, "
              << nmom << " momenta\n";
    check(cudaMemGetInfo(&bytes_free, &bytes_total));
    std::cout << "GPU memory used after setup " << bytes_total - bytes_free << " bytes\n";
    report("CUDA and FFT setup", setup_start);

    for (int config = 0; config < num_files; config += 2) {
        std::cout << "\n------------------------ Configuration " << config / 2 + 1
                  << " / " << num_files / 2 << " ------------------------\n";
        auto config_start = Clock::now();
        std::cout << "Gauge " << files[config] << " -> " << files[config + 1] << '\n';
        std::ifstream input(files[config], std::ios::binary);
        IldgHeader header = read_header(input);
        if (header.lattice.shape != full.shape)
            throw std::runtime_error("All configurations in one invocation must have the same shape");
        Matrix* current = gauge.ptr;
        Matrix* other = next.ptr;
        if (header.precision == 64) load_gauge<double, std::uint64_t>(input, header, current + 4 * first_site, file_start, num_links);
        else load_gauge<float, std::uint32_t>(input, header, current + 4 * first_site, file_start, num_links);
        report("Gauge load and upload", config_start);
        slab.exchange(current);

        std::optional<H5File> output;
        hid_t complex_type = -1, loops = -1, filespace = -1, memspace = -1;
        hsize_t global_nt = slab.nt;
        hsize_t slab_count[] = {1, num_operators, global_nt, hsize_t(nmom)};
        if (slab.rank == 0) {
            output.emplace(files[config + 1]);
            hsize_t n = nmom;
            output->write("mvec", H5T_NATIVE_INT, {n, 3}, momenta.xyz.data());
            output->write("stout_steps", H5T_NATIVE_INT, {stouts.size()}, stouts.data());
            hid_t names = H5Tcopy(H5T_C_S1);
            h5check(H5Tset_size(names, sizeof(operators[0])), "Set operator name width");
            output->write("operators", names, {num_operators}, operators);
            H5Tclose(names);

            // h5py reads the cuFFT double pair directly as complex128 with these field names.
            complex_type = H5Tcreate(H5T_COMPOUND, sizeof(cufftDoubleComplex));
            h5check(H5Tinsert(complex_type, "r", HOFFSET(cufftDoubleComplex, x), H5T_NATIVE_DOUBLE), "Real part");
            h5check(H5Tinsert(complex_type, "i", HOFFSET(cufftDoubleComplex, y), H5T_NATIVE_DOUBLE), "Imaginary part");
            loops = output->dataset("loops", complex_type, {stouts.size(), num_operators, global_nt, n});
            filespace = H5Dget_space(loops);
            memspace = H5Screate_simple(4, slab_count, nullptr);
        }
        int previous = 0;
        for (size_t level = 0; level < stouts.size(); ++level) {
            int stout = stouts[level];
            auto phase_start = Clock::now();
            for (; previous < stout; ++previous) {
                size_t blocks = (num_links + block_size - 1) / block_size;
                stout_step<<<blocks, block_size>>>(current, other, lattice, rho, 4 * first_site, num_links);
                check(cudaGetLastError());
                std::swap(current, other);
                slab.exchange(current);
            }
            check(cudaDeviceSynchronize());
            report("Stout " + std::to_string(stout) + " smear", phase_start);

            phase_start = Clock::now();
            for (size_t t = 0; t < nt; t += batch) {
                int active = std::min<size_t>(batch, nt - t);
                measure<<<blocks_per_batch, block_size>>>(
                    current, lattice, first_site + t * lattice.spatial, active * lattice.spatial,
                    batch_volume, fields.ptr, plaquette_sums.ptr + (t / batch) * blocks_per_batch);
                check(cudaGetLastError());
                check(cufftExecD2Z(fft.handle, fields.ptr, spectrum.ptr));
                select_modes<<<(selected_count + block_size - 1) / block_size, block_size>>>(
                    spectrum.ptr, momenta.spectrum_size, mode_indices.ptr, nmom, batch, selected.ptr);
                check(cudaGetLastError());
                check(cudaMemcpy(host_selected.data(), selected.ptr,
                                 selected_count * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost));
                for (int op = 0; op < num_operators; ++op)
                    std::copy_n(host_selected.data() + size_t(op) * batch * nmom, active * nmom,
                                local_loops_host.data() + (op * nt + t) * nmom);
            }
            check(cudaMemcpy(host_sums.data(), plaquette_sums.ptr, num_sums * sizeof(double),
                             cudaMemcpyDeviceToHost));
            double local_plaq = std::accumulate(host_sums.begin(), host_sums.end(), 0.0);
            double plaq = 0;
            MPI_Reduce(&local_plaq, &plaq, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
            slab.gather(local_loops_host, gathered, nmom);
            if (slab.rank != 0) continue;
            report("Stout " + std::to_string(stout) + " measure and FFT", phase_start);

            if (std::any_of(host_loops.begin(), host_loops.end(), [](const auto& value) {
                    return !std::isfinite(value.x) || !std::isfinite(value.y);
                }))
                throw std::runtime_error("Non-finite gluon loop for " + std::string(files[config])
                                         + " at stout " + std::to_string(stout));
            plaq /= 18.0 * full.volume;
            if (!std::isfinite(plaq)) throw std::runtime_error("Non-finite plaquette");
            std::cout << "Stout " << stout << " plaquette " << std::setprecision(14) << plaq << '\n';

            phase_start = Clock::now();
            hsize_t slab_start[] = {level, 0, 0, 0};
            h5check(H5Sselect_hyperslab(filespace, H5S_SELECT_SET, slab_start, nullptr, slab_count, nullptr),
                    "Select stout level");
            h5check(H5Dwrite(loops, complex_type, memspace, filespace, H5P_DEFAULT, host_loops.data()),
                    "Write loops");
            report("Stout " + std::to_string(stout) + " HDF5 write", phase_start);
        }
        if (slab.rank != 0) continue;
        H5Sclose(memspace);
        H5Sclose(filespace);
        h5check(H5Dclose(loops), "Close loops dataset");
        h5check(H5Tclose(complex_type), "Close complex datatype");
        output->close();
        report("FINISHED " + std::string(files[config]), config_start);
    }
}

int main(int argc, char** argv) {
    auto start = Clock::now();
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 0) std::cout.setstate(std::ios::failbit);
    try {
        std::cout << std::unitbuf;
        report("MPI startup", start);
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            self_test();
            MPI_Finalize();
            return 0;
        }
        if (argc < 6 || (argc - 4) % 2)
            throw std::runtime_error("Usage: GluonLoops MAX_N2 RHO STOUT_STEPS GAUGE OUT.h5 [GAUGE OUT.h5 ...]");
        int max_n2 = std::stoi(argv[1]);
        double rho = std::stod(argv[2]);
        std::vector<int> stouts;
        std::istringstream levels(argv[3]);
        for (std::string value; std::getline(levels, value, ',');) stouts.push_back(std::stoi(value));
        if (max_n2 < 0 || !(rho >= 0.0 && rho <= 0.15) || stouts.empty() || stouts.front() < 0 ||
            std::adjacent_find(stouts.begin(), stouts.end(), std::greater_equal<int>()) != stouts.end())
            throw std::runtime_error("Use nonnegative MAX_N2, 0 <= RHO <= 0.15, and increasing stout levels");
        run(max_n2, rho, stouts, argv + 4, argc - 4);
        MPI_Finalize();
    } catch (const std::exception& error) {
        std::cerr << "Rank " << rank << " " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    if (rank == 0) {
        const int configurations = (argc - 4) / 2;
        const double seconds = elapsed_seconds(start);
        std::cout << "\nTOTAL " << configurations
                  << (configurations == 1 ? " configuration in " : " configurations in ")
                  << std::fixed << std::setprecision(2) << seconds << " s ("
                  << seconds / configurations << " s/config)\n";
    }
}
