// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/unitiger/ppm4_cuda.hpp"
#include "octotiger/cuda_util/cuda_helper.hpp"
#include "octotiger/unitiger/ppm4_cuda_kernels.hpp"
#include "octotiger/unitiger/hydro_impl/hydro_performance_counters.hpp"

#include <aggregation_manager.hpp>
#include <cuda_buffer_util.hpp>
#include <hpx/synchronization/once.hpp>
#include <stream_manager.hpp>

#include <algorithm>
#include <cstring>
#include <mutex>

namespace {
using namespace octotiger::ppm4::gpu;
constexpr auto kernel = variant::OCTOTIGER_PPM4_CUDA_KERNEL;
using exec_type=hpx::cuda::experimental::cuda_executor;
static const char pool_name[]="ppm4_cuda";
using batch_pool=aggregation_pool<pool_name,exec_type,pool_strategy>;

void submit(layout b,int count,const double* host_input,double* host_output,
        double* input,double* output,double* work,int* invalid,int* status,cudaStream_t stream) {
    *status=cudaMemcpyAsync(input,host_input,std::size_t(count)*b.input()*sizeof(double),
        cudaMemcpyHostToDevice,stream);
    if (*status==cudaSuccess) *status=launch(kernel,b,count,input,output,work,invalid,stream);
    if (*status==cudaSuccess)
        *status=cudaMemcpyAsync(host_output,output,std::size_t(count)*b.output()*sizeof(double),
            cudaMemcpyDeviceToHost,stream);
}

void set_physics(std::size_t device,int nf) {
    using phys=physics<3>;
    static std::once_flag initialized[recycler::max_number_gpus];
    std::call_once(initialized[device],[&] {
        eos_config config;
        config.gamma=phys::fgamma_; config.dual_switch=phys::de_switch_1;
        config.A=phys::A_; config.B=phys::B_;
        config.gas=phys::IPR_IC_; config.radiation=phys::IPR_RC_;
        config.tolerance=phys::IPR_NR_tol; config.energy_floor=phys::IPR_eint_floor;
        config.iterations=phys::IPR_NR_maxiter;
        if (config.radiation!=0.)
            std::copy_n(phys::mu_.begin(),nf-phys::spc_i,config.mu);
        initialize_eos(device,config,config.radiation!=0. ? nf-phys::spc_i : 0);
    });
}
} // namespace

timestep_t launch_ppm4_cuda(const hydro::state_type& u,const hydro::x_type& x,double omega,
        std::size_t preferred_device,std::vector<hydro_state_t<std::vector<safe_real>>>& flux) {
    using namespace octotiger::ppm4::gpu;
    static_assert(NDIM==3 && H_BW==3 && physics<3>::spc_i==species_begin);
    const layout b{INX,static_cast<int>(u.size())};
    if (!opts().number_gpus || !opts().executors_per_gpu || !opts().max_kernels_fused)
        throw std::invalid_argument("CUDA PPM4 requires a GPU, an executor, and a nonzero batch size");
    if (b.nf<species_begin || b.nf>max_fields || preferred_device>=opts().number_gpus)
        throw std::invalid_argument("Invalid CUDA PPM4 field count or device");
    static hpx::once_flag pool_initialized;
    hpx::call_once(pool_initialized,[] {
        batch_pool::init(16,opts().max_kernels_fused,Aggregated_Executor_Modes::EAGER,opts().number_gpus);
    });
    auto slice=batch_pool::request_executor_slice().value().get();
    // Cppuddle selects both admission and aggregation by HPX worker. An HPX
    // task may migrate while waiting, so the actual slice owns all buffers.
    const auto device=slice.parent.gpu_id;
    set_physics(device,b.nf);
    const std::size_t count=slice.number_slices;
    auto pinned=slice.make_allocator<double,recycler::detail::cuda_pinned_allocator<double>>();
    auto pinned_int=slice.make_allocator<int,recycler::detail::cuda_pinned_allocator<int>>();
    auto gpu=slice.make_allocator<double,recycler::detail::cuda_device_allocator<double>>();
    auto gpu_int=slice.make_allocator<int,recycler::detail::cuda_device_allocator<int>>();
    std::vector<double,decltype(pinned)> host_input(count*b.input(),pinned),host_output(count*b.output(),pinned);
    std::vector<int,decltype(pinned_int)> error(1,pinned_int);
    recycler::cuda_aggregated_device_buffer<double,decltype(gpu)> input(count*b.input(),gpu);
    recycler::cuda_aggregated_device_buffer<double,decltype(gpu)> output(count*b.output(),gpu);
    recycler::cuda_aggregated_device_buffer<double,decltype(gpu)> work(count*b.work(kernel),gpu);
    recycler::cuda_aggregated_device_buffer<int,decltype(gpu_int)> invalid(count,gpu_int);
    double* packed=host_input.data()+slice.id*b.input();
    const double* result=host_output.data()+slice.id*b.output();
#ifndef NDEBUG
    std::fill_n(packed,b.input(),std::numeric_limits<double>::signaling_NaN());
    std::fill_n(host_output.data()+slice.id*b.output(),b.output(),std::numeric_limits<double>::signaling_NaN());
    if (slice.id==0) error[0]=-1;
#endif
    for (int field=0;field<b.nf;++field)
        std::memcpy(packed+field*b.cells(),u[field].data(),b.cells()*sizeof(double));
    const int p=b.pitch(), strides[]={p*p,p,1};
    for (int d=0;d<3;++d) for (int i=0;i<p;++i)
        packed[b.nf*b.cells()+d*p+i]=x[d][i*strides[d]];
    packed[b.input()-2]=x[0][strides[0]]-x[0][0];
    packed[b.input()-1]=omega;
    slice.wrap_async([&] {
        int* status=error.data();
        *status=cudaSuccess;
        return hpx::async(slice.get_underlying_executor(),submit,b,static_cast<int>(count),host_input.data(),
            host_output.data(),input.device_side_buffer,output.device_side_buffer,work.device_side_buffer,
            invalid.device_side_buffer,status).then([status,device](auto ready) {
                try {ready.get();}
                catch (...) {
                    // Previously enqueued operations must retire before their
                    // buffers are recycled, even when HPX fails to add an event.
                    auto err=cudaSetDevice(device);
                    if (err==cudaSuccess) err=cudaDeviceSynchronize();
                    if (*status==cudaSuccess) *status=err==cudaSuccess ? cudaErrorUnknown : err;
                }
            });
    }).get();
    if (error[0]!=cudaSuccess)
        throw std::runtime_error(std::string("CUDA PPM4: ")+cudaGetErrorString(static_cast<cudaError_t>(error[0])));
    const double* peak=result+3*b.nf*b.faces();
    if (!(peak[0]>0.)) throw std::domain_error("CUDA PPM4: inadmissible state after donor-cell fallback");
    // Each normal-plane slice uses compact physical faces, including both
    // exterior boundaries; copy the final mass flux along with every field.
    for (int d=0;d<3;++d) for (int f=0;f<b.nf;++f) {
        const double* values=result+(d*b.nf+f)*b.faces();
        for (int n=0;n<=INX;++n) for (int y=0;y<INX;++y) {
            if (d!=2) {
                const int i=d==0?n:y, j=d==0?y:n;
                std::copy_n(values+(n*INX+y)*INX,INX,flux[d][f].begin()+findex(i,j,0));
            } else for (int z=0;z<INX;++z)
                flux[d][f][findex(y,z,n)]=values[(n*INX+y)*INX+z];
        }
    }
    timestep_t ts{};
    ts.a=peak[0]; ts.dim=static_cast<int>(peak[1]);
    ts.x=peak[2]; ts.y=peak[3]; ts.z=peak[4];
    ts.ul.assign(peak+5,peak+5+b.nf); ts.ur.assign(peak+5+b.nf,peak+5+2*b.nf);
    ++octotiger::hydro::hydro_cuda_gpu_subgrids_processed;
    if (slice.id==0) ++octotiger::hydro::hydro_cuda_gpu_aggregated_subgrids_launches;
    return ts;
}
