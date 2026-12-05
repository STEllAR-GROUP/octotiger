#include "octotiger/grid.hpp"
#include "octotiger/options.hpp"
#include "octotiger/cuda_util/cuda_helper.hpp"
#include "octotiger/gravity/hanawa_cuda.hpp"
#include "octotiger/gravity/hanawa_mass.hpp"
#include <cuda_buffer_util.hpp>
#include <aggregation_manager.hpp>
#include <hpx/synchronization/once.hpp>

namespace {
using namespace octotiger::hanawa::cuda;
constexpr char pool_name[]="hanawa_gravity_sources";
using pool=aggregation_pool<pool_name,hpx::cuda::experimental::cuda_executor,pool_strategy>;

void submit(int count,const double* host_input,double* host_output,double* input,
        double* output,int* error,cudaStream_t stream) {
    *error=cudaMemcpyAsync(input,host_input,count*input_size*sizeof(double),cudaMemcpyHostToDevice,stream);
    if (*error==cudaSuccess) *error=launch(input,output,count,stream);
    if (*error==cudaSuccess)
        *error=cudaMemcpyAsync(host_output,output,count*output_size*sizeof(double),cudaMemcpyDeviceToHost,stream);
}
}

void grid::add_hanawa_sources_cuda(const hanawa_mass_halo& halo) {
    using namespace octotiger::hanawa::cuda;
    static hpx::once_flag initialized;
    hpx::call_once(initialized,[] {
        pool::init(16,opts().max_kernels_fused,Aggregated_Executor_Modes::EAGER,opts().number_gpus);
    });
    auto slice=pool::request_executor_slice().value().get();
    const auto count=slice.number_slices;
    auto hp=slice.make_allocator<double,recycler::detail::cuda_pinned_allocator<double>>();
    auto ip=slice.make_allocator<int,recycler::detail::cuda_pinned_allocator<int>>();
    auto dp=slice.make_allocator<double,recycler::detail::cuda_device_allocator<double>>();
    std::vector<double,decltype(hp)> input(count*input_size,hp),output(count*output_size,hp);
    std::vector<int,decltype(ip)> error(1,ip);
    recycler::cuda_aggregated_device_buffer<double,decltype(dp)> din(count*input_size,dp),dout(count*output_size,dp);
    double* p=input.data()+slice.id*input_size;
    double* result=output.data()+slice.id*output_size;
#ifndef NDEBUG
    std::fill_n(result,output_size,std::numeric_limits<double>::signaling_NaN());
    if (slice.id==0) error[0]=-1;
#endif
    std::copy_n(hanawa_potential(),phi_size,p);
    double* rho=p+phi_size;
    for (int i=-1; i<=n; ++i) for (int j=-1; j<=n; ++j) {
        std::copy_n(U[rho_i].data()+hindex(i+H_BW,j+H_BW,H_BW-1),n+2,rho);
        rho+=n+2;
    }
    for (int d=0; d<3; ++d)
        octotiger::hanawa::mass_faces<n>::pack(d,F[d][rho_i].data(),halo,rho+d*mass_size);
    p[metadata]=dx;
    std::copy_n(xmin.begin(),3,p+metadata+1);
    p[metadata+4]=omega;
    slice.wrap_async([&] {
        int* status=error.data();
        *status=cudaSuccess;
        return hpx::async(slice.get_underlying_executor(),submit,int(count),input.data(),output.data(),
            din.device_side_buffer,dout.device_side_buffer,status).then([status,device=slice.parent.gpu_id](auto ready) {
                try {ready.get();}
                catch (...) {
                    auto e=cudaSetDevice(device);
                    if (e==cudaSuccess) e=cudaDeviceSynchronize();
                    if (*status==cudaSuccess) *status=e==cudaSuccess ? cudaErrorUnknown : e;
                }
            });
    }).get();
    if (error[0]!=cudaSuccess)
        throw std::runtime_error(std::string("CUDA gravity source kernel: ")+cudaGetErrorString(cudaError_t(error[0])));
    const int field[]={sx_i,sy_i,sz_i,lx_i,ly_i,lz_i,egas_i};
    for (int f=0; f<7; ++f)
        for (int c=0; c<cells; ++c) dUdt[field[f]][c]+=result[f*cells+c];
}
