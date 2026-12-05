// Distributed under the Boost Software License, Version 1.0.
#include "bench.hpp"
#include "octotiger/unitiger/ppm4_cuda_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace bench {
namespace {
using namespace octotiger::ppm4::gpu;
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> struct device_free { void operator()(T* p) const { cudaFree(p); } };
template<class T> auto device(std::size_t count) {
    T* p;
    check(cudaMalloc(&p,count*sizeof(T)));
    return std::unique_ptr<T,device_free<T>>(p);
}
template<class T> struct host_free { void operator()(T* p) const { cudaFreeHost(p); } };
template<class T> auto pinned(std::size_t count) {
    T* p;
    check(cudaMallocHost(&p,count*sizeof(T)));
    return std::unique_ptr<T,host_free<T>>(p);
}
struct event {
    cudaEvent_t handle;
    event() { check(cudaEventCreate(&handle)); }
    ~event() { cudaEventDestroy(handle); }
};
struct stream {
    cudaStream_t handle;
    stream() { check(cudaStreamCreateWithFlags(&handle,cudaStreamNonBlocking)); }
    ~stream() { cudaStreamDestroy(handle); }
};
} // namespace

void cuda(const settings& s,const std::vector<block>& blocks) {
    const layout shape{n,nf};
    if (shape.output()!=result_size) throw std::logic_error("incompatible GPU output layout");
    check(cudaSetDevice(0));
    cudaDeviceProp props;
    check(cudaGetDeviceProperties(&props,0));
    std::printf("# device,%s,sm_%d%d\n",props.name,props.major,props.minor);
    eos_config eos;
    eos.gamma=physics::fgamma_; eos.dual_switch=physics::de_switch_1;
    eos.A=physics::A_; eos.B=physics::B_; eos.gas=physics::IPR_IC_; eos.radiation=physics::IPR_RC_;
    eos.tolerance=physics::IPR_NR_tol; eos.energy_floor=physics::IPR_eint_floor; eos.iterations=physics::IPR_NR_maxiter;
    std::copy_n(physics::mu_,nf-physics::spc_i,eos.mu);
    initialize_eos(0,eos,nf-physics::spc_i);

    const std::size_t ni=std::size_t(s.batch)*shape.input(), no=std::size_t(s.batch)*shape.output();
    auto input=pinned<double>(2*ni), output_host=pinned<double>(2*no);
    auto input_dev=device<double>(2*ni), output_dev=device<double>(2*no);
    auto status=device<int>(2*s.batch);
    std::size_t largest=0;
    for (int v=0;v<4;++v) {
        const auto doubles=std::size_t(shape.work(static_cast<variant>(v)));
        largest=std::max(largest,doubles);
        std::printf("# scratch_bytes_per_block,cuda,%d,%zu\n",v,doubles*sizeof(double));
    }
    auto work=device<double>(largest*s.batch);
    for (std::size_t b=0;b<blocks.size();++b) {
        const auto& input_block=blocks[b];
        double* dst=input.get()+b*shape.input();
        for (const auto& f:input_block.u) dst=std::copy(f.begin(),f.end(),dst);
        constexpr int stride[]={pitch*pitch,pitch,1};
        for (int d=0;d<3;++d) for (int i=0;i<pitch;++i) *dst++=input_block.x[d][i*stride[d]];
        *dst++=input_block.x[0][pitch*pitch]-input_block.x[0][0];
        *dst=input_block.omega;
    }
    stream queue;
    const auto push=[&](int group) {
        check(cudaMemcpyAsync(input_dev.get()+group*ni,input.get()+group*ni,ni*sizeof(double),
            cudaMemcpyHostToDevice,queue.handle));
    };
    const auto pull=[&](int group) {
        check(cudaMemcpyAsync(output_host.get()+group*no,output_dev.get()+group*no,no*sizeof(double),
            cudaMemcpyDeviceToHost,queue.handle));
    };
    const auto solve=[&](int v,int group) {
        check(launch(static_cast<variant>(v),shape,s.batch,input_dev.get()+group*ni,
            output_dev.get()+group*no,work.get(),status.get()+group*s.batch,queue.handle));
    };
    push(0); push(1);
    check(cudaStreamSynchronize(queue.handle));

    if (!s.time_only) {
        output baseline(blocks.size()), actual(blocks.size());
        auto status_host=pinned<int>(2*s.batch);
        host_reference(blocks,baseline);
        for (int v=0;v<4;++v) if (s.variant==-1 || s.variant==v) {
            check(cudaMemsetAsync(output_dev.get(),0xff,2*no*sizeof(double),queue.handle));
            for (int g=0;g<2;++g) { solve(v,g); pull(g); }
            check(cudaMemcpyAsync(status_host.get(),status.get(),2*s.batch*sizeof(int),
                cudaMemcpyDeviceToHost,queue.handle));
            check(cudaStreamSynchronize(queue.handle));
            for (std::size_t b=0;b<blocks.size();++b) {
                if (status_host.get()[b]) throw std::runtime_error("GPU rejected physical benchmark input");
                std::copy_n(output_host.get()+b*shape.output(),shape.output(),actual.at(b));
            }
            compare("cuda",v,s.batch,baseline,actual);
        }
    }
    if (s.verify_only) return;
    event first,last;
    for (bool copies:{false,true}) {
        measure(s,copies ? "pinned_copies" : "resident",[&](int v,int repeats) {
            check(cudaEventRecord(first.handle,queue.handle));
            for (int r=0;r<repeats;++r) for (int g=0;g<2;++g) {
                if (copies) push(g);
                solve(v,g);
                if (copies) pull(g);
            }
            check(cudaEventRecord(last.handle,queue.handle));
            check(cudaEventSynchronize(last.handle));
            float ms;
            check(cudaEventElapsedTime(&ms,first.handle,last.handle));
            return .001*ms;
        });
    }
}
} // namespace bench
