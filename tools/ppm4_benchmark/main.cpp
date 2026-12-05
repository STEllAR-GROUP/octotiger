// Distributed under the Boost Software License, Version 1.0.
#include "bench.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace bench {
namespace {
int number(const char* arg) {
    int value;
    const std::string_view text(arg);
    const auto conv=std::from_chars(text.begin(),text.end(),value);
    if (conv.ec!=std::errc{} || conv.ptr!=text.end() || value<0)
        throw std::invalid_argument("expected a non-negative integer");
    return value;
}
double quantile(const std::vector<double>& sorted,double q) {
    const double pos=q*(sorted.size()-1);
    const auto lo=static_cast<std::size_t>(pos), hi=static_cast<std::size_t>(std::ceil(pos));
    return sorted[lo]+(pos-lo)*(sorted[hi]-sorted[lo]);
}
} // namespace

void measure(const settings& s,const char* path,const runner& run) {
    std::vector<int> variants;
    for (int v=0;v<4;++v) if (s.variant==-1 || v==s.variant) variants.push_back(v);
    for (int w=0;w<s.warmup;++w)
        for (std::size_t i=0;i<variants.size();++i) run(variants[(i+w)%variants.size()],s.repeats);
    std::array<std::vector<double>,4> times;
    for (int sample=0;sample<s.samples;++sample) {
        for (std::size_t i=0;i<variants.size();++i) {
            const int v=variants[(i+sample)%variants.size()];
            const double seconds=run(v,s.repeats);
            if (!(seconds>0 && std::isfinite(seconds))) throw std::runtime_error("invalid elapsed time");
            times[v].push_back(seconds);
        }
    }
    const double updates=double(2*s.batch)*interior*s.repeats;
    for (int v:variants) {
        auto& t=times[v];
        for (int sample=0;sample<s.samples;++sample)
            std::printf("sample,%s,%s,%d,%d,%d,%d,%.12g,%.12g\n",
                s.backend.c_str(),path,v,s.batch,sample,s.repeats,t[sample],updates/t[sample]);
        std::sort(t.begin(),t.end());
        const double median=quantile(t,.5);
        std::printf("summary,%s,%s,%d,%d,%d,%d,%.12g,%.12g,%.12g,%.12g\n",
            s.backend.c_str(),path,v,s.batch,s.samples,s.repeats,quantile(t,.25),median,
            quantile(t,.75),updates/median);
    }
}
} // namespace bench

int main(int argc,char** argv) {
    try {
        bench::settings s;
        for (int i=1;i<argc;++i) {
            const std::string_view opt(argv[i]);
            if (opt=="--help") {
                std::puts("ppm4_benchmark [--backend cpu|cuda] [--batch N] [--samples N] [--repeats N] "
                    "[--warmup N] [--variant 0|1|2|3] [--verify-only|--time-only]");
                return 0;
            } else if (opt=="--verify-only") s.verify_only=true;
            else if (opt=="--time-only") s.time_only=true;
            else {
                if (++i==argc) throw std::invalid_argument("missing option value");
                if (opt=="--backend") s.backend=argv[i];
                else if (opt=="--batch") s.batch=bench::number(argv[i]);
                else if (opt=="--samples") s.samples=bench::number(argv[i]);
                else if (opt=="--repeats") s.repeats=bench::number(argv[i]);
                else if (opt=="--warmup") s.warmup=bench::number(argv[i]);
                else if (opt=="--variant") s.variant=bench::number(argv[i]);
                else throw std::invalid_argument("unknown option: "+std::string(opt));
            }
        }
        if (s.batch<1 || s.batch>1024 || s.samples<1 || s.repeats<1 || s.variant>3 ||
            (s.time_only && s.verify_only))
            throw std::invalid_argument("invalid batch, sample count, variant or timing mode");
        const auto blocks=bench::inputs(s.batch);
        std::printf("# block,n=%d,halo=%d,fields=%d,padded_input_cells=%d,flux_and_cfl_doubles=%d\n",
            bench::n,bench::bw,bench::nf,bench::cells,bench::result_size);
        std::printf("# compiler,%s\n",__VERSION__);
        std::puts("# verify,backend,variant,batch,values_compared,max_scaled_error");
        std::puts("# sample,backend,path,variant,batch,sample,repeats,seconds,cells_per_second");
        std::puts("# summary,backend,path,variant,batch,samples,repeats,q25_s,median_s,q75_s,cells_per_second");
        if (s.backend=="cpu") bench::cpu(s,blocks);
#ifdef PPM4_BENCH_CUDA
        else if (s.backend=="cuda") bench::cuda(s,blocks);
#endif
        else throw std::invalid_argument("requested backend is unavailable");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
