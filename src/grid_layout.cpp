// Distributed under the Boost Software License, Version 1.0.
#include "octotiger/grid.hpp"

#if !defined(HPX_COMPUTE_DEVICE_CODE)
namespace {
template<int BW>
class grid_block final : public grid {
public:
    grid_block(real dx, std::array<real,NDIM> origin) : grid(hydro_layout<BW>,dx,origin) {}
    grid_block(const init_func_type& init,real dx,std::array<real,NDIM> origin)
        : grid(hydro_layout<BW>,init,dx,origin) {}
    explicit grid_block(grid&& data) : grid(std::move(data)) {}
private:
    timestep_t compute_weno_fluxes() override { return compute_weno_fluxes_for<BW>(); }
};

template class grid_block<1>;
template class grid_block<2>;
template class grid_block<3>;

template<class... Args>
std::shared_ptr<grid> make_block(int width,Args&&... args) {
    switch (width) {
    case 1: return std::make_shared<grid_block<1>>(std::forward<Args>(args)...);
    case 2: return std::make_shared<grid_block<2>>(std::forward<Args>(args)...);
    case 3: return std::make_shared<grid_block<3>>(std::forward<Args>(args)...);
    default: throw std::logic_error("Unsupported hydro ghost width");
    }
}
} // namespace

const hydro_block_layout& grid::configured_layout() {
    const auto& method=opts().hydro_reconstruction;
    if (method=="weno1") return hydro_layout<1>;
    if (method=="weno2" || method=="weno3") return hydro_layout<2>;
    return hydro_layout<3>;
}

int grid::configured_ghost_width() { return configured_layout().width; }

std::shared_ptr<grid> grid::make(real dx,std::array<real,NDIM> origin) {
    return make_block(configured_ghost_width(),dx,origin);
}
std::shared_ptr<grid> grid::make(const init_func_type& init,real dx,std::array<real,NDIM> origin) {
    return make_block(configured_ghost_width(),init,dx,origin);
}
std::shared_ptr<grid> grid::make(grid&& data) {
    return make_block(data.ghost_width(),std::move(data));
}

// Direct grid instances (e.g. callers predating the factory) use their own
// stored geometry. Blocks made by node_server enter the specialization directly.
timestep_t grid::compute_weno_fluxes() {
    switch (ghost_width()) {
    case 1: return compute_weno_fluxes_for<1>();
    case 2: return compute_weno_fluxes_for<2>();
    default: return compute_weno_fluxes_for<3>();
    }
}
#endif
