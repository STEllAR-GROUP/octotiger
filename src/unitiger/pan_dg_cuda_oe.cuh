// Distributed under the Boost Software License, Version 1.0.
// Included in pan_dg_cuda.cpp inside its device implementation namespace.
template<bool maximum>
__device__ double reduce(double value, double* shared) {
    const int t = threadIdx.x;
    shared[t] = value;
    __syncthreads();
    for (int step = blockDim.x / 2; step; step /= 2) {
        if (t < step) {
            if constexpr (maximum) shared[t] = fmax(shared[t],shared[t+step]);
            else shared[t] += shared[t+step];
        }
        __syncthreads();
    }
    return shared[0];
}

// First reduce the domain means, then the deviations about those means.
// Subtracting the mean before evaluating higher modes resolves small waves.
template<bool maximum>
__global__ void sensor_partials(const double* state, const sample_matrices* table, int cells,
        const double* means, double* partials) {
    if (!table) table=&sensor_table;
    __shared__ double shared[threads];
    const int field = blockIdx.y, t = threadIdx.x;
    double value = 0.0;
    if constexpr (maximum) {
        for (std::size_t c = blockIdx.x; c < std::size_t(cells); c += gridDim.x) {
            const double* u = state + std::size_t(c)*dofs + field*modes;
            for (int q=t; q<volume_nodes+surface_nodes; q+=blockDim.x) {
                double delta = u[0] - means[field];
                if (q < volume_nodes)
                    for (int m=1; m<modes; ++m) delta += u[m]*table->volume[m][q];
                else
                    for (int m=1; m<modes; ++m) delta += u[m]*table->trace[m][q-volume_nodes];
                value = fmax(value,fabs(delta));
            }
        }
    } else {
        const double anchor = state[field*modes];
        for (std::size_t c=blockIdx.x*blockDim.x+t; c<std::size_t(cells); c+=gridDim.x*blockDim.x)
            value += state[std::size_t(c)*dofs+field*modes]-anchor;
    }
    const double total=reduce<maximum>(value,shared);
    if (!t) partials[field*gridDim.x+blockIdx.x]=total;
}

template<bool maximum>
__global__ void finish_scale(const double* state, int cells, int groups,
        const double* partials, const double* means, double* output, double gamma,const double* physical=nullptr) {
    __shared__ double shared[threads];
    const int field=blockIdx.x, t=threadIdx.x;
    const double total=reduce<maximum>(t<groups ? partials[field*groups+t] : 0.0,shared);
    if (!t) {
        if constexpr (maximum) output[field]=inverse_deviation(total,oe_reference_scale(field,physical ? physical : means,gamma));
        else output[field]=state[field*modes]+total/cells;
    }
}

__device__ int adjacent(int cell, int n, int axis, int direction) {
    const int stride = axis==0 ? n*n : axis==1 ? n : 1;
    const int index = cell / stride % n;
    const bool wraps = direction>0 ? index==n-1 : index==0;
    return cell + direction*(wraps ? 1-n : 1)*stride;
}

// Each thread forms one mixed derivative for one field. The whole block
// shares the two modal states, their normal trace jumps and face integrals.
__global__ void interface_sensor(const double* state, int n, const double* scale, double* sigma) {
    __shared__ double left[dofs], right[dofs], traces[dofs], averages[dofs];
    const int cell=blockIdx.x, axis=blockIdx.y, t=threadIdx.x;
    const int other=adjacent(cell,n,axis,1);
    if (t<dofs) {
        left[t]=state[std::size_t(cell)*dofs+t];
        right[t]=state[std::size_t(other)*dofs+t];
    }
    __syncthreads();
    const int m=t%modes, field=t/modes;
    if (t<dofs && scale[field]!=0.0) {
        const int dn=degree(m,0), b=degree(m,1), c=degree(m,2);
        double sum=0.0;
        for (int a=dn; a<=3-b-c; ++a) {
            const int index = field*modes + (axis==0 ? mode_index(a,b,c)
                : axis==1 ? mode_index(c,a,b) : mode_index(b,c,a));
            const double jump=(a-dn)%2 ? left[index]+right[index] : left[index]-right[index];
            sum+=legendre_partial(a,dn,1.0)*jump;
        }
        traces[t]=sum;
    }
    __syncthreads();
    if (t<dofs) {
        averages[t]=scale[field]==0.0 ? 0.0 : derivative_jump_average(
            traces+field*modes,degree(m,0),degree(m,1),degree(m,2));
    }
    __syncthreads();
    if (t<4) {
        double largest=0.0;
        for (int f=0; f<fields; ++f) {
            double sum=0.0;
            for (int k=mode_index(t,0,0); k<mode_index(t+1,0,0); ++k)
                sum+=averages[f*modes+k];
            largest=fmax(largest,oe_scale(t)*sum*scale[f]);
        }
        sigma[(std::size_t(cell)*3+axis)*4+t]=largest;
    }
}

__global__ void damp(double* state, int n, double gamma, double dt_dx, const double* sigma) {
    __shared__ double rates[4], factors[4];
    const int cell=blockIdx.x, t=threadIdx.x;
    double* u=state+std::size_t(cell)*dofs;
    if (t<4) {
        double rate=0.0;
        for (int d=0; d<3; ++d) {
            const int lower=adjacent(cell,n,d,-1);
            rate+=mean_wave(u,1,d,gamma)*(sigma[(std::size_t(lower)*3+d)*4+t]
                +sigma[(std::size_t(cell)*3+d)*4+t]);
        }
        rates[t]=rate;
    }
    __syncthreads();
    if (t>0 && t<4) {
        double rate=rates[0];
        for (int k=1; k<=t; ++k) rate+=rates[k];
        factors[t]=exp(-dt_dx*rate);
    }
    __syncthreads();
    if (t<dofs && t%modes) {
        const int m=t%modes, order=m<4 ? 1 : m<10 ? 2 : 3;
        u[t] *= factors[order];
    }
}

// One factor per polynomial restores admissibility at every volume and
// surface quadrature node while retaining the cell average exactly.
__global__ void preserve_positivity(double* state, const matrices* table, double gamma, int* invalid) {
    __shared__ double coeff[dofs], reduction[threads];
    const int t=threadIdx.x;
    double* u=state+std::size_t(blockIdx.x)*dofs;
    if (t<dofs) coeff[t]=u[t];
    __syncthreads();
    double mean[fields];
    for (int f=0; f<fields; ++f) mean[f]=coeff[f*modes];
    double theta=1.0;
    for (int q=t; q<volume_nodes+surface_nodes; q+=threads) {
        double point[fields];
        for (int f=0; f<fields; ++f) point[f]=mean[f];
        for (int m=1; m<modes; ++m) {
            const double phi=q<volume_nodes ? table->volume[m][q] : table->trace[m][q-volume_nodes];
            for (int f=0; f<fields; ++f) point[f]+=coeff[f*modes+m]*phi;
        }
        theta=fmin(theta,positivity_point(mean,point,gamma));
    }
    theta=-reduce<true>(-theta,reduction);
    if (theta<0.0) {
        if (!t) atomicExch(invalid,1);
    } else if (theta<1.0 && t<dofs && t%modes) {
        u[t]=theta*coeff[t];
    }
}

void periodic_oe(double* u, double* inactive, const matrices* table, int n,
        double dx, double gamma, double dt, int* invalid) {
    const int cells=n*n*n, groups=cells<threads ? cells : threads;
    // The inactive RK stage is large enough even for a one-cell grid.
    double* sigma=inactive;
    double* partials=sigma+std::size_t(12)*cells;
    double* means=partials+fields*groups;
    double* scale=means+fields;
    const dim3 grid(groups,fields);
    sensor_partials<false><<<grid,threads>>>(u,table,cells,means,partials);
    finish_scale<false><<<fields,threads>>>(u,cells,groups,partials,means,means,gamma);
    sensor_partials<true><<<grid,threads>>>(u,table,cells,means,partials);
    finish_scale<true><<<fields,threads>>>(u,cells,groups,partials,means,scale,gamma);
    interface_sensor<<<dim3(cells,3),threads>>>(u,n,scale,sigma);
    damp<<<cells,threads>>>(u,n,gamma,dt/dx,sigma);
    preserve_positivity<<<cells,threads>>>(u,table,gamma,invalid);
}
