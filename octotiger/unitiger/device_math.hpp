// Distributed under the Boost Software License, Version 1.0.
#pragma once

// These scalar numerical routines also build in standalone CPU tests.
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIPCC__)
#define UNITIGER_HD __host__ __device__
#else
#define UNITIGER_HD
#endif
