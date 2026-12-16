# Scalar powers for the white-dwarf equation of state

This is an adaptation of Arm optimized-routines [v24.05](https://github.com/ARM-software/optimized-routines/tree/864fb5e16e6fea44e74fd0f05bcd334e5d38c7ed/math)
under the [MIT license](LICENSE). The files derive from `math/pow.c`,
`math/pow_log_data.c` and `math/exp_data.c`. We use the 128-entry
logarithm and exponential tables, the order-eight logarithm and the
order-five exponential. The log table omits the unused padding column.
The two tables occupy 5 KiB in total.

The scalar CPU white-dwarf solver needs reproducible binary64 powers
for density, pressure and thermal energy. This implementation fixes
the fused operations explicitly and assumes round-to-nearest. The
reduction and polynomials use the FMA path. Other contractions are
disabled. These results match the reference evaluation order and are
not guaranteed to be correctly rounded. In particular, the exponent
`1.0 / 3.0` is the binary64 approximation.

For positive bases from 2^-140 through 2^140 and exponents from 1/8
through 5, the result lies between 2^-700 and 2^700. This allows the
normal-range code without overflow or underflow handling. For all
other inputs, including signed zero and nonfinite values, the wrapper
uses the system `pow`. It does not replace any global math symbol.
