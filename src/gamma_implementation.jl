# Stirling series for large x adapted from Cephes Mathematical Library (MIT license https://en.smath.com/view/CephesMathLibrary/license) by Stephen L. Moshier
# Copied from Bessels.jl (MIT license https://github.com/JuliaMath/Bessels.jl/)
"""
    gamma(x::Number)

Returns the gamma function, ``Γ(x)``.

```math
\\Gamma(x) = \\int_0^\\infty e^{-t} t^{x-1} dt \\,
```

External links: [DLMF](https://dlmf.nist.gov/5.2.1), [Wikipedia](https://en.wikipedia.org/wiki/Gamma_function)

# Implementation
- `Float32`, `Float64`: ``Γ(2+a)`` with ``|a| ≤ 1/2`` from a polynomial, times or divided by a
  product of shifted arguments that is carried in two parts. `Float64` uses Stirling's series
  for large ``|x|``.
- `BigFloat` and complex: ``\\exp(\\log Γ(x))``.
"""
gamma(x::Number) = _gamma(float(x))

function _gamma(x::T) where {T<:Union{Float32,Float64}}
    abs(x) < eps(T) / 64 && return inv(x)  # includes 0, and avoids overflow below
    x < 0 && (isinteger(x) || isinf(x)) &&
        throw(DomainError(x, "NaN result for non-NaN input."))
    x > gamma_xmax(T) && return T(Inf)
    x < gamma_xmin(T) && return isodd(floor(x)) ? -zero(T) : zero(T)
    # Float32 overflows before Stirling's series would pay off.
    T === Float64 && abs(x) > 11.5 && return _gamma_stirling(x)

    if x >= T(1.5)
        a, hi, lo = _shift_down(x)
        t = a * @inline(evalpoly(a, gamma_poly(T)))
        return hi + muladd(hi, t, lo * (1 + t))
    end
    # Scale the divisor so that it does not overflow when the result is subnormal.
    scale = x < -20 ? T(0x1p-60) : one(T)
    a, hi, lo = _shift_up(x, scale)
    t = a * @inline(evalpoly(a, gamma_poly(T)))
    num = 1 + t
    q = num / hi
    r = fma(-q, hi, num) + (t - (num - 1)) - q * lo
    return (q + r / hi) * scale
end

# For x ≥ 3/2, return a with |a| ≤ 1/2 and hi + lo with Γ(x) = Γ(2+a) (hi + lo).
@inline function _shift_down(x::T) where {T}
    hi, lo = one(T), zero(T)
    while x >= T(2.5)
        x -= 1  # exact
        hi, lo = _mul_two_part(hi, lo, x)
    end
    return x - 2, hi, lo
end

# For x < 3/2, return a with |a| ≤ 1/2 and hi + lo with Γ(x) = scale Γ(2+a) / (hi + lo).
@inline function _shift_up(x::T, scale::T) where {T}
    hi, lo = x * scale, zero(T)
    y, shift = x, -one(T)
    while y < T(0.5)
        next = y + 1
        err = y - (next - 1)
        carry = hi * err
        hi, lo = _mul_two_part(hi, lo, next)
        lo += carry
        y = next
        shift += 1
    end
    return x + shift, hi, lo  # exact, unlike y - 1
end

# (hi + lo) * y, rounded to two parts
@inline function _mul_two_part(hi::T, lo::T, y::T) where {T}
    p = hi * y
    return p, muladd(lo, y, fma(hi, y, -p))
end

function _gamma_stirling(x::Float64)
    y = abs(x)
    w = @inline(evalpoly(inv(y), (
        1.0, 8.333333333333331800504e-2, 3.472222222230075327854e-3,
        -2.681327161876304418288e-3, -2.294719747873185405699e-4,
        7.840334842744753003862e-4, 6.989332260623193171870e-5,
        -5.950237554056330156018e-4, -2.363848809501759061727e-5,
        7.147391378143610789273e-4,
    )))
    # avoid overflow
    v = y^muladd(0.5, y, -0.25)
    res = sqrt(2π) * v * w
    x > 0 && return res * (v / exp(y))
    # Divide in two steps so that subnormal results survive.
    return π / (res * sinpi(x) * y) / (v / exp(y))
end

# the largest x with finite Γ(x), and a bound below which Γ(x) rounds to zero
gamma_xmax(::Type{Float64}) = 171.6243769563027
gamma_xmax(::Type{Float32}) = 35.040096f0
gamma_xmin(::Type{Float64}) = -200.0
gamma_xmin(::Type{Float32}) = -43f0

# (Γ(2+a) - 1)/a, fitted at Chebyshev nodes to MPFR values and then rounded
gamma_poly(::Type{Float64}) = (
    0.4227843350984671, 0.4118403304264397, 0.08157691924711025, 0.0742490107535019,
    -0.00026698207129733937, 0.011154045719407263, -0.002852645716731871,
    0.002103933288481185, -0.0009195759739844205, 0.0004903895184934823,
    -0.0002409169950366213, 0.00012166158508350245, -6.095630515446432e-5,
    3.0535271071835075e-5, -1.4605147247966914e-5, 7.30685756221295e-6,
    -5.085355881064242e-6, 2.5431723243464746e-6,
)
gamma_poly(::Type{Float32}) = (
    0.42278433f0, 0.41184026f0, 0.08157696f0, 0.074253134f0, -0.00026901314f0,
    0.011095396f0, -0.0028237717f0, 0.0024076295f0, -0.001069021f0,
)

_gamma(x::Float16) = Float16(_gamma(Float32(x)))

function gamma(n::Integer)
    n < 0 && throw(DomainError(n, "`n` must not be negative."))
    FT = float(typeof(n))
    n == 0 && return FT(Inf)
    n > 20 && return gamma(float(n))
    @inbounds return FT(factorial(n-1))
end
function gamma(n::BigInt)
    n < 0 && throw(DomainError(n, "`n` must not be negative."))
    return iszero(n) ? BigFloat(Inf) : BigFloat(factorial(n-1))
end

gamma_near_1(x) = evalpoly(x-one(x), (1.0, -0.5772156649015329, 0.9890559953279725, -0.23263776388631713))

# exp(loggamma(x)) loses as many bits as loggamma(x) has before the binary point. Past
# 2^64 real x overflows or underflows. Complex x can lose accuracy there.
function _gamma_extra_bits(x)
    size = abs(x)
    return 1 < size < Inf ? min(exponent(size), 64) + 7 : 0
end

# Γ(x) < 0 on (-1, 0), > 0 on (-2, -1), and so on
_gamma_sign(x::BigFloat) = x < 0 && isodd(floor(x)) ? -1 : 1

_gamma_big(x::BigFloat) = _gamma_sign(x) * exp(_logabsgamma_real_bigfloat(x))
_gamma_big(z::Complex{BigFloat}) = exp(_loggamma_complex_bigfloat(z))

# Round to the current precision.
_round_big(x::BigFloat) = BigFloat(x)
_round_big(z::Complex{BigFloat}) = Complex(BigFloat(real(z)), BigFloat(imag(z)))

function _gamma(x::BigFloat)
    if x == -Inf || (x < 0 && isinteger(x))
        throw(DomainError(x, "NaN result for non-NaN input."))
    end
    isfinite(x) || return x
    # Γ(x) = 1/x - γ + ...
    (iszero(x) || exponent(x) < -precision(BigFloat) - 2) && return inv(x)
    return _bigfloat_guarded(_gamma_big, x, _gamma_extra_bits(x))
end
gamma(x::Complex) = iszero(imag(x)) ? complex(gamma(real(x))) : exp(loggamma(x))

function gamma(x::Complex{BigFloat})
    iszero(imag(x)) && return complex(gamma(real(x)))
    return _bigfloat_guarded(_gamma_big, x, _gamma_extra_bits(x))
end
