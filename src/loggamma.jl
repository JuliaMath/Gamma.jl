# Pure Julia loggamma and logabsgamma implementations
# Partly adapted from SpecialFunctions.jl (MIT license)
# using Stirling asymptotic series, Taylor series at z=1 and z=2,
# reflection formula, and shift recurrence.
# See: D. E. G. Hare, "Computing the principal branch of log-Gamma,"
# J. Algorithms 25, pp. 221-236 (1997)

####################################
## Typed getters returning literals
####################################

# Stirling coefficients
function _stirling_coeffs(::Type{Float64})
    return (
        8.333333333333333333333368e-02, -2.777777777777777777777778e-03,
        7.936507936507936507936508e-04, -5.952380952380952380952381e-04,
        8.417508417508417508417510e-04, -1.917526917526917526917527e-03,
        6.410256410256410256410257e-03, -2.955065359477124183006535e-02
    )
end
function _stirling_coeffs(::Type{Float32})
    return (
        0.083333336f0, -0.0027777778f0, 0.0007936508f0,
        -0.0005952381f0, 0.0008417508f0
    )
end

# Remez approximation of stirling series
# on real range (7, Inf)
# generated with the following code
#=
using Remez
# 23 length stirling approximation as reference
nums = (1, -1, 1, -1, 1, -691, 1, -3617, 43867, -174611, 77683, -236364091, 657931, -3392780147, 1723168255201, -7709321041217, 151628697551, -26315271553053477373, 154210205991661, -261082718496449122051, 1520097643918070802691, -2530297234481911294093, 25932657025822267968607)
dens = (12, 360, 1260, 1680, 1188, 360360, 156, 122400, 244188, 125400, 5796, 1506960, 300, 93960, 2492028, 505920, 396, 2418179400, 444, 21106800, 3109932, 118680, 25380)
f(x) = evalpoly(x, nums .// dens)
# bounds are (0.0, 1/big(49)) because this polynomial is evaluated on 1/x^2 where x in (7,inf)
Float64.(Tuple(ratfn_minimax(f, (0.0, 1/big(49)), 5, 0)[1]))
Float32.(Tuple(ratfn_minimax(f, (0.0, 1/big(49)), 2, 0)[1]))
=#
function _real_stirling_coeffs(::Type{Float64})
    return (
        0.08333333333333316, -0.002777777777178877, 0.0007936504460165119,
        -0.0005951639750962075, 0.0008345327674207549, -0.001584519557112229
    )
end
function _real_stirling_coeffs(::Type{Float32})
    return (0.083333336f0, -0.0027776447f0, 0.0007760338f0)
end

# Taylor series around 1 and 2
function _taylor1(::Type{Float64})
    return (
        -5.7721566490153286060651188e-01, 8.2246703342411321823620794e-01,
        -4.0068563438653142846657956e-01, 2.705808084277845478790009e-01,
        -2.0738555102867398526627303e-01, 1.6955717699740818995241986e-01,
        -1.4404989676884611811997107e-01, 1.2550966952474304242233559e-01,
        -1.1133426586956469049087244e-01, 1.000994575127818085337147e-01,
        -9.0954017145829042232609344e-02, 8.3353840546109004024886499e-02,
        -7.6932516411352191472827157e-02, 7.1432946295361336059232779e-02,
        -6.6668705882420468032903454e-02
    )
end
function _taylor1(::Type{Float32})
    return (
        -0.5772157f0, 0.822467f0, -0.40068564f0, 0.2705808f0,
        -0.20738555f0, 0.16955718f0, -0.1440499f0, 0.12550966f0,
        -0.111334264f0, 0.10009946f0
    )
end

function _taylor2(::Type{Float64})
    return (
        4.2278433509846713939348812e-01, 3.2246703342411321823620794e-01,
        -6.7352301053198095133246196e-02, 2.0580808427784547879000897e-02,
        -7.3855510286739852662729527e-03, 2.8905103307415232857531201e-03,
        -1.1927539117032609771139825e-03, 5.0966952474304242233558822e-04,
        -2.2315475845357937976132853e-04, 9.9457512781808533714662972e-05,
        -4.4926236738133141700224489e-05, 2.0507212775670691553131246e-05
    )
end
function _taylor2(::Type{Float32})
    return (
        0.42278433f0, 0.32246703f0, -0.0673523f0, 0.020580808f0,
        -0.007385551f0, 0.0028905103f0, -0.0011927539f0, 0.00050966954f0
    )
end

# Typed constant getters
_half_log2pi(::Type{Float64}) = 0.9189385332046728
_half_log2pi(::Type{Float32}) = 0.9189385f0

_logpi(::Type{Float64}) = 1.1447298858494002
_logpi(::Type{Float32}) = 1.1447299f0

# Generic loggamma entry points
loggamma(z::Number) = _loggamma(float(z))
_loggamma(z::T) where {T<:Union{Float16,ComplexF16}} = T(_loggamma(widen(z)))

"""
    logfactorial(x)

Compute the logarithmic factorial of a nonnegative integer `x` via loggamma.
"""
function logfactorial(x::Integer)
    if x < 0
        throw(DomainError(x, "`x` must be non-negative."))
    end
    return loggamma(float(x + oneunit(x)))
end

####################################
## Float64 / Float32 loggamma and logabsgamma implementations
####################################

"""
    logabsgamma(x::Real)

Returns a tuple `(log(abs(Γ(x))), sign(Γ(x)))` for real `x`.
"""
logabsgamma(x::Real) = _logabsgamma(float(x))
function logabsgamma(x::Float16)
    y, s = _logabsgamma(Float32(x))
    return Float16(y), s
end

function _loggamma_stirling_real(x)
    T = typeof(real(x))
    tinv = inv(x)
    w = tinv * tinv
    tail = tinv * evalpoly(w, _real_stirling_coeffs(T))
    return muladd(x - one(T)/2, log(x), _half_log2pi(T) - x + tail)
end

# Coefficients of loggamma(2+a)/(a*(1+a)) for |a| ≤ 1/2. Dividing out the zeros at
# a = -1 and a = 0 keeps the relative accuracy near them.
_loggamma_near_2_coeffs(::Type{Float64}) = (
    0.42278433509846713, -0.10031730167435392, 0.03296500062115359, -0.012384192193370211,
    0.0049986411649353725, -0.002108130834069472, 0.0009153769125087831,
    -0.00040570739285611585, 0.0001825528383907226, -8.309522146915126e-5,
    3.816660593339992e-5, -1.7660586231652296e-5, 8.23747667463625e-6,
    -3.854622136251583e-6, 1.749054030806819e-6, -8.247688082905913e-7,
    5.236568534841362e-7, -2.489029529650396e-7,
)
_loggamma_near_2_coeffs(::Type{Float32}) = (
    0.42278433f0, -0.1003173f0, 0.032965794f0, -0.012384553f0, 0.004982936f0,
    -0.0021009708f0, 0.0010136577f0, -0.0004504985f0,
)
@inline _loggamma_near_2(a) =
    a * (1 + a) * @inline(evalpoly(a, _loggamma_near_2_coeffs(real(typeof(a)))))

function _loggamma_unsafe_pos(x::T) where T<:Union{Float32,Float64}
    return x < 7 ? _loggamma_shifted(x)[1] : _loggamma_stirling_real(x)
end

# log|Γ(x)| from loggamma(2+a) and the shift product that gamma uses, and a number with
# the sign of Γ(x)
@inline function _loggamma_shifted(x::T) where {T}
    if x >= T(1.5)
        x < T(2.5) && return _loggamma_near_2(x - 2), one(T)
        a, hi, lo = _shift_down(x)
        return log(hi) + (lo / hi + _loggamma_near_2(a)), hi
    end
    a, hi, lo = _shift_up(x, one(T))
    return (_loggamma_near_2(a) - lo / hi) - log(abs(hi)), hi
end

# logabsgamma for negative non-integer x
function _logabsgamma_unsafe_sub0(x::T) where T<:Union{Float32,Float64}
    if x > -T(11.5)
        y, s = _loggamma_shifted(x)
    else
        # Faster here, and it cancels only within about 1e-8 of an integer.
        s = sinpi(x)
        y = _logpi(T) - log(abs(s)) - _loggamma_unsafe_pos(T(1) - x)
    end
    return y, signbit(s) ? -1 : 1
end

function _logabsgamma(x::T) where T<:Union{Float32,Float64}
    if isnan(x)
        return x, 1
    elseif isinf(x)
        return (x > 0 ? x : T(NaN)), 1
    elseif x > zero(x)
        return _loggamma_unsafe_pos(x), 1
    elseif iszero(x)
        return T(Inf), Int(sign(1 / x))
    elseif isinteger(x)
        return T(Inf), 1
    end
    return _logabsgamma_unsafe_sub0(x)
end

"""
    loggamma(x::Real)

Returns the log of the absolute value of ``\\Gamma(x)`` for real `x`.
Throws a `DomainError` if ``\\Gamma(x)`` is negative.

For complex arguments, `exp(loggamma(x))` matches `gamma(x)` up to floating-point error
but may differ from `log(gamma(x))` by an integer multiple of ``2\\pi i``.

External links: [DLMF](https://dlmf.nist.gov/5.4), [Wikipedia](https://en.wikipedia.org/wiki/Gamma_function#The_log-gamma_function)
"""
function _loggamma(x::Union{Float32,Float64,BigFloat})
    y, sgn = _logabsgamma(x)
    sgn < 0 && !iszero(x) &&
        throw(DomainError(x, "`gamma(x)` must be non-negative"))
    return y
end

####################################
## Complex{Float64} / Complex{Float32} loggamma implementation
####################################

function _loggamma_stirling(x)
    T = typeof(real(x))
    tinv = inv(x)
    w = tinv * tinv
    tail = tinv * evalpoly(w, _stirling_coeffs(T))
    return muladd(x - one(T)/2, log(x), -x + _half_log2pi(T) + tail)
end

function _loggamma(z::Complex{T}) where T<:Union{Float32,Float64}
    x, y = reim(z)
    yabs = abs(y)

    if !isfinite(x) || !isfinite(y)
        if isinf(x) && isfinite(y)
            return Complex{T}(x, x > 0 ? (iszero(y) ? y : copysign(T(Inf), y)) : copysign(T(Inf), -y))
        elseif isfinite(x) && isinf(y)
            return Complex{T}(-T(Inf), y)
        else
            return Complex{T}(T(NaN), T(NaN))
        end
    elseif x > 7 || yabs > 7
        return _loggamma_stirling(z)
    elseif x < 0.1
        if iszero(x) && iszero(y)
            imagpart = signbit(x) ? copysign(T(π), -y) : -y
            return Complex{T}(T(Inf), imagpart)
        end
        return Complex(_logpi(T), copysign(2T(pi), y) * floor((one(T)/2) * x + one(T)/4)) -
            log(sinpi(z)) - _loggamma(Complex{T}(1 - x, -y))
    elseif abs(x - 1) + yabs < 0.1
        w = Complex{T}(x - one(T), y)
        return w * evalpoly(w, _taylor1(T))
    elseif abs(x - 2) + yabs < 0.1
        w = Complex{T}(x - 2, y)
        return w * evalpoly(w, _taylor2(T))
    else
        shiftprod = Complex{T}(x, yabs)
        xshift = x + one(T)
        sb = false
        signflips = 0
        while xshift ≤ 7
            shiftprod *= Complex{T}(xshift, yabs)
            sbp = signbit(imag(shiftprod))
            signflips += sbp & (sbp != sb)
            sb = sbp
            xshift += one(T)
        end
        shift = log(shiftprod)
        if signbit(y)
            shift = Complex(real(shift), signflips * -2T(pi) - imag(shift))
        else
            shift = Complex(real(shift), imag(shift) + signflips * 2T(pi))
        end
        return _loggamma_stirling(Complex{T}(xshift, y)) - shift
    end
end

####################################
## Complex{BigFloat} loggamma implementation
####################################
# Adapted from SpecialFunctions.jl (MIT license)
# Uses Stirling series with the Bernoulli numbers cached in digamma.jl,
# reflection formula and upward recurrence.

const _STIRLING_COEFFS_BIG = Dict{Tuple{Int,Int},Vector{BigFloat}}()
const _STIRLING_COEFFS_BIG_LOCK = ReentrantLock()

function _stirling_coeffs(::Type{BigFloat}, n::Integer)
    lock(_STIRLING_COEFFS_BIG_LOCK) do
        # The working precision depends on the argument, so keep the cache bounded.
        length(_STIRLING_COEFFS_BIG) > 100 && empty!(_STIRLING_COEFFS_BIG)
        get!(_STIRLING_COEFFS_BIG, (precision(BigFloat), n)) do
            c = Vector{BigFloat}(undef, n)
            f = big(6)  # (2k+1)!
            for k = 1:n
                c[k] = BigFloat(_bernoulli_scaled(k)) / (f * (2k * (2k - 1)))
                f *= (2k + 2) * (2k + 3)
            end
            return c
        end
    end
end

# N terms of the Stirling series
function _loggamma_stirling_big(z, N)
    w = inv(z)
    tail = w * evalpoly(w * w, _stirling_coeffs(BigFloat, N))
    return tail + (z - 0.5) * log(z) - z + log(2 * big(π)) / 2
end

function _loggamma_complex_bigfloat(z::Complex{BigFloat})
    bigpi = big(π)
    x = real(z)
    y = imag(z)

    if !isfinite(x) || !isfinite(y)
        inf = BigFloat(Inf)
        nan = BigFloat(NaN)
        if isinf(x) && isfinite(y)
            yim = x > 0 ? (iszero(y) ? y : copysign(inf, y)) : copysign(inf, -y)
            return Complex{BigFloat}(x, yim)
        elseif isfinite(x) && isinf(y)
            return Complex{BigFloat}(-inf, y)
        else
            return Complex{BigFloat}(nan, nan)
        end
    end

    # reflection formula on the principal branch (Hare 1997). For |y| ≥ p the Stirling
    # series is accurate without it, and sinpi(z) could overflow.
    p = precision(BigFloat)
    if x < 0.5 && abs(y) < p
        branch = copysign(2 * bigpi, y) * floor(x / 2 + 0.25)
        return Complex(log(bigpi), branch) - log(sinpi(z)) - _loggamma_complex_bigfloat(1 - z)
    end

    # upward recurrence: shift z into the Stirling region
    r = abs(z) < p ? ceil(Int, p - abs(z)) : 0
    zr = z + r

    # Stirling series: the first omitted term is about (2N/(2πe|zr|))^(2N) and
    # |zr| ≥ p/√2 after the shift, so N = p/12 keeps the truncation below 2^-p
    N = max(10, p ÷ 12)
    lg = _loggamma_stirling_big(zr, N)

    # undo upward shift via log of product, whose argument is known mod 2π
    if r > 0
        logprod = log(prod(z + (i - 1) for i in 1:r))
        xf, yf = Float64(x), Float64(y)
        arg = sum(atan(yf, xf + (i - 1)) for i in 1:r)
        k = round((arg - Float64(imag(logprod))) / 2π)
        lg -= logprod + Complex(zero(x), 2 * bigpi * k)
    end

    return lg
end

function _logabsgamma_real_bigfloat(x::BigFloat)
    (x == 1 || x == 2) && return zero(x)
    bigpi = big(π)

    # reflection formula
    if x < 0.5
        return log(bigpi) - log(abs(sinpi(x))) - _logabsgamma_real_bigfloat(1 - x)
    end

    # upward recurrence: shift x into the Stirling region
    p = precision(BigFloat)
    r = x < p / 4 ? ceil(Int, p / 4 - x) : 0
    xr = x + r

    # Stirling series
    lg = _loggamma_stirling_big(xr, max(10, p ÷ 7))

    # undo upward shift via log of product
    if r > 0
        lg -= log(prod(x + (i - 1) for i in 1:r))
    end

    return lg
end

# The kernels above have no guard bits. These wrappers add them and round the result.
# The shift-and-undo in the kernels cancels terms of size about p*log(p), so the guard
# grows with the precision.
_guard_bits() = 16 + 2 * ndigits(precision(BigFloat); base=2)

function _bigfloat_guarded(f, x, extra=0)
    return _round_big(setprecision(() -> f(x), precision(BigFloat) + _guard_bits() + extra))
end

# For functions with zeros: repeat with more bits while the result is too small for the guard.
function _bigfloat_guarded_relative(f, x)
    p, base = precision(BigFloat), _guard_bits()
    guard = base
    while true
        y = setprecision(() -> f(x), p + guard)
        small = isfinite(y) && !iszero(y) ? -exponent(abs(y)) : 0
        small <= guard - base ÷ 2 && return _round_big(y)
        guard = base + small
    end
end

# loggamma(n + d) = digamma(n) d + O(d^2) for n = 1, 2, which is enough for tiny d.
function _loggamma_guarded(f, x)
    n = real(x) < 1.5 ? 1 : 2
    if 0 < abs(x - n) < ldexp(one(BigFloat), -precision(BigFloat) - 8)
        return _bigfloat_guarded(x -> (n - 1 - big(MathConstants.eulergamma)) * (x - n), x)
    end
    return _bigfloat_guarded_relative(f, x)
end

# Complex{BigFloat} entry point
function _loggamma(z::Complex{BigFloat})
    iszero(imag(z)) && real(z) > 0 && return Complex(loggamma(real(z)))
    return _loggamma_guarded(_loggamma_complex_bigfloat, z)
end

function _logabsgamma(x::BigFloat)
    if isnan(x)
        return x, 1
    elseif isinf(x)
        return x > 0 ? (x, 1) : (BigFloat(NaN), 1)
    elseif x > 0
        return _loggamma_guarded(_logabsgamma_real_bigfloat, x), 1
    elseif iszero(x)
        return BigFloat(Inf), Int(sign(1 / x))
    end

    isinteger(x) && return BigFloat(Inf), 1
    return _bigfloat_guarded_relative(_logabsgamma_real_bigfloat, x), _gamma_sign(x)
end
