# Partly adapted from SpecialFunctions.jl (MIT license).

"""
    digamma(x)

Compute the digamma function of `x`, the logarithmic derivative of `gamma(x)`.

External links: [DLMF](https://dlmf.nist.gov/5.2#E2), [Wikipedia](https://en.wikipedia.org/wiki/Digamma_function)
"""
digamma(z::Number) = _digamma(float(z))

_digamma(z::T) where {T<:Union{Float16,ComplexF16}} = T(_digamma(widen(z)))

_cotpi(x::Union{Float32, Float64, BigFloat}) = inv(tanpi(x))

function _cotpi(z::Complex{T}) where T<:Union{Float32, Float64, BigFloat}
    x, y = reim(z)
    iszero(y) && return Complex{T}(inv(tanpi(x)), -zero(T))
    if abs(y) < 1
        # cot(πz) = (sin πx cos πx - i sinh πy cosh πy) / (sin²πx + sinh²πy). Unlike
        # cosh 2πy - cos 2πx, this denominator does not cancel near the poles z ∈ ℤ.
        s, c = sincospi(x)
        sh = sinh(T(π) * y)
        d = s * s + sh * sh
        T !== BigFloat && d < floatmin(T) && return _cotpi_tiny(x, y, s, sh)
        ch = sqrt(one(T) + sh * sh)  # cosh πy
        return Complex{T}(c * s / d, -ch * sh / d)
    end
    e = exp(-2T(π) * abs(y))
    e2 = e * e
    sech = 2e / (one(T) + e2)
    tanh = (one(T) - e2) / (one(T) + e2)
    denom = one(T) - cospi(2x) * sech
    return Complex{T}(sinpi(2x) * sech / denom, -copysign(tanh, y) / denom)
end

# Within about √floatmin of the pole at 0, sin²πx + sinh²πy underflows. Rescale sin πx and
# sinh πy by the same power of 2 before squaring.
@noinline function _cotpi_tiny(x::T, y::T, s::T, sh::T) where T<:Union{Float32, Float64}
    k = exponent(max(abs(s), abs(sh)))
    s, sh = ldexp(s, -k), ldexp(sh, -k)
    d = s * s + sh * sh
    return Complex{T}(ldexp(cospi(x) * s / d, -k), ldexp(-cosh(T(π) * y) * sh / d, -k))
end

# The positive root of digamma, in two parts
_digamma_root(::Type{Float64}) = (1.4616321449683622, 9.549995429965697e-17)
_digamma_root(::Type{Float32}) = (1.4616321f0, 1.243815f-8)

# Coefficients of digamma(3/2+t)/(3/2+t-root) for |t| ≤ 1/2
_digamma_near_root_coeffs(::Type{Float64}) = (
    0.9510558760318328, -0.4236274212814573, 0.24054248424078478, -0.14840492305485808,
    0.09498872445354183, -0.06192213319072707, 0.0407608338843387, -0.026975800029253667,
    0.017907250563619775, -0.011908146513976738, 0.007926972735646359,
    -0.005280903066090605, 0.0035187504361950134, -0.002337552647103118,
    0.0015580749137213761, -0.0010776863967234226, 0.0007184107969046378,
    -0.00035476352053371977, 0.00023650171719339814, -0.0003783907897248858,
    0.0002522590506964885,
)
_digamma_near_root_coeffs(::Type{Float32}) = (
    0.9510559f0, -0.42362744f0, 0.24053845f0, -0.14840224f0, 0.09511622f0,
    -0.06200707f0, 0.03936942f0, -0.026048882f0, 0.023909071f0, -0.015906317f0,
)

function _digamma_near_root(x::T) where T<:Union{Float32, Float64}
    hi, lo = _digamma_root(T)
    return ((x - hi) - lo) * @inline(evalpoly(x - T(1.5), _digamma_near_root_coeffs(T)))
end

# Reflect to Re(z) > 0, shift up with ψ(z) = ψ(z+1) - 1/z, and use the asymptotic series.
function _digamma(z::Union{T, Complex{T}}) where T<:Union{Float32, Float64}
    if z isa Real
        1 <= z <= 2 && return _digamma_near_root(z)
        z == -Inf && return T(NaN)
    end
    if real(z) <= 0
        ψ = -T(π) * _cotpi(z)
        z = 1 - z
    else
        ψ = zero(z)
    end
    if real(z) < digamma_series_min(T)
        n = digamma_series_min(T) - floor(Int, real(z))
        for ν = 1:n-1
            ψ -= inv(z + ν)
        end
        ψ -= inv(z)
        z += n
    end
    t = inv(z)
    ψ += log(z) - t / 2
    t *= t
    return ψ - t * @inline(evalpoly(t, digamma_series(T)))
end

# where the series below reaches full precision
digamma_series_min(::Type{Float64}) = 8
digamma_series_min(::Type{Float32}) = 4

# B_2k / 2k
digamma_series(::Type{Float64}) = (
    0.08333333333333333, -0.008333333333333333, 0.003968253968253968,
    -0.004166666666666667, 0.007575757575757576, -0.021092796092796094,
    0.08333333333333333, -0.4432598039215686,
)
digamma_series(::Type{Float32}) =
    (0.083333336f0, -0.008333334f0, 0.003968254f0, -0.004166667f0, 0.007575758f0)

# BigFloat implementation
# Following MPFR, cache the integers B[2n] * (2n+1)! and absorb the
# factorial into the asymptotic recurrence.
const _BERNOULLI_SCALED = BigInt[
    1,
    -4,
    120,
    -12096,
    3024000,
    -1576143360,
    1525620096000,
    -2522591034163200,
    6686974460694528000,
    -27033456071346536448000,
    160078872315904478576640000,
    -1342964491649083924630732800000,
    15522270327163593186886877184000000,
    -241364461951740682229320388129587200000,
    4946702463524336786354770193822515200000000,
    -131259771031915242949184995422830881406976000000,
]
const _BERNOULLI_SCALED_LOCK = ReentrantLock()

function _isprime_odd(n::Int)
    d = 3
    while d*d <= n
        n % d == 0 && return false
        d += 2
    end
    return true
end

function _bernoulli_denominator(n::Int)
    den = BigInt(6)
    for p in 5:2:n+1
        n % (p - 1) == 0 && _isprime_odd(p) && (den *= p)
    end
    return den
end

function _scaled_bernoulli_candidate(n::Int, den::BigInt, p::Int)
    scale = BigInt(1) << p
    zeta = copy(scale)
    zeta += cld(scale, BigInt(1) << n)

    k = 3
    while true
        kn = BigInt(k)^n
        kn > scale && break
        zeta += scale ÷ kn
        k += 1
    end
    zeta += cld(scale, (n - 1) * BigInt(k)^(n - 1))

    setrounding(BigFloat, RoundNearest) do
        setprecision(p + 32) do
            x = BigFloat(zeta)
            x *= 2den * factorial(BigInt(n))
            x = ldexp(x, -p) / (2big(π))^n
            return round(BigInt, x)
        end
    end
end

function _scaled_bernoulli(n::Int, guard::Int=16)
    m = 2n
    den = _bernoulli_denominator(m)
    bits = 1 + ndigits(den; base=2) +
           loggamma(Float64(m + 1)) / log(2) - m * log2(2π)
    p = max(32, ceil(Int, bits) + guard)
    a = _scaled_bernoulli_candidate(m, den, p)
    b = _scaled_bernoulli_candidate(m, den, p + 32)
    while a != b
        p += 32
        a = b
        b = _scaled_bernoulli_candidate(m, den, p + 32)
    end
    b *= factorial(BigInt(m + 1)) ÷ den
    return isodd(n) ? b : -b
end

function _bernoulli_scaled(n::Int)
    lock(_BERNOULLI_SCALED_LOCK) do
        while length(_BERNOULLI_SCALED) < n
            push!(_BERNOULLI_SCALED, _scaled_bernoulli(length(_BERNOULLI_SCALED) + 1))
        end
        return _BERNOULLI_SCALED[n]
    end
end

function _digamma_asymptotic_big(z::BigFloat)
    psi = log(z) - inv(2z)
    w = inv(z * z)
    threshold = ldexp(one(BigFloat), -precision(BigFloat) - 8) *
                max(abs(psi), one(BigFloat))
    t = one(z)
    n = 1
    while true
        t *= w
        t /= 2n * (2n +1)
        term = t * _bernoulli_scaled(n) / 2n
        abs(term) <= threshold && break
        psi -= term
        n += 1
    end
    return psi
end

function _digamma_asymptotic_big(z::Complex{BigFloat})
    psi = log(z) - inv(2z)
    w = inv(z * z)
    threshold = ldexp(one(BigFloat), -precision(BigFloat) - 8) *
                max(abs(psi), one(BigFloat))
    t = one(z)
    n = 1
    while true
        t *= w
        t /= 2n * (2n + 1)
        term = t * _bernoulli_scaled(n) / 2n
        abs(term) <= threshold && break
        psi -= term
        n += 1
    end
    return psi
end

_digamma_cutoff_big() = max(2, (precision(BigFloat) + 3) ÷ 4)

function _digamma_positive_big(z::BigFloat)
    cutoff = _digamma_cutoff_big()
    s = zero(z)
    while z < cutoff
        s += inv(z)
        z += 1
    end
    return _digamma_asymptotic_big(z) - s
end

function _digamma_positive_big(z::Complex{BigFloat})
    cutoff = _digamma_cutoff_big()
    cutoff2 = BigFloat(cutoff)^2
    s = zero(z)
    while real(z) < cutoff && abs2(z) < cutoff2
        s += inv(z)
        z += 1
    end
    return _digamma_asymptotic_big(z) - s
end

function _digamma_big(z::Union{BigFloat, Complex{BigFloat}})
    if real(z) < big"0.5"
        return _digamma_positive_big(1 - z) - big(π) * _cotpi(z)
    else
        return _digamma_positive_big(z)
    end
end

function _digamma(x::BigFloat)
    isnan(x) && return x
    isinf(x) && return x > 0 ? x : BigFloat(NaN)
    iszero(x) && return copysign(BigFloat(Inf), -x)
    x < 0 && isinteger(x) && return BigFloat(NaN)

    p0 = precision(BigFloat)
    e = exponent(x)
    e <= -2 * max(precision(x), p0) && return -inv(x)
    x > 0 && p0 + 30 < e && return log(x)

    setprecision(p0 + max(16, ndigits(p0; base=2) + 8)) do
        xhi = BigFloat(x)
        yhi = _digamma_big(xhi)
        setprecision(p0) do
            return BigFloat(yhi)
        end
    end
end

function _digamma(z::Complex{BigFloat})
    x, y = reim(z)
    if isnan(x) || isnan(y)
        return Complex{BigFloat}(BigFloat(NaN), BigFloat(NaN))
    elseif isinf(x) || isinf(y)
        return log(z)
    elseif iszero(x) && iszero(y)
        return Complex{BigFloat}(_digamma(x), zero(BigFloat))
    end

    p0 = precision(BigFloat)
    setprecision(p0 + max(16, ndigits(p0; base=2) + 8)) do
        zhi = Complex{BigFloat}(x, y)
        yhi = _digamma_big(zhi)
        setprecision(p0) do
            return Complex{BigFloat}(real(yhi), imag(yhi))
        end
    end
end
