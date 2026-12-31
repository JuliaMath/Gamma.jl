####################################
## Public entry points
####################################

"""
    gamma(a, z)

Compute the unnormalised upper incomplete gamma function `Γ(a,z)`.
"""
gamma(a::T, z::T) where {T<:AbstractFloat} = _gamma(a, z)
gamma(a::Complex{T}, z::Complex{T}) where {T<:AbstractFloat} = _gamma(a, z)
function gamma(a::Number, z::Number)
    a, z = promote(float(a), float(z))
    return _gamma(a, z)
end

"""
    gamma_lower(a, z)

Compute the unnormalised lower incomplete gamma function `γ(a,z)`.
"""
gamma_lower(a::T, z::T) where {T<:AbstractFloat} = _gamma_lower(a, z)
gamma_lower(a::Complex{T}, z::Complex{T}) where {T<:AbstractFloat} =
    _gamma_lower(a, z)
function gamma_lower(a::Number, z::Number)
    a, z = promote(float(a), float(z))
    return _gamma_lower(a, z)
end

"""
    gamma_inc(a, z)

Return the regularised lower and upper incomplete gamma functions `(P, Q)`,
with `P + Q = 1`.
"""
gamma_inc(a::T, z::T) where {T<:AbstractFloat} = _gamma_inc(a, z)
gamma_inc(a::Complex{T}, z::Complex{T}) where {T<:AbstractFloat} =
    _gamma_inc(a, z)
function gamma_inc(a::Number, z::Number)
    a, z = promote(float(a), float(z))
    return _gamma_inc(a, z)
end

####################################
## Shared numerical methods
####################################

# Σ_{n≥0} z^n / ((a+1)...(a+n)), so that γ(a,z) = z^a exp(-z) / a times this
function _gamma_lower_sum(a::T, z::T; maxiter::Union{Nothing,Int}=nothing) where {T}
    tol = 8 * eps(real(T))
    cap = isnothing(maxiter) ? 50_000 : maxiter
    term = total = one(z)
    stable = 0
    for n = 1:cap
        term *= z / (a + n)
        total += term
        stable = _En_converged(term, total, total, tol) ? stable + 1 : 0
        stable >= 2 && return total
    end
    throw(IncompleteGammaConvergenceError(:lower_incomplete_gamma_series, cap))
end

function _gamma_lower_series(a::T, z::T) where {T}
    if z isa Real && z < 0
        lower = _En_safeexpmult(a * log(-z), _gamma_lower_negative_sum(a, z))
        return iseven(a) ? lower : -lower
    end
    return _En_safeexpmult(a * log(z) - z, _gamma_lower_sum(a, z) / a)
end

# Whether to compute γ(a,z) by its series rather than from Γ(a,z). For Re(a) < 0 the
# series cancels unless Im(a) is large, while Γ(a,z) is accurate everywhere.
function _gamma_lower_direct(a::T, z::T) where {T}
    z isa Real && z < 0 && return true
    abs(imag(a)) > 2 && _En_use_gamma_series(1 - a, z) && return true
    real(a) < 0 && return false
    if isreal(a) && isreal(z) && real(a) > 0 && real(z) >= 0
        return real(z) <= real(a) + oftype(real(a), 0.1)
    end
    return abs(z) < abs(a) + 1
end

# Working bits to add to the current BigFloat precision.
function _incomplete_gamma_guard(a, z)
    p = precision(BigFloat)
    # The prefactor z^a exp(-z) / Γ(a) cancels terms of size a*log(a).
    guard = max(24, ndigits(p; base=2) + 12) + max(0, exponent(abs(a) + abs(z) + 1))
    if abs(z) * 15 < p + guard
        # The origin expansion of E_{1-a}(z) and its recurrence lose up to about exp(3|z|).
        guard += ceil(Int, 4.5 * Float64(abs(z)))
        # Near a pole at a = 0, -1, ... the distance to it has fewer correct bits.
        if 2 * real(a) < 1 && !isinteger(a)
            guard += clamp(-exponent(abs(a - round(real(a)))), 0, p)
        end
    end
    return guard
end

_round_big(t::Tuple) = map(_round_big, t)

# Evaluate f(x, z), with guard bits for BigFloat. a is the first argument of Γ(a,z).
_with_guard_bits(f::F, x::T, z::T, a) where {F,T} = f(x, z)
function _with_guard_bits(
    f::F, x::T, z::T, a
) where {F,T<:Union{BigFloat,Complex{BigFloat}}}
    p = precision(BigFloat)
    return setprecision(p + _incomplete_gamma_guard(a, z)) do
        value = f(_round_big(x), _round_big(z))
        setprecision(() -> _round_big(value), p)
    end
end

function _gamma_upper_unsafe(a::T, z::T) where {T}
    iszero(z) && return gamma(a)
    # Γ(a) - γ(a,z) cancels near the poles at a = 0, -1, ...
    if 2 * real(a) > 1 && _gamma_lower_direct(a, z)
        return gamma(a) - _gamma_lower_series(a, z)
    end
    return _En_safeexpmult(a * log(z) - z, _gamma_upper_scaled(a, z))
end

# exp(z) z^-a Γ(a,z) = exp(z) E_{1-a}(z)
function _gamma_upper_scaled(a::T, z::T) where {T}
    if 2 * real(a) <= 1 && _En_use_origin(1 - a, z)
        return _En_safeexpmult(z, _En_origin(1 - a, z))
    end
    return _expint_from_cf(1 - a, z, true)
end

function _gamma_lower_unsafe(a::T, z::T) where {T}
    _gamma_lower_direct(a, z) && return _gamma_lower_series(a, z)
    complete = gamma(a)
    return isinf(complete) ? complete : complete - _gamma_upper_unsafe(a, z)
end

# γ(a,z) z^-a for z < 0 and integer a > 0, where every term is positive
function _gamma_lower_negative_sum(a::T, z::T) where {T<:Real}
    power = one(z)
    total = inv(a)
    for k = 1:50_000
        power *= -z / k
        term = power / (a + k)
        total += term
        term <= eps(T) * total && return total
    end
    throw(IncompleteGammaConvergenceError(:lower_incomplete_gamma_series, 50_000))
end

####################################
## Domain checks
####################################

function _check_incomplete_gamma_domain(a, z; pole_at_a::Bool)
    z isa Real && z < 0 && !(isinteger(a) && a > 0) &&
        throw(DomainError(
            z,
            "a negative real z has a complex principal value; pass complex(z)",
        ))
    if !(real(a) > 0)
        pole_at_a && isinteger(a) &&
            throw(DomainError(a, "the lower incomplete gamma has a pole at a"))
        iszero(z) &&
            throw(DomainError(z, "the incomplete gamma is singular at z = 0"))
    end
end

####################################
## Upper and lower incomplete gamma
####################################

_gamma(a::Float16, z::Float16) =
    Float16(_gamma(Float32(a), Float32(z)))
_gamma(a::ComplexF16, z::ComplexF16) =
    ComplexF16(_gamma(ComplexF32(a), ComplexF32(z)))

function _gamma(a::T, z::T) where {T}
    _check_incomplete_gamma_domain(a, z; pole_at_a=false)
    if !(isfinite(a) && isfinite(z))
        return isfinite(a) && _is_real_inf(z) ? zero(z) : T(NaN)
    end
    return _with_guard_bits(_gamma_upper_unsafe, a, z, a)
end

_gamma_lower(a::Float16, z::Float16) =
    Float16(_gamma_lower(Float32(a), Float32(z)))
_gamma_lower(a::ComplexF16, z::ComplexF16) =
    ComplexF16(_gamma_lower(ComplexF32(a), ComplexF32(z)))

function _gamma_lower(a::T, z::T) where {T}
    _check_incomplete_gamma_domain(a, z; pole_at_a=true)
    if !(isfinite(a) && isfinite(z))
        return isfinite(a) && _is_real_inf(z) ? gamma(a) : T(NaN)
    end
    return _with_guard_bits(_gamma_lower_unsafe, a, z, a)
end

####################################
## Regularised incomplete gamma
####################################

# value * z^a exp(-z) / Γ(a)
function _ig_scale(a::T, z::T, value::T) where {T}
    if T <: Union{Float32,Float64} && a >= 12
        # Γ(a) = sqrt(2π/a) (a/e)^a exp(tail). Pulling out (a/e)^a avoids cancelling
        # terms of size a*log(a).
        μ = (z - a) / a
        ϕ = 2z < a ? log(z / a) - μ : log1pmx(μ)
        tail = evalpoly(inv(a * a), _real_stirling_coeffs(T)) / a
        return sqrt(a / (2 * T(π))) * _En_safeexpmult(a * ϕ - tail, value)
    end
    exponent = a * log(z) - z
    if isreal(a)
        x = real(a)
        x isa Float64 && 0 < x < 12 && return _En_safeexpmult(exponent, value) / gamma(x)
        # 1/Γ(a) = a/Γ(a+1), which is more accurate for small a.
        logabs, sign = logabsgamma(x + 1)
        return x * sign * _En_safeexpmult(exponent - logabs, value)
    end
    return _En_safeexpmult(exponent - loggamma(a), value)
end

# Taylor coefficients of η/(λ-1) in η, from the first power on, where λ - 1 - log(λ) = η²/2.
_temme_coeffs(::Type{Float64}) = (
    -0.3333333333333333, 0.08333333333333333, -0.014814814814814815,
    0.0011574074074074073, 0.0003527336860670194, -0.0001787551440329218,
    3.919263178522438e-5, -2.185448510679992e-6, -1.85406221071516e-6,
    8.296711340953087e-7, -1.7665952736826078e-7, 6.707853543401498e-9,
    1.0261809784240309e-8, -4.382036018453353e-9, 9.14769958223679e-10,
    -2.5514193994946248e-11, -5.830772132550426e-11, 2.4361948020667415e-11,
    -5.0276692801141755e-12, 1.1004392031956135e-13, 3.371763262400985e-13,
    -1.392388722418162e-13, 2.8534893807047445e-14, -5.139111834242572e-16,
    -1.9752288294349442e-15, 8.099521156704561e-16,
)
_temme_coeffs(::Type{Float32}) = (
    -0.33333334f0, 0.083333336f0, -0.014814815f0, 0.0011574074f0, 0.00035273368f0,
    -0.00017875514f0, 3.919263f-5, -2.1854485f-6, -1.8540622f-6,
)

# For p bits and |z/a - 1| ≤ 1/2, each coefficient gains at least 2.5 bits.
const _TEMME_COEFFS_BIG = Dict{Int,Vector{BigFloat}}()
const _TEMME_COEFFS_BIG_LOCK = ReentrantLock()
function _temme_coeffs(::Type{BigFloat})
    p = precision(BigFloat)
    lock(_TEMME_COEFFS_BIG_LOCK) do
        length(_TEMME_COEFFS_BIG) > 100 && empty!(_TEMME_COEFFS_BIG)
        get!(() -> setprecision(() -> _temme_coeffs_big(2p ÷ 5 + 10), p + 64), _TEMME_COEFFS_BIG, p)
    end
end
# With λ - 1 = Σ m_k η^k, the coefficients m_k follow from (λ-1) dλ/dη = ηλ. Then divide.
function _temme_coeffs_big(n::Int)
    m = ones(BigFloat, n + 1)
    for k = 2:n+1
        s = sum((j * m[k+1-j] * m[j] for j = 2:k-1); init=big(0.0))
        m[k] = (m[k-1] - s) / (k + 1)
    end
    f = ones(BigFloat, n + 1)
    for k = 1:n
        f[k+1] = -sum(m[j+1] * f[k+1-j] for j = 1:k)
    end
    return f[2:end]
end
# The smallest a for which the expansion reaches full precision
_temme_min(::Type{T}) where {T<:Union{Float32,Float64}} = T(12)
_temme_min(::Type{BigFloat}) = BigFloat(precision(BigFloat))

# Temme's uniform expansion for large a and z near a. With λ = z/a and y = aη²/2,
#   Q(a,z) = erfc(±sqrt(y))/2 + exp(-y) S(η) / sqrt(2πa), with the sign of η.
# S comes from the backward recurrence of Gil, Segura & Temme, "Efficient and accurate
# algorithms for the computation and inversion of the incomplete gamma function ratios",
# SIAM J. Sci. Comput. 34 (2012).
function _gamma_inc_temme(a::T, z::T) where {T}
    μ = (z - a) / a
    half_η² = -log1pmx(μ)
    η = copysign(sqrt(2 * half_η²), μ)
    y = a * half_η²
    coeffs = _temme_coeffs(T)
    β = βnext = S = zero(T)
    for n = length(coeffs):-1:1
        β, βnext = coeffs[n] + (n + 1) * βnext / a, β
        S = muladd(S, η, β)
    end
    # 1 + βnext/a is the Stirling correction factor of Γ(a).
    R = S / ((1 + βnext / a) * sqrt(2 * T(π) * a))
    # The smaller of p and q
    tail = exp(-y) * (erfcx(sqrt(y)) / 2 + flipsign(R, μ))
    return μ >= 0 ? (1 - tail, tail) : (tail, 1 - tail)
end

# P(a,z) by its series
function _gamma_lower_series_normalized(a::T, z::T) where {T}
    if z isa Real && z < 0
        p = _En_safeexpmult(a * log(-z) - loggamma(a), _gamma_lower_negative_sum(a, z))
        return iseven(a) ? p : -p
    end
    return _ig_scale(a, z, _gamma_lower_sum(a, z)) / a
end

# P and Q for |Re(a)| ≤ 1/2 and small z. With L = a*log(z) - loggamma(1+a) and S the origin
# sum, P = exp(L) (1 + aS). Writing Q = 1 - P with expm1 keeps it accurate as a → 0.
function _gamma_inc_origin(a::T, z::T) where {T}
    L = a * (log(z) - _loggamma1p_ratio(a))
    as = a * _En_origin_sum(a, z)
    m = expm1(L)
    q = -m - (1 + m) * as
    2 * abs(q) <= 1 && return one(q) - q, q
    p = exp(L) * (1 + as)
    return p, one(p) - p
end

function _gamma_inc_unsafe(a::T, z::T) where {T}
    iszero(z) && return zero(z), one(z)
    if T <: Real && a >= _temme_min(T) && a / 2 <= z <= 3 * (a / 2)
        return _gamma_inc_temme(a, z)
    end
    2 * abs(real(a)) <= 1 && _En_use_origin(1 - a, z) && return _gamma_inc_origin(a, z)
    direct = _gamma_lower_direct(a, z)
    if !direct || 2 * real(a) <= 1
        q = _ig_scale(a, z, _gamma_upper_scaled(a, z))
        # For small a, either of p and q can be the small one.
        (!direct || 2 * abs(q) <= 1) && return one(q) - q, q
    end
    p = _gamma_lower_series_normalized(a, z)
    return p, one(p) - p
end

function _gamma_inc(a::Float16, z::Float16)
    p, q = _gamma_inc(Float32(a), Float32(z))
    return Float16(p), Float16(q)
end

function _gamma_inc(a::ComplexF16, z::ComplexF16)
    p, q = _gamma_inc(ComplexF32(a), ComplexF32(z))
    return ComplexF16(p), ComplexF16(q)
end

function _gamma_inc(a::T, z::T) where {T}
    _check_incomplete_gamma_domain(a, z; pole_at_a=true)
    if !(isfinite(a) && isfinite(z))
        isfinite(a) && _is_real_inf(z) && return one(z), zero(z)
        _is_real_inf(a) && isfinite(z) && return zero(z), one(z)
        return T(NaN), T(NaN)
    end
    return _with_guard_bits(_gamma_inc_unsafe, a, z, a)
end
