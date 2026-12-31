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

function _gamma_lower_series(a::T, z::T;
                             maxiter::Union{Nothing,Int}=nothing) where {T}
    R = typeof(real(z))
    tol = 8 * eps(one(R))
    cap = isnothing(maxiter) ? 50_000 : maxiter
    term = one(z) / a
    total = term
    stable = 0
    for n = 1:cap
        term *= z / (a + n)
        total += term
        if _En_converged(term, total, zero(total), tol)
            stable += 1
            stable >= 2 &&
                return _En_safeexpmult(a * log(z) - z, total)
        else
            stable = 0
        end
    end
    throw(IncompleteGammaConvergenceError(:lower_incomplete_gamma_series, cap))
end

# Γ(a,z) = z^a E_{1-a}(z)
_gamma_upper_cf(a::T, z::T) where {T} =
    _En_safeexpmult(a * log(z) - z, _expint_from_cf(1 - a, z, true))

function _gamma_lower_direct(a::T, z::T) where {T}
    if isreal(a) && isreal(z) && real(a) > 0 && real(z) >= 0
        return real(z) <= real(a) + oftype(real(a), 0.1)
    end
    real(a) < 0 && abs(z) >= _gamma_upper_cf_min(real(T)) && return false
    return abs(z) < abs(a) + 1
end

# For Re(a) < 0 the lower series cancels badly as |z| grows. The continued fraction for
# E_{1-a} does not, but it converges slowly for small |z|. Below 2 the series still has
# about 12 digits in Float64.
_gamma_upper_cf_min(::Type{T}) where {T<:AbstractFloat} = T(2)
# BigFloat makes up for the cancellation with guard bits, so this is about speed only.
_gamma_upper_cf_min(::Type{BigFloat}) = BigFloat(precision(BigFloat) / 15)

# Working bits to add to the current BigFloat precision.
function _incomplete_gamma_guard(a, z)
    p = precision(BigFloat)
    guard = max(24, ndigits(p; base=2) + 12)
    if real(a) < 0 && abs(z) * 15 < p + guard
        # Relative to Γ(a,z), the series terms reach about exp(2|z|), and the poles of
        # Γ(a) and γ(a,z) at a = 0, -1, ... cancel.
        guard += ceil(Int, 2.9 * Float64(abs(z))) + exponent(abs(a) + abs(z) + 1)
        isinteger(a) || (guard -= min(0, exponent(abs(a - round(real(a))))))
    end
    return guard
end

function _gamma_upper_unsafe(a::T, z::T) where {T}
    at_pole = isinteger(a) && real(a) <= 0
    if !at_pole && _gamma_lower_direct(a, z)
        lower = _gamma_lower_series(a, z)
        return gamma(a) - lower
    end
    return _gamma_upper_cf(a, z)
end

function _gamma_lower_unsafe(a::T, z::T) where {T}
    if _gamma_lower_direct(a, z)
        return _gamma_lower_series(a, z)
    end
    complete = gamma(a)
    upper = _gamma_upper_cf(a, z)
    return complete - upper
end

####################################
## Domain checks and working precision
####################################

function _check_incomplete_gamma_domain(a, z; pole_at_a::Bool)
    z isa Real && z < 0 && !isinteger(a) &&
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

_round_big(t::Tuple) = map(_round_big, t)

# Evaluate f(a, z), with guard bits for BigFloat.
_incomplete_gamma_eval(f::F, a::T, z::T) where {F,T} = f(a, z)
function _incomplete_gamma_eval(
    f::F, a::T, z::T
) where {F,T<:Union{BigFloat,Complex{BigFloat}}}
    p = precision(BigFloat)
    return setprecision(p + _incomplete_gamma_guard(a, z)) do
        value = f(_round_big(a), _round_big(z))
        setprecision(() -> _round_big(value), p)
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
    return _incomplete_gamma_eval(_gamma_upper_unsafe, a, z)
end

_gamma_lower(a::Float16, z::Float16) =
    Float16(_gamma_lower(Float32(a), Float32(z)))
_gamma_lower(a::ComplexF16, z::ComplexF16) =
    ComplexF16(_gamma_lower(ComplexF32(a), ComplexF32(z)))

function _gamma_lower(a::T, z::T) where {T}
    _check_incomplete_gamma_domain(a, z; pole_at_a=true)
    return _incomplete_gamma_eval(_gamma_lower_unsafe, a, z)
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

# Adapted from SpecialFunctions.jl 2.8.0 (MIT license).
function _gamma_inc_taylor_x(a::Float64, x::Float64)
    l = 3.0
    c = x
    total = x / (a + 3.0)
    tol = 15e-15 / (a + 1.0)
    while true
        l += 1.0
        c *= -x / l
        term = c / (a + l)
        total += term
        abs(term) <= tol && break
    end

    correction =
        a * x * ((total / 6.0 - 0.5 / (a + 2.0)) * x + 1.0 / (a + 1.0))
    exponent = a * log(x)

    h = if a < 0.1
        top = evalpoly(a, (
            0.577215664901533, -0.409078193005776, -0.230975380857675,
            0.0597275330452234, 0.007669681649490,
            -0.00514889771323592, 0.000589597428611429,
        ))
        bottom = evalpoly(a, (
            1.0, 0.427569613095214, 0.158451672430138,
            0.0261132021441447, 0.00423244297896961,
        ))
        a * top / bottom
    else
        inv(gamma(a + 1.0)) - 1.0
    end
    inverse_gamma = 1.0 + h

    if (x < 0.25 && exponent > -0.13394) || a < x / 2.59
        power_minus_one = expm1(exponent)
        power = 1.0 + power_minus_one
        q = max(
            (power * correction - power_minus_one) * inverse_gamma - h,
            0.0,
        )
        return 1.0 - q, q
    end

    p = exp(exponent) * inverse_gamma * (1.0 - correction)
    return p, 1.0 - p
end

function _gamma_lower_series_normalized(
    a::T, z::T; maxiter::Union{Nothing,Int}=nothing
) where {T}
    iszero(z) && return zero(z)
    R = typeof(real(z))
    tol = 8 * eps(one(R))
    cap = isnothing(maxiter) ? 50_000 : maxiter
    term = one(z)
    total = term
    stable = 0
    for n = 1:cap
        term *= z / (a + n)
        total += term
        if _En_converged(term, total, zero(total), tol)
            stable += 1
            stable >= 2 && return _ig_scale(a, z, total) / a
        else
            stable = 0
        end
    end
    throw(IncompleteGammaConvergenceError(
        :normalized_lower_incomplete_gamma_series, cap
    ))
end

function _gamma_inc_unsafe(a::T, z::T) where {T}
    if T === Float64 && 0 < a < 1 && 0 < z < 1.1
        return _gamma_inc_taylor_x(a, z)
    elseif T <: Union{Float32,Float64} && a >= 12 && a / 2 <= z <= 3 * (a / 2)
        return _gamma_inc_temme(a, z)
    elseif _gamma_lower_direct(a, z)
        p = _gamma_lower_series_normalized(a, z)
        return p, one(p) - p
    end
    q = _ig_scale(a, z, _expint_from_cf(1 - a, z, true))
    return one(q) - q, q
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
    return _incomplete_gamma_eval(_gamma_inc_unsafe, a, z)
end
