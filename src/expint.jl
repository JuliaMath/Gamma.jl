# Adapted from SpecialFunctions.jl, src/expint.jl, version 2.7.2, MIT License.

"""
    IncompleteGammaConvergenceError(algorithm, iterations)

The requested precision was not reached by an incomplete-gamma algorithm.
"""
struct IncompleteGammaConvergenceError <: Exception
    algorithm::Symbol
    iterations::Int
end

function Base.showerror(io::IO, err::IncompleteGammaConvergenceError)
    print(io, err.algorithm, " did not converge after ", err.iterations,
          " iterations at the requested precision")
end

####################################
## Public entry points
####################################

"""
    expint(z)
    expint(ν, z)

Compute the generalized exponential integral
`E_ν(z) = ∫₁^∞ exp(-z*t)/t^ν dt` on its principal branch.
"""
expint(ν::T, z::T) where {T<:AbstractFloat} = _expint(ν, z, false)
expint(ν::Complex{T}, z::Complex{T}) where {T<:AbstractFloat} =
    _expint(ν, z, false)
function expint(ν::Number, z::Number)
    ν, z = promote(float(ν), float(z))
    return _expint(ν, z, false)
end
expint(z::Number) = expint(one(z), z)

"""
    expintx(z)
    expintx(ν, z)

Compute the exponentially scaled generalized exponential integral
`exp(z) * E_ν(z)`.
"""
expintx(ν::T, z::T) where {T<:AbstractFloat} = _expint(ν, z, true)
expintx(ν::Complex{T}, z::Complex{T}) where {T<:AbstractFloat} =
    _expint(ν, z, true)
function expintx(ν::Number, z::Number)
    ν, z = promote(float(ν), float(z))
    return _expint(ν, z, true)
end
expintx(z::Number) = expintx(one(z), z)

####################################
## Evaluation dispatch
####################################

_expint(ν::Float16, z::Float16, expscaled::Bool) =
    Float16(_expint(Float32(ν), Float32(z), expscaled))
_expint(ν::ComplexF16, z::ComplexF16, expscaled::Bool) =
    ComplexF16(_expint(ComplexF32(ν), ComplexF32(z), expscaled))

function _expint(ν::T, z::T, expscaled::Bool) where {T}
    if isnan(ν) || isnan(z)
        return oftype(z, NaN) * z
    elseif z isa Real && z < 0
        throw(DomainError(z,
            "expint has a complex value for negative z; pass complex(z)"))
    elseif iszero(z)
        return oftype(z, real(ν) > 1 ? inv(ν - 1) : Inf)
    elseif !(isfinite(ν) && isfinite(z))
        vanishes = isfinite(ν) ? _is_real_inf(z) : _is_real_inf(ν) && isfinite(z)
        return vanishes ? zero(z) : oftype(z, NaN)
    elseif iszero(ν)
        return expscaled ? inv(z) : exp(-z) / z
    end
    return _with_guard_bits((ν, z) -> _expint_unsafe(ν, z, expscaled), ν, z, 1 - ν)
end

_is_real_inf(z) = real(z) == Inf && isfinite(imag(z))

function _expint_unsafe(ν::T, z::T, expscaled::Bool) where {T}
    if _En_use_origin(ν, z)
        result = _En_origin(ν, z)
        return expscaled ? _En_safeexpmult(z, result) : result
    end
    # Here the continued fraction can converge to a wrong value.
    real(ν) < 0 && _gamma_lower_direct(1 - ν, z) &&
        return _expint_from_gamma(ν, z, expscaled)
    return _expint_from_cf(ν, z, expscaled)
end

# E_ν(z) away from the origin. This is also Γ(1-ν,z) z^(ν-1).
function _expint_from_cf(ν::T, z::T, expscaled::Bool) where {T}
    if _En_use_gamma_series(ν, z)
        a = 1 - ν
        scaled = exp(loggamma(a) - a * log(z) + z) - _gamma_lower_sum(a, z) / a
        return expscaled ? scaled : _En_safeexpmult(-z, scaled)
    elseif T <: Complex && real(z) <= 0
        return _expint_left_halfplane(ν, z, expscaled)
    end
    cf = _En_cf(ν, z)
    return expscaled ? cf : _En_safeexpmult(-z, cf)
end

# The continued fraction breaks down when |Im(ν)| is larger than about |z|. There the
# series for γ(1-ν,z) does not cancel.
_En_use_gamma_series(ν::Real, z::Real) = false
_En_use_gamma_series(ν::Complex, z::Complex) = abs(z) <= abs(imag(ν))

# E_ν(z) = z^(ν-1) Γ(1-ν) Q(1-ν,z)
function _expint_from_gamma(ν::T, z::T, expscaled::Bool) where {T}
    a = 1 - ν
    _, q = _gamma_inc_unsafe(a, z)
    exponent = loggamma(a) - a * log(z)
    expscaled && (exponent += z)
    return _En_safeexpmult(exponent, q)
end

####################################
## Shared numerical helpers
####################################

@inline function _En_converged(
    delta::T, first::T, second::T, tol
) where {T<:Real}
    return abs(delta) <= tol * max(abs(first), abs(second))
end

@inline function _En_converged(
    delta::Complex{T}, first::Complex{T}, second::Complex{T}, tol
) where {T<:AbstractFloat}
    delta2 = abs2(delta)
    scale2 = max(abs2(first), abs2(second))
    if isfinite(delta2) && !iszero(delta2) &&
       isfinite(scale2) && !iszero(scale2)
        return delta2 <= abs2(tol) * scale2
    end
    return abs(delta) <= tol * max(abs(first), abs(second))
end

function _En_safeexpmult(z::T, value::T) where {T<:Real}
    ez = exp(z)
    if isinf(ez) || iszero(ez)
        return sign(value) * exp(z + log(abs(value)))
    end
    return ez * value
end

function _En_safeexpmult(
    z::Complex{T}, value::Complex{T}
) where {T<:AbstractFloat}
    ez = exp(z)
    if isinf(ez) || iszero(ez)
        return exp(z + log(value))
    end
    return ez * value
end

####################################
## Continued fraction
####################################

# Even part of the gamma-free continued fraction for exp(z)*E_ν(z) (DLMF 8.19.17):
#   1/(z+ν - 1ν/(z+ν+2 - 2(ν+1)/(z+ν+4 - ...)))
# summed by Steed's method.
function _En_cf_nogamma(
    ν::T, z::T; maxiter::Union{Nothing,Int}=nothing,
    throw_on_failure::Bool=true
) where {T}
    R = typeof(real(z))
    tol = 8 * eps(one(R))
    cap = isnothing(maxiter) ? 50_000 : maxiter
    b = z + ν
    D = inv(b)
    delta = total = D
    stable = 0

    for i = 2:cap
        a = -(i - 1) * (ν + (i - 2))
        b += 2
        D = inv(b + a * D)
        delta *= b * D - 1
        total += delta
        if _En_converged(delta, total, total, tol)
            stable += 1
            stable >= 2 && return total, i, true
        else
            stable = 0
        end
    end

    throw_on_failure &&
        throw(IncompleteGammaConvergenceError(:expint_continued_fraction, cap))
    return total, cap, false
end

# exp(z)*E_ν(z), evaluated backward from a fixed depth where that depth is known.
_En_cf(ν::T, z::T) where {T} =
    _En_fixed_depth(ν, z) ? _En_cf_backward(real(ν), z) : _En_cf_nogamma(ν, z)[1]

# The depth is only known for real ν ≥ 0. It falls short for large z near the negative
# axis, and q overflows for large ν.
_En_fixed_depth(ν, z) = false
_En_fixed_depth(ν::T, z::T) where {T<:Union{Float32,Float64,ComplexF32,ComplexF64}} =
    isreal(ν) && 0 <= real(ν) <= 200 && 1 <= abs(z) <= 50 && 2 * (abs(z) + real(z)) >= 3

# The truncation error falls like exp(-4*real(sqrt(n*z))), and x = 2*real(sqrt(z))^2.
# Fitted to reach full precision.
_En_depth(x::Float32) = ceil(28 / x) + 5
_En_depth(x::Float64) = ceil(124 / x) + 9

function _En_cf_backward(ν::R, z::Union{R,Complex{R}}) where {R<:Union{Float32,Float64}}
    n = _En_depth(abs(z) + real(z))
    b0 = z + ν
    # The tail below level n is about s - n, where s^2 + (b0 + 1/2)s + z/2 + ν = n*z.
    h = (b0 + R(0.5)) / 2
    s = sqrt(h * h + n * z - ν - z / 2) - h
    # q/p is the fraction below the current level. Start small, as both grow quickly.
    p = floatmin(R) / eps(R) * one(b0)
    q = (b0 + n + s) * p
    while n >= 1
        q, p = muladd(b0 + 2 * (n - 1), q, -n * (ν + (n - 1)) * p), q
        n -= 1
    end
    return p / q
end

####################################
## Origin expansion
####################################

# The origin expansion cancels as |z| grows, and the continued fraction slows down as it
# shrinks. For large ν the fraction is always fast, and Γ(1-ν) overflows below -20.
function _En_use_origin(ν::T, z::T) where {T}
    R = real(T)
    -20 <= real(ν) <= precision(R) ÷ 3 || return false
    abs(imag(ν)) > 2 && _En_use_gamma_series(ν, z) && return false
    R === BigFloat && return 15 * abs(z) < max(45, precision(R))
    return abs(z) < (2 * real(ν) < 1 ? 3 : T <: Real ? 1 : 2)
end

# expm1(a*x)/a and loggamma(1+a)/a, with their limits at a = 0
_expm1_ratio(a, x) = iszero(a) ? x : expm1(a * x) / a
_loggamma1p_ratio(a::Union{Float32,Float64,ComplexF32,ComplexF64}) =
    isreal(a) || _in_near_disc(a) ? _loggamma_near_1_ratio(a) : loggamma(1 + a) / a
function _loggamma1p_ratio(a::Union{BigFloat,Complex{BigFloat}})
    # 1 + a loses the low bits of a small a.
    return abs2(a) < eps(BigFloat) ? -oftype(a, MathConstants.eulergamma) : loggamma(1 + a) / a
end

# Σ_{k≥1} (-z)^k / (k! (a+k))
function _En_origin_sum(a::T, z::T; maxiter::Union{Nothing,Int}=nothing) where {T}
    if T <: Union{Float32,Float64} && z <= 1 && isnothing(maxiter)
        return _En_origin_sum_fixed(a, z)
    end
    return _En_origin_sum_loop(a, z, isnothing(maxiter) ? 50_000 : maxiter)
end
function _En_origin_sum_loop(a::T, z::T, cap::Int) where {T}
    tol = 8 * eps(real(T))
    power = one(z)
    total = zero(z)
    stable = 0
    for k = 1:cap
        power *= -z / k
        term = power / (a + k)
        total += term
        stable = _En_converged(term, total, one(total), tol) ? stable + 1 : 0
        stable >= 2 && return total
    end
    throw(IncompleteGammaConvergenceError(:expint_origin_series, cap))
end
# For 0 < z ≤ 1 a fixed length is enough, and the divisions do not wait for each other.
@inline function _En_origin_sum_fixed(a::T, z::T) where {T}
    signs = _origin_coeffs(T)
    coeffs = ntuple(k -> @inbounds(signs[k]) / (a + k), Val(length(signs)))
    return z * @inline(evalpoly(z, coeffs))
end
# (-1)^k / k!
const _ORIGIN_COEFFS64 = ntuple(k -> (-1.0)^k / factorial(k), 18)
const _ORIGIN_COEFFS32 = ntuple(k -> Float32((-1.0)^k / factorial(k)), 11)
_origin_coeffs(::Type{Float64}) = _ORIGIN_COEFFS64
_origin_coeffs(::Type{Float32}) = _ORIGIN_COEFFS32

# E_ν(z) = Γ(a) z^-a - Σ_{k≥0} (-z)^k / (k! (a+k)) with a = 1-ν. The poles at integer
# ν ≥ 1 cancel. Following Gautschi, combine Γ(a) with the k = 0 term for the order nearest
# to 1, and then use E_{ν+1}(z) = (exp(-z) - z E_ν(z)) / ν.
function _En_origin(ν::T, z::T; maxiter::Union{Nothing,Int}=nothing) where {T}
    steps = max(round(real(ν)) - 1, 0)
    a = (steps + 1) - ν
    logz = log(z)
    result = if 2 * real(ν) < 1
        gamma(a) * exp(-a * logz) - inv(a)
    else
        (_expm1_ratio(a, _loggamma1p_ratio(a)) - _expm1_ratio(a, logz)) * exp(-a * logz)
    end
    result -= _En_origin_sum(a, z; maxiter)
    expz = exp(-z)
    for k = 1:Int(steps)
        result = (expz - z * result) / (k - a)
    end
    return result
end

####################################
## Left-half-plane continuation
####################################

# Taylor step from start = exp(z0)*E_ν(z0) to exp(z0)*E_ν(z0+delta). The caller
# multiplies by exp(delta), which is the same for every step.
function _En_taylor(ν::T, start::T, z0::T, delta::T;
                    maxiter::Union{Nothing,Int}=nothing) where {T}
    a = start
    total = a
    delta_prod_fact = -delta
    R = typeof(real(total))
    tol = 8 * eps(one(R))
    cap = isnothing(maxiter) ? max(32, 2 * precision(R)) : maxiter
    stable = 0

    for k = 0:cap
        a = (delta_prod_fact + a * delta * (ν - k - 1) / (k + 1)) / z0
        total += a
        if _En_converged(a, total, total, tol)
            stable += 1
            stable >= 2 && return total
        else
            stable = 0
        end
        delta_prod_fact *= -delta / (k + 2)
    end
    throw(IncompleteGammaConvergenceError(:expint_continuation_series, cap))
end

function _expint_left_halfplane(
    ν::Complex{T}, z::Complex{T}, expscaled
) where {T<:AbstractFloat}
    reflect = imag(z) < 0
    rez, imz = real(z), abs(imag(z))
    original_z = z
    z = reflect ? conj(z) : z
    ν = reflect ? conj(ν) : ν
    R = typeof(real(z))
    quick = max(64, 2 * precision(R))
    target = -log(8 * eps(one(R)))
    s = R(5) * target / (R(16) * sqrt(R(quick)))
    estimate = 2 * s * sqrt(s^2 - real(z))
    imstart = max(imz, estimate)
    # Rounding errors grow like exp(z) z^(ν-1) along the path. For Im(ν) < 0 that can favour
    # coming from below the negative axis, and adding the jump across the cut.
    below = false
    if imag(ν) < -2 && imz < -2 * rez
        real(ν) > 1 && (imstart = max(imstart, -2 * rez))
        θ, θ0 = angle(z), angle(complex(rez, imstart))
        from_above = -imag(ν) * (θ - θ0) + (real(ν) - 1) * log(abs(z) / hypot(rez, imstart))
        from_below = max(
            imag(ν) * (oftype(θ, π) - θ) + (real(ν) - 1) * log(abs(z) / -rez),
            imag(ν) * (2 * oftype(θ, π) - θ - θ0) + (real(ν) - 1) * log(abs(z) / hypot(rez, imstart)),
        )
        below = from_below < from_above
    end
    side = below ? -1 : 1
    z0 = complex(rez, side * imstart)
    cf, _, converged = _En_fixed_depth(ν, z0) ? (_En_cf(ν, z0), 0, true) :
        _En_cf_nogamma(ν, z0; maxiter=quick, throw_on_failure=false)

    doublings = 0
    while !converged
        imstart *= 2
        z0 = complex(rez, side * imstart)
        cf, _, converged = _En_cf_nogamma(ν, z0; maxiter=quick,
                                          throw_on_failure=false)
        doublings += 1
        doublings > 4 * precision(R) + 64 &&
            throw(IncompleteGammaConvergenceError(:expint_left_halfplane, quick))
    end

    if imz > 0 && z0 == z
        result = expscaled ? cf : _En_safeexpmult(-z0, cf)
        return reflect ? conj(result) : result
    end

    start = cf
    distance = imstart - side * imz
    # The Taylor series has radius |z0|, so keep the steps well below that.
    nsteps = ceil(Int, abs(z) < 2 ? 2 * distance : distance)
    nsteps > 1_000_000 &&
        throw(IncompleteGammaConvergenceError(:expint_left_halfplane, nsteps))
    delta = -side * distance * im / nsteps
    expdelta = exp(delta)
    for _ = 1:nsteps
        start = expdelta * _En_taylor(ν, start, z0, delta)
        z0 += delta
    end
    if below && !(iszero(imz) && signbit(imag(original_z)))
        start -= 2 * oftype(rez, π) * im * exp(z + (ν - 1) * log(-z) - loggamma(ν))
    end

    result = reflect ? conj(start) : start
    expscaled || (result = _En_safeexpmult(-original_z, result))
    if iszero(imz)
        x = real(z)
        shift = expscaled ? x : zero(x)
        upper_lip = !signbit(imag(original_z))
        branchsign = upper_lip ? 1 : -1
        if isreal(ν)
            logabs, sign = logabsgamma(real(ν))
            jump_half = sign * oftype(x, π) *
                        exp(shift + (real(ν) - 1) * log(-x) - logabs)
            result = real(result) - branchsign * jump_half * im
        elseif !upper_lip && !below
            branchjump = 2 * oftype(x, π) *
                         exp(shift + (ν - 1) * log(-x) - loggamma(ν)) * im
            result += branchjump
        end
    end
    return result
end
