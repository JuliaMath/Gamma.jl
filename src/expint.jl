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

function _expint(ν::T, z::T, expscaled::Bool) where {T<:AbstractFloat}
    if isnan(ν) || isnan(z)
        return oftype(z, NaN) * z
    elseif z < 0
        throw(DomainError(z,
            "expint has a complex value for negative z; pass complex(z)"))
    elseif iszero(z)
        return oftype(z, ν > 1 ? inv(ν - 1) : T(Inf))
    elseif iszero(ν)
        return expscaled ? inv(z) : exp(-z) / z
    end
    return _expint_unsafe(ν, z, expscaled)
end

function _expint(ν::Complex{T}, z::Complex{T},
                 expscaled::Bool) where {T<:AbstractFloat}
    if isnan(ν) || isnan(z)
        return oftype(z, NaN) * z
    elseif iszero(z)
        return oftype(z, real(ν) > 1 ? inv(ν - 1) : T(Inf))
    elseif iszero(ν)
        return expscaled ? inv(z) : exp(-z) / z
    end
    return _expint_unsafe(ν, z, expscaled)
end

function _expint_unsafe(ν::T, z::T, expscaled::Bool) where {T}
    realν = real(ν)
    # Γ(1-ν) in the origin series overflows for very negative ν.
    if abs2(z) < 9 && -20 <= realν <= typemax(Int)
        positive_integer = isreal(ν) && isinteger(realν) && realν > 0
        result = positive_integer ? _En_expand_origin_posint(realν, z) :
                                    _En_expand_origin_general(ν, z)
        return expscaled ? _En_safeexpmult(z, result) : result
    end
    # Here the continued fraction can converge to a wrong value.
    realν < 0 && _gamma_lower_direct(1 - ν, z) &&
        return _expint_from_gamma(ν, z, expscaled)
    return _expint_from_cf(ν, z, expscaled)
end

# E_ν(z) away from the origin, by continued fraction. This is also Γ(1-ν,z) z^(ν-1).
function _expint_from_cf(ν::T, z::T, expscaled::Bool) where {T}
    T <: Complex && real(z) <= 0 && return _expint_left_halfplane(ν, z, expscaled)
    cf = _En_cf(ν, z)
    return expscaled ? cf : _En_safeexpmult(-z, cf)
end

# E_ν(z) = z^(ν-1) Γ(1-ν) Q(1-ν,z)
function _expint_from_gamma(ν::T, z::T, expscaled::Bool) where {T}
    a = 1 - ν
    _, q = _gamma_inc(a, z)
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
## Origin expansions
####################################

function _En_expand_origin_posint(
    n, z::T; maxiter::Union{Nothing,Int}=nothing
) where {T<:AbstractFloat}
    m = n - 1
    gammaterm = if m < 100
        result = one(z)
        for k = 1:Int(m)
            result *= -z / k
        end
        result
    else
        sign = isodd(m) ? -one(m) : one(m)
        sign * exp(m * log(abs(z)) - loggamma(m + 1))
    end
    return _En_expand_origin_posint(n, z, gammaterm, maxiter)
end

function _En_expand_origin_posint(
    n, z::Complex{T}; maxiter::Union{Nothing,Int}=nothing
) where {T<:AbstractFloat}
    m = n - 1
    gammaterm = if m < 100
        result = one(z)
        for k = 1:Int(m)
            result *= -z / k
        end
        result
    else
        exp(m * log(-z) - loggamma(m + 1))
    end
    return _En_expand_origin_posint(n, z, gammaterm, maxiter)
end

function _En_expand_origin_posint(n, z::T, gammaterm::T,
                                  maxiter::Union{Nothing,Int}) where {T}
    frac = one(z)
    gammaterm *= digamma(oftype(real(z), n)) - log(z)
    sumterm = n == 1 ? zero(z) : frac / (1 - n)
    R = typeof(real(z))
    tol = 8 * eps(one(R))
    cap = isnothing(maxiter) ? 50_000 : maxiter
    stable = 0

    for k = 1:cap
        frac *= -z / k
        if k != n - 1
            term = frac / (k + 1 - n)
            sumterm += term
            if _En_converged(term, sumterm, one(sumterm), tol)
                stable += 1
                stable >= 2 && return gammaterm - sumterm
            else
                stable = 0
            end
        end
    end
    throw(IncompleteGammaConvergenceError(:expint_origin_series, cap))
end

function _En_expand_origin_general(
    ν::T, z::T; maxiter::Union{Nothing,Int}=nothing
) where {T}
    gammaterm = gamma(1 - ν) * z^(ν - 1)
    frac = one(z)
    sumterm = frac / (1 - ν)
    R = typeof(real(z))
    tol = 8 * eps(one(R))
    cap = isnothing(maxiter) ? 50_000 : maxiter
    stable = 0

    for k = 1:cap
        frac *= -z / k
        term = frac / (k + 1 - ν)
        sumterm += term
        if _En_converged(term, sumterm, one(sumterm), tol)
            stable += 1
            stable >= 2 && return gammaterm - sumterm
        else
            stable = 0
        end
    end
    throw(IncompleteGammaConvergenceError(:expint_origin_series, cap))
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
    z0 = complex(rez, imstart)
    cf, _, converged = _En_fixed_depth(ν, z0) ? (_En_cf(ν, z0), 0, true) :
        _En_cf_nogamma(ν, z0; maxiter=quick, throw_on_failure=false)

    doublings = 0
    while !converged
        imstart *= 2
        z0 = complex(rez, imstart)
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
    distance = imstart - imz
    # The Taylor series has radius |z0|, so keep the steps well below that.
    nsteps = ceil(Int, abs(z) < 2 ? 2 * distance : distance)
    nsteps > 1_000_000 &&
        throw(IncompleteGammaConvergenceError(:expint_left_halfplane, nsteps))
    delta = (imz - imstart) * im / nsteps
    expdelta = exp(delta)
    for _ = 1:nsteps
        start = expdelta * _En_taylor(ν, start, z0, delta)
        z0 += delta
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
        elseif !upper_lip
            branchjump = 2 * oftype(x, π) *
                         exp(shift + (ν - 1) * log(-x) - loggamma(ν)) * im
            result += branchjump
        end
    end
    return result
end
