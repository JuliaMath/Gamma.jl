using Gamma: IncompleteGammaConvergenceError

include("inc_gamma_mpmath_cases.jl")

_refmetric(got, ref) = iszero(ref) ? abs(got - ref) : abs((got - ref) / ref)

const _FLOAT64_LOWER_RTOL = Dict(
    "small-z" => 5e-14,
    "crossover" => 4e-14,
    "large-z" => 3e-14,
    "negative-a" => 4e-15,
    "complex-quadrants" => 5e-15,
    "negative-axis" => 8e-15,
    "complex-crossover" => 1.1e-14,
)

const _FLOAT64_UPPER_RTOL = Dict(
    "small-z" => 1.5e-15,
    "crossover" => 2e-12,
    "large-z" => 3e-14,
    "negative-a" => 4e-10,
    "complex-quadrants" => 5e-15,
    "negative-axis" => 8e-15,
    "complex-crossover" => 1.1e-14,
)

function _parse_float64_case(case)
    _, ar, ai, zr, zi, lr, li, ur, ui, regime = case
    a = complex(parse(Float64, ar), parse(Float64, ai))
    z = complex(parse(Float64, zr), parse(Float64, zi))
    lower = complex(Float64(parse(BigFloat, lr)), Float64(parse(BigFloat, li)))
    upper = complex(Float64(parse(BigFloat, ur)), Float64(parse(BigFloat, ui)))
    return a, z, lower, upper, regime
end

function _parse_bigfloat_case(case)
    _, ar, ai, zr, zi, lr, li, ur, ui, regime = case
    a = complex(parse(BigFloat, ar), parse(BigFloat, ai))
    z = complex(parse(BigFloat, zr), parse(BigFloat, zi))
    lower = complex(parse(BigFloat, lr), parse(BigFloat, li))
    upper = complex(parse(BigFloat, ur), parse(BigFloat, ui))
    return a, z, lower, upper, regime
end

@testset "incomplete gamma API" begin
    for T in (
        Float16, Float32, Float64, BigFloat,
        Complex{Float16}, Complex{Float32}, ComplexF64, Complex{BigFloat},
    )
        a, z = T(2), T(3)
        @test @inferred(gamma(a, z)) isa T
        @test @inferred(gamma_lower(a, z)) isa T
        p, q = @inferred Gamma.gamma_inc(a, z)
        @test p isa T
        @test q isa T
        @test p + q == one(T)
    end

    @test @inferred(gamma(2, 3)) isa Float64
    @test @inferred(gamma_lower(2, 3)) isa Float64
    @test @inferred(Gamma.gamma_inc(2, 3)) isa Tuple{Float64,Float64}
    @test @inferred(gamma(2, 3.0)) isa Float64
    @test @inferred(gamma_lower(2, 3.0)) isa Float64
    @test @inferred(Gamma.gamma_inc(2, 3.0)) isa Tuple{Float64,Float64}
    @test @inferred(gamma(Float32(2), 3.0)) isa Float64
    @test @inferred(gamma_lower(Float32(2), 3.0)) isa Float64
    @test @inferred(Gamma.gamma_inc(Float32(2), 3.0)) isa
          Tuple{Float64,Float64}
    @test @inferred(gamma(2, π)) isa Float64
    @test @inferred(gamma_lower(2, π)) isa Float64
    @test @inferred(Gamma.gamma_inc(2, π)) isa Tuple{Float64,Float64}
    @test @inferred(gamma(2 + 0im, 3.0)) isa ComplexF64
    @test @inferred(gamma_lower(2 + 0im, 3.0)) isa ComplexF64
    @test @inferred(Gamma.gamma_inc(2 + 0im, 3.0)) isa
          Tuple{ComplexF64,ComplexF64}
    @test @inferred(gamma(big"2", 3.0 + 0im)) isa Complex{BigFloat}
    @test @inferred(gamma_lower(big"2", 3.0 + 0im)) isa Complex{BigFloat}
    @test @inferred(Gamma.gamma_inc(big"2", 3.0 + 0im)) isa
          Tuple{Complex{BigFloat},Complex{BigFloat}}

    @test_throws MethodError Gamma.gamma_inc(2.0, 3.0, 0)
    @test_throws DomainError gamma_lower(0.0, 1.0)
    @test_throws DomainError gamma_lower(-1.0, 1.0)
    @test_throws DomainError gamma_lower(0.5, -1.0)
    @test_throws DomainError gamma(0.5, -1.0)
    @test_throws DomainError Gamma.gamma_inc(0.5, -1.0)
    @test_throws DomainError Gamma.gamma_inc(0.0, 1.0)
    @test_throws DomainError gamma_lower(big(-1.0), big(1.0))
    @test_throws DomainError gamma_lower(big(0.5), big(-1.0))
    @test_throws DomainError gamma(big(0.5), big(-1.0))
    @test_throws DomainError Gamma.gamma_inc(big(0.5), big(-1.0))
    for T in (ComplexF64, Complex{BigFloat})
        a, z = T(0), T(1)
        @test gamma(a, z) ≈ Gamma.expint(T(1), z)
        @test_throws DomainError gamma_lower(a, z)
        @test_throws DomainError Gamma.gamma_inc(a, z)
    end
    @test_throws IncompleteGammaConvergenceError Gamma._En_cf_nogamma(
        0.5, 2.0; maxiter=5
    )

    Gamma.gamma_inc(2.5, 2.0)
    Gamma.gamma_inc(2.5 + 0.2im, 2.0 + 0.1im)
    @test (@allocated Gamma.gamma_inc(2.5, 2.0)) == 0
    @test (@allocated Gamma.gamma_inc(2.5 + 0.2im, 2.0 + 0.1im)) == 0
end

@testset "Float16 evaluation through Float32" begin
    a, z = Float16(2.5), Float16(2)
    a32, z32 = Float32(a), Float32(z)
    @test gamma(a, z) === Float16(gamma(a32, z32))
    @test gamma_lower(a, z) === Float16(gamma_lower(a32, z32))
    p32, q32 = Gamma.gamma_inc(a32, z32)
    @test Gamma.gamma_inc(a, z) === (Float16(p32), Float16(q32))

    a, z = ComplexF16(0.5, 0.25), ComplexF16(2, 1)
    a32, z32 = ComplexF32(a), ComplexF32(z)
    @test gamma(a, z) === ComplexF16(gamma(a32, z32))
    @test gamma_lower(a, z) === ComplexF16(gamma_lower(a32, z32))
    p32, q32 = Gamma.gamma_inc(a32, z32)
    @test Gamma.gamma_inc(a, z) === (ComplexF16(p32), ComplexF16(q32))
    @test Gamma.gamma_inc(real(a), z) ===
          Gamma.gamma_inc(ComplexF16(real(a)), z)

    @test Gamma.gamma_inc(Float16(25), Float16(1000)) ===
          (Float16(1), Float16(0))
    @test Gamma.gamma_inc(Float16(300), Float16(300)) ===
          (Float16(0.508), Float16(0.4924))
end

@testset "closed forms and identities" begin
    for T in (Float64, ComplexF64)
        z = T(3)
        for n = 1:8
            upper_big, lower_big = setprecision(128) do
                zb = BigFloat(3)
                complete = BigFloat(factorial(n - 1))
                ub = complete * exp(-zb) *
                     sum(zb^k / factorial(k) for k = 0:n-1)
                ub, complete - ub
            end
            upper, lower = T(upper_big), T(lower_big)
            @test gamma(T(n), z) ≈ upper rtol=16eps(Float64)
            @test gamma_lower(T(n), z) ≈ lower rtol=16eps(Float64)
        end
    end

    for T in (Float64, BigFloat)
        a, z = T(1.75), T(0.8)
        lower = gamma_lower(a, z)
        upper = gamma(a, z)
        @test lower + upper ≈ gamma(a) rtol=128eps(T)
        @test gamma_lower(a + one(T), z) ≈
              a * lower - z^a * exp(-z) rtol=256eps(T)
    end

    a, z = 0.5, 1.25
    @test gamma_lower(a, z) ≈ sqrt(π) * SpecialFunctions.erf(sqrt(z))
    @test gamma(a, z) ≈ sqrt(π) * SpecialFunctions.erfc(sqrt(z))
    @test gamma(a, z) ≈ z^a * Gamma.expint(1 - a, z) rtol=32eps(Float64)
end

@testset "generalized exponential integral" begin
    for T in (
        Float16, Float32, Float64, BigFloat,
        Complex{Float16}, Complex{Float32}, ComplexF64, Complex{BigFloat},
    )
        ν, z = T(2), T(2)
        @test @inferred(Gamma.expint(ν, z)) isa T
        @test @inferred(Gamma.expintx(ν, z)) isa T
    end
    for f in (Gamma.expint, Gamma.expintx)
        ν, z = Float16(0.5), Float16(2)
        @test f(ν, z) === Float16(f(Float32(ν), Float32(z)))
        ν, z = ComplexF16(0.5, 0.25), ComplexF16(2, 1)
        @test f(ν, z) === ComplexF16(f(ComplexF32(ν), ComplexF32(z)))
        @test f(real(ν), z) === f(ComplexF16(real(ν)), z)
    end
    @test @inferred(Gamma.expint(1, 2.0)) isa Float64
    @test @inferred(Gamma.expintx(1, 2.0)) isa Float64
    @test @inferred(Gamma.expint(Float32(1), 2.0)) isa Float64
    @test @inferred(Gamma.expintx(Float32(1), 2.0)) isa Float64
    @test @inferred(Gamma.expint(1, π)) isa Float64
    @test @inferred(Gamma.expintx(1, π)) isa Float64
    @test @inferred(Gamma.expint(1 + 0im, 2.0)) isa ComplexF64
    @test @inferred(Gamma.expintx(1 + 0im, 2.0)) isa ComplexF64
    @test @inferred(Gamma.expint(big"1", 2.0 + 0im)) isa Complex{BigFloat}
    @test @inferred(Gamma.expintx(big"1", 2.0 + 0im)) isa Complex{BigFloat}

    setprecision(256) do
        cases = (
            (complex(big"0.5"), complex(big"2"),
             complex(big"0.05702612399289204827645887193117990741350550876172169370280621084224744842308610367344716230811960771")),
            (complex(big"1"), complex(big"1"),
             complex(big"0.21938393439552027367716377546012164903104729340690820757797861307356869855914154472221025103513725")),
            (complex(big"2.3"), complex(big"1", big"2"),
             complex(big"-0.08900094783292969603230068696548775791852855369872728695579144430812641514561403479949250371475292285",
                     big"-0.04708186526834273439842211340143026024172539176077138569967436983433323606340448808894006124274060858")),
            (complex(big"-0.5"), complex(big"-3", big"0.1"),
             complex(big"-5.279703637332678779535765471007746416904813944781438259335574021808117056613629975047922595892107188",
                     big"0.5748584955040566259508322825190196921611540523181709746994239790504698808465109404900441709276139088")),
        )
        for (ν, z, reference) in cases
            value = Gamma.expint(ν, z)
            @test _refmetric(value, reference) < big"1e-72"
            @test Gamma.expintx(ν, z) ≈ exp(z) * value rtol=big"1e-72"
        end
    end

    @test isnan(Gamma.expint(NaN, 1.0))
    @test isnan(Gamma.expint(1.0, NaN))
    @test isnan(Gamma.expint(complex(NaN), 1.0 + 0im))
    @test isnan(Gamma.expint(1.0 + 0im, complex(NaN)))
    @test_throws DomainError Gamma.expint(1.0, -1.0)
    @test Gamma.expint(2.0, 0.0) == 1.0
    @test isinf(Gamma.expint(1.0, 0.0))
    @test Gamma.expint(2.0 + 0im, 0.0 + 0im) == 1.0 + 0im
    @test isinf(real(Gamma.expint(1.0 + 0im, 0.0 + 0im)))
    @test Gamma.expint(0.0, 2.0) ≈ exp(-2) / 2
    @test Gamma.expintx(0.0, 2.0) == 0.5
    @test Gamma.expint(0.0 + 0im, 2.0 + 1im) ==
          exp(-(2.0 + 1im)) / (2.0 + 1im)
    @test Gamma.expintx(0.0 + 0im, 2.0 + 1im) == inv(2.0 + 1im)
    @test Gamma.expint(2.0) == Gamma.expint(1.0, 2.0)
    @test Gamma.expintx(2.0) == Gamma.expintx(1.0, 2.0)
    @test Gamma.expintx(0.5, 1e20) == 1e-20
    @test Gamma.expintx(1e20, 1e20) == 5e-21
    for T in (Float64, BigFloat)
        ν, z = parse(T, "1e20"), T(0.5)
        value = Gamma.expint(ν, z)
        @test isfinite(value) && value > 0
        @test Gamma.expint(complex(ν), complex(z)) == complex(value)
    end

    reference = sqrt(π / 4) * SpecialFunctions.erfc(2)
    @test Gamma.expint(0.5, 4.0) ≈ reference rtol=8eps()
    @test Gamma.expintx(0.5, 4.0) ≈ exp(4) * reference rtol=8eps()

    z = 0.5
    for n in (2, 101)
        @test n * Gamma.expint(n + 1, z) ≈
              exp(-z) - z * Gamma.expint(n, z) rtol=8eps()
    end

    branch_cases = (
        (1.0, complex(-3.0, 0.0),
         -9.933832570625416558 - 3.1415926535897932385im),
        (1.0, complex(-3.0, -0.0),
         -9.933832570625416558 + 3.1415926535897932385im),
        (0.5 + 0.25im, complex(-3.0, 0.0),
         -7.6931876545950181363 - 1.7637064918779949669im),
        (0.5 + 0.25im, complex(-3.0, -0.0),
         -9.258828300557080910 - 0.0037977027808670030im),
    )
    for (ν, zcut, expected) in branch_cases
        @test Gamma.expint(ν, zcut) ≈ expected rtol=8eps()
    end
end

@testset "incomplete gamma special values" begin
    @test gamma_lower(2.5, 0.0) == 0.0
    @test_throws DomainError gamma_lower(-0.5, 0.0)
    @test_throws DomainError Gamma.gamma_inc(BigFloat(0), BigFloat(1))
    @test_throws DomainError Gamma.gamma_inc(BigFloat(-0.5), BigFloat(0))
    @test_throws DomainError Gamma.gamma_inc(
        complex(big"-0.5", big"0.25"), complex(big"0")
    )
    @test gamma(2.5, 0.0) == gamma(2.5)
    @test gamma(2.5 + 0im, 0.0 + 0im) == gamma(2.5 + 0im)
    @test_throws DomainError gamma(0.0, 0.0)
    @test_throws DomainError gamma(0.0 + 0im, 0.0 + 0im)

    @test gamma(0.0, 1.0) ≈ Gamma.expint(1.0)
    @test gamma(-1.0, 1.0) ≈ exp(-1) - Gamma.expint(1.0)

    @test Gamma.gamma_inc(2.5, 0.0) == (0.0, 1.0)
    @test Gamma.gamma_inc(Inf, 0.0) == (0.0, 1.0)
    @test_throws DomainError Gamma.gamma_inc(-0.5, 0.0)
    @test Gamma.gamma_inc(2.5 + 0im, 0.0 + 0im) ==
          (0.0 + 0im, 1.0 + 0im)
    @test Gamma.gamma_inc(complex(Inf), complex(0.0)) ==
          (0.0 + 0im, 1.0 + 0im)
    @test_throws DomainError Gamma.gamma_inc(-0.5 + 0im, 0.0 + 0im)

    complex_p, complex_q = Gamma.gamma_inc(2.0 + 0im, 1.0 + 0im)
    real_p, real_q = Gamma.gamma_inc(2.0, 1.0)
    @test complex_p ≈ real_p
    @test complex_q ≈ real_q
    fallback_p, fallback_q = Gamma.gamma_inc(12.0 + 0im, 15.0 + 0im)
    @test fallback_p + fallback_q == 1.0 + 0im

    a, z = 0.5 + 0.2im, -4.0 + 1.0im
    p, q = Gamma.gamma_inc(a, z)
    complete = gamma(a)
    @test p + q ≈ 1
    @test p ≈ gamma_lower(a, z) / complete rtol=2e-14
    @test q ≈ gamma(a, z) / complete rtol=2e-14
end

@testset "incomplete gamma convergence reporting" begin
    @test Gamma.gamma_inc(1e19, 1.0) == (0.0, 1.0)

    _, iterations, converged = Gamma._En_cf_nogamma(
        0.5, 2.0; maxiter=2, throw_on_failure=false
    )
    @test iterations == 2
    @test !converged

    forced_failures = (
        (:expint_origin_series, 1,
         () -> Gamma._En_origin_sum_loop(0.5, 0.5; maxiter=1)),
        (:expint_continuation_series, 1,
         () -> Gamma._En_taylor(
             0.5 + 0im, Gamma.expint(0.5, 3 + 3im), 3.0 + 3.0im, 0.1im;
             maxiter=1
         )),
        (:lower_incomplete_gamma_series, 1,
         () -> Gamma._gamma_lower_sum(0.5, 0.5; maxiter=1)),
        (:lower_incomplete_gamma_series, 1,
         () -> Gamma._gamma_lower_negative_sum(2.0, -0.5; maxiter=1)),
    )
    for (algorithm, iterations, f) in forced_failures
        err = try
            f()
            nothing
        catch caught
            caught
        end
        @test err isa IncompleteGammaConvergenceError
        @test err.algorithm == algorithm
        @test err.iterations == iterations
        @test sprint(showerror, err) ==
              "$algorithm did not converge after $iterations iterations at the requested precision"
    end

    err = try
        Gamma._expint_left_halfplane(complex(NaN), -10.0 + 1im, false)
        nothing
    catch caught
        caught
    end
    @test err isa IncompleteGammaConvergenceError
    @test err.algorithm == :expint_left_halfplane

    # Far enough into the left half-plane that the integration path needs over 10^6 steps.
    err = try
        Gamma.expint(1.0 + 0im, -1e12 + 1im)
        nothing
    catch caught
        caught
    end
    @test err isa IncompleteGammaConvergenceError
    @test err.algorithm == :expint_left_halfplane
    @test err.iterations > 1_000_000
end

@testset "mpmath Float64 and ComplexF64 references" begin
    for case in INCOMPLETE_GAMMA_MPMATH_FLOAT64_CASES
        case[10] == "temme-gap" && continue
        a, z, lower_ref, upper_ref, regime = _parse_float64_case(case)
        lower, upper = gamma_lower(a, z), gamma(a, z)
        @test _refmetric(lower, lower_ref) <= _FLOAT64_LOWER_RTOL[regime]
        @test _refmetric(upper, upper_ref) <= _FLOAT64_UPPER_RTOL[regime]
    end
end

@testset "mpmath BigFloat and Complex{BigFloat} references" begin
    for bits in (256, 512)
        setprecision(bits) do
            tolerance = BigFloat(10)^6 * eps(BigFloat)
            for case in INCOMPLETE_GAMMA_MPMATH_CASES
                a, z, lower_ref, upper_ref, _ = _parse_bigfloat_case(case)
                @test _refmetric(gamma_lower(a, z), lower_ref) <= tolerance
                @test _refmetric(gamma(a, z), upper_ref) <= tolerance
            end
        end
    end
end

@testset "real mpmath references" begin
    float_cases = filter(c -> c[3] == "0" && c[5] == "0" &&
                             !startswith(c[4], "-") &&
                             c[10] != "temme-gap",
                         INCOMPLETE_GAMMA_MPMATH_FLOAT64_CASES)
    for case in float_cases
        _, ar, _, zr, _, lr, _, ur, _, regime = case
        a, z = parse(Float64, ar), parse(Float64, zr)
        lower_ref = Float64(parse(BigFloat, lr))
        upper_ref = Float64(parse(BigFloat, ur))
        @test _refmetric(gamma_lower(a, z), lower_ref) <=
              _FLOAT64_LOWER_RTOL[regime]
        @test _refmetric(gamma(a, z), upper_ref) <=
              _FLOAT64_UPPER_RTOL[regime]
    end

    big_cases = filter(c -> c[3] == "0" && c[5] == "0" &&
                           !startswith(c[4], "-") &&
                           c[10] != "temme-gap",
                       INCOMPLETE_GAMMA_MPMATH_CASES)
    for bits in (256, 512)
        setprecision(bits) do
            tolerance = BigFloat(10)^6 * eps(BigFloat)
            for case in big_cases
                _, ar, _, zr, _, lr, _, ur, _, _ = case
                a, z = parse(BigFloat, ar), parse(BigFloat, zr)
                lower_ref, upper_ref = parse(BigFloat, lr), parse(BigFloat, ur)
                @test _refmetric(gamma_lower(a, z), lower_ref) <= tolerance
                @test _refmetric(gamma(a, z), upper_ref) <= tolerance
            end
        end
    end
end

@testset "cross precision" begin
    selected = (
        ("0.5", "2.0"),
        ("5.0", "5.9"),
        ("100.0", "101.1"),
        ("-0.5001", "3.0"),
    )
    values256 = setprecision(256) do
        [(gamma_lower(parse(BigFloat, a), parse(BigFloat, z)),
          gamma(parse(BigFloat, a), parse(BigFloat, z))) for (a, z) in selected]
    end
    setprecision(512) do
        for ((a, z), (lower256, upper256)) in zip(selected, values256)
            lower512 = gamma_lower(parse(BigFloat, a), parse(BigFloat, z))
            upper512 = gamma(parse(BigFloat, a), parse(BigFloat, z))
            @test _refmetric(BigFloat(lower256), lower512) < big"1e-74"
            @test _refmetric(BigFloat(upper256), upper512) < big"1e-74"
        end
    end
end

@testset "SpecialFunctions comparison and small z" begin
    positive_real_cases = filter(
        c -> c[3] == "0" && c[5] == "0" &&
             parse(BigFloat, c[2]) > 0 && parse(BigFloat, c[4]) >= 0,
        INCOMPLETE_GAMMA_MPMATH_FLOAT64_CASES,
    )
    for case in positive_real_cases
        _, ar, _, zr, _, lr, _, ur, _, regime = case
        a, z = parse(Float64, ar), parse(Float64, zr)
        lower_big, upper_big = parse(BigFloat, lr), parse(BigFloat, ur)
        p_ref = lower_big / (lower_big + upper_big)
        q_ref = upper_big / (lower_big + upper_big)
        p, q = Gamma.gamma_inc(a, z)
        @test isfinite(p)
        @test isfinite(q)
        @test p + q == 1
        use_p = p_ref <= q_ref
        got, reference = use_p ? p : q, use_p ? p_ref : q_ref
        rounded = Float64(reference)
        if iszero(rounded) || abs(rounded) < floatmin(Float64)
            @test iszero(got)
        else
            @test abs(BigFloat(got) - reference) / abs(reference) <= 3e-12
        end
    end

    for (a, z) in (
        (1e-16, prevfloat(1.1)),
        (0.25, prevfloat(1.1)),
        (prevfloat(0.5), prevfloat(1.1)),
        (0.5, 1e-300),
        (prevfloat(1.0), 1e-300),
    )
        p, q = Gamma.gamma_inc(a, z)
        p_ref, q_ref = setprecision(512) do
            Gamma.gamma_inc(BigFloat(a), BigFloat(z))
        end
        use_p = abs(p_ref) <= abs(q_ref)
        got, reference = use_p ? p : q, use_p ? p_ref : q_ref
        @test _refmetric(BigFloat(got), reference) <= 384eps(Float64)
    end

    setprecision(256) do
        a, z = big"2.5", big"1e-100"
        p, q = Gamma.gamma_inc(a, z)
        sp, sq = SpecialFunctions.gamma_inc(a, z)
        @test p > 0
        @test sp == 0
        @test q == 1 - p
        @test sq == 1
    end
end

# (γ(a,z), Γ(a,z), Γ(a)) from the power series, with enough precision to absorb its cancellation.
function _series_reference(a, z)
    setprecision(1024) do
        a, z = big(a), big(z)
        complete = isreal(a) ? SpecialFunctions.gamma(real(a)) : gamma(a)
        term = one(z)
        total = term / a
        for k in 1:600
            term *= -z / k
            total += term / (a + k)
        end
        lower = exp(a * log(z)) * total
        return lower, complete - lower, complete
    end
end

@testset "incomplete gamma with negative a" begin
    for (a, z) in (
        (-20.5, 15.0), (-20.5, 4.0), (-20.5, 21.0), (-3.5, 2.0), (-0.5, 1.0), (-59.9, 16.0),
        (-20.5 + 0im, 15.0 + 0im), (-20.5 + 2im, 12.0 - 9im),
        (-20.5 + 2im, -12.0 + 9im), (-20.5 - 2im, -1.0 - 3im),
    )
        lower, upper, complete = _series_reference(a, z)
        @test _refmetric(gamma(a, z), upper) < 5e-14
        @test _refmetric(gamma_lower(a, z), lower) < 5e-14
        p, q = Gamma.gamma_inc(a, z)
        @test _refmetric(p, lower / complete) < 5e-14
        @test _refmetric(q, upper / complete) < 5e-14
    end
    _, upper, complete = _series_reference(-20.5f0, 15f0)
    @test _refmetric(gamma(-20.5f0, 15f0), upper) < 1f-5
    @test _refmetric(Gamma.gamma_inc(-20.5f0, 15f0)[2], upper / complete) < 1f-5
    for (a, z) in (
        (big"-20.5", big"15.0"), (big"-20.5" + 2im, big"-12.0" + 9im),
        (big"-20.5", big"1.5"), (big"-1e-40", big"2.0"), (big"-3.0" + big"1e-30", big"0.5"),
    )
        lower, upper, complete = _series_reference(a, z)
        p, q = Gamma.gamma_inc(a, z)
        @test _refmetric(gamma(a, z), upper) < 4eps(BigFloat)
        @test _refmetric(gamma_lower(a, z), lower) < 4eps(BigFloat)
        @test _refmetric(p, lower / complete) < 4eps(BigFloat)
        @test _refmetric(q, upper / complete) < 4eps(BigFloat)
    end
end

@testset "fixed-depth continued fraction" begin
    points = (1.0, 1.5, 2.0, 7.0, 50.0, 0.75 + 1im, -1.0 + 2.5im, 3.0 - 4im, -45.0 - 20im)
    for ν in (0.0, 0.3, 1.0, 1.3, 4.5, 40.0, 200.0), z in points, T in (Float32, Float64)
        ν, z = promote(T(ν), z isa Real ? T(z) : Complex{T}(z))
        @test Gamma._En_fixed_depth(ν, z)
        reference, _, _ = setprecision(() -> Gamma._En_cf_nogamma(big(ν), big(z)), 160)
        @test _refmetric(Gamma._En_cf(ν, z), reference) < 6eps(T)
    end
end

@testset "expintx far into the left half-plane" begin
    # exp(z) underflows here, so the continuation has to run on the scaled function.
    for z in (-750.0 + 1im, -1e4 + 1im)
        reference = sum((-1)^k * factorial(big(k)) / big(z)^(k + 1) for k in 0:20)
        @test _refmetric(Gamma.expintx(1.0 + 0im, z), reference) < 5e-15
    end
    @test Gamma.expintx(Float16(100), ComplexF16(-100, 1)) ≈ -0.00554 - 0.11588im rtol=2e-3
end

@testset "expint with negative order" begin
    reference(ν, z) = setprecision(1024) do
        ν, z = big(ν), big(z)
        _series_reference(1 - ν, z)[2] * exp((ν - 1) * log(z))
    end
    for (ν, z) in (
        (-20.5, 4.0), (-50.0, 10.0), (-50.5, 10.0), (-50.5, 51.0), (-50.5, 53.0),
        (-100.5, 3.1), (-180.0, 2.0), (-5.5, 2.0),
        (-50.0 + 0im, 10.0 + 0im), (-45.0 + 1im, 5.0 - 15im),
        (-45.0 + 1im, -5.0 - 14im), (-45.0 + 0im, complex(-5.0, -0.0)),
    )
        ref = reference(ν, z)
        @test _refmetric(Gamma.expint(ν, z), ref) < 3e-13
        @test _refmetric(Gamma.expintx(ν, z), exp(big(z)) * ref) < 3e-13
    end
    @test _refmetric(Gamma.expint(-20.5f0, 4f0), reference(-20.5f0, 4f0)) < 2f-5
    for (ν, z) in ((big"-50.5", big"10.0"), (big"-45.0" + 1im, big"5.0" - 15im))
        ref = reference(ν, z)
        @test _refmetric(Gamma.expint(ν, z), ref) < big"1e-73"
        @test _refmetric(Gamma.expintx(ν, z), exp(z) * ref) < big"1e-73"
    end
end

@testset "gamma_inc for large a" begin
    reference(a, z) = setprecision(() -> Gamma.gamma_inc(big(a), big(z)), 192)
    # The BigFloat path is independent of the uniform expansion.
    for T in (Float32, Float64), a in T.((12, 15.5, 40, 300, 2000)),
        r in T.((0.5, 0.8, 0.97, 1, 1.02, 1.2, 1.5))
        z = r * a
        pref, qref = reference(a, z)
        p, q = Gamma.gamma_inc(a, z)
        @test p + q == 1
        got, ref = z < a ? (p, pref) : (q, qref)
        # Rounding errors in the exponent grow with its size.
        tolerance = (30 - 2 * log(Float64(ref) + floatmin())) * eps(T)
        ref > 100 * floatmin(T) && @test _refmetric(got, ref) < tolerance
    end
    # Too large for the BigFloat series. From the uniform expansion in 200 bits.
    for (a, z, pref, qref) in (
        (1e6, 1.002e6, 0.9771959041012301372418, 0.02280409589876986275816),
        (1e10, 1.00001e10, 0.8413447460725757653160, 0.1586552539274242346839),
        (1e15, 9.9999997e14, 0.1713908558420923819407, 0.8286091441579076180592),
    )
        p, q = Gamma.gamma_inc(a, z)
        @test p ≈ pref rtol=16eps()
        @test q ≈ qref rtol=16eps()
    end
    @test @inferred(Gamma.gamma_inc(100f0, 101f0)) isa Tuple{Float32,Float32}
end

@testset "near-integer orders" begin
    for n in (0, 1, 2, 5, 19), δ in (0.0, 1e-13, -1e-13, 1e-8, -1e-3), z in (1e-5, 0.3, 0.99, 1.5, 6.0)
        a = -n + δ
        # Keep the reference off the pole, where only Γ(a,z) is finite.
        lower, upper, complete = _series_reference(iszero(δ) ? a + big"1e-60" : big(a), z)
        @test _refmetric(gamma(a, z), upper) < 5e-14
        # 1 - a rounds, so take the order as the input for expint.
        ν = 1 - a
        a2 = 1 - big(ν)
        _, upper2, _ = _series_reference(iszero(a2 + n) ? a2 + big"1e-60" : a2, z)
        @test _refmetric(Gamma.expint(ν, z), upper2 * exp(-a2 * log(big(z)))) < 5e-14
        iszero(δ) && continue
        @test _refmetric(gamma_lower(a, z), lower) < 5e-14
        p, q = Gamma.gamma_inc(a, z)
        @test _refmetric(p, lower / complete) < 5e-14
        @test _refmetric(q, upper / complete) < 5e-14
    end
    for a in (1e-10, 1e-3, 0.3, 0.5, 0.9), z in (1e-8, 0.05, 0.5, 1.05)
        lower, upper, complete = _series_reference(a, z)
        p, q = Gamma.gamma_inc(a, z)
        @test _refmetric(p, lower / complete) < 20eps()
        @test _refmetric(q, upper / complete) < 20eps()
        @test _refmetric(gamma(a, z), upper) < 20eps()
        p, q = Gamma.gamma_inc(Float32(a), Float32(z))
        _, upper, complete = _series_reference(Float32(a), Float32(z))
        @test _refmetric(q, upper / complete) < 30eps(Float32)
    end
    for (a, z) in ((big"1e-30", big"0.05"), (big"1e-100", big"0.5"), (big"0.0", big"0.5"))
        _, upper, _ = _series_reference(iszero(a) ? big"1e-100" : a, z)
        @test _refmetric(gamma(a, z), upper) < 4eps(BigFloat)
    end
end

@testset "infinite, NaN and huge arguments" begin
    for T in (Float32, Float64, BigFloat)
        a, one_ = T(2), one(T)
        @test gamma(a, T(Inf)) == 0
        @test gamma_lower(a, T(Inf)) == 1
        @test Gamma.gamma_inc(a, T(Inf)) == (1, 0)
        @test Gamma.gamma_inc(T(Inf), one_) == (0, 1)
        @test Gamma.expint(one_, T(Inf)) == Gamma.expintx(one_, T(Inf)) == 0
        @test isnan(gamma(T(NaN), one_)) && isnan(gamma(one_, T(NaN)))
        @test all(isnan, Gamma.gamma_inc(one_, T(NaN)))
    end
    @test Gamma.expint(1.0 + 0im, complex(Inf, 0.0)) == 0
    @test Gamma.expintx(1.0, 1e160) == 1e-160
    @test Gamma.expintx(1f0, 1f20) == 1f-20
    @test gamma_lower(300.0, 301.0) == Inf
end

@testset "negative z with positive integer a" begin
    # Γ(n,z) = (n-1)! exp(-z) Σ_{k<n} z^k/k!
    for T in (Float64, BigFloat), n in (1, 2, 3, 8), z in (-0.25, -1.0, -7.5, -30.0)
        ref = setprecision(512) do
            factorial(n - 1) * exp(-big(z)) * sum(big(z)^k / factorial(k) for k in 0:n-1)
        end
        scale = abs(ref) + factorial(n - 1)
        @test abs(gamma(T(n), T(z)) - ref) <= 40eps(T) * scale
        @test abs(gamma_lower(T(n), T(z)) - (factorial(n - 1) - ref)) <= 40eps(T) * scale
        @test abs(Gamma.gamma_inc(T(n), T(z))[2] - ref / factorial(n - 1)) <= 40eps(T) * scale / factorial(n - 1)
    end
    @test gamma(3, -1) ≈ exp(1)
    @test_throws DomainError gamma(-2.0, -1.0)
    @test_throws DomainError gamma(2.5, -1.0)
end

@testset "large negative z" begin
    # exp(-z) overflows here, but the results may not.
    p, q = Gamma.gamma_inc(3000.0, -800.0)
    @test p ≈ 9.66e-75 rtol=1e-3
    @test q == 1
    @test Gamma.gamma_inc(1e4, -1e6) == (Inf, -Inf)

    # P(a,z) = (-1)^a |z|^a / Γ(a) Σ |z|^k / (k! (a+k))
    for T in (Float32, Float64, BigFloat),
        (a, z) in ((3000, -800), (3001, -800), (2000, -540), (30, -29), (30, -31), (30, -54),
                   (5, -60), (2, -700), (10, -652), (900, -240))
        ref = setprecision(2000) do
            power = big(1.0)
            s = power / a
            for k in 1:4000
                power *= big(-z) / k
                s += power / (a + k)
            end
            (-1)^a * exp(a * log(big(-z)) - loggamma(big(a))) * s
        end
        p, q = Gamma.gamma_inc(T(a), T(z))
        # The exponent is of size a + |z|, and its rounding error is a relative error here.
        tol = 2 * (a - z) * eps(T)
        if floatmin(T) < abs(ref) < floatmax(T)
            @test abs(p - ref) <= tol * abs(ref)
        end
        abs(ref) < floatmax(T) && @test abs(q - (1 - ref)) <= tol * (1 + abs(ref))
    end
end

@testset "gamma(a, z) where Γ(a) overflows" begin
    @test gamma(1039.5, 124.7) == Inf
    @test gamma(200.0, -1.0) == Inf
    @test gamma(2484.0, -1710.0) == -Inf
    @test gamma(2001.0, -1710.0) == Inf
    @test gamma(200f0, 100f0) == Inf32
    # Γ(a) overflows, but Γ(a,z) does not.
    @test gamma(171.7, 171.0) ≈ gamma(big(171.7), big(171.0)) rtol=1e-12
    ref = gamma(big(174.0) - 65im, big(-75.0) - 71im)
    @test gamma(174.0 - 65im, -75.0 - 71im) === ComplexF64(ref) === complex(Inf, -Inf)
end

@testset "large imaginary order" begin
    # Γ(a,z) = Γ(a) - z^a Σ (-z)^k / (k! (a+k))
    function reference(a, z)
        setprecision(900) do
            a, z = Complex{BigFloat}(a), Complex{BigFloat}(z)
            term = one(z)
            total = term / a
            for k = 1:900
                term *= -z / k
                total += term / (a + k)
            end
            gamma(a) - z^a * total
        end
    end
    relerr(x, ref) = Float64(abs(x - ref) / abs(ref))
    for a in (-18.0 + 6im, -2.3 + 41im, 4.6 - 28im, 13.2 + 12im, 22.0 - 3.5im),
        r in (0.05, 0.6, 1.1, 1.6, 2.5), θ in (-3.1, -2.4, -1.2, 0.3, 1.7, 2.6, 3.1)

        z = r * abs(imag(a)) * cis(θ)
        ref = reference(a, z)
        @test relerr(gamma(a, z), ref) < 1e-10
        ν = 1 - a
        @test relerr(Gamma.expint(ν, z), reference(1 - big(ν), z) * exp(-(1 - big(ν)) * log(big(z)))) < 1e-10
    end
end

@testset "BigFloat gamma_inc for large a" begin
    for (a, z) in ((400, 390), (400, 590), (3000, 3010), (3000, 1600))
        p, q = Gamma.gamma_inc(big(float(a)), big(float(z)))
        # Q(a,z) = exp(-z) Σ_{k<a} z^k/k! for integer a
        ref = setprecision(2500) do
            term = total = big(1.0)
            for k = 1:a-1
                term *= big(z) / k
                total += term
            end
            total * exp(-big(z))
        end
        @test abs(q - ref) <= 4eps(BigFloat) * ref
        @test abs(p - (1 - ref)) <= 4eps(BigFloat) * (1 - ref)
    end
    for (a, z) in ((1e10, 1.00001e10), (1e15, 1e15 - 3e7))
        p, q = Gamma.gamma_inc(big(a), big(z))
        p2, q2 = setprecision(() -> Gamma.gamma_inc(big(a), big(z)), 700)
        @test abs(p - p2) <= 4eps(BigFloat) * p2
        @test abs(q - q2) <= 4eps(BigFloat) * q2
    end
end

@testset "complex gamma_inc for large a" begin
    # P(a,z) = z^a exp(-z) / Γ(a+1) Σ z^n / ((a+1)...(a+n)). The terms cancel heavily for
    # complex arguments, so this needs far more bits than the result has.
    function reference(a, z)
        setprecision(3000) do
            a, z = Complex{BigFloat}(a), Complex{BigFloat}(z)
            term = total = one(z)
            n = 0
            while abs(term) > abs(total) * big(2.0)^-2900 || n < abs(z) - real(a)
                n += 1
                term *= z / (a + n)
                total += term
            end
            p = exp(a * log(z) - z - loggamma(a + 1)) * total
            p, 1 - p
        end
    end
    for r in (30.0, 100.0, 1000.0), φ in (0.0, 0.1, 0.8, -1.4), ρ in (0.5, 0.95, 1.0, 1.05, 1.6)
        a = r * cis(φ)
        z = a * ρ * cis(0.05)
        p, q = Gamma.gamma_inc(a, z)
        pref, qref = reference(a, z)
        # The exponent has terms of size |a| log|a|.
        rtol = 4 * eps() * r * log(r)
        @test abs(p - pref) <= rtol * abs(pref) + floatmin()
        @test abs(q - qref) <= rtol * abs(qref) + floatmin()
    end
end

@testset "complex gamma(a, z) near overflow" begin
    # z^a exp(-z) overflows here, but the result does not.
    a, z = 171.5 + 0.5im, 180.0 + 1.0im
    @test abs(exp(a * log(z) - z)) == Inf
    @test Gamma.gamma(a, z) ≈ ComplexF64(Gamma.gamma(big(a), big(z))) rtol=1e-12
end

@testset "complex arguments on the positive real axis" begin
    @test Gamma.gamma_inc(1e8 + 0im, 1e8 + 0im) === ComplexF64.(Gamma.gamma_inc(1e8, 1e8))
    for f in (Gamma.gamma, Gamma.gamma_lower, Gamma.expint, Gamma.expintx), a in (-2.5, 0.3, 20.0), z in (0.4, 21.0)
        @test f(complex(a), complex(z)) === complex(f(a, z))
    end
end

@testset "Float32 methods stay in Float32" begin
    # Float64 is slow or missing on GPUs. A stray Float64 constant would widen these.
    a, z = 0.3f0, 0.4f0
    for c in (Gamma.gamma_poly, Gamma._loggamma_near_2_coeffs, Gamma._digamma_series,
              Gamma._digamma_near_root_coeffs, Gamma._origin_coeffs)
        @test all(x -> x isa Float32, c(Float32))
    end
    @test Gamma._shift_up(a, 1f0) isa NTuple{3,Float32}
    @test Gamma._shift_down(5f0) isa NTuple{3,Float32}
    @test Gamma._digamma_near_root(1.4f0) isa Float32
    @test Gamma._loggamma_near_1_ratio(a) isa Float32
    @test Gamma._En_origin_sum(a, z) isa Float32
    @test Gamma._En_origin(a, z) isa Float32
    @test Gamma._En_cf(2.5f0, 3f0) isa Float32
    @test Gamma._gamma_inc_origin(a, z) isa NTuple{2,Float32}
    @test Gamma._gamma_inc_temme(20f0, 21f0) isa NTuple{2,Float32}
    @test Gamma._gamma_lower_sum(a, z) isa Float32
    @test Gamma._ig_scale(a, z, 1f0) isa Float32
    @test Gamma._expint_left_halfplane(1.5f0 + 0f0im, -3f0 + 1f0im, true) isa ComplexF32
end
