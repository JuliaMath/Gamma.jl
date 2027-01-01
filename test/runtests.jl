using Gamma
using Test
import SpecialFunctions
using Random
Random.seed!(1993)

# how many iters to run randomized tests for
const NUM_RUNS = 10000


@testset "gamma type inference and return type" begin
    @testset "T: $T" for T in (Float16, Float32, Float64, BigFloat,
              Complex{Float16}, Complex{Float32}, Complex{Float64}, Complex{BigFloat},
              Int32 , Int64, BigInt)
        @inferred gamma(one(T))
        @test gamma(one(T)) isa float(T)
    end
end

@testset "gamma(::$T)" for (T, max, rtol) in ((Float16, 13, 1.0), (Float32, 43, 1.0), (Float64, 170, 7))
    @inferred gamma(one(T))
    for _ in 1:NUM_RUNS
        x = rand(T)*max
        @test isapprox(T(SpecialFunctions.gamma(widen(x))), gamma(x), rtol=rtol*eps(T))
        if isinteger(x) && x != 0
            @test_throws DomainError gamma(-x)
        else
            @test isapprox(T(SpecialFunctions.gamma(widen(-x))), gamma(-x), atol=nextfloat(T(0.),2), rtol=rtol*eps(T))
        end
    end
    @test isnan(gamma(T(NaN)))
    @test isinf(gamma(T(Inf)))
    @test_throws DomainError isinf(gamma(-T(Inf)))
end

@testset "gamma overflow and underflow" begin
    @test gamma(171.6) ≈ 1.5858969096672565e308
    @test gamma(1000.0) == Inf
    @test gamma(-1000.5) === -0.0
    @test gamma(-1001.5) === 0.0
    @test gamma(-171.5) ≈ 1.9316265431712e-310
    @test gamma(-175.5) ≈ 2.1075e-319 rtol=1e-4
end

@testset "gamma(::Float32)" begin
    # Float64 gamma is accurate enough to be the reference.
    xs = Iterators.flatten((range(1f-3, 35.04f0; length=20_001), range(-41.99f0, -1f-3; length=20_001)))
    @test all(xs) do x
        isinteger(x) && return true
        ref = SpecialFunctions.gamma(Float64(x))
        abs(gamma(x) - ref) <= 1.01 * eps(Float32(ref))
    end
    @test gamma(35.040096f0) < Inf32
    @test gamma(nextfloat(35.040096f0)) == gamma(Inf32) == Inf32
    @test gamma(0f0) == Inf32 && gamma(-0f0) == -Inf32
    @test gamma(1f-45) == Inf32
    @test gamma(-1f-30) == -1f30
    @test gamma(-41.7f0) === 0f0
    @test gamma(-42.5f0) === -0f0
    @test isnan(gamma(NaN32))
    @test_throws DomainError gamma(-2f0)
    @test_throws DomainError gamma(-Inf32)
end

@testset "gamma(::Float64) and conversions" begin
    for x in Iterators.flatten((range(1e-3, 11.5; length=3001), range(-11.499, -1e-3; length=3001)))
        isinteger(x) && continue
        ref = SpecialFunctions.gamma(big(x))
        @test abs(gamma(x) - ref) <= 1.1 * eps(Float64(abs(ref)))
    end
    @test gamma(171.6243769563027) < Inf
    @test gamma(nextfloat(171.6243769563027)) == Inf
    @test gamma(5//2) === gamma(2.5)
    @test gamma(big(5)//2) == gamma(big(2.5))
    @test gamma(complex(big(5)//2)) == gamma(big(2.5))
    @test gamma(π) === gamma(Float64(π))
    @test gamma(3 + 0im) === 2.0 + 0.0im
end

x = [0, 1, 2, 3, 8, 15, 20, 30]
@test SpecialFunctions.gamma.(x) ≈ gamma.(x)
@inferred gamma(1)

# gamma_near_1 exact at expansion point (constant term = Γ(1) = 1)
@test Gamma.gamma_near_1(1.0) === 1.0
# nearby values: degree-3 Taylor gives O((x-1)^4) error,
# ≲ 1e-4 for |x-1| ≤ 0.1
for x in (0.90, 0.95, 1.0, 1.05, 1.10)
    @test Gamma.gamma_near_1(x) ≈ gamma(x) atol=1e-3
end

include("test_loggamma.jl")
include("test_digamma.jl")
include("test_incomplete_gamma.jl")
