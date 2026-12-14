# Double64 and Float128 with the FFT of FFTA.jl: every transform against the direct sum in
# the same type at a tolerance far below Float64, and an unreachable tolerance throws. Kernels of
# width W ≈ 20 compile slowly for Double64, so the sizes stay small and mostly 1D. Without
# FULL_TESTS only the NFFT in Double64. Then the precomputation for MultiFloats' Float32x3.
using DoubleFloats, Quadmath, MultiFloats

@testset "Precision beyond Float64" begin
  modes(I, N) = ntuple(d -> d == 1 ? I[1] - 1 : I[d] - 1 - N[d] ÷ 2, length(N))
  rdirect(k, N, h) = [sum(real(h[I] * cispi(-2 * sum(modes(I, N) .* Tuple(k[:, j])))) for I in CartesianIndices(h))
                      for j in 1:size(k, 2)]
  radjoint(k, N, y) = [sum(y[j] * cispi(2 * sum(modes(I, N) .* Tuple(k[:, j]))) for j in eachindex(y))
                       for I in CartesianIndices((N[1] ÷ 2 + 1, Base.tail(N)...))]
  fft = FFTABackend()

  full = !isdefined(Main, :FULL_TESTS) || Main.FULL_TESTS
  @testset "$T" for (T, tol, unreachable) in (full ? ((Double64, 1e-20, 1e-35), (Float128, 1e-20, 1e-38)) :
                                                     ((Double64, 1e-20, 1e-35),))
    rng = Xoshiro(5)
    N = (16,); J = 20
    k = T.(rand(rng, 1, J) .- 0.5); kr = abs.(k)
    f = randn(rng, Complex{T}, N); y = randn(rng, Complex{T}, J); yr = real.(y)

    p = plan_nfft(k, N; reltol=tol, fft); q = NDFTPlan(k, N)
    @test p * f isa Vector{Complex{T}}
    @test relerr(p * f, q * f) <= tol
    @test relerr(adjoint(p) * y, adjoint(q) * y) <= tol
    @test_throws ArgumentError plan_nfft(k, N; reltol=unreachable, fft)
    if full
      p = plan_rnfft(k, N; reltol=tol, fft); h = randn(rng, Complex{T}, size_in(p))
      @test relerr(p * h, rdirect(k, N, h)) <= tol
      @test relerr(adjoint(p) * yr, radjoint(k, N, yr)) <= tol

      for (P, Q) in ((plan_nfct, NDCTPlan), (plan_nfst, NDSTPlan))
        p = P(kr, N; reltol=tol, fft); q = Q(kr, N); g = randn(rng, T, N)
        @test relerr(p * g, q * g) <= tol
        @test relerr(transpose(p) * yr, transpose(q) * yr) <= tol
      end

      src = T.((rand(rng, 1, J) .- 0.5) .* 8)
      p = plan_nnfft(k, src; reltol=tol, fft); q = NNDFTPlan(k, src)
      @test relerr(p * y, q * y) <= tol
      @test relerr(adjoint(p) * y, adjoint(q) * y) <= tol

      @test_throws ArgumentError plan_rnfft(k, N; reltol=unreachable, fft)
      @test_throws ArgumentError plan_nfct(kr, N; reltol=unreachable, fft)
      @test_throws ArgumentError plan_nfst(kr, N; reltol=unreachable, fft)
      @test_throws ArgumentError plan_nnfft(k, src; reltol=unreachable, fft)
    end
  end

  full && @testset "Float128 in 2D" begin
    rng = Xoshiro(6)
    N = (10, 8); J = 30
    k = Float128.(rand(rng, 2, J) .- 0.5); f = randn(rng, Complex{Float128}, N)
    p = plan_nfft(k, N; reltol=1e-20, fft)
    @test relerr(p * f, NDFTPlan(k, N) * f) <= 1e-20
  end

  # Grid positions of wide nodes: x·Ñ = i + t from the exact products of their Float64 pieces, t off
  # by at most eps(R) of the wide type R (one rounding of x·Ñ was off by up to eps(R)·Ñ/2).
  @testset "exact grid positions, $X" for X in (full ? (Double64, Float128, Float32x2, Float64x2) : (Double64, Float32x2))
    setprecision(BigFloat, 512) do
      rng = Xoshiro(8)
      R = NFFT.posprec(X, X)
      for Ñ in (640, 3 * 2^20)
        xs = [X((rand(rng, -Ñ÷2:Ñ÷2-1) + big(δ)) / Ñ) for δ in (-1e-25, -1e-12, 0, 1e-12, 1e-25) for _ in 1:50]
        append!(xs, X.((big.(rand(rng, 50)) .+ big.(rand(rng, 50)) .* big(2.0)^-60) .- 0.5))
        for x in xs
          i, t = NFFT.gridsplit(x, Ñ, R)
          @test 0 <= i < Ñ && 0 <= t < 1
          d = Float64((i + big(t)) - mod(big(x) * Ñ, Ñ))
          @test min(abs(d), abs(d - Ñ), abs(d + Ñ)) <= NFFT.f64(eps(R))
        end
      end
    end
  end

  # MultiFloats' Float32x3 (69 bits) is its own wide type but has no cospi or sinh: the window fit, φ̂
  # and the phases of the direct transforms are computed in BigFloat, without MultiFloats' global
  # switch `use_bigfloat_transcendentals()`. Compared with the same quantities computed in Double64.
  @testset "Float32x3 without use_bigfloat_transcendentals" begin
    T = Float32x3
    d64(x::Real) = Double64(BigFloat(x)); d64(z::Complex) = Complex(d64(real(z)), d64(imag(z)))
    @test NFFT.precomp_type(NFFT.wide(T)) === BigFloat
    for (window, W) in ((ExpSemicircle(), 17), (KaiserBessel(), 20))
      φ = NFFT.window_function(window, W, 2.4W, 0.5)
      K = NFFT.make_kernel(φ, W, T); Kd = NFFT.make_kernel(φ, W, Double64)
      c = reduce(vcat, collect.(K.even)); cd = reduce(vcat, collect.(Kd.even))
      @test maximum(abs.(d64.(c) .- cd)) <= 1e-19 * maximum(abs, cd)
      for N in (40, 300)    # direct quadrature and Chebyshev interpolation
        ph = NFFT.inv_kernel_ft(φ, W, (N,), (2N,), T, 1)[1]; phd = NFFT.inv_kernel_ft(φ, W, (N,), (2N,), Double64, 1)[1]
        @test maximum(abs.(d64.(ph) .- phd) ./ abs.(phd)) <= 1e-19
      end
    end
    rng = Xoshiro(7)
    N = (6, 5); J = 12
    k = rand(rng, 2, J) .- 0.5; f = randn(rng, ComplexF64, N); y = randn(rng, ComplexF64, J)
    p = NDFTPlan(T.(k), N); q = NDFTPlan(Double64.(k), N)
    @test relerr(d64.(p * Complex{T}.(f)), q * Complex{Double64}.(f)) <= 1e-19
    @test relerr(d64.(adjoint(p) * Complex{T}.(y)), adjoint(q) * Complex{Double64}.(y)) <= 1e-19
    src = (rand(rng, 2, 7) .- 0.5) .* 8; g = randn(rng, ComplexF64, 7)
    p = NNDFTPlan(T.(k), T.(src)); q = NNDFTPlan(Double64.(k), Double64.(src))
    @test relerr(d64.(p * Complex{T}.(g)), q * Complex{Double64}.(g)) <= 1e-19
  end
end
