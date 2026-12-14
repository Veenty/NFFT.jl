# The prolate spheroidal window: the PSWF itself, plans with the window selected explicitly (against
# the direct sum, within the predicted error), its choice by `window = :auto`, element types.
using DoubleFloats

@testset "Prolate window" begin
  rng = Xoshiro(11)
  relerr(x, y) = norm(x - y) / norm(y)

  @testset "PSWF" begin
    # ψ₀ᶜ is an eigenfunction of the finite Fourier transform: ∫ e^{icxt} ψ(t) dt = λψ(x) on [−1, 1]
    for c in (5.0, 20.0, 60.0)
      a = NFFT.pswf_coefficients(c, Float64)
      x, w = NFFT.gausslegendre(200)
      ψ(s) = NFFT.legendre_even(a, s)
      F(s) = sum(w[q] * cos(c * s * x[q]) * ψ(x[q]) for q in eachindex(x))
      λ = F(0.0) / ψ(0.0)
      @test maximum(abs(F(s) - λ * ψ(s)) for s in -1:0.05:1) <= 1e-13 * abs(λ) * ψ(0.0)
    end
    # the window: 1 at the centre, 0 at the edge; Float64 against BigFloat and Double64
    f = NFFT.ProlateFunction(10, NFFT.prolate_c(10, 2.0))
    @test f(0.0) ≈ 1 && abs(f(5 - 1e-13)) < 1e-12 && f(5.0) == 0 && f(-6.0) == 0
    for z in (0.3, 2.7, 4.9)
      @test abs(f(z) - f(big(z))) < 1e-15
      @test abs(f(Double64(z)) - f(big(z))) < 1e-30
    end
  end

  @testset "explicit window, $(D)D" for (D, N, J) in ((1, (60,), 200), (2, (20, 16), 300), (3, (10, 8, 12), 400))
    k = rand(rng, D, J) .- 0.5
    q = NDFTPlan(k, N)
    x = randn(rng, ComplexF64, N); y = randn(rng, ComplexF64, J)
    for tol in (1e-4, 1e-8, 1e-11)
      p = plan_nfft(k, N; window=ProlateSpheroidal(), reltol=tol)
      @test p.kernel.window == ProlateSpheroidal()
      @test 4 <= p.kernel.W <= 16 && accuracy(p) <= tol
      @test p.kernel.β ≈ NFFT.prolate_c(p.kernel.W, p.kernel.σ)
      @test relerr(p * x, q * x) <= accuracy(p)
      @test relerr(adjoint(p) * y, adjoint(q) * y) <= accuracy(p)
    end
    # explicit W and an untabulated σ: c by the rule for that σ
    p = plan_nfft(k, N; window=ProlateSpheroidal(), W=9, σ=1.73)
    @test p.kernel.W == 9 && p.kernel.σ == 1.73 && p.kernel.β ≈ NFFT.prolate_c(9, 1.73)
    @test relerr(p * x, q * x) <= accuracy(p)
  end

  @testset "worst case: nodes at one grid offset" begin
    N = (32, 24); W = 8; σ = 1.5
    p0 = plan_nfft(rand(rng, 2, 4) .- 0.5, N; window=ProlateSpheroidal(), W, σ)
    Ñ = NFFT.oversampled_size(p0)
    for t in (0.0, 0.5, 0.31)
      k = reduce(hcat, [[(rand(rng, 0:Ñ[d]-1) + t) / Ñ[d] - 0.5 for d in 1:2] for _ in 1:100])
      p = plan_nfft(k, N; window=ProlateSpheroidal(), W, σ); q = NDFTPlan(k, N)
      for m in ((1, 1), (17, 13), (32, 24))
        x = zeros(ComplexF64, N); x[m...] = 1
        @test relerr(p * x, q * x) <= accuracy(p)
      end
    end
  end

  @testset ":auto" begin
    # a candidate of the automatic choice (against the table optimised for est_sup it is not the
    # cheapest anywhere: its est_sup is a median 1.7× the best table window's); restricted to it, a
    # plan reaches 1e-13
    @test any(e -> e.window == ProlateSpheroidal(), NFFT.kernel_candidates(:auto, nothing, nothing, Float64))
    k = rand(rng, 1, 300) .- 0.5; N = (256,)
    x = randn(rng, ComplexF64, N)
    @test accuracy(plan_nfft(k, N; reltol=1e-13)) <= 1e-13
    p = plan_nfft(k, N; reltol=1e-13, window=ProlateSpheroidal())
    @test p.kernel.window == ProlateSpheroidal() && accuracy(p) <= 1e-13
    @test relerr(p * x, NDFTPlan(k, N) * x) <= 1e-13
    # beyond the table (explicit W > 16) :auto keeps the Kaiser–Bessel extension
    @test plan_nfft(k, N; W=20, σ=2.0).kernel.window == KaiserBessel()
    @test plan_nfft(k, N; W=20, σ=2.0, window=ProlateSpheroidal()).kernel.window == ProlateSpheroidal()
  end

  @testset "Float32, NNFFT, wide types" begin
    k = rand(rng, Float32, 2, 300) .- 0.5f0; N = (24, 20)
    p = plan_nfft(k, N; window=ProlateSpheroidal(), reltol=1e-5)
    x = randn(rng, ComplexF32, N)
    @test relerr(p * x, NDFTPlan(Float64.(k), N) * ComplexF64.(x)) <= 1e-5
    src = (rand(rng, 1, 50) .- 0.5) .* 8; tgt = rand(rng, 1, 40) .- 0.5
    r = plan_nnfft(tgt, src; window=ProlateSpheroidal(), reltol=1e-9)
    y = randn(rng, ComplexF64, 50)
    @test relerr(r * y, NNDFTPlan(tgt, src) * y) <= 1e-9
    # Double64 beyond Float64: the prolate of the extension (W > 16), fitted in Double64
    kd = Double64.(rand(rng, 1, 20) .- 0.5); Nd = (16,)
    p = plan_nfft(kd, Nd; window=ProlateSpheroidal(), reltol=1e-20, fft=FFTABackend())
    @test p.kernel.window == ProlateSpheroidal() && p.kernel.W > 16
    xd = randn(rng, Complex{Double64}, Nd)
    @test relerr(p * xd, NDFTPlan(kd, Nd) * xd) <= 1e-20
  end
end
