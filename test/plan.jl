# NFFT.jl-specific behaviour of plans: backends, options, errors, copies.
using FFTW

@testset "Plan" begin

  @testset "backend" begin
    @test NFFT.backend() isa NFFTBackend
    AbstractNFFTs.set_active_backend!(missing)
    @test ismissing(AbstractNFFTs.active_backend())
    with(nfft_backend => NFFT.backend()) do
      @test AbstractNFFTs.active_backend() isa NFFTBackend
    end
    @test ismissing(AbstractNFFTs.active_backend())
    # a scoped backend takes what set_active_backend! takes: a module or missing
    with(nfft_backend => NFFT) do
      @test AbstractNFFTs.active_backend() isa NFFTBackend
      with(nfft_backend => missing) do
        @test ismissing(AbstractNFFTs.active_backend())
      end
    end
    NFFT.activate!()
    @test AbstractNFFTs.active_backend() isa NFFTBackend
  end

  rng = Xoshiro(7)
  N = (24, 20); J = 300
  k = rand(rng, 2, J) .- 0.5
  f = randn(rng, ComplexF64, N); fHat = randn(rng, ComplexF64, J)

  @testset "argument errors" begin
    @test_throws ArgumentError plan_nfft(rand(rng, 3) .- 0.5, -4)              # size
    @test_throws ArgumentError plan_nfft(rand(rng, 1, 3) .- 0.5, (8, 0); dims=1)
    @test_throws ArgumentError plan_nfft(k, N; eltype=Int)
    @test_throws ArgumentError plan_nfft(k, N; eltype=Float16)
    @test_throws ArgumentError plan_nfft(k, N; eltype=BigFloat)                # FFTL: Float32/Float64
    @test_throws ArgumentError plan_nfft(k, N; tilesize=0)
    @test_throws ArgumentError plan_nfft(k, N; fft=:fftw)
    @test_throws ArgumentError plan_nfft(k, N; measure=1)
    @test_throws ArgumentError plan_nfft(zeros(1, 4), (2, 2))               # node dimension
    @test_throws ArgumentError plan_nfft([-1.6 0.3; 0.2 -0.1], (4, 4))      # node beyond ±1
    @test_throws ArgumentError plan_nfft([-0.3 0.3; 0.3 NaN], (4, 4))       # NaN node
    @test_throws ArgumentError plan_nfft(k, N; m=4)                          # unknown option
    @test_throws ArgumentError plan_nfft(k, N; reltol=-1)
    @test_throws ArgumentError plan_nfft(k, N; dims=2:3)
    @test_throws ArgumentError plan_nfft(k, N; window=CustomWindow((z, W) -> exp(-z^2)))  # needs W, σ
    @test_throws ArgumentError plan_nfft(k, N; σ=0.8)                        # grid smaller than N
    @test_throws ArgumentError plan_nfft(k, N; W=1)
    p = plan_nfft(k, N)
    @test_throws ArgumentError nodes!(p, [1.7 0.1; 0.1 0.1])
    @test_throws DimensionMismatch nodes!(p, rand(3, 10) .- 0.5)
    @test_throws DimensionMismatch mul!(zeros(ComplexF64, J + 1), p, f)
    @test_throws DimensionMismatch mul!(zeros(ComplexF64, N .+ 1), adjoint(p), fHat)
  end

  @testset "nodes in [-1, 1] are folded" begin
    kf = [0.504 -0.3 0.1 -0.95 1.0 -1.0; 0.2 -0.5004 0.7 0.0 0.3 -0.2]
    kw = kf .- round.(kf)
    Nf = (16, 12); ff = randn(rng, ComplexF64, Nf); yf = randn(rng, ComplexF64, 6)
    pf = plan_nfft(kf, Nf); d = NDFTPlan(kw, Nf)
    @test pf * ff ≈ d * ff
    @test adjoint(pf) * yf ≈ adjoint(d) * yf
    @test nodes(pf) ≈ kw
    q = plan_nfft(rand(rng, 2, 6) .- 0.5, Nf); nodes!(q, kf); @test q * ff ≈ d * ff
    r, r0 = plan_rnfft(kf, Nf), plan_rnfft(kw, Nf)
    x = randn(rng, ComplexF64, size_in(r))
    @test r * x ≈ r0 * x
    @test_throws ArgumentError plan_nfct([0.6 0.1], (16,))   # the NFCT/NFST are not folded
  end

  @testset "nodes at ±1/2 and given as ranges" begin
    p = plan_nfft(range(-0.5, 0.5; length=50), 30)
    q = plan_nfft(collect(range(-0.5, 0.5; length=50)), 30)
    g = randn(rng, ComplexF64, 30)
    @test p * g ≈ q * g
    @test nodes(p) == range(-0.5, 0.5; length=50)'
  end

  @testset "options are respected" begin
    p = plan_nfft(k, N; window=KaiserBessel(), W=9, σ=1.75)
    @test p.kernel.window == KaiserBessel() && p.kernel.W == 9 && p.kernel.σ == 1.75
    p = plan_nfft(k, N; window=ExpSemicircle())
    @test p.kernel.window == ExpSemicircle()
    for tol in (1e-4, 1e-8, 1e-12)
      @test accuracy(plan_nfft(k, N; reltol=tol)) <= tol
    end
    # the most accurate kernel is reachable, anything below it an error
    best = minimum(NFFT.predicted_error(e, N, Float64) for e in NFFT.kernel_candidates(:auto, nothing, nothing, Float64))
    @test best < 3e-14   # 2D, 24 × 20: est_sup down to 2e-15 per dimension (W = 16), rounding floor ≈ 1e-14
    # the table, optimised per (W, σ) for est_sup: est_sup falls with σ for each family and W (above
    # the rounding floor), and the family with a free exponent is at least as good as Kaiser–Bessel
    for w in (KaiserBessel(), ExpSemicircle()), W in 4:16
      es = [e.est for e in sort(filter(e -> e.window == w && e.W == W, NFFT.KERNEL_TABLE); by=e -> e.σ)]
      @test all(i -> es[i] <= es[i-1] || es[i] < 1e-13, 2:length(es))
    end
    kb = Dict((e.W, e.σ) => e.est for e in NFFT.KERNEL_TABLE if e.window == KaiserBessel())
    @test all(e -> e.window != ExpSemicircle() || e.est <= 1.05 * kb[(e.W, e.σ)] || e.est < 1e-13, NFFT.KERNEL_TABLE)
    @test accuracy(plan_nfft(k, N; reltol=best)) == best
    @test_throws ArgumentError plan_nfft(k, N; reltol=best / 2)
    @test_throws ArgumentError plan_nfft(Float32.(k), N; reltol=1e-9)
    @test_throws ArgumentError plan_nfft(k, N; reltol=1e-14, W=6)
    @test plan_nfft(k, N; reltol=1e-14, W=6, σ=2.0).kernel.W == 6      # W and σ fixed: as given
    @test_throws ArgumentError plan_nnfft(k, 4 .* k; reltol=1e-17)
    @test plan_nfft(Float32.(k), N).options.reltol == default_reltol(Float32)
    # beyond the table: Kaiser–Bessel with an analytic β (explicit W, or automatic for wider types)
    p = plan_nfft(k, N; W=20, σ=2.0)
    @test p.kernel.window == KaiserBessel() && p.kernel.β ≈ π * 20 * 0.75
    @test norm(p * f - NDFTPlan(k, N) * f) / norm(NDFTPlan(k, N) * f) < 1e-13
    @test eltype(plan_nfft(k, N; eltype=Float32)) == ComplexF32
    # measure: one of the cheapest candidates of the cost model, same transform
    p = plan_nfft(k, N; reltol=1e-8, measure=true)
    cands = first.(NFFT.choose_kernels(1e-8, N, J, Float64; n=NFFT.MEASURE_CANDIDATES))
    @test p.kernel in cands
    @test accuracy(p) <= 1e-8
    @test norm(p * f - plan_nfft(k, N; reltol=1e-12) * f) / norm(p * f) < 1e-7
    q = plan_nfst(rand(rng, 2, 50) ./ 2, (12, 10); reltol=1e-6, measure=true, W=8)
    @test q.kernel.W == 8
    # cost model: fitted on this machine, or set per storage and element type
    c = NFFT.calibrate_cost(; densities=(0.1, 1), W=4:5, σ=(1.5, 2.0), dims=1:1, sizes=(((2^10,), (2^12,)),), nrep=1, set=false)
    @test all(>=(0), c[1])
    @test length(c[1]) == 4 && all(isfinite, c[1])
    fftonly = Dict(D => (0.0, 0.0, 1.0, 0.0) for D in 1:3)
    NFFT.set_cost_model!(Array, Float64, fftonly)
    e = first(NFFT.choose_kernels(1e-6, N, J, Float64))[1]
    NFFT.set_cost_model!(Array, Float64, nothing)
    @test e.σ <= 1.25   # the smallest grid (σ = 1.2 and 1.25 round to the same size)
    # Wmax (the C library's compiled widths): a narrower window on a larger grid that still reaches
    # reltol (3D Float32 at 1e-4: W = 7 without the bound), or an error
    k3 = rand(rng, 3, 60) .- 0.5; f3 = randn(rng, ComplexF32, 12, 9, 6); v3 = randn(rng, ComplexF32, 60)
    @test first(NFFT.choose_kernels(1e-4, (12, 9, 6), 60, Float32))[1].W > 6
    for (tol, Wmax) in ((1e-4, 6), (1e-5, 8))
      e, err = first(NFFT.choose_kernels(tol, (12, 9, 6), 60, Float32; Wmax))
      @test e.W <= Wmax && err <= tol
      p = plan_nfft(Float32.(k3), (12, 9, 6); window=e.window, W=e.W, σ=e.σ)
      ref = NDFTPlan(Float64.(Float32.(k3)), (12, 9, 6))
      @test relerr(p * f3, ref * ComplexF64.(f3)) <= tol
      @test relerr(adjoint(p) * v3, adjoint(ref) * ComplexF64.(v3)) <= tol
    end
    @test_throws ArgumentError NFFT.choose_kernels(1e-10, (12, 9, 6), 60, Float64; Wmax=8)
    @test NFFT.cost_model(Array, Float64) === NFFT.COST_COEF
    # a custom window with explicit width and oversampling
    gauss = CustomWindow((z, W) -> abs(z) < W / 2 ? exp(-(2z / W)^2 * 9) : 0.0)
    p = plan_nfft(k, N; window=gauss, W=8, σ=2.0)
    @test isnan(accuracy(p))
    @test norm(p * f - plan_nfft(k, N; reltol=1e-10) * f) / norm(p * f) < 1e-2
    # σ = 1 (no oversampling) only with a custom window: the modes near ±N/2 alias at order one, the
    # low ones stay accurate (callers that weight the modes, such as Ewald sums, bound the rest)
    @test_throws ArgumentError plan_nfft(k, N; window=KaiserBessel(), W=8, σ=1.0)
    @test_throws ArgumentError plan_nfft(k, N; window=gauss, W=8, σ=0.9)
    p1 = plan_nfft(k, N; window=gauss, W=8, σ=1.0)
    @test NFFT.oversampled_size(p1) == map(NFFT.smooth_size, N)
    low = zeros(ComplexF64, N); low[(N .÷ 2 .+ 1 .+ 1)...] = 1                # mode (1, 1, …)
    @test norm(p1 * low - NDFTPlan(k, N) * low) / norm(NDFTPlan(k, N) * low) < 1e-3
    # gridsize: any grid of at least σN points, also with factors 7, 11 and odd
    ref = NDFTPlan(k, N)
    for Ñ in ((56, 44), (49, 33))
      p = plan_nfft(k, N; window=KaiserBessel(), W=10, σ=1.6, gridsize=Ñ)
      @test p.core.Ñ == Ñ
      @test norm(p * f - ref * f) / norm(ref * f) < 1e-7
      @test norm(adjoint(p) * fHat - adjoint(ref) * fHat) / norm(adjoint(ref) * fHat) < 1e-7
    end
    # Ñ + W a multiple of 8: the padded grid gets 4 extra points (padded_size)
    p = plan_nfft(k, N; window=KaiserBessel(), W=10, σ=1.6, gridsize=(54, 46), nthreads=3)
    @test size(p.core.gp) == (68, 56)
    @test norm(p * f - ref * f) / norm(ref * f) < 1e-7
    @test norm(adjoint(p) * fHat - adjoint(ref) * fHat) / norm(adjoint(ref) * fHat) < 1e-7
    k3 = rand(rng, 3, 400) .- 0.5; f3 = randn(rng, ComplexF64, 12, 10, 14); v3 = randn(rng, ComplexF64, 400)
    ref3 = NDFTPlan(k3, (12, 10, 14))
    p = plan_nfft(k3, (12, 10, 14); window=KaiserBessel(), W=10, σ=2.0, gridsize=(30, 22, 30), nthreads=3)
    @test size(p.core.gp) == (44, 36, 40)
    @test norm(p * f3 - ref3 * f3) / norm(ref3 * f3) < 1e-7
    @test norm(adjoint(p) * v3 - adjoint(ref3) * v3) / norm(adjoint(ref3) * v3) < 1e-7
    p = plan_nfft(k, N; reltol=1e-6, gridsize=77)
    @test p.core.Ñ == (77, 77)
    @test norm(p * f - ref * f) / norm(ref * f) < 1e-6
    nodes!(p, k[:, 1:100])
    @test p.core.Ñ == (77, 77)
    fb = randn(rng, ComplexF64, N..., 3)
    pb = plan_nfft(k, (N..., 3); dims=1:2, W=10, σ=2.0, gridsize=(56, 44))
    @test norm(pb * fb - plan_nfft(k, (N..., 3); dims=1:2, W=10, σ=2.0) * fb) / norm(pb * fb) < 1e-8
    @test_throws ArgumentError plan_nfft(k, N; W=10, σ=2.0, gridsize=(47, 44))   # below σN
    @test_throws ArgumentError plan_nfft(k, N; W=10, σ=2.0, gridsize=(56, 44, 3))
    @test_throws ArgumentError plan_nfct(rand(rng, 2, 50) ./ 2, N; gridsize=(56, 44))
  end

  @testset "threads and copies give the same result" begin
    p = plan_nfft(k, N; reltol=1e-9)
    q = plan_nfft(k, N; reltol=1e-9, nthreads=1)
    @test p * f ≈ q * f
    @test adjoint(p) * fHat ≈ adjoint(q) * fHat
    c = copy(p)
    @test c.core.gp !== p.core.gp
    @test c * f == p * f
    @test adjoint(c) * fHat ≈ adjoint(p) * fHat
    # copies used concurrently
    plans = [copy(p) for _ in 1:4]
    out = Vector{Any}(undef, 4)
    Threads.@threads for i in 1:4
      out[i] = plans[i] * f
    end
    @test all(o -> o == p * f, out)
  end

  @testset "FFTW: flags are kept, the global thread count is not changed" begin
    n = FFTW.get_num_threads()
    fft = FFTWBackend(flags=FFTW.MEASURE)
    p = plan_nfft(k, N; fft)
    @test FFTW.get_num_threads() == n
    @test copy(p).core.fft.flags == FFTW.MEASURE
    for nt in (1, 4)
      q = plan_nfft(k, (N..., 16); dims=1:2, fft, nthreads=nt)
      cores = q.core isa Vector ? q.core : [q.core]
      cores[1] isa NFFT.NFFTCore && @test all(c -> c.fft.flags == FFTW.MEASURE, cores)
    end
  end

  @testset "show" begin
    p = plan_nfft(k, N)
    @test occursin("NFFTPlan", sprint(show, p))
    @test occursin("Adjoint", sprint(show, adjoint(p)))
  end

  # The grid position x·Ñ = i + t is exact but for the rounding of t: also for nodes whose product,
  # rounded once, lands on the other side of an integer (x = (m ± δ)/Ñ) and for x < 0 (x + 1 rounded).
  @testset "exact grid positions" begin
    setprecision(BigFloat, 256) do
      rng = Xoshiro(9)
      for Ñ in (640, 1000, 2^14 * 3, 2^12)
        xs = Float64[]
        for _ in 1:300, δ in (-1e-9, -1e-13, 1e-13, 1e-9)
          push!(xs, Float64((rand(rng, -Ñ÷2:Ñ÷2-1) + big(δ)) / Ñ))
        end
        append!(xs, rand(rng, 1000) .- 0.5, (-1e-300, -2.0^-60, -0.0, 0.0, -0.5, prevfloat(0.5)))
        crossed = 0
        for x in xs
          u = mod(big(x) * Ñ, Ñ)
          i, t = NFFT.gridsplit(x, Ñ, Float64)
          @test 0 <= i < Ñ && 0 <= t < 1
          d = (i + big(t)) - u
          @test min(abs(d), abs(d - Ñ), abs(d + Ñ)) <= eps()
          # the single rounding of the product (x + 1 for x < 0)
          v = (x < 0 ? x + 1 : x) * Ñ
          crossed += floor(v) != floor(u)
        end
        Ñ == 2^12 || @test crossed > 0      # the naive product misplaced some of these nodes
      end
      # Float32 nodes (not tiny): i + t is exact
      for x in rand(rng, Float32, 100) .- 0.5f0
        i, t = NFFT.gridsplit(x, 1000, Float64)
        @test i + big(t) == mod(big(x) * 1000, 1000)
      end
    end
    # end to end: nodes just off integer grid positions, the most accurate plan against the direct
    # sum (whose phases are exact as well); rounding the product once gave errors of ≈ 2·eps·N per node
    rng = Xoshiro(10)
    Nl = (4096,)
    best = minimum(NFFT.predicted_error(e, Nl, Float64) for e in NFFT.kernel_candidates(:auto, nothing, nothing, Float64))
    p = plan_nfft(rand(rng, 1, 4) .- 0.5, Nl; reltol=best)
    Ñ = NFFT.oversampled_size(p)[1]
    kl = reshape([Float64((rand(rng, 0:Ñ-1) + big(δ)) / Ñ - big(0.5)) for δ in (-1e-12, 1e-12, -1e-14) for _ in 1:8], 1, :)
    NFFT.nodes!(p, kl)
    q = NDFTPlan(kl, Nl)
    for m in (1, 2, 4096, 1025)
      fl = zeros(ComplexF64, Nl); fl[m] = 1
      @test relerr(p * fl, q * fl) <= accuracy(p)
    end
    @test accuracy(p) < 3e-14        # the rounding floor no longer grows with N
    @test accuracy(q) < 1e-13
  end

  # Correction factors in BigFloat where their rounding in Float64 (up to 22·eps·A at the band edge)
  # would be a sizable part of the error: off by ≈ eps·(1 + log A) instead.
  @testset "precise correction factors" begin
    e = only(filter(e -> e.window == KaiserBessel() && e.W == 16 && e.σ == 2.0, NFFT.KERNEL_TABLE))
    @test NFFT.precise_ft(e, Float64) && !NFFT.precise_ft(e, Float32)
    @test !NFFT.precise_ft(only(filter(e -> e.window == KaiserBessel() && e.W == 8 && e.σ == 2.0, NFFT.KERNEL_TABLE)), Float64)
    φ = NFFT.window_function(e)
    for (n, Ñ) in ((7, 16), (64, 128), (1000, 2000))
      a = NFFT.kernel_ft(NFFT.PlanWindow(φ, true), 16, n, Ñ, Float64)
      b = NFFT.kernel_ft(φ, 16, n, Ñ, Float64)
      ref = setprecision(BigFloat, 256) do
        q = NFFT.window_quadrature(φ, 16, BigFloat)
        [Float64(q(big(k) / Ñ)) for k in -n÷2:n-n÷2-1]
      end
      @test maximum(abs.(a ./ ref .- 1)) <= 2 * (1 + log(e.amp)) * eps()
      n > 7 && @test maximum(abs.(b ./ ref .- 1)) > maximum(abs.(a ./ ref .- 1))
    end
    @test NFFT.kernel_ft(NFFT.PlanWindow(φ, true), 16, 1, 16, Float64) ≈ NFFT.kernel_ft(φ, 16, 1, 16, Float64)
    # a window whose φ̂ changes sign within the band falls back to the plain interpolant
    ψ = z -> abs(z) < 2 ? 1.0 : 0.0          # φ̂ = sin(4πξ)/(πξ), zero at ξ = 1/4
    @test NFFT.kernel_ft(NFFT.PlanWindow(ψ, true), 4, 200, 220, Float64) == NFFT.kernel_ft(ψ, 4, 200, 220, Float64)
  end
end
