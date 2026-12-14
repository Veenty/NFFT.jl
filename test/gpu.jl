# GPU tests. Included by test/gpu/<backend>.jl, which loads the GPU package and defines
# `arrayTypes` (GPU array types) and `floatTypes` (precisions the device supports).

using NFFT, NFFTTools, Test, Random, LinearAlgebra, MultiFloats
using NFFT: NDFTPlan

isdefined(@__MODULE__, :relerr) || include("contract.jl")   # relerr, allowed (once per session)

# Options for a CPU plan with the kernel of plan p: GPU and CPU have different cost models.
same_kernel(p) = (; window=p.kernel.window, W=p.kernel.W, σ=p.kernel.σ)

# both FFTs on the device unless the backend file restricts them
isdefined(@__MODULE__, :fftBackends) || (fftBackends = [AbstractFFTsBackend(), FFTLBackend()])

# one enclosing testset: a failure with one backend does not skip the other
@testset "GPU" begin
@testset "$arrayType, $(nameof(typeof(fft)))" for arrayType in arrayTypes, fft in fftBackends
  @testset "$T, N = $N" for T in floatTypes, N in [(256,), (32, 32), (12, 12, 12)]
    Random.seed!(1)
    D = length(N)
    J = prod(N)
    k = rand(T, D, J) .- T(1 // 2)
    reltol = T == Float32 ? 1e-5 : 1e-9

    p = plan_nfft(k, N; reltol, storage=arrayType, fft)
    pcpu = plan_nfft(k, N; reltol, same_kernel(p)...)
    pndft = NDFTPlan(k, N)

    f = randn(Complex{T}, N)
    fHat = randn(Complex{T}, J)

    # against the exact transform at the accuracy the plan promises, and against the CPU plan
    # with the same parameters at the rounding level
    y = Array(@inferred(p * arrayType(f)))
    @test y isa Vector{Complex{T}}
    @test relerr(y, pndft * f) < 10 * accuracy(p)
    @test relerr(y, pcpu * f) < 100 * eps(T)

    x = Array(@inferred(adjoint(p) * arrayType(fHat)))
    @test x isa Array{Complex{T},D}
    @test relerr(x, adjoint(pndft) * fHat) < 10 * accuracy(p)
    @test relerr(x, adjoint(pcpu) * fHat) < 100 * eps(T)

    # the adjoint resampling by tiles (2D, 3D, if its buffers fit into local memory) has no
    # atomics: repeated calls agree exactly
    if p.core.nodes.tiles !== nothing
      @test Array(adjoint(p) * arrayType(fHat)) == x
    end
    # by subproblems, the tiles are added to the grid with atomics: repeated calls agree
    # up to rounding (on an RTX A6000 in Float64 1D up to 10.2 eps)
    if p.core.nodes.subs !== nothing
      @test relerr(Array(adjoint(p) * arrayType(fHat)), x) < 100 * eps(T)
    end

    # options of the CPU code are rejected, not ignored
    @test_throws ArgumentError plan_nfft(k, N; reltol, storage=arrayType, tilesize=8)
    @test_throws ArgumentError plan_nfft(k, N; reltol, storage=arrayType, fft=NFFT.FFTWBackend())

    # measure: one of the candidates, timed on the device
    q = plan_nfft(k, N; reltol, storage=arrayType, measure=true, fft)
    @test relerr(Array(q * arrayType(f)), pndft * f) < 10 * accuracy(q)

    # storage defaults to the array type of the nodes
    q = plan_nfft(arrayType(k), N; reltol, fft)
    @test relerr(Array(q * arrayType(f)), y) < 100 * eps(T)
  end

  @testset "batch $T, N = $N, dims = $dims" for T in floatTypes,
      (N, dims) in [((4, 256), 2:2), ((256, 4), 1:1), ((3, 32, 32), 2:3), ((24, 24, 2), 1:2), ((2, 12, 12, 12), 2:4)]
    Random.seed!(2)
    Dd = length(dims)
    J = 500
    k = rand(T, Dd, J) .- T(1 // 2)
    reltol = T == Float32 ? 1e-5 : 1e-9
    p = plan_nfft(k, N; dims, reltol, storage=arrayType, fft)
    pcpu = plan_nfft(k, N; dims, reltol, same_kernel(p)...)
    f = randn(Complex{T}, N)
    fHat = randn(Complex{T}, size_out(pcpu))
    @test relerr(Array(p * arrayType(f)), pcpu * f) < 100 * eps(T)
    @test relerr(Array(adjoint(p) * arrayType(fHat)), adjoint(pcpu) * fHat) < 100 * eps(T)
  end

  # real transforms against the CPU plans: RNFFT (real values at the nodes), NFCT, NFST (real data,
  # nodes in [0, 1/2]); with batch dimensions
  @testset "$name $T, N = $N, dims = $dims" for name in ("rnfft", "nfct", "nfst"), T in floatTypes,
      (N, dims) in [((256,), 1:1), ((32, 32), 1:2), ((12, 12, 12), 1:3), ((3, 32, 32), 2:3), ((24, 20, 2), 1:2)]
    Random.seed!(3)
    Dd = length(dims)
    J = 600
    reltol = T == Float32 ? 1e-5 : 1e-9
    if name == "rnfft"
      k = rand(T, Dd, J) .- T(1 // 2)
      p = plan_rnfft(k, N; dims, reltol, storage=arrayType, fft)
      pcpu = plan_rnfft(k, N; dims, reltol, same_kernel(p)...)
      x = randn(Complex{T}, size_in(pcpu))
      y = randn(T, size_out(pcpu))
      back = adjoint
    else
      k = rand(T, Dd, J) ./ 2
      plan = name == "nfct" ? plan_nfct : plan_nfst
      p = plan(k, N; dims, reltol, storage=arrayType, fft)
      pcpu = plan(k, N; dims, reltol, same_kernel(p)...)
      x = randn(T, N)
      y = randn(T, size_out(pcpu))
      back = transpose
    end
    @test relerr(Array(p * arrayType(x)), pcpu * x) < 100 * eps(T)
    @test relerr(Array(back(p) * arrayType(y)), back(pcpu) * y) < 100 * eps(T)
  end

  @testset "nnfft $T, D = $D" for T in floatTypes, D in 1:3
    Random.seed!(4)
    y = (rand(T, D, 200) .- T(0.3)) .* 6 .+ 1
    k = (rand(T, D, 300) .- T(0.6)) .* 12
    reltol = T == Float32 ? 1e-4 : 1e-9
    p = plan_nnfft(k, y; reltol, storage=arrayType, fft)
    pcpu = plan_nnfft(k, y; reltol)
    f = randn(Complex{T}, 200); v = randn(Complex{T}, 300)
    @test relerr(Array(p * arrayType(f)), pcpu * f) < 100 * eps(T) * pcpu.outer.amp
    @test relerr(Array(adjoint(p) * arrayType(v)), adjoint(pcpu) * v) < 100 * eps(T) * pcpu.outer.amp
    # batch dimensions
    pb = plan_nnfft(k, y, (2, 200, 3); dims=2, reltol, storage=arrayType, fft)
    F = randn(Complex{T}, 2, 200, 3)
    @test relerr(Array(pb * arrayType(F))[2, :, 3], pcpu * F[2, :, 3]) < 100 * eps(T) * pcpu.outer.amp
  end

  # The adjoint by owned tiles serves element types without atomic additions (Float32x2 of
  # MultiFloats, Double64); forced here for the device's float types, also with W above the tile
  # edge (3D: 8). Backends that run kernels as CPU loops (JLArrays) have no tiles.
  ext = Base.get_extension(NFFT, :NFFTGPUExt)
  if ext.use_tiles(ext.KA.get_backend(arrayType(Float32[])))
    @testset "owned tiles $T, N = $N, W = $W" for T in floatTypes,
        (N, W) in [((256,), nothing), ((32, 32), nothing), ((12, 12, 12), nothing), ((12, 10, 8), 12)]
      Random.seed!(5)
      D = length(N)
      J = 700
      k = rand(T, D, J) .- T(1 // 2)
      reltol = T == Float32 ? 1e-5 : 1e-9
      opts = W === nothing ? (; reltol) : (; W, σ=2.0, window=NFFT.KaiserBessel())
      ext.FORCE_GATHER[] = true
      p, pr = try
        plan_nfft(k, N; opts..., storage=arrayType, fft), plan_rnfft(k, N; opts..., storage=arrayType, fft)
      finally
        ext.FORCE_GATHER[] = false
      end
      @test p.core.nodes.tiles isa ext.GatherTiles && pr.core.nodes.tiles isa ext.GatherTiles
      pcpu = plan_nfft(k, N; same_kernel(p)...)
      fHat = randn(Complex{T}, J)
      x = Array(adjoint(p) * arrayType(fHat))
      @test relerr(x, adjoint(pcpu) * fHat) < 100 * eps(T)
      @test Array(adjoint(p) * arrayType(fHat)) == x          # no atomics: deterministic
      prc = plan_rnfft(k, N; same_kernel(pr)...)
      y = randn(T, J)
      @test relerr(Array(adjoint(pr) * arrayType(y)), adjoint(prc) * y) < 100 * eps(T)
    end
  end

  # Double-word element types (MultiFloats' Float32x2) in 2D and 3D: interpolation and adjoint on the
  # limbs (NFFTGPUDoubleWord.jl), complex and real plans; clustered nodes give bins that split into
  # subproblems through scratch. Against the Float64 CPU plan with the same kernel. FFTL's FFTs (the
  # vendor FFTs take Float32 and Float64 only).
  if ext.use_tiles(ext.KA.get_backend(arrayType(Float32[]))) && fft isa FFTLBackend
    @testset "double word, N = $N, $kind" for (N, J) in [((24, 20), 3000), ((10, 12, 8), 3000)],
        kind in (:uniform, :clustered)
      Random.seed!(6)
      D = length(N)
      k = kind == :uniform ? rand(D, J) .- 0.5 : mod.(0.02 .* randn(D, J) .+ 0.5, 1) .- 0.5
      T = Float32x2
      f64 = x -> sum(Float64, NFFT.dw_limbs(x))
      c64 = z -> complex(f64(real(z)), f64(imag(z)))
      p = plan_nfft(T.(k), N; reltol=1e-10, storage=arrayType, fft)
      @test p.core.nodes.tiles isa ext.DWBins
      kind == :clustered && @test length(p.core.nodes.tiles.xnode) > 1      # extra subproblems
      pcpu = plan_nfft(k, N; same_kernel(p)...)
      f = randn(ComplexF64, N); v = randn(ComplexF64, J)
      @test relerr(c64.(Array(p * arrayType(Complex{T}.(f)))), pcpu * f) < 1e-12
      x = Array(adjoint(p) * arrayType(Complex{T}.(v)))
      @test relerr(c64.(x), adjoint(pcpu) * v) < 1e-12
      @test Array(adjoint(p) * arrayType(Complex{T}.(v))) == x               # no atomics: deterministic
      pr = plan_rnfft(T.(k), N; reltol=1e-10, storage=arrayType, fft)
      prc = plan_rnfft(k, N; same_kernel(pr)...)
      y = randn(J)
      h = adjoint(prc) * y
      @test relerr(c64.(Array(adjoint(pr) * arrayType(T.(y)))), h) < 1e-12
      @test relerr(c64.(Array(pr * arrayType(Complex{T}.(h)))), prc * h) < 1e-12
      # batches (two transforms, batch dimension first and last): each against the single plan; the
      # extra subproblems of one transform go through the scratch before the next one's
      for (Nb, dims, sl) in (((2, N...), 2:D+1, (A, l) -> selectdim(A, 1, l)), ((N..., 2), 1:D, (A, l) -> selectdim(A, D + 1, l)))
        pb = plan_nfft(T.(k), Nb; dims, reltol=1e-10, storage=arrayType, fft)
        @test pb.core.nodes.tiles isa ext.DWBins
        vb = randn(ComplexF64, dims == 1:D ? (J, 2) : (2, J))
        xb = Array(adjoint(pb) * arrayType(Complex{T}.(vb)))
        fb = randn(ComplexF64, Nb)
        yb = Array(pb * arrayType(Complex{T}.(fb)))
        for l in 1:2
          vl = dims == 1:D ? vb[:, l] : vb[l, :]
          @test relerr(c64.(sl(xb, l)), adjoint(pcpu) * vl) < 1e-12
          @test relerr(c64.(dims == 1:D ? yb[:, l] : yb[l, :]), pcpu * collect(sl(fb, l))) < 1e-12
        end
      end
    end
  end

  @testset "sdc" begin
    # equispaced nodes: all weights equal 1/|N|
    N = (9, 8)
    T = first(floatTypes)
    grid(n) = T.((0:n-1) / n .- 1 // 2)
    nodes = reduce(hcat, [[x; y] for x in grid(N[1]), y in grid(N[2])])
    p = plan_nfft(nodes, N; reltol = T == Float32 ? 1e-5 : 1e-8, storage=arrayType, fft)
    weights = Array(sdc(p; iters=10))
    @test weights ≈ fill(T(1 / prod(N)), length(weights)) rtol = 1e-3
  end
end
end
