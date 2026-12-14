# Parameter choice: window, width W, oversampling σ and the window's shape parameters from a
# table of optimised kernels, by predicted error and a fitted cost model.
#
# data/kernel_table.csv: for each window family (kb: Kaiser–Bessel, shape β; es: exponential of
# semicircle, shape β and exponent e₀), W = 4…16 and σ = 1.20:0.05:2.50 the shape parameters that
# minimise the bound for any nodes
# est_sup = max_{ξ,t} |Σ_l φ(t−l) e^{2πiξ(t−l)}/φ̂(ξ) − 1|, the error of the single mode ξ at a node
# with fractional grid offset t (nodes at one offset, as in Cartesian sampling, add the aliases of a
# mode coherently). est_sup holds for the window as evaluated: the weights of the package's Float64
# kernel (`make_kernel`, `weights`), φ̂ by its quadrature (`window_quadrature`), the sum in Float64.
# It is the only column the planner reads. The others, at the same parameters (φ̂ by quadrature with
# 40W + 200 nodes, aliases |r| ≤ 8, 257 modes ξ ∈ [0, 1/(2σ)]): est_max = max_ξ √(Σ_{r≠0} φ̂(ξ+r)²)/|φ̂(ξ)|,
# the worst-mode aliasing in the mean square over nodes; est_rms, the RMS of that ratio over the
# modes (the error for random nodes); est_wc = max_ξ Σ_{0<|r|≤6} |φ̂(ξ+r)|/|φ̂(ξ)|, which
# overestimates by the triangle inequality and misses the alias tail where φ̂ decays slowly. The
# kernel (degree W+3) matches the window to ≈ 1e-15, so est_sup goes down to 2e-15 (W = 16); est_max,
# est_rms and est_wc carry a rounding floor of ≈ 1e-14…5e-14 there.
#
# Optimisation (December 2026), per family, W and σ, on est_sup itself; the parameters scaled as
# β/β₀, β₀ = πW(1 − 1/(2σ)). Global grid (kb: β/β₀ ∈ [0.5, 1.3], 161 points; es: 36 × 26 points over
# β/β₀ ∈ [0.55, 1.25] × e₀ ∈ [0.30, 0.80]; no optimum on its boundary), then golden section (kb) or
# Nelder–Mead restarted at its result (es) from the best local minima of the grid, the previous
# table's parameters and the optima of the neighbours in σ (±0.05, ±0.10) and W (±1); the neighbour
# restarts repeated until no entry improved by 0.2 % (4 rounds; at the end only entries below 1e-12
# moved, by up to 13 %). est_sup during the search: 33 offsets t ∈ [0, 1/2] (the error is symmetric
# under t ↔ 1 − t) × max(65, 12W/σ + 1) modes, then a pattern search from the 8 largest local maxima.
# The modes need that density: at the optimum several narrow error peaks near the band edge
# balance (W = 12, σ = 1.2: a peak 0.01/(2σ) wide at ξ = 0.99/(2σ)), and a 48-mode grid missed
# one by 40 %. The column: the larger of that search on 129 × max(257, 48W/σ) points with 16 local
# maxima refined and of 256 offsets × 513 modes refined around the 8 largest.
# Against the previous table (shape parameters chosen for est_max, est_sup recomputed): 634 of 702
# entries changed (an entry changes when est_sup drops by more than 1 %); est_sup lower by 0.86× in
# the median for kb (0.30–0.99×; 288 entries) and 0.78× for es (0.045–0.99×, the smallest below
# 1e-13; 346 entries), es by W: 0.61× (W = 4), 0.79–0.94× (W = 5…12), 0.57–0.74× (W = 13…16);
# amplification φ̂(0)/φ̂(1/(2σ)) 0.73–1.10× of before. est_sup now falls monotonically with σ for each
# family and W above 1e-13 (before it rose at 8 places, Kaiser–Bessel entries the est_max optimiser
# had left in local minima, by up to 1.6×). es is at most 3 % worse than kb (3 entries), 2.5× better
# in the median. The planner (CPU cost model, reltol 1e-4…1e-13 in Float64 and 1e-10…1e-12 in
# Float32x2, D = 1…3, two sizes, J/N = 0.1, 1, 10): 111 of 234 choices change, 34 to another W,
# predicted time 0.85–1.00× (3D, 1e-6, J/N = 10: W = 8, σ = 1.85 → W = 7, σ = 2.5, 0.85×), none slower.
# A third parameter, a Gaussian factor exp(a·(2z/W)²) on es (optimised the same way on
# σ = 1.2:0.1:2.5), lowers est_sup further by 0.75–0.95× in the median per W (down to 0.54× at
# W = 5…7, σ ≤ 1.4) but changes the planner's choices by at most 7 % in predicted time (median 1 %
# of the 41 of 234 choices that change), within the cost model's accuracy: not used.
# The kernel family with a free exponent and the per-(W, σ) optimisation follow ducc (Arras et al.,
# A&A 646, A58, 2021); the table itself is independent of ducc's.

struct KernelEntry
  window::AbstractWindow
  W::Int
  σ::Float64
  β::Float64
  e0::Float64
  est::Float64        # error bound per dimension for any nodes (est_sup of the table)
  amp::Float64        # amplification of the resampling correction, φ̂(0)/φ̂(1/(2σ))
end

window_function(e::KernelEntry) = window_function(e.window, e.W, e.β, e.e0)
# The window of a plan of element type T: with correction factors in BigFloat where their rounding
# matters (`precise_ft`).
window_function(e::KernelEntry, ::Type{T}) where {T} = PlanWindow(window_function(e), precise_ft(e, T))

# The resampling correction multiplies the modes at the edge of the band by up to A = φ̂(0)/φ̂(1/(2σ)),
# and with them the rounding errors of the grid values: the error grows by ≈ 10·eps(T)·A (Float32,
# W = 10, σ = 1.2: A = 140, measured 1.6e-4 for nodes on grid points). Large for small σ and large W.
function amplification(window, W, σ, β, e0)
  φ̂ = window_quadrature(window_function(window, W, β, e0), W)
  φ̂(0.0) / φ̂(1 / (2σ))
end

# The table is read when the package is precompiled; include_dependency recompiles it when the file
# changes (otherwise the cache keeps the old values).
const KERNEL_TABLE_FILE = joinpath(@__DIR__, "..", "data", "kernel_table.csv")
include_dependency(KERNEL_TABLE_FILE)
const KERNEL_TABLE = let lines = readlines(KERNEL_TABLE_FILE)[2:end]
  map(split.(lines, ",")) do v
    w = table_window(v[1]); W = parse(Int, v[2]); σ = parse(Float64, v[3])
    β = parse(Float64, v[4]); e0 = parse(Float64, v[5])
    KernelEntry(w, W, σ, β, e0, parse(Float64, v[9]), amplification(w, W, σ, β, e0))
  end
end

# Cost model (ms, direct + adjoint NFFT): t ≈ Σᵢ cᵢ·tᵢ with the terms tᵢ of `cost_terms` for the
# storage and coefficients c per dimension (D ≤ 3), storage and element type: the defaults of
# `default_cost`, or those set by `set_cost_model!` (`calibrate_cost`).
#
# CPU: t ≈ a·J·W^D (taps) + a1·J·W (window evaluation per node and dimension; the same term as the
# taps in 1D) + b·M·log2(M) (FFT of the oversampled grid, M = Ñ^D) + c (fixed costs: tasks, small
# loops), all nonnegative. Fitted by `calibrate_cost` on an M1 Max with 8 threads, Float64, over the
# node densities J/N = 0.01…100, W = 4:2:14, σ = 1.25…2.5, two sizes per dimension, grids from
# {2, 3, 5}: model/measured median 0.97–0.98, 5–95 % quantiles 0.40–1.31. Per tap a = 0.43 ns (1D),
# 0.057 ns (2D), 0.053 ns (3D); b = 0.17–0.21 ns; c = 0.4–0.7 ms.
const COST_COEF = Dict(1 => [4.30e-07, 0.0, 2.14e-07, 0.403],
                       2 => [5.72e-08, 8.09e-07, 1.73e-07, 0.440],
                       3 => [5.30e-08, 1.44e-06, 2.08e-07, 0.719])

cost_terms(::Type{<:Array}, D, W, M, J, T) = (J * W^D, J * W, M * log2(M), 1.0)
default_cost(::Type{<:Array}, T) = COST_COEF

const COST_MODELS = Dict{Tuple{Core.TypeName,DataType},Dict{Int,Vector{Float64}}}()

# MtlArray{Float32, 2} and MtlArray share a model
storage_key(::Type{S}) where {S} = Base.typename(Base.unwrap_unionall(S))

cost_model(::Type{S}, ::Type{T}) where {S,T} = get(() -> default_cost(S, T), COST_MODELS, (storage_key(S), T))

"""
    NFFT.set_cost_model!(storage, eltype, coef)
    NFFT.set_cost_model!(storage, eltype, nothing)

Use the coefficients `coef` (a `Dict` from the dimension 1, 2, 3 to a tuple, as returned by
[`NFFT.calibrate_cost`](@ref)) when plans with this `storage` and `eltype` choose their parameters;
`nothing` restores the built-in model. The setting holds for the Julia session.
"""
function set_cost_model!(S, ::Type{T}, coef) where {T}
  key = (storage_key(S), T)
  coef === nothing ? delete!(COST_MODELS, key) :
    (COST_MODELS[key] = Dict{Int,Vector{Float64}}(d => collect(Float64, c) for (d, c) in coef))
  nothing
end

# The plan options hold the storage as an abstract `Type`: Array goes through methods that infer
# (juliac --trim), other storage through `device_cost`, which the GPU extension defines.
predicted_cost(S, ::Type{T}, W, M, J, D) where {T} =
  S <: Array ? model_cost(Array, T, W, M, J, D) : device_cost(S, T, W, M, J, D)::Float64

device_cost(S, T, W, M, J, D) = throw(ArgumentError("no cost model for storage = $S"))

# Whether a device runs a kernel of width W on its fast path (the GPU extension: the adjoint by
# subproblems). Kernels off that path are chosen only when no other reaches the tolerance: the cost
# model is not fitted to the slower paths they take.
preferred_width(S, ::Type{T}, W, D) where {T} = S <: Array ? true : device_preferred_width(S, T, W, D)::Bool
device_preferred_width(S, T, W, D) = true

function model_cost(::Type{S}, ::Type{T}, W, M, J, D) where {S,T}
  c = cost_model(S, T)[min(D, 3)]
  t = cost_terms(S, D, W, M, J, T)
  length(c) == length(t) || throw(ArgumentError("the cost model of $S has $(length(t)) terms, got $(length(c)) coefficients"))
  # a loop: the broadcast over Int and Float64 terms does not infer for juliac --trim
  x = 0.0
  for i in eachindex(c)
    x += c[i] * t[i]
  end
  x
end

# Beyond the table, W = 17…40, for element types wider than Float64 or an explicit W: the continuous
# Kaiser–Bessel window with the analytic shape parameter β = πW(1 − 1/(2σ)) (Potts & Tasche 2021; at
# W = 12, σ = 2 its aliasing estimate is 4 % above that of the optimised β). The bound est_wc, computed
# as for the table but in BigFloat (256 bits) for W = 12…48 and σ = 1.5, 2, 2.5, is
# exp(r − πW√(1 − 1/σ)) with r between 2.98 and 4.31; `est` takes r = log 80.
const EXTENDED_W = 17:40    # Float128 reaches its rounding floor (≈ 1e-33) at W ≈ 33
const EXTENDED_σ = 1.5:0.25:2.5
function extended_entry(W, σ)
  β = π * W * (1 - 1 / (2σ))
  KernelEntry(KaiserBessel(), W, Float64(σ), β, NaN, 80 * exp(-π * W * sqrt(1 - 1 / σ)),
              amplification(KaiserBessel(), W, σ, β, NaN))
end
const EXTENDED_KERNELS = [extended_entry(W, σ) for σ in EXTENDED_σ for W in EXTENDED_W]

# Bound on the relative error for any nodes: per dimension the aliases of a mode add up to est, the
# tensor-product window to (1 + est)^D − 1. Measured (W = 4…12, D = 1…3): up to 0.51 of it for
# Cartesian nodes, 0.38 for random ones; the RMS estimate est_rms·√D·1.5 is exceeded 2.5× by
# Cartesian nodes.
window_error(e::KernelEntry, D) = expm1(D * log1p(e.est))    # (1 + est)^D − 1 without cancellation

# Rounding floor: the working precision T adds ≈ 5·eps(T) (FFT, summation); the grid positions
# (`gridsplit`) are exact but for the rounding of their fractional part to wide(T), ≤ eps(wide(T))/2
# grid points, which shifts the phase of mode k by 2π·k·δu/Ñ ≤ π·eps(wide(T))/(2σ) per dimension.
# Before, the product x·Ñ was rounded to wide(T): off by up to eps·Ñ/2 grid points, a floor of
# (3π/4)·eps·N_d per dimension (measured in Float64: 2.0–2.2·eps·N per node at σ = 2.5). Now the
# rounding no longer grows with N: Float64 against a Double64 plan with the same kernel (W = 8…16,
# full-mantissa nodes, 1D N = 64…4096, 2D 64…1024, 3D 32 and 64): per node up to 32, 69 and 126·eps
# for single modes in 1D, 2D, 3D (Kaiser–Bessel W = 16, σ = 2, A = 8.5), 2–25·eps for random data,
# the same at every N and within error_floor + amp_error.
error_floor(N, ::Type{T}) where {T} = 5 * f64(eps(T)) + 2 * f64(eps(wide(T))) * length(N)

# The NNFFT computes its scaled nodes (sources y/h·n, targets h·k) in wide(T): rounded, they are off
# by up to eps(wide(T)) relative, ≈ eps·n grid points on a grid of n points; the floor of its stages
# keeps the term that grows with the grid.
nnfft_floor(n, ::Type{T}) where {T} = 3π / 4 * f64(eps(wide(T))) * sum(n) + 5 * f64(eps(T))

# Whether a plan computes its correction factors in BigFloat (`PlanWindow`): where their rounding in
# wide(T), up to 22·eps(wide(T))·A, exceeds a tenth of the window error and of the rounding in T.
# For Float64 the kernels of W ≥ 14 at σ ≥ 2.2 (Kaiser–Bessel) or σ ≥ 2 (ES), W = 15 and 16 down to
# σ = 1.85…1.45; never for Float32 (its wide type is Float64).
precise_ft(e::KernelEntry, ::Type{T}) where {T} =
  isfinite(e.amp) && 22 * f64(eps(wide(T))) * e.amp > (e.est + 10 * f64(eps(T)) * e.amp) / 10

# Rounding errors amplified by the resampling correction (A = e.amp per dimension):
# - the grid values in T: ≈ 10·eps(T)·A, and for modes in a corner of the band, whose correction is
#   the product of D factors up to A, also ≈ 0.5·eps(T)·A^D. Measured against a plan in a wider type
#   with the same kernel, single modes, per node: Float32, D = 2, 3 up to 0.41·eps·A^D (Kaiser–Bessel
#   W = 10, σ = 1.25, A = 107; norm 0.15), 0.26 (W = 8, σ = 1.25); Float64 3D up to 0.21 (W = 16,
#   σ = 2), 0.10 in norm for ES W = 16, σ = 1.5, A = 90 (1.6e-11 where 10·eps·A predicted 2e-13).
# - the correction factors 1/φ̂, per dimension. Computed in wide(T) these are off by up to
#   22·eps(wide(T))·A relative (their Chebyshev interpolant for N > 128, Kaiser–Bessel W = 4…16
#   against φ̂ in BigFloat; the direct quadrature for N ≤ 128 by up to 6.3·eps·A): 25·eps(wide(T))·A.
#   Computed precisely (`precise_ft`), by up to 1.47·eps(wide(T))·(1 + log A) (Kaiser–Bessel and ES,
#   W = 4…16, σ = 1.25…2.5, N = 1…4099): 2·eps(wide(T))·(1 + log A).
amp_error(e::KernelEntry, ::Type{T}, D=1; precise=precise_ft(e, T)) where {T} =
  f64(eps(T)) * (10 * e.amp + 0.5 * e.amp^D) +
  D * f64(eps(wide(T))) * (precise ? 2 * (1 + log(e.amp)) : 25 * e.amp)

# Rounding error of the FFT beyond the ≈ 5·eps(T) of error_floor: FFTA's FFT loses accuracy with the
# length (measured 3–4400 eps for n = 64…16384 in Float16, Float32, Float64 and Double64, ≤ 0.27·n·eps);
# FFTW and the GPU FFTs stay within a few eps.
fft_error(fft, Ñ, ::Type{T}) where {T} = fft isa FFTABackend ? 0.3 * f64(eps(T)) * maximum(Ñ) : 0.0

predicted_error(e::KernelEntry, N::NTuple{D,Int}, ::Type{T}, fft=nothing) where {D,T} =
  window_error(e, D) + error_floor(N, T) + amp_error(e, T, D) + fft_error(fft, grid_size(e.σ, N, e.W), T)

grid_size(σ, N) = map(n -> smooth_size(ceil(Int, σ * n)), N)
# The grid of a plan has at least W points, so that the halo (W points) wraps around it once.
grid_size(σ, N, W) = map(n -> smooth_size(max(ceil(Int, σ * n), W)), N)

kernel_cost(e::KernelEntry, N::NTuple{D,Int}, J, S=Array, ::Type{T}=Float64) where {D,T} =
  predicted_cost(S, T, e.W, prod(grid_size(e.σ, N)), J, D)

# The kernels a plan may use, from its options `window`, `W`, `σ`, as pairs (entry, predicted
# error): a CustomWindow as given (its error is unknown), otherwise the `n` cheapest table entries
# that reach the tolerance (`choose_kernels`).
function select_kernels(window, W, σ, reltol, N, J, ::Type{T}; Ncost=N, n=1, storage=Array, fft=nothing) where {T}
  check_window_options(W, σ; unit=window isa CustomWindow)
  if window isa CustomWindow
    (W === nothing || σ === nothing) && throw(ArgumentError("a CustomWindow needs W and σ"))
    [(KernelEntry(window, W, σ, NaN, NaN, NaN, NaN), NaN)]
  elseif window === :auto || window isa AbstractWindow
    choose_kernels(reltol, N, J, T; window, W, σ, Ncost, n, storage, fft)
  else
    throw(ArgumentError("window must be :auto or an AbstractWindow, got $window"))
  end
end

# σ < 1 gives a grid smaller than the modes, which then alias. σ = 1 (no oversampling, `unit`) only
# with a CustomWindow: the modes near ±N/2 then carry aliasing of order one, which suits callers
# that weight the modes so that those near the band edge do not matter (Ewald sums: spreading, FFT,
# a multiplier divided by the window's transform squared, FFT, interpolation) and bound the error
# themselves.
function check_window_options(W, σ; unit=false)
  W === nothing || (W isa Integer && W >= 2) || throw(ArgumentError("W must be an integer ≥ 2, got $W"))
  σ === nothing || σ > 1 || (unit && σ == 1) ||
    throw(ArgumentError("σ must be > 1 (σ = 1 only with a CustomWindow), got $σ"))
  nothing
end

# Indices of the n smallest values, smallest first (n is small: repeated selection).
function cheapest(cost::Vector{Float64}, n)
  idx = Int[]
  for _ in 1:min(n, length(cost))
    i = 0
    for j in eachindex(cost)
      j in idx && continue
      (i == 0 || cost[j] < cost[i]) && (i = j)
    end
    push!(idx, i)
  end
  idx
end

# The `n` table entries of lowest predicted cost that reach `reltol`, restricted by the user's
# `window` (`:auto` or a family), `W` and `σ`, cheapest first, as pairs (entry, predicted error);
# σ is replaced by the user's σ when given. `Ncost` is the size whose oversampled grid the cost
# model sees (NFCT/NFST: the error is that of an NFFT of twice the size on half its grid), `storage`
# selects the cost model, `fft` the FFT backend (its rounding error).
# `Wmax` bounds the window width (the C library compiles a fixed range of widths).
function choose_kernels(reltol, N::NTuple{D,Int}, J, ::Type{T}; window=:auto, W=nothing, σ=nothing, Ncost=N,
                        n=1, storage=Array, fft=nothing, Wmax=typemax(Int)) where {D,T}
  cands = filter(e -> e.W <= Wmax, kernel_candidates(window, W, σ, T))
  isempty(cands) && throw(ArgumentError("no kernel for window = $window, W = $W, σ = $σ with W ≤ $Wmax"))
  err = [predicted_error(e, N, T, fft) for e in cands]
  emin = minimum(err)
  limit = Wmax < typemax(Int) ? ", W ≤ $Wmax" : ""
  (W === nothing || σ === nothing) && check_reach(emin, reltol, "N = $N$limit", T, window, W, σ)
  tol = max(reltol, emin)
  ok = cands[err .<= tol]
  # a loop, not filter with a closure over `storage` (see below)
  fast = falses(length(ok))
  for (i, e) in enumerate(ok)
    fast[i] = preferred_width(storage, T, e.W, D)
  end
  any(fast) && (ok = ok[fast])
  # the cost once per entry: it searches the next FFT-friendly grid size. A loop: a closure over
  # `storage` (an abstract `Type`) does not infer, and juliac --trim rejects it.
  cost = zeros(length(ok))
  for (i, e) in enumerate(ok)
    cost[i] = kernel_cost(e, Ncost, J, storage, T)
  end
  best = ok[cheapest(cost, n)]
  σ === nothing ? [(e, predicted_error(e, N, T, fft)) for e in best] :
                  [(with_σ(e, σ), predicted_error(e, N, T, fft)) for e in best]
end

# Table entries for the user's window, W and σ (the nearest tabulated σ); the extension beyond the
# table for an explicit W > 16 or an element type wider than Float64.
function kernel_candidates(window, W, σ, ::Type{T}) where {T}
  extend = (W !== nothing && W in EXTENDED_W) || eps(T) < eps(Float64)
  pool = window isa ProlateSpheroidal ? prolate_candidates(extend) :
         window === :auto ? auto_candidates(extend) :
         extend ? vcat(KERNEL_TABLE, EXTENDED_KERNELS) : KERNEL_TABLE
  cands = filter(pool) do e
    (window === :auto || e.window == window) && (W === nothing || e.W == W)
  end
  if σ !== nothing && !isempty(cands)
    σtab = argmin(s -> abs(s - σ), unique(e.σ for e in cands))
    cands = filter(e -> e.σ == σtab, cands)
  end
  isempty(cands) && throw(ArgumentError("no kernel for window = $window, W = $W, σ = $σ"))
  cands
end

# Entry e with the user's σ: the extension takes the analytic β for it, a table entry keeps the
# shape parameters of the nearest tabulated σ.
with_σ(e::KernelEntry, σ) = e.window isa ProlateSpheroidal ? prolate_with_σ(e, σ) :
  e.W in EXTENDED_W ? extended_entry(e.W, σ) :
  KernelEntry(e.window, e.W, Float64(σ), e.β, e.e0, e.est, e.amp)

# A reltol out of reach throws (only checked unless the user fixed both W and σ): the predicted error
# bounds the measured one, so a plan whose prediction is at most reltol keeps error ≤ reltol, and
# none other is taken.
# repr(window) without `show`, which juliac --trim cannot compile for a Symbol.
window_label(w::Symbol) = ":" * String(w)
window_label(w::AbstractWindow) = String(nameof(typeof(w))) * "()"
window_label(w) = string(w)
function check_reach(reach, reltol, size, ::Type{T}, window, W, σ) where {T}
  reach > reltol || return nothing
  restricted = window === :auto && W === nothing && σ === nothing ? "" : ", window = $(window_label(window)), W = $W, σ = $σ"
  throw(ArgumentError("reltol = $reltol is out of reach for eltype $T, $size$restricted: the most accurate " *
                      "parameters give ≈ $(round(reach; sigdigits=2))"))
end
