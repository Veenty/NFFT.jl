# Prolate spheroidal window: selected with `window = ProlateSpheroidal()`, and a candidate of
# `window = :auto` alongside the table windows, taken where its error estimate lets a cheaper W and
# σ reach the tolerance. FINUFFT's default kernel since v2.5.0 is the order-0 prolate spheroidal
# wave function ψ₀ᶜ with c = πW(1 − 1/(2σ)) − 0.05. Measured with this package's transform (Float64,
# relative l2 error for random nodes and data against the direct sum, σ = 2, W = 4…14, 1D–3D) it is
# 0.3–0.5 digits more accurate than FINUFFT's former exponential-of-semicircle rule and on a par with
# this package's table ES (median ratio table ES / prolate 0.94–1.11). On est_sup, the bound by
# which the planner chooses, the prolate with the rule below is a median 1.24 of the table's ES
# (10–90 % 0.70–1.92) and below both table windows at 81 of the 351 (W, σ), mostly W = 4 and 14–16.
#
# The shape parameter follows a rule (no per-(W, σ) optimisation): c = πW(1 − 1/(2σ)) − 0.15. Over
# W = 4…16, σ = 1.20…2.50 its est_sup is a median 1.15 (90 % quantile 1.47, max 2.1) of the
# per-entry optimum c (c/c₀ = 0.97–1.00), against 1.26 (1.94) for FINUFFT's shift 0.05 and 1.22
# (1.42) for a shift 0.2. The window is continuous (ψ₀ᶜ minus its edge value; FINUFFT keeps the
# jump, whose est_sup is a median 0.98 of this one, 10–90 % 0.77–1.17).
# est_sup of each (W, σ) of the kernel table grid is tabulated in data/prolate_table.csv
# (data/prolate_table.jl), so that a plan with a tolerance can choose W and σ. ψ₀ᶜ is evaluated on
# the host at plan time, in the precision of the kernel fit (wide(T)); the window is then fitted by
# polynomial pieces like the others, so the transforms (CPU and GPU) are unchanged.

"""
    ProlateSpheroidal()

Prolate spheroidal window: the order-0 prolate spheroidal wave function ψ₀ᶜ(2z/W) on the support,
minus its value at the edge so that the window is continuous, with the shape parameter
c = πW(1 − 1/(2σ)) − 0.15 (FINUFFT ≥ 2.5 uses the prolate with the shift 0.05). A candidate of the
automatic choice (`window = :auto`) for W ≤ 16, where its error estimate is compared with that of
the table windows; `window = ProlateSpheroidal()` restricts the choice to it.
"""
struct ProlateSpheroidal <: AbstractWindow end

# Shape parameter of the prolate window for width W and oversampling σ.
prolate_c(W, σ) = π * W * (1 - 1 / (2σ)) - 0.15

## ψ₀ᶜ in a Legendre expansion, in any precision R (no LAPACK). Ported from the KernelConvolutions.jl
## package.
#
# L ψ = −((1 − x²)ψ')' + c²x²ψ = χψ; ψ₀ is the eigenfunction of the smallest χ. In the basis
# P̄ₙ = √(n + 1/2)Pₙ (n even) L is symmetric tridiagonal:
#   L[n, n]     = n(n + 1) + c²(2n² + 2n − 1)/((2n − 1)(2n + 3))
#   L[n, n + 2] = c²(n + 1)(n + 2)/((2n + 3)√((2n + 1)(2n + 5)))
# The smallest eigenvalue by bisection on the Sturm count, the eigenvector by inverse iteration.
# Returns the coefficients a of ψ = Σₖ aₖ P₂ₖ.
function pswf_coefficients(c, ::Type{R}) where {R}
  m = ceil(Int, f64(c) / 2 + 30 - 0.6 * log10(f64(eps(R))))
  c2 = R(c)^2
  d = [R(n) * (n + 1) + c2 * (2R(n)^2 + 2n - 1) / ((2R(n) - 1) * (2R(n) + 3)) for n in 0:2:2m-2]
  e = [c2 * (R(n) + 1) * (n + 2) / ((2R(n) + 3) * sqrt((2R(n) + 1) * (2R(n) + 5))) for n in 0:2:2m-4]
  # number of eigenvalues below x: the negative pivots of the LDLᵀ factorization of L − xI
  function below(x)
    q = d[1] - x
    cnt = Int(q < 0)
    for i in 2:m
      q = d[i] - x - e[i-1]^2 / (iszero(q) ? eps(R) : q)
      cnt += q < 0
    end
    cnt
  end
  # Gershgorin bounds of the smallest eigenvalue
  lo = minimum(d[i] - (i > 1 ? abs(e[i-1]) : zero(R)) - (i < m ? abs(e[i]) : zero(R)) for i in 1:m)
  hi = d[1] + abs(e[1])
  while true
    mid = (lo + hi) / 2
    (mid == lo || mid == hi) && break
    below(mid) >= 1 ? (hi = mid) : (lo = mid)
  end
  # inverse iteration with a shift just below the eigenvalue: L − sI is positive definite, so the
  # elimination needs no pivoting
  s = lo - sqrt(eps(R)) * (1 + abs(lo))
  x = ones(R, m)
  for _ in 1:20
    dd = d .- s; b = copy(x)
    for i in 2:m
      w = e[i-1] / dd[i-1]
      dd[i] -= w * e[i-1]
      b[i] -= w * b[i-1]
    end
    b[m] /= dd[m]
    for i in m-1:-1:1
      b[i] = (b[i] - e[i] * b[i+1]) / dd[i]
    end
    b ./= sqrt(sum(abs2, b))
    b[1] < 0 && (b .= .-b)
    δ = maximum(abs, b .- x)
    x = b
    δ <= 4eps(R) && break
  end
  a = [x[k+1] * sqrt(2R(k) + R(1) / 2) for k in 0:m-1]
  # the coefficients decay faster than exponentially beyond degree ≈ c: those below the rounding
  # error of the sum are dropped (half of them in Float64; the window is evaluated ≈ 4(W + 3)·W
  # times per plan)
  amax = maximum(abs, a)
  a[1:something(findlast(v -> abs(v) > eps(R) * amax / 16, a), 1)]
end

# Σₖ a[k+1] P₂ₖ(x) by Clenshaw's recurrence on the three-term recurrence of Pₙ
function legendre_even(a::AbstractVector{R}, x::R) where {R}
  b1 = zero(R); b2 = zero(R)
  for n in 2(length(a) - 1):-1:0
    cn = iseven(n) ? a[n÷2+1] : zero(R)
    b1, b2 = cn + (2n + 1) * x * b1 / (n + 1) - (n + 1) * b2 / (n + 2), b1
  end
  b1
end

# The coefficients of (ψ₀ᶜ − ψ₀ᶜ(1))/(ψ₀ᶜ(0) − ψ₀ᶜ(1)), the window on x = 2z/W, normalized to 1 at
# the centre and 0 at the edge (the constant P₀ carries the edge value).
function prolate_window_coefficients(c, ::Type{R}) where {R}
  a = pswf_coefficients(c, R)
  a[1] -= legendre_even(a, one(R))
  a ./ legendre_even(a, zero(R))
end

# Coefficients per (c, precision): a plan in Float64 or Float32 fits in Float64, a plan in a wider
# type in that type (BigFloat also by its current precision).
const PROLATE_COEFFICIENTS = Dict{Tuple{Float64,DataType,Int},Any}()
const PROLATE_LOCK = ReentrantLock()
prolate_key(c, ::Type{R}) where {R} = (Float64(c), R, R === BigFloat ? precision(BigFloat) : 0)
function prolate_coefficients(c, ::Type{R}) where {R}
  lock(PROLATE_LOCK) do
    get!(() -> prolate_window_coefficients(c, R), PROLATE_COEFFICIENTS, prolate_key(c, R))
  end::Vector{R}
end

# The window as a function of z (grid units): the coefficients in Float64 at hand (computed
# without the cache: a plan needs them once, and the C library compiles no dictionary of untyped
# values), other precisions from the cache.
struct ProlateFunction
  W::Int
  c::Float64
  a::Vector{Float64}
end
ProlateFunction(W, c) = ProlateFunction(W, c, prolate_window_coefficients(c, Float64))
(f::ProlateFunction)(z::Float64) = (x = 2z / f.W; abs(x) < 1 ? legendre_even(f.a, x) : 0.0)
function (f::ProlateFunction)(z::R) where {R<:Real}
  x = 2z / f.W
  abs(x) < 1 ? legendre_even(prolate_coefficients(f.c, R), x) : zero(x)
end

window_function(::ProlateSpheroidal, W, c, e0) = ProlateFunction(W, c)

## Error estimates for the automatic choice of W and σ

# est_sup of the prolate window for W = 4…16 and the σ of the kernel table, with c by prolate_c,
# computed as for the kernel table (data/prolate_table.jl).
const PROLATE_TABLE = let lines = readlines(joinpath(@__DIR__, "..", "data", "prolate_table.csv"))[2:end]
  map(split.(lines, ",")) do v
    W = parse(Int, v[1]); σ = parse(Float64, v[2]); c = prolate_c(W, σ)
    KernelEntry(ProlateSpheroidal(), W, σ, c, NaN, parse(Float64, v[3]), amplification(ProlateSpheroidal(), W, σ, c, NaN))
  end
end

# Beyond the table (W = 17…40, explicit W or element types wider than Float64): the bound of the
# Kaiser–Bessel extension, which the prolate window stays below (see `extended_entry`).
function prolate_extended_entry(W, σ)
  c = prolate_c(W, σ)
  KernelEntry(ProlateSpheroidal(), W, Float64(σ), c, NaN, 80 * exp(-π * W * sqrt(1 - 1 / σ)),
              amplification(ProlateSpheroidal(), W, σ, c, NaN))
end
const PROLATE_EXTENDED = [prolate_extended_entry(W, σ) for σ in EXTENDED_σ for W in EXTENDED_W]

# The candidates of `kernel_candidates` for window = ProlateSpheroidal(), and for :auto: the table
# windows and the prolate of W ≤ 16 (beyond, only the Kaiser–Bessel extension: the prolate's
# estimate there is the same bound, not one of its own).
prolate_candidates(extend) = extend ? vcat(PROLATE_TABLE, PROLATE_EXTENDED) : PROLATE_TABLE
auto_candidates(extend) = extend ? vcat(KERNEL_TABLE, PROLATE_TABLE, EXTENDED_KERNELS) : vcat(KERNEL_TABLE, PROLATE_TABLE)

# A prolate entry for the user's σ: c by the rule for that σ, the estimate of the nearest σ
prolate_with_σ(e::KernelEntry, σ) = e.W in EXTENDED_W ? prolate_extended_entry(e.W, σ) :
  KernelEntry(e.window, e.W, Float64(σ), prolate_c(e.W, σ), NaN, e.est,
              amplification(e.window, e.W, σ, prolate_c(e.W, σ), NaN))
