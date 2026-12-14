# The window as W polynomial pieces of degree P in s = 2t − 1 ∈ [−1, 1], t the fractional grid
# offset of a node. The weight of support point i (0-based) is φ(1 + i − W/2 − t).

struct PolyKernel{W,P1,T}
  coeffs::NTuple{P1,SVector{W,T}}   # coeffs[k][i]: coefficient of s^(k-1) for support point i
end

# Least-squares fit at Chebyshev points; the monomial basis is well conditioned on [−1, 1]. Fitted
# in wide(T) (or its precomp_type), so that the kernel is accurate to the precision of T also beyond
# Float64.
PolyKernel(φ, W::Integer, P::Integer; T=Float64) = PolyKernel(φ, Val(W), Val(P), T)
function PolyKernel(φ, ::Val{W}, ::Val{P}, ::Type{T}) where {W,P,T}
  R = precomp_type(wide(T))
  C = with_precomp(wide(T)) do
    ns = 4P
    s = [cospi(R(2k - 1) / (2ns)) for k in 1:ns]
    V = [sk^k for sk in s, k in 0:P]
    B = [φ(1 + i - R(W) / 2 - (sk + 1) / 2) for sk in s, i in 0:W-1]
    least_squares!(V, B)
  end
  PolyKernel{W,P + 1,T}(ntuple(k -> SVector{W,T}(map(T, view(C, k, :))), Val(P + 1)))
end

# The least-squares solution X (n × m) of A X ≈ B for A (r × n, r ≥ n, full rank) by Householder QR;
# A and B are overwritten. In Julia rather than LAPACK, so that planning needs no BLAS library
# (the C library of NFFT.jl is shipped without one).
function least_squares!(A::Matrix{R}, B::Matrix{R}) where {R<:AbstractFloat}
  r, n = size(A)
  for j in 1:n
    α = sqrt(sum(abs2, view(A, j:r, j)))
    α = A[j, j] > 0 ? -α : α
    v = A[j:r, j]; v[1] -= α
    β = sum(abs2, v)
    for M in (A, B), c in (M === A ? (j:n) : axes(B, 2))
      t = 2 * sum(v[i] * M[j+i-1, c] for i in eachindex(v)) / β
      for i in eachindex(v)
        M[j+i-1, c] -= t * v[i]
      end
    end
  end
  X = B[1:n, :]
  for c in axes(X, 2), j in n:-1:1          # back substitution with R = triu(A[1:n, :])
    X[j, c] = (X[j, c] - sum(A[j, l] * X[l, c] for l in j+1:n; init=zero(R))) / A[j, j]
  end
  X
end

# The window kernel of the resampling (polynomial degree W+3, accurate to the window itself) and the
# correction factors 1/φ̂ of the modes −N÷2 … N−N÷2−1 per dimension.
# With W as a Val the type of the kernel is inferred.
make_kernel(φ, W::Integer, ::Type{T}) where {T} = make_kernel(φ, Val(W), T)
make_kernel(φ, ::Val{W}, ::Type{T}) where {W,T} = SymKernel(PolyKernel(φ, Val(W), Val(W + 3), T))
# φ::F: a function that is only passed on is otherwise not specialised on.
# Dimensions of the same size as the first (the common N × N × N) copy its factors.
function inv_kernel_ft(φ::F, W, N, Ñ, ::Type{T}, nthreads) where {F,T}
  inv1 = T.(1 ./ kernel_ft(φ, W, N[1], Ñ[1], wide(T); nthreads))
  ntuple(d -> d == 1 ? inv1 : (N[d], Ñ[d]) == (N[1], Ñ[1]) ? copy(inv1) :
                      T.(1 ./ kernel_ft(φ, W, N[d], Ñ[d], wide(T); nthreads)), length(N))
end

# The window is symmetric: piece W−1−i at s equals piece i at −s. With wᵢ(s) = Eᵢ(s²) + s·Oᵢ(s²)
# one Horner chain in s² over the first ⌈W/2⌉ pieces gives all weights (the even/odd evaluation of
# ducc); for odd W the middle piece maps onto itself and is kept once.
struct SymKernel{W,H,NE,NO,T}
  even::NTuple{NE,SVector{H,T}}
  odd::NTuple{NO,SVector{H,T}}
end
function SymKernel(K::PolyKernel{W,P1,T}) where {W,P1,T}
  H = cld(W, 2)
  even = ntuple(k -> SVector{H,T}(ntuple(i -> K.coeffs[2k-1][i], Val(H))), Val(cld(P1, 2)))
  odd = ntuple(k -> SVector{H,T}(ntuple(i -> K.coeffs[2k][i], Val(H))), Val(P1 ÷ 2))
  SymKernel{W,H,cld(P1, 2),P1 ÷ 2,T}(even, odd)
end

# The Horner chain is unrolled at compile time as a sequence of statements: with a runtime index
# into the coefficient tuple the compiler keeps the tuple in memory (up to 8× slower for W ≥ 10),
# and a nested fused broadcast falls back to a generic path for W ≥ 14.
@generated function weights(K::SymKernel{W,H,NE,NO,T}, s::T) where {W,H,NE,NO,T}
  esteps = [:(e = muladd.(e, z, ce[$k])) for k in NE-1:-1:1]
  osteps = [:(o = muladd.(o, z, co[$k])) for k in NO-1:-1:1]
  quote
    Base.@_inline_meta
    ce = K.even; co = K.odd
    z = s * s
    e = ce[$NE]
    o = co[$NO]
    $(esteps...)
    $(osteps...)
    so = s .* o
    lo = e .+ so
    hi = e .- so
    SVector{W,T}($([:(lo[$i]) for i in 1:H]...), $([:(hi[$i]) for i in (W - H):-1:1]...))
  end
end

# Nodes (increasing) and weights of the n-point Gauss–Legendre rule in precision R, by Newton's
# method on the Legendre polynomial P_n (no eigenvalue solver: planning needs no LAPACK).
# `init`: the nodes of a less precise rule to start from (fewer Newton steps); `tol`: the last Newton
# step, below which the nodes are accurate to about its square.
function gausslegendre(n, ::Type{R}=Float64; init=nothing, tol=4eps(R)) where {R}
  x = zeros(R, n); w = zeros(R, n)
  for i in 1:cld(n, 2)
    z = init === nothing ? cospi((i - R(0.25)) / (n + R(0.5))) : R(init[n+1-i])
    dp = zero(R)
    for _ in 1:100
      p0, p1 = one(R), z                      # P_{k-1}, P_k
      for k in 2:n
        p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
      end
      n == 1 && (p0, p1 = one(R), z)
      dp = n * (z * p1 - p0) / (z^2 - 1)
      dz = p1 / dp
      z -= dz
      abs(dz) <= tol && break
    end
    p0, p1 = one(R), z
    for k in 2:n
      p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
    end
    dp = n * (z * p1 - p0) / (z^2 - 1)
    x[i] = -z; x[n+1-i] = z
    w[i] = w[n+1-i] = 2 / ((1 - z^2) * dp^2)
  end
  x, w
end

# The Float64 rules for the quadrature of the window table (nq = 2W + 20 ≤ 52), computed once.
const GAUSS_LEGENDRE = [gausslegendre(n) for n in 1:64]
# Wider rules start from the Float64 nodes: fewer Newton steps (in BigFloat 2–3 instead of 5–6).
function gauss_legendre_rule(n, ::Type{R}=Float64) where {R}
  n <= length(GAUSS_LEGENDRE) || return gausslegendre(n, R)
  R === Float64 ? GAUSS_LEGENDRE[n] : gausslegendre(n, R; init=GAUSS_LEGENDRE[n][1])
end

# Quadrature nodes and Chebyshev points for φ̂ in precision R: 2W + 20 and 32 reach the rounding
# floor of Float64; a wider R needs more of both, in proportion to its digits.
digits_ratio(::Type{R}) where {R} = log(f64(eps(R))) / log(eps(Float64))
default_nq(W, ::Type{R}) where {R} = R === Float64 ? 2W + 20 : ceil(Int, (2W + 20) * digits_ratio(R))
default_nc(::Type{R}) where {R} = R === Float64 ? 32 : 32 * nextpow(2, ceil(Int, digits_ratio(R)))

# φ̂(ξ) = ∫ φ(z) cos(2πξz) dz for ξ = k/Ñ, k = −N÷2 … N−N÷2−1, in precision R. φ̂ is even and smooth
# on [0, 1/2], so it is computed by Gauss–Legendre quadrature at nc Chebyshev points and
# interpolated (Clenshaw) at the N modes; quadrature per mode costs O(N·nq) (130 ms for N = 2^18).
# In Float64, 32 points reach the rounding floor of the quadrature itself (≈ 1e-13 relative).
# The quadrature runs in precomp_type(R), the interpolation in R.
function kernel_ft(φ::F, W, N, Ñ, ::Type{R}=Float64; nq=default_nq(W, R), nc=default_nc(R),
                   nthreads=Threads.nthreads()) where {F,R}
  ks = -N÷2:N-N÷2-1
  kmax = max(N ÷ 2, N - N ÷ 2 - 1)
  N <= 4nc && return with_precomp(R) do
    P = precomp_type(R)
    quad = window_quadrature(φ, W, P; nq)
    R[quad(P(k) / Ñ) for k in ks]
  end
  ft = WindowFT(φ, W, R(kmax) / Ñ, R; nq, nc)
  even_modes(ft, identity, N, Ñ, R, nthreads)
end

# Correction factors accurate to a few eps(R) also where φ̂ is small. In R, the quadrature of φ̂
# and its Chebyshev interpolant are off by up to 6 resp. 22·eps(R)·A relative at the band edge
# (A = φ̂(0)/φ̂(ξmax), Kaiser–Bessel W = 4…16 against BigFloat): their terms are of the size of φ̂(0),
# and the rounding errors of those (cospi, the Chebyshev sums) stay. Here the quadrature runs in
# BigFloat and the interpolant is of log(φ̂/φ̂(0)), of size log A, evaluated in R with an exp per mode:
# off by at most 1.5·eps(R)·(1 + log A), ≤ 3·eps for A ≤ 9 and 12·eps for A ≈ 2000 (σ = 1.25), for
# Kaiser–Bessel and ES windows of W = 4…16 and N = 1…4099 against BigFloat. Only for the kernels
# whose rounding error would otherwise be a sizable part of the predicted error (`precise_ft`): the
# BigFloat precomputation takes ≈ 3 ms per distinct (N, Ñ) (W = 16, Apple M4 Max), against
# 0.1 ms for a whole small plan.
# The window of a plan: φ, and whether its correction factors are computed this way.
struct PlanWindow{F}
  φ::F
  precise::Bool
end
(p::PlanWindow)(z) = p.φ(z)

function kernel_ft(p::PlanWindow, W, N, Ñ, ::Type{R}=Float64; nq=default_nq(W, R), nc=default_nc(R),
                   nthreads=Threads.nthreads()) where {R}
  p.precise || return kernel_ft(p.φ, W, N, Ñ, R; nq, nc, nthreads)
  kmax = max(N ÷ 2, N - N ÷ 2 - 1)
  ξmax = R(kmax) / Ñ
  fc = setprecision(BigFloat, precomp_bits(R)) do
    P = BigFloat
    # nodes to ≈ 2^-200 (from the Float64 rule, Newton steps until one is below 2^-100)
    x, w = nq <= length(GAUSS_LEGENDRE) ? gausslegendre(nq, P; init=GAUSS_LEGENDRE[nq][1], tol=P(2)^-100) :
                                          gauss_legendre_rule(nq, P)
    # φ and cos are even: the nodes z ≥ 0 (z = 0 for odd nq, with half its weight)
    h = nq ÷ 2 + 1
    z = x[h:end] .* (P(W) / 2); wz = w[h:end] .* P(W) .* p.φ.(z)
    isodd(nq) && (wz[1] /= 2)
    quad(ξ) = sum(wz[i] * cospi(2ξ * z[i]) for i in eachindex(z))
    q0 = quad(zero(P))
    # Chebyshev coefficients of log(φ̂/φ̂(0)) on [0, ξmax]; cos(mθ) by the recurrence of T_m
    ct = [cospi((j - P(0.5)) / nc) for j in 1:nc]
    fv = [quad(P(ξmax) * (t + 1) / 2) for t in ct]
    all(>(0), fv) || return nothing           # a window whose φ̂ changes sign: the plain interpolant
    lv = log.(fv ./ q0)
    cs = zeros(P, nc); tm1 = ones(P, nc); tm = copy(ct)
    cs[1] = sum(lv) / nc
    for m in 1:nc-1
      cs[m+1] = 2 * sum(lv .* tm) / nc
      tm, tm1 = 2 .* ct .* tm .- tm1, tm
    end
    R(q0), R.(cs)
  end
  fc === nothing && return kernel_ft(p.φ, W, N, Ñ, R; nq, nc, nthreads)
  f0, c = fc
  kmax == 0 && return fill(f0, N)
  even_modes(WindowFT{R}(c, ξmax), y -> f0 * exp(y), N, Ñ, R, nthreads)
end

# g(ft(|k|/Ñ)) for the modes k = −N÷2 … N−N÷2−1: ft is even, so it is evaluated at |k| = 0 … kmax,
# four modes at a time (the Clenshaw recurrence is a chain of dependent FMAs, latency bound for a
# single mode).
function even_modes(ft, g::G, N, Ñ, ::Type{R}, nthreads) where {G,R}
  ks = -N÷2:N-N÷2-1
  kmax = max(N ÷ 2, N - N ÷ 2 - 1)
  N < 2^14 && (nthreads = 1)                # starting the tasks costs more than they save
  v = Vector{R}(undef, kmax + 1)
  @maybe_threads nthreads for r in chunks(0:kmax, nthreads)
    i = first(r)
    while i + 3 <= last(r)
      y = ft((R(i) / Ñ, R(i + 1) / Ñ, R(i + 2) / Ñ, R(i + 3) / Ñ))
      for j in 1:4
        v[i+j] = g(y[j])
      end
      i += 4
    end
    for a in i:last(r)
      v[a+1] = g(ft(R(a) / Ñ))
    end
  end
  out = Vector{R}(undef, N)
  @maybe_threads nthreads for r in chunks(eachindex(ks), nthreads)
    for i in r
      out[i] = v[abs(ks[i])+1]
    end
  end
  out
end

# ξ ↦ ∫ φ(z) cos(2πξz) dz by Gauss–Legendre quadrature with nq points in precision R
function window_quadrature(φ::F, W, ::Type{R}=Float64; nq=default_nq(W, R)) where {F,R}
  x, w = gauss_legendre_rule(nq, R)
  z = x .* (R(W) / 2); wz = w .* (R(W) / 2) .* φ.(z)
  ξ -> sum(wz[q] * cospi(2ξ * z[q]) for q in eachindex(z))
end

# φ̂ on [0, ξmax] as a Chebyshev interpolant of degree nc − 1 of the quadrature, its coefficients
# computed in precomp_type(R) and evaluated in R
struct WindowFT{R}
  c::Vector{R}
  ξmax::R
end
function WindowFT(φ::F, W, ξmax, ::Type{R}=Float64; nq=default_nq(W, R), nc=default_nc(R)) where {F,R}
  ξm = R(ξmax)
  c = with_precomp(R) do
    P = precomp_type(R)
    quad = window_quadrature(φ, W, P; nq)
    θ = [P(π) * (j - P(0.5)) / nc for j in 1:nc]
    fv = [quad(P(ξm) * (cos(t) + 1) / 2) for t in θ]
    c = [P(2) / nc * sum(fv[j] * cos(m * θ[j]) for j in 1:nc) for m in 0:nc-1]
    c[1] /= 2
    c
  end
  WindowFT{R}(R.(c), ξm)
end
function (ft::WindowFT{R})(ξ) where {R}
  c = ft.c
  y = 2ξ / ft.ξmax - 1
  b1 = zero(R); b2 = zero(R)
  for m in length(c):-1:2
    b1, b2 = muladd(2y, b1, -b2) + c[m], b1
  end
  muladd(y, b1, -b2) + c[1]
end
function (ft::WindowFT{R})(ξ::NTuple{L,R}) where {L,R}
  c = ft.c
  y = map(x -> 2x / ft.ξmax - 1, ξ)
  b1 = map(_ -> zero(R), ξ); b2 = b1
  for m in length(c):-1:2
    b1, b2 = map((y, b1, b2) -> muladd(2y, b1, -b2) + c[m], y, b1, b2), b1
  end
  map((y, b1, b2) -> muladd(y, b1, -b2) + c[1], y, b1, b2)
end
