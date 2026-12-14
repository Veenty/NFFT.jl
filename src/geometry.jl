# Grid geometry. The oversampled grid of size Ñ carries a halo of (below, above) = halo(W) points
# per dimension, so the resampling never wraps indices: the padded grid has at least Ñ + W points,
# node l (0-based, periodic) sits at padded index l + fld(W, 2) + 1.

halo(W) = (fld(W, 2), cld(W, 2))

# Size of the padded grid of an NFFT core: Ñ + W per dimension, plus 4 unused points at the end of
# each dimension but the last whose length Ñ + W is a multiple of 8. The FFT passes along the
# other dimensions run over lines whose stride is a product of these lengths; with many factors of
# two in it, FFTW's ESTIMATE plans lose up to 2.9× through cache set conflicts (4 extra points
# leave 2² in the stride, so complex Float32 lines stay 32-byte aligned). The extra points lie
# behind the upper halo, are zeroed with the grid and never read.
padded_size(Ñ::NTuple{D,Int}, W) where {D} = ntuple(d -> (n = Ñ[d] + W; d < D && n % 8 == 0 ? n + 4 : n), Val(D))

# ⌈x⌉ as Int, also for types without a conversion to Int (|x| < 2^53)
ceil_int(x) = applicable(Int, x) ? ceil(Int, x) : Int(f64(ceil(x)))

# Float64 numbers whose sum is exactly x, each with at most 53 significant bits, so that their products
# with the grid size split into two Float64 without rounding (`gridsplit`). IEEE types: x itself;
# MultiFloats: its limbs (package extension); other types (Double64, Float128): peeled off by rounding
# to Float64 and subtracting, which is exact for binary types (the remainder fits in their mantissa).
# Four pieces carry 212 bits, beyond those of Double64 (106) and Float128 (113); zero pieces end them.
@inline pos_limbs(x::Base.IEEEFloat) = (Float64(x),)
@inline function pos_limbs(x)
  h1 = Float64(x); r1 = x - h1
  iszero(r1) && return (h1, 0.0, 0.0, 0.0)
  h2 = Float64(r1); r2 = r1 - h2
  iszero(r2) && return (h1, h2, 0.0, 0.0)
  h3 = Float64(r2)
  (h1, h2, h3, Float64(r2 - h3))
end

# Precision of the grid positions of nodes of type X in a plan of element type T: the wide type of
# both. Binning and support must use the same one.
posprec(::Type{X}, ::Type{T}) where {X,T} = wide(promote_type(X, wide(T)))

# Grid position x·Ñ of node x ∈ [−1, 1) on the periodic grid of Ñ points, as i + t with an integer
# i ∈ [0, Ñ) and t ∈ [0, 1) in precision R. Each Float64 piece h of x gives h·Ñ = p + e exactly
# (p = fl(h·Ñ), e by an fma); i comes from ⌊p⌋ of the leading piece and the sign of the remainder
# t = (p − ⌊p⌋) + e + …, which is summed in R; the shift of x < 0 by Ñ is on the integer i. So only t
# is rounded: i + t is off by at most eps(R)/2 grid points (measured against BigFloat for nodes of
# Float16, Float32, Float64, Double64, Float128 and MultiFloats' Float32x2, Float32x3, Float64x2,
# Ñ = 64 … 3·2^20, nodes just off integer positions included), independently of Ñ. Rounded once, the
# product x·Ñ (and x + 1 for x < 0) was off by up to 0.65·eps(R)·Ñ grid points, which shifts the phase
# of mode k by up to π·eps·|k| (2.0–2.2·eps·N per node measured at σ = 2.5 in Float64). Bit-identical to
# the single rounding where that was exact (Float16 and Float32 nodes; Float64 nodes from rand() with
# Ñ a power of two). The same time per node as before in Float64 and Float32 (0.8–1.0 ns with the
# support offset, Apple M4 Max), less for Double64 (13–22 instead of 32 ns), Float128 (68–77 instead
# of 91 ns) and Float32x2 (7 instead of 127 ns: no conversion through BigFloat).
# Binning and support must use this same function with the same R: a node just below an integer
# position must land in the tile that holds its support.
@inline function gridsplit(x, Ñ::Int, ::Type{R}) where {R}
  n = Float64(Ñ)
  l = pos_limbs(x)
  h = first(l)
  p = h * n
  f = floor(p)
  t = (R(p) - R(f)) + R(fma(h, n, -p))
  for h in Base.tail(l)
    iszero(h) && break
    q = h * n
    t = t + R(q) + R(fma(h, n, -q))
  end
  i = unsafe_trunc(Int, f)
  # |e| ≤ ulp(p)/2 < 1 (and the further pieces are smaller still): t ∈ (−1, 2) before this
  if t < 0
    t += one(R); i -= 1
  end
  if t >= one(R)     # also after t + 1 rounded up to 1
    t -= one(R); i += 1
  end
  i < 0 ? i + Ñ : (i >= Ñ ? i - Ñ : i), t
end

# Offset into the padded grid (index of support point 0 minus 1) and the position s = 2t − 1 of
# node x in its window pieces (t the fractional grid offset of u − W/2, u = x·Ñ), in one dimension.
# The first support node l0 lies in [1 − cld(W, 2), Ñ − fld(W, 2)].
@inline function support_offset(x, Ñ::Int, W, ::Type{T}) where {T}
  i, t = gridsplit(x, Ñ, posprec(typeof(x), T))
  if isodd(W)    # u − W/2 = (i − cld(W, 2)) + (t + 1/2) or (i − fld(W, 2)) + (t − 1/2)
    half = one(t) / 2
    if t < half
      t += half; i -= 1
    else
      t -= half
    end
  end
  i + 1, 2 * T(t) - one(T)
end

# Offset and window weights of node x in one dimension.
@inline function support(K::SymKernel{W,H,NE,NO,T}, x, Ñ::Int) where {W,H,NE,NO,T}
  off, s = support_offset(x, Ñ, W, T)
  off, weights(K, s)
end

# Kept modes −N÷2 … N−N÷2−1 sit in the two corners of the oversampled grid (1-based ranges).
keptranges(N, Ñ) = (1:N-N÷2, Ñ-N÷2+1:Ñ)

# Grid index (1-based, unpadded) of mode index i = 1…N (mode i − 1 − N÷2).
@inline gridindex(i, N, Ñ) = mod(i - 1 - N ÷ 2, Ñ) + 1
