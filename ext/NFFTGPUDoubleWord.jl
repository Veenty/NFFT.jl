# Resampling on GPUs for double-word element types (`NFFT.double_word(T)`: the unevaluated sum hi + lo
# of two floats F, such as MultiFloats' Float32x2 on Apple GPUs, which have no Float64) in 2D and 3D.
# Included by NFFTGPUExt.
#
# The kernels compute on the limbs. A sum of products is kept as (h, l): each product w·g as h·h plus
# its rounding error and the cross terms (`lprod`, three FMAs), h accumulated with an error-free
# two_sum whose error goes into l (`lacc`), normalized once per row. MultiFloats' operations normalize
# after every addition and multiplication: about 29 Float32 operations per multiply-add against 12. The
# window weights are evaluated the same way (`dw_weights`).
#
# Interpolation (`resample_dw_kernel!`): one work-item per node, as `resample_kernel!`, with loops
# instead of the W^D unrolled terms (unrolled, the register pressure made the 2D kernel 6× slower).
#
# Adjoint (`adjoint_dw!`): no atomic additions exist for these types. Bins of edge B ≥ W − 1 by the
# start of the support; the nodes are ordered by the color of their bin (the parities of its indices),
# then by bin and, in 3D, by the z start within the bin. Bins of one color have disjoint footprints
# (B + W − 1 ≤ 2B per dimension). Pass c takes the bins of color c: the first ≤ `sub_max` nodes of a bin
# (its first subproblem) accumulate in local memory and are added to the padded grid, which no other
# work-group of the pass touches; further subproblems of a bin with more nodes write their footprints
# to scratch, and `gather_dw_kernel!` adds them to the grid point by point. Within a work-group the
# work-item (rx, ry) owns the tile points x ≡ rx, y ≡ ry (mod W): it holds exactly one point of every
# node's support, so no two work-items add to the same point and the nodes need no barrier between
# them. In 3D the work-group sweeps the planes of its footprint, (B + W − 1)² points in local memory,
# with the nodes whose z support covers the plane. The window weights of a pass's nodes are computed
# once into a buffer (`dw_weights_kernel!`); the tile values are renormalized after every addition.

using KernelAbstractions.Extras: @unroll

isdw(::Type{T}) where {T} = NFFT.double_word(T) !== nothing
dw_type(::Type{T}) where {T} = NFFT.double_word(T)
@inline dwl(x) = NFFT.dw_limbs(x)
@inline dwv(::Type{T}, h, l) where {T} = NFFT.dw_value(T, h, l)

## limb arithmetic

@inline function two_sum(a, b)
  s = a + b; bb = s - a
  s, (a - (s - bb)) + (b - bb)
end
@inline fast_two_sum(a, b) = (s = a + b; (s, b - (s - a)))
# (wh + wl)(ah + al) as an unevaluated sum (ph, pe): pe holds the rounding error and the cross terms
@inline function lprod(wh, wl, ah, al)
  ph = wh * ah
  pe = fma(wh, ah, -ph); pe = fma(wh, al, pe); pe = fma(wl, ah, pe)
  ph, pe
end
@inline nprod(w, a) = (p = lprod(w[1], w[2], a[1], a[2]); fast_two_sum(p[1], p[2]))
# (h, l) += (wh + wl)(gh + gl), the low limb collecting errors (normalized by the caller)
@inline function lacc(h, l, wh, wl, gh, gl)
  ph, pe = lprod(wh, wl, gh, gl)
  s, er = two_sum(h, ph)
  s, l + (er + pe)
end
# e·z + c on (h, l) pairs
@inline function lmuladd(e, z, c)
  ph, pe = lprod(e[1], e[2], z[1], z[2])
  h, er = two_sum(ph, c[1])
  (h, er + pe + c[2])
end
# (h, l) + (ph, pe), normalized
@inline dw_add(h, l, ph, pe) = (s = two_sum(h, ph); fast_two_sum(s[1], l + (s[2] + pe)))

## window weights on limbs (the Horner chains of NFFT.weights, unrolled through the coefficient tuples)

@inline _chain(e, cs::Tuple{}, z) = e
@inline _chain(e, cs::Tuple, z) = _chain(map((ei, ci) -> lmuladd(ei, z, ci), e, last(cs)), Base.front(cs), z)
@inline chain(cs::Tuple, z) = _chain(last(cs), Base.front(cs), z)
@inline limbs_of(v) = map(dwl, Tuple(v))
# the W weights at s as normalized (hi, lo) pairs
@inline function dw_weights(K::NFFT.SymKernel{W,H,NE,NO,T}, s::T) where {W,H,NE,NO,T}
  sh, sl = dwl(s)
  zh = sh * sh; ze = fma(sh, sh, -zh); ze = fma(2 * sh, sl, ze)
  z = fast_two_sum(zh, ze)
  e = chain(map(limbs_of, K.even), z)
  o = chain(map(limbs_of, K.odd), z)
  so = map(oi -> lprod(sh, sl, oi[1], oi[2]), o)
  lo = map((ei, si) -> (h = two_sum(ei[1], si[1]); fast_two_sum(h[1], h[2] + ei[2] + si[2])), e, so)
  hi = map((ei, si) -> (h = two_sum(ei[1], -si[1]); fast_two_sum(h[1], h[2] + ei[2] - si[2])), e, so)
  (ntuple(i -> lo[i], Val(H))..., ntuple(i -> hi[W-H+1-i], Val(W - H))...)
end

## interpolation

# Σ w1 × grid values of the row starting after index b (0-based, Int32) of the grid after o, as
# (re h, re l, im h, im l), normalized
@inline function dw_row(g, o, b, w1, ::Val{W}, ::Type{G}) where {W,G}
  F = typeof(w1[1][1])
  rh = zero(F); rl = zero(F); ih = zero(F); il = zero(F)
  @unroll for t in 1:W
    c = @inbounds g[o+Int(b+Int32(t))]
    wh, wl = w1[t]
    gh, gl = dwl(real(c)); rh, rl = lacc(rh, rl, wh, wl, gh, gl)
    if G <: Complex
      gh, gl = dwl(imag(c)); ih, il = lacc(ih, il, wh, wl, gh, gl)
    end
  end
  rh, rl = fast_two_sum(rh, rl); ih, il = fast_two_sum(ih, il)
  rh, rl, ih, il
end

# w[k] for a runtime k (1-based) as a chain of selects: indexing a tuple at run time puts it in memory
@inline pick(w::Tuple, k) = _pick(Base.tail(w), k, Int32(2), w[1])
@inline _pick(w::Tuple{}, k, i, acc) = acc
@inline _pick(w::Tuple, k, i, acc) = _pick(Base.tail(w), k, i + Int32(1), ifelse(k == i, first(w), acc))

# One work-item per node and transform (ndrange (J, L)): the rows along dimension 1 (unrolled) weighted
# by dimension 2 in a loop; in 3D a loop over dimension 3, whose weights (NFFT.weights) are indexed at run
# time. The register use is close to a cliff on Apple GPUs (M4 Max, Float32x2, W = 11): with dimension 2
# unrolled as well, small changes elsewhere (the batch index, real and complex grids in one kernel) made
# the 2D kernel 3–5× slower; the limb weights of a third dimension made the 3D kernel 6× slower.
@kernel function resample_dw_kernel!(out, @Const(g), K, @Const(offs), @Const(ss), @Const(perm), L1, str, ng,
                                     ::Val{D}, ::Val{W}, ::Type{T}, ::Type{F}) where {D,W,T,F}
  q, l = @index(Global, NTuple)
  G = eltype(g)
  w1 = dw_weights(K, @inbounds ss[1, q]); w2 = dw_weights(K, @inbounds ss[2, q])
  # Int32 index arithmetic: with 64-bit indices the kernel took 2.9× the time (M4 Max, 2D)
  base = sum(ntuple(d -> @inbounds(offs[d, q]) * str[d], Val(D)))
  o = (l - 1) * ng
  sh = zero(F); sl = zero(F); th = zero(F); tl = zero(F)
  if D == 2
    for i in Int32(1):Int32(W)
      rh, rl, ih, il = dw_row(g, o, base + (i - Int32(1)) * str[2], w1, Val(W), G)
      wh, wl = pick(w2, i)
      sh, sl = lacc(sh, sl, wh, wl, rh, rl)
      G <: Complex && ((th, tl) = lacc(th, tl, wh, wl, ih, il))
    end
  else
    w3 = NFFT.weights(K, @inbounds ss[3, q])
    for k in Int32(1):Int32(W)
      ah = zero(F); al = zero(F); bh = zero(F); bl = zero(F)
      @unroll for i in 1:W
        rh, rl, ih, il = dw_row(g, o, base + Int32(i - 1) * str[2] + (k - Int32(1)) * str[3], w1, Val(W), G)
        wh, wl = w2[i]
        ah, al = lacc(ah, al, wh, wl, rh, rl)
        G <: Complex && ((bh, bl) = lacc(bh, bl, wh, wl, ih, il))
      end
      ah, al = fast_two_sum(ah, al); bh, bl = fast_two_sum(bh, bl)
      wh, wl = dwl(@inbounds w3[k])
      sh, sl = lacc(sh, sl, wh, wl, ah, al)
      G <: Complex && ((th, tl) = lacc(th, tl, wh, wl, bh, bl))
    end
  end
  sh, sl = fast_two_sum(sh, sl); th, tl = fast_two_sum(th, tl)
  a, b = batch(l, L1)
  @inbounds out[a, perm[q], b] = G <: Complex ? complex(dwv(T, sh, sl), dwv(T, th, tl)) : dwv(T, sh, sl)
end

resample_dw!(backend, nd, vals, gp, L1, ::Val{D}) where {D} =
  length(nd.perm) == 0 || resample_dw_kernel!(backend, (WORKGROUP, 1))(vals, vec(gp), nd.kernel, nd.offs, nd.ss, nd.perm, L1,
    strides_of(map(Int32, size(gp)[1:D]), Val(D)), prod(size(gp)[1:D]), Val(D), Val(nd.W), real(eltype(gp)),
    dw_type(real(eltype(gp))); ndrange=(length(nd.perm), size(gp, D + 1)))

## adjoint

const DW_WORKGROUP = 128     # ≥ W² for W ≤ 11; wider windows loop over the residues
const DW_CHUNK = 16          # nodes staged per iteration
dw_edge(W) = max(16, W - 1)
# Subproblems: at most clamp(J/256, DW_SUB_MIN, DW_SUB_MAX) nodes, so that clustered nodes still give
# enough work-groups; the extra subproblems of a bin go through scratch, at most DW_SCRATCH bytes at a
# time. In 3D a work-group takes one plane of its subproblem's footprint (the planes are disjoint, so this
# needs no scratch): on an M4 Max (Float32x2, 64³ modes, 10⁶ uniform nodes) 25.6 ms with one work-group
# per subproblem, 17.7 with ~16 planes each, 16.4 with one plane.
const DW_SUB_MAX = (2 => 1024, 3 => 2048)
# whether the local arrays of adjoint_dw_kernel! (complex grids) fit into LOCAL_BYTES; else the owned tiles
function dw_fits(W, ::Type{T}) where {T}
  f = sizeof(dw_type(T)); e = dw_edge(W) + W - 1
  e^2 * 4f + DW_CHUNK * W * 6f + DW_CHUNK * (4f + 16) <= LOCAL_BYTES
end
const DW_SUB_MIN = 128
const DW_SCRATCH = 1 << 27

struct DWBins{D,P}
  B::NTuple{D,Int}
  nb::NTuple{D,Int}
  pass::Vector{NTuple{4,Int}}  # per color: first node, node count, first subproblem, subproblem count
  nfirst::Int                  # subproblems 1:nfirst are the first of their bins, the others extra
  xnode::Vector{Int}           # first node of each extra subproblem, and the end
  sstart::P                    # subproblems: first node, node count, bin (linear, 1-based)
  scount::P
  sbin::P
  zptr::P                      # 3D: per subproblem B[3] + 1 offsets of its nodes by z start; else unused
  xfirst::P                    # per bin: its first extra subproblem (index among the extras) and count
  xcount::P
  wlen::Int                    # nodes of the largest pass
end

# Offsets, fractional positions, permutation and DWBins of the nodes k (CPU) for the padded grid P.
# Node order: the first subproblems of the bins of color 0, of color 1, …, then the extra subproblems;
# within a subproblem by z start (3D).
function dw_bins(storage, k, Ñ::NTuple{D,Int}, P::NTuple{D,Int}, W, ::Type{T}) where {D,T}
  J = size(k, 2)
  e = dw_edge(W)
  B = ntuple(_ -> e, D)
  nb = cld.(P, B)
  nbin = prod(nb)
  bstr = col_strides(nb)
  offs = Matrix{Int32}(undef, D, J); ss = Matrix{T}(undef, D, J)
  key = Vector{Int}(undef, J)
  Threads.@threads for j in 1:J
    t = 0; c = 0
    for d in 1:D
      o, x = NFFT.support_offset(k[d, j], Ñ[d], W, T)
      offs[d, j] = o; ss[d, j] = x
      bd = o ÷ B[d]
      t += bd * bstr[d]; c += (bd % 2) << (d - 1)
    end
    key[j] = (c * nbin + t) * B[D] + (D == 3 ? offs[3, j] % B[3] : 0)
  end
  order = sortperm(key)
  ck = key[order] .÷ B[D]                     # c·nbin + t
  sub_max = clamp(cld(J, 256), DW_SUB_MIN, Dict(DW_SUB_MAX)[D])
  # subproblems as ranges of `order`: (color, bin, first, last)
  firsts = Tuple{Int,Int,Int,Int}[]; extras = Tuple{Int,Int,Int,Int}[]
  i = 1
  while i <= J
    j = i
    while j < J && ck[j+1] == ck[i]
      j += 1
    end
    c, t = divrem(ck[i], nbin)
    if j - i + 1 <= sub_max
      push!(firsts, (c, t, i, j))
    else
      # a bin that splits: a short first subproblem (the passes wait for their longest work-group,
      # 0.5 ms for 1024 nodes in 2D on an M4 Max), the rest in parallel
      push!(firsts, (c, t, i, i + DW_SUB_MIN - 1))
      for q in i+DW_SUB_MIN:sub_max:j
        push!(extras, (c, t, q, min(q + sub_max - 1, j)))
      end
    end
    i = j + 1
  end
  subs = [firsts; extras]
  perm = reduce(vcat, [order[a:b] for (_, _, a, b) in subs]; init=Int[])
  offs = offs[:, perm]; ss = ss[:, perm]
  sstart = Int32[]; scount = Int32[]; sbin = Int32[]; zptr = Int32[]
  q = 1
  for (_, t, a, b) in subs
    n = b - a + 1
    push!(sstart, q); push!(scount, n); push!(sbin, t + 1)
    if D == 3
      zl = sort(offs[3, q:q+n-1] .% B[3])
      append!(zptr, Int32.(searchsortedfirst.(Ref(zl), 0:B[3]) .- 1))
    end
    q += n
  end
  isempty(zptr) && push!(zptr, 0)
  pass = NTuple{4,Int}[]; wlen = 0
  for c in 0:2^D-1
    r = findall(f -> f[1] == c, firsts)
    n0 = isempty(r) ? 1 : sstart[first(r)]
    nn = isempty(r) ? 0 : sum(scount[r])
    push!(pass, (n0, nn, isempty(r) ? 1 : first(r), length(r)))
    wlen = max(wlen, nn)
  end
  nfirst = length(firsts)
  xnode = [Int.(sstart[nfirst+1:end]); J + 1]
  xfirst = zeros(Int32, nbin); xcount = zeros(Int32, nbin)
  for (x, (_, t, _, _)) in enumerate(extras)
    xcount[t+1] == 0 && (xfirst[t+1] = x)
    xcount[t+1] += 1
  end
  db = DWBins{D,typeof(storage(Int32[]))}(B, nb, pass, nfirst, xnode, storage(sstart), storage(scount), storage(sbin),
                                          storage(zptr), storage(xfirst), storage(xcount), wlen)
  offs, ss, Int32.(perm), db
end

# The window weights of the nodes q0 … q0 + nn − 1, all dimensions, as (hi, lo): weight t of node q in
# dimension d at wbuf[((d − 1)·W + t − 1)·nn + q − q0 + 1], so that consecutive work-items (nodes) write
# consecutive entries (node-major, the kernel took 7× the time on an M4 Max).
@kernel function dw_weights_kernel!(wbuf, K, @Const(ss), q0, nn, ::Val{D}, ::Val{W}) where {D,W}
  i = @index(Global, Linear)
  d = (i - 1) ÷ nn + 1; n = (i - 1) % nn
  ws = dw_weights(K, @inbounds ss[d, q0+n])
  for t in 1:W
    @inbounds wbuf[((d-1)*W+t-1)*nn+n+1] = ws[t]
  end
end
dw_weights!(backend, wbuf, nd, q0, n, ::Val{D}) where {D} =
  n > 0 && dw_weights_kernel!(backend, WORKGROUP)(wbuf, nd.kernel, nd.ss, q0, n, Val(D), Val(nd.W); ndrange=n * D)

# Work-group g: subproblem s0 + g ÷ nsl + 1, plane slice g % nsl of nsl (3D), batch l. Subproblems up to
# nfirst add their footprint to the padded grid gp, the others write it to scratch slot s − x0. wbuf holds
# the weights of the nn nodes from q0. NV limbs per tile point: (re h, re l, im h, im l), or (h, l) for real
# grids. See the top of the file.
@kernel function adjoint_dw_kernel!(gp, scr, @Const(wbuf), @Const(offs), @Const(perm), @Const(vals),
                                    @Const(sstart), @Const(scount), @Const(sbin), @Const(zptr),
                                    s0, nsl, nfirst, x0, q0, nn, nb, L1, l, ::Val{D}, ::Val{W}, ::Val{B}, ::Val{BZ},
                                    ::Val{NV}, ::Val{S}, ::Type{T}, ::Type{F}) where {D,W,B,BZ,NV,S,T,F}
  g = Int32(@index(Group, Linear)) - Int32(1)
  s = s0 + g ÷ nsl + Int32(1); sl = g % nsl
  li = Int32(@index(Local, Linear)) - Int32(1)
  C = DW_CHUNK
  gs = Int32(DW_WORKGROUP)
  E = Int32(B + W - 1); EZ = Int32(D == 3 ? BZ + W - 1 : 1)
  # sizes: @localmem is hoisted above the local variables
  tile = @localmem NTuple{NV,F} (S,)
  w1v = @localmem NTuple{2,F} (DW_CHUNK * W,)
  av = @localmem NTuple{NV,F} (DW_CHUNK * W,)
  uv = @localmem NTuple{NV,F} (DW_CHUNK,)
  rb = @localmem NTuple{4,Int32} (DW_CHUNK,)   # b1, b2 (tile offsets of the support), b1 mod W, b2 mod W
  z0 = ntuple(_ -> zero(F), Val(NV))
  i = li
  while i < Int32(S)
    @inbounds tile[i+1] = z0
    i += gs
  end
  qs = @inbounds sstart[s]; cnt = @inbounds scount[s]
  bc = cart0(UInt32(@inbounds(sbin[s]) - Int32(1)), nb)
  o = (bc[1] * Int32(B), bc[2] * Int32(B), D == 3 ? bc[D] * Int32(BZ) : Int32(0))
  a0, b0 = batch(l, L1)
  P = size(gp)
  zb = (s - Int32(1)) * Int32(BZ + 1)
  za = (sl * EZ) ÷ nsl; ze = ((sl + Int32(1)) * EZ) ÷ nsl
  zl = za
  while zl < ze
    # the nodes whose z support covers plane zl: z start max(0, zl − W + 1) … min(BZ − 1, zl)
    if D == 3
      p0 = qs + @inbounds(zptr[zb+max(Int32(0), zl - Int32(W - 1))+Int32(1)])
      p1 = qs + @inbounds(zptr[zb+min(Int32(BZ - 1), zl)+Int32(2)])
    else
      p0 = qs; p1 = qs + cnt
    end
    qc = p0
    while qc < p1
      m = min(Int32(C), p1 - qc)
      @synchronize
      # per node: u = w3(zl − z start)·v (3D) or v, and the tile offsets of its support
      a = li
      while a < m
        q = qc + a
        v = @inbounds vals[a0, perm[q], b0]
        vr = dwl(real(v)); vi = NV == 2 ? vr : dwl(imag(v))
        if D == 3
          t = zl - (@inbounds(offs[3, q]) - o[3])
          w3 = @inbounds wbuf[(2*W+t)*nn+(q-q0)+1]
          ur = nprod(w3, vr); ui = nprod(w3, vi)
        else
          ur = vr; ui = vi
        end
        @inbounds uv[a+1] = NV == 4 ? (ur[1], ur[2], ui[1], ui[2]) : (ur[1], ur[2])
        b1 = @inbounds(offs[1, q]) - o[1]; b2 = @inbounds(offs[2, q]) - o[2]
        @inbounds rb[a+1] = (b1, b2, b1 % Int32(W), b2 % Int32(W))
        a += gs
      end
      @synchronize
      # per (node, y): w1[y] and w2[y]·u
      a = li
      while a < Int32(W) * m
        c = a ÷ Int32(W); y = a - c * Int32(W)
        q = qc + c
        @inbounds w1v[a+1] = wbuf[y*nn+(q-q0)+1]
        w = @inbounds wbuf[(W+y)*nn+(q-q0)+1]
        u = @inbounds uv[c+1]
        t1 = nprod(w, (u[1], u[2]))
        @inbounds av[a+1] = NV == 4 ? (t1[1], t1[2], nprod(w, (u[3], u[4]))...) : t1
        a += gs
      end
      @synchronize
      # taps: work-item r owns the tile points ≡ (r mod W, r ÷ W) mod W; W² of them
      r = li
      while r < Int32(W * W)
        rx = r % Int32(W); ry = r ÷ Int32(W)
        c = Int32(0)
        while c < m
          b1, b2, m1, m2 = @inbounds rb[c+1]
          x = rx - m1; x += Int32(W) * (x < Int32(0))
          y = ry - m2; y += Int32(W) * (y < Int32(0))
          j = b1 + x + (b2 + y) * E + Int32(1)
          wh, wl = @inbounds w1v[c*Int32(W)+x+Int32(1)]
          ak = @inbounds av[c*Int32(W)+y+Int32(1)]
          tv = @inbounds tile[j]
          ph, pe = lprod(wh, wl, ak[1], ak[2])
          h1, l1 = dw_add(tv[1], tv[2], ph, pe)
          if NV == 4
            qh, qe = lprod(wh, wl, ak[3], ak[4])
            h2, l2 = dw_add(tv[3], tv[4], qh, qe)
            @inbounds tile[j] = (h1, l1, h2, l2)
          else
            @inbounds tile[j] = (h1, l1)
          end
          c += Int32(1)
        end
        r += gs
      end
      qc += Int32(C)
    end
    @synchronize
    # plane zl of the footprint: into the padded grid (first subproblem of its bin) or into scratch
    i = li
    while i < Int32(S)
      tv = @inbounds tile[i+1]
      if s <= nfirst
        x = i % E; y = i ÷ E
        gx = o[1] + x; gy = o[2] + y; gz = o[3] + zl
        if gx < P[1] && gy < P[2] && (D == 2 || gz < P[3])
          gi = D == 3 ? (Int(gx) + 1, Int(gy) + 1, Int(gz) + 1, l) : (Int(gx) + 1, Int(gy) + 1, l)
          @inbounds gp[gi...] = dw_grid_add(gp[gi...], tv, T)
        end
      else
        @inbounds scr[((Int(s-x0)-1)*Int(EZ)+Int(zl))*S+Int(i)+1] = tv
      end
      @inbounds tile[i+1] = z0
      i += gs
    end
    zl += Int32(1)
  end
end

# a grid value plus the limbs tv (normalized)
@inline function dw_grid_add(g, tv, ::Type{T}) where {T}
  rh, rl = dwl(real(g))
  h1, l1 = dw_add(rh, rl, tv[1], tv[2])
  length(tv) == 2 && return dwv(T, h1, l1)
  ih, il = dwl(imag(g))
  h2, l2 = dw_add(ih, il, tv[3], tv[4])
  complex(dwv(T, h1, l1), dwv(T, h2, l2))
end
@inline dw_tv_add(tv, u) = length(tv) == 2 ? dw_add(tv[1], tv[2], u[1], u[2]) :
                                             (dw_add(tv[1], tv[2], u[1], u[2])..., dw_add(tv[3], tv[4], u[3], u[4])...)

# Each padded point adds the scratch footprints of the extra subproblems x1 … x2 (indices among the
# extras; slot x − x1 + 1) of the bins whose footprint covers it: per dimension the bin of the point
# and the one before.
@kernel function gather_dw_kernel!(gp, @Const(scr), @Const(xfirst), @Const(xcount), x1, x2, nb, l,
                                   ::Val{D}, ::Val{W}, ::Val{B}, ::Val{BZ}, ::Val{NV}, ::Type{T}, ::Type{F}) where {D,W,B,BZ,NV,T,F}
  I = @index(Global, Cartesian)
  E = Int32(B + W - 1); EZ = Int32(D == 3 ? BZ + W - 1 : 1)
  S = (B + W - 1)^2
  px = Int32(I[1]) - Int32(1); py = Int32(I[2]) - Int32(1); pz = D == 3 ? Int32(I[3]) - Int32(1) : Int32(0)
  tv = ntuple(_ -> zero(F), Val(NV))
  hit = false
  for kz in Int32(0):Int32(D == 3 ? 1 : 0), ky in Int32(0):Int32(1), kx in Int32(0):Int32(1)
    cx = px ÷ Int32(B) - kx; cy = py ÷ Int32(B) - ky; cz = D == 3 ? pz ÷ Int32(BZ) - kz : Int32(0)
    lx = px - cx * Int32(B); ly = py - cy * Int32(B); lz = pz - cz * Int32(BZ)
    if cx >= 0 && cy >= 0 && cz >= 0 && cx < nb[1] && cy < nb[2] && (D == 2 || cz < nb[D]) && lx < E && ly < E && lz < EZ
      t = Int(cx + cy * nb[1] + (D == 3 ? cz * nb[1] * nb[2] : Int32(0))) + 1
      f = @inbounds xfirst[t]; n = @inbounds xcount[t]
      for x in max(f, x1):min(f + n - Int32(1), x2)
        u = @inbounds scr[((Int(x-x1))*Int(EZ)+Int(lz))*S+Int(lx+ly*E)+1]
        tv = dw_tv_add(tv, u); hit = true
      end
    end
  end
  if hit
    gi = (Tuple(I)[1:D]..., l)
    @inbounds gp[gi...] = dw_grid_add(gp[gi...], tv, T)
  end
end

# padded grids gp (all points written) from the values (L1, J, L3)
function adjoint_dw!(backend, nd, gp, vals, L1, ::Val{D}) where {D}
  db = nd.tiles
  T = real(eltype(gp)); F = dw_type(T); W = nd.W
  NV = eltype(gp) <: Complex ? 4 : 2
  B = db.B[1]; BZ = db.B[D]
  EZ = D == 3 ? BZ + W - 1 : 1
  S = (B + W - 1)^2
  nb = map(Int32, db.nb)
  nx = length(db.xnode) - 1
  cap = max(1, DW_SCRATCH ÷ (EZ * S * NV * sizeof(F)))            # extra subproblems per batch
  xb = [(a, min(a + cap - 1, nx)) for a in 1:cap:nx]
  wlen = max(db.wlen, maximum(((a, b),) -> db.xnode[b+1] - db.xnode[a], xb; init=0))
  fill!(gp, 0)
  wbuf = KA.allocate(backend, NTuple{2,F}, max(1, wlen * D * W))
  scr = KA.allocate(backend, NTuple{NV,F}, nx == 0 ? 1 : min(cap, nx) * EZ * S)
  run(s0, ns, q0, nn, x0, ls=1:size(gp, D + 1)) = (nsl = EZ;
    for l in ls
      adjoint_dw_kernel!(backend, DW_WORKGROUP)(gp, scr, wbuf, nd.offs, nd.perm, vals, db.sstart, db.scount, db.sbin,
        db.zptr, Int32(s0 - 1), Int32(nsl), Int32(db.nfirst), Int32(x0), Int32(q0), Int32(nn), nb, L1, l, Val(D), Val(W), Val(B),
        Val(BZ), Val(NV), Val(S), T, F; ndrange=ns * nsl * DW_WORKGROUP)
    end)
  for (n0, nn, s0, ns) in db.pass
    ns == 0 && continue
    dw_weights!(backend, wbuf, nd, n0, nn, Val(D))
    run(s0, ns, n0, nn, 0)
  end
  for (a, b) in xb
    q0 = db.xnode[a]
    nn = db.xnode[b+1] - q0
    dw_weights!(backend, wbuf, nd, q0, nn, Val(D))
    # one transform of the batch at a time: the scratch holds the extra subproblems of one
    for l in 1:size(gp, D + 1)
      run(db.nfirst + a, b - a + 1, q0, nn, db.nfirst + a - 1, l:l)
      gather_dw_kernel!(backend, D == 3 ? (8, 8, 4) : (16, 16))(gp, scr, db.xfirst, db.xcount, Int32(a), Int32(b), nb, l,
        Val(D), Val(W), Val(B), Val(BZ), Val(NV), T, F; ndrange=size(gp)[1:D])
    end
  end
  gp
end
