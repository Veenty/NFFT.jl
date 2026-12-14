# Computes data/prolate_table.csv: est_sup of the prolate window (shape parameter by
# NFFT.prolate_c) for W = 4…16 and the σ of the kernel table, as for the kernel table: the error of
# a single mode ξ at a node with fractional grid offset t, through the package's own window
# polynomial (degree W + 3) and correction factor, maximised over 256 offsets and 513 modes of the
# kept band [0, 1/(2σ)] and refined around the largest samples. Run with
# `julia -t 4 --project data/prolate_table.jl` (≈ 10 s).
using NFFT, Printf

function est_sup(φ, W, σ; nt=256, nξ=512)
  K = NFFT.make_kernel(φ, W, Float64)
  quad = NFFT.window_quadrature(φ, W, Float64)
  err(t, ξ, w, ph) = abs(sum(w[i+1] * cispi(2ξ * (1 + i - W / 2 - t)) for i in 0:W-1) / ph - 1)
  ξs = range(0, 1 / (2σ), nξ + 1)
  φ̂ = [quad(ξ) for ξ in ξs]
  best = Tuple{Float64,Float64,Float64}[]      # (error, t, ξ): the largest over ξ per offset t
  for t in range(0, 1, nt + 1)[1:end-1]
    w = NFFT.weights(K, 2t - 1)
    e, j = findmax(j -> err(t, ξs[j], w, φ̂[j]), eachindex(ξs))
    push!(best, (e, t, ξs[j]))
  end
  e = maximum(first, best)
  # refined on a 41 × 41 grid around the 8 largest samples
  dt = 1 / nt; dξ = step(ξs)
  for (_, t0, ξ0) in sort(best; rev=true)[1:8]
    for t in range(t0 - dt, t0 + dt, 41), ξ in range(max(ξ0 - dξ, 0.0), min(ξ0 + dξ, 1 / (2σ)), 41)
      e = max(e, err(mod(t, 1.0), ξ, NFFT.weights(K, 2mod(t, 1.0) - 1), quad(ξ)))
    end
  end
  e
end

pts = [(W, σ) for W in 4:16 for σ in 1.20:0.05:2.50]
est = zeros(length(pts))
Threads.@threads :dynamic for i in eachindex(pts)
  W, σ = pts[i]
  est[i] = est_sup(NFFT.ProlateFunction(W, NFFT.prolate_c(W, σ)), W, σ)
end
open(joinpath(@__DIR__, "prolate_table.csv"), "w") do io
  println(io, "W,sigma,est_sup")
  for ((W, σ), e) in zip(pts, est)
    @printf(io, "%d,%s,%.4e\n", W, string(round(σ; digits=2)), e)
  end
end
