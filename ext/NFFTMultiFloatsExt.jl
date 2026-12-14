module NFFTMultiFloatsExt

# MultiFloats' two-limb types as double-word element types (see `NFFT.double_word`): the GPU resampling
# computes on their limbs.

using NFFT, MultiFloats

NFFT.double_word(::Type{MultiFloat{F,2}}) where {F<:Union{Float32,Float64}} = F
@inline NFFT.dw_limbs(x::MultiFloat{F,2}) where {F} = x._limbs
@inline NFFT.dw_value(::Type{MultiFloat{F,2}}, h::F, l::F) where {F} = MultiFloat{F,2}((h, l))

# The same trait for FFTL's GPU FFTs, whose butterflies then compute on the limbs (Float32x2 FFTs on
# Metal 0.54–0.84× the time). FFTL versions without the trait keep their MultiFloats arithmetic.
const FFTL = NFFT.FFTL
if isdefined(FFTL, :double_word)
  FFTL.double_word(::Type{MultiFloat{F,2}}) where {F<:Union{Float32,Float64}} = F
  @inline FFTL.dw_limbs(x::MultiFloat{F,2}) where {F} = x._limbs
  @inline FFTL.dw_value(::Type{MultiFloat{F,2}}, h::F, l::F) where {F} = MultiFloat{F,2}((h, l))
end

# The limbs sum exactly to the value and have at most 53 bits each: the pieces of the exact grid
# positions (`NFFT.gridsplit`); MultiFloats has no conversion of Float32x2 to Float64.
@inline NFFT.pos_limbs(x::MultiFloat{F}) where {F<:Union{Float32,Float64}} = map(Float64, x._limbs)

# MultiFloats has exp, log and sqrt but no cospi, cos or sinh of its own (only through its global
# switch `use_bigfloat_transcendentals()`): the precomputation of plans whose wide type is a MultiFloat
# (Float32x3, Float64x2, …; Float32x2 computes in Float64) evaluates them in BigFloat.
NFFT.precomp_type(::Type{<:MultiFloat}) = BigFloat

end
