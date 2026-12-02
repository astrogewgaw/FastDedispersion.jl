"""Dispersion constant, in s MHz² pc⁻¹ cm³."""
const 𝓓 = 4.1488064239e3

"""Dispersion delay (in seconds) per unit DM between frequencies `fₕ` and `fₗ` (in MHz)."""
Δξperdm(fₕ, fₗ) = 𝓓 * (fₗ^-2 - fₕ^-2)

"""Dispersion delay (in seconds) at DM `dm` between frequencies `fₕ` and `fₗ` (in MHz)."""
delay(dm, fₕ, fₗ) = dm * Δξperdm(fₕ, fₗ)

"""
The fraction of the dispersion delay across `[f_lo, f_hi]` that lies between
`f_a` and `f_b`.
"""
cff(f_a, f_b, f_lo, f_hi) = (f_b^-2 - f_a^-2) / (f_lo^-2 - f_hi^-2)

# Child row selection, exactly as in the original recursive implementation.
# Kept as `(y * a) / b` (not `y * (a / b)`) so that results are bit-identical.
@inline childrow(y, ξc, ξ) = round(Int, y * ξc / ξ + 0.5)
