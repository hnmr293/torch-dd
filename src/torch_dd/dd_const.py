"""Double-double constants as exact (hi, lo) float pairs.

Generated with mpmath at 300-bit precision (hi = round(v), lo = round(v -
hi), both stored as exact hex literals) and re-verified against mpmath in
the test suite, so a transcription error cannot survive CI.
"""

_f = float.fromhex

LN2 = (_f('0x1.62e42fefa39efp-1'), _f('0x1.abc9e3b39803fp-56'))
TWO_PI = (_f('0x1.921fb54442d18p+2'), _f('0x1.1a62633145c07p-52'))
PI_OVER_2 = (_f('0x1.921fb54442d18p+0'), _f('0x1.1a62633145c07p-54'))
PI_OVER_16 = (_f('0x1.921fb54442d18p-3'), _f('0x1.1a62633145c07p-57'))
INV_TWO_PI = (_f('0x1.45f306dc9c883p-3'), _f('-0x1.6b01ec5417056p-57'))

# sin(k*pi/16) and cos(k*pi/16) for k = 0..4.
SIN_PI16 = [
    (_f('0x0.0p+0'), _f('0x0.0p+0')),
    (_f('0x1.8f8b83c69a60bp-3'), _f('-0x1.26d19b9ff8d82p-57')),
    (_f('0x1.87de2a6aea963p-2'), _f('-0x1.72cedd3d5a610p-57')),
    (_f('0x1.1c73b39ae68c8p-1'), _f('0x1.b25dd267f6600p-55')),
    (_f('0x1.6a09e667f3bcdp-1'), _f('-0x1.bdd3413b26456p-55')),
]
COS_PI16 = [
    (_f('0x1.0000000000000p+0'), _f('0x0.0p+0')),
    (_f('0x1.f6297cff75cb0p-1'), _f('0x1.562172a361fd3p-56')),
    (_f('0x1.d906bcf328d46p-1'), _f('0x1.457e610231ac2p-56')),
    (_f('0x1.a9b66290ea1a3p-1'), _f('0x1.9f630e8b6dac8p-60')),
    (_f('0x1.6a09e667f3bcdp-1'), _f('-0x1.bdd3413b26456p-55')),
]

# 1/i! for i = 0..20.
INV_FACT = [
    (_f('0x1.0000000000000p+0'), _f('0x0.0p+0')),
    (_f('0x1.0000000000000p+0'), _f('0x0.0p+0')),
    (_f('0x1.0000000000000p-1'), _f('0x0.0p+0')),
    (_f('0x1.5555555555555p-3'), _f('0x1.5555555555555p-57')),
    (_f('0x1.5555555555555p-5'), _f('0x1.5555555555555p-59')),
    (_f('0x1.1111111111111p-7'), _f('0x1.1111111111111p-63')),
    (_f('0x1.6c16c16c16c17p-10'), _f('-0x1.f49f49f49f49fp-65')),
    (_f('0x1.a01a01a01a01ap-13'), _f('0x1.a01a01a01a01ap-73')),
    (_f('0x1.a01a01a01a01ap-16'), _f('0x1.a01a01a01a01ap-76')),
    (_f('0x1.71de3a556c734p-19'), _f('-0x1.c154f8ddc6c00p-73')),
    (_f('0x1.27e4fb7789f5cp-22'), _f('0x1.cbbc05b4fa99ap-76')),
    (_f('0x1.ae64567f544e4p-26'), _f('-0x1.c062e06d1f209p-80')),
    (_f('0x1.1eed8eff8d898p-29'), _f('-0x1.2aec959e14c06p-83')),
    (_f('0x1.6124613a86d09p-33'), _f('0x1.f28e0cc748ebep-87')),
    (_f('0x1.93974a8c07c9dp-37'), _f('0x1.05d6f8a2efd1fp-92')),
    (_f('0x1.ae7f3e733b81fp-41'), _f('0x1.1d8656b0ee8cbp-97')),
    (_f('0x1.ae7f3e733b81fp-45'), _f('0x1.1d8656b0ee8cbp-101')),
    (_f('0x1.952c77030ad4ap-49'), _f('0x1.ac981465ddc6cp-103')),
    (_f('0x1.6827863b97d97p-53'), _f('0x1.eec01221a8b0bp-107')),
    (_f('0x1.2f49b46814157p-57'), _f('0x1.2650f61dbdcb4p-112')),
    (_f('0x1.e542ba4020225p-62'), _f('0x1.ea72b4afe3c2fp-120')),
]
