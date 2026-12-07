"""Extended phase graph (EPG) simulation of a CPMG fast spin-echo train, batched and differentiable in torch.

States are a complex tensor [..., 3, K]: rows F+, F-, Z; column k is dephasing order k. Each echo spacing is one crusher
pair around the refocusing pulse, so each half echo spacing advances the states by one order (Hargreaves' epg_grad).
After N refocusing pulses the highest populated order is 2N, so K = 2N + 2 holds the train without truncation.

Conventions follow Weigel, JMR 2010 and Hargreaves' EPG code (as in Tamir's T2 Shuffling FSE_signal.m): excitation
about phase pi/2, refocusing about phase 0 (CPMG), signal = F+ at order 0 after the second half echo spacing.
"""
import math

import torch


def order_zero(like):
    """A one-hot vector over the orders of `like` [..., K] that selects order 0."""
    unit = torch.zeros(like.shape[-1], dtype=like.dtype, device=like.device)
    unit[0] = 1
    return unit


def rf_rotation(states, flip_rad, phase_rad):
    """`states` [..., 3, K] after an instantaneous RF pulse of `flip_rad` [...] about the axis at `phase_rad` (scalar)."""
    flip = flip_rad[..., None]
    cos_half_sq, sin_half_sq = torch.cos(flip / 2) ** 2, torch.sin(flip / 2) ** 2
    sin_flip, cos_flip = torch.sin(flip), torch.cos(flip)
    phasor = complex(math.cos(phase_rad), math.sin(phase_rad))
    conj_phasor = phasor.conjugate()
    f_plus, f_minus, z = states.unbind(-2)
    new_f_plus = cos_half_sq * f_plus + phasor ** 2 * sin_half_sq * f_minus - 1j * phasor * sin_flip * z
    new_f_minus = conj_phasor ** 2 * sin_half_sq * f_plus + cos_half_sq * f_minus + 1j * conj_phasor * sin_flip * z
    new_z = -0.5j * conj_phasor * sin_flip * f_plus + 0.5j * phasor * sin_flip * f_minus + cos_flip * z
    return torch.stack([new_f_plus, new_f_minus, new_z], dim=-2)


def relax(states, t1_s, t2_s, duration_s):
    """`states` after `duration_s` of T1/T2 relaxation, with Z0 recovering towards equilibrium M0 = 1."""
    e1 = torch.exp(-duration_s / t1_s)[..., None]
    e2 = torch.exp(-duration_s / t2_s)[..., None]
    f_plus, f_minus, z = states.unbind(-2)
    return torch.stack([e2 * f_plus, e2 * f_minus, e1 * z + (1 - e1) * order_zero(z)], dim=-2)


def dephase(states):
    """`states` after one unit of crusher gradient: F+ moves up one order, F- down one, F+0 refills from conj(F-0)."""
    f_plus, f_minus, z = states.unbind(-2)
    shifted_minus = torch.cat([f_minus[..., 1:], torch.zeros_like(f_minus[..., :1])], dim=-1)
    shifted_plus = torch.cat([shifted_minus[..., :1].conj(), f_plus[..., :-1]], dim=-1)
    return torch.stack([shifted_plus, shifted_minus, z], dim=-2)


def excited_states(batch_shape, num_orders, initial_mz, b1, complex_dtype, device=None):
    """States [*batch_shape, 3, num_orders] right after the 90 degree excitation (phase pi/2) of `initial_mz`."""
    unit = torch.zeros(num_orders, dtype=complex_dtype, device=device)
    unit[0] = 1
    z = initial_mz.expand(batch_shape)[..., None].to(complex_dtype) * unit
    states = torch.stack([torch.zeros_like(z), torch.zeros_like(z), z], dim=-2)
    return rf_rotation(states, (b1 * math.pi / 2).expand(batch_shape), math.pi / 2)


def echo_spacing_step(states, flip_rad, t1_s, t2_s, echo_spacing_s):
    """`states` one echo spacing later: half relax + crush, refocusing pulse (phase 0), half relax + crush."""
    states = dephase(relax(states, t1_s, t2_s, echo_spacing_s / 2))
    states = rf_rotation(states, flip_rad, 0.0)
    return dephase(relax(states, t1_s, t2_s, echo_spacing_s / 2))


def fse_train(refocusing_flip_rad, echo_spacing_s, t1_s, t2_s, b1=1.0, initial_mz=1.0):
    """(complex F+0 at each echo [..., N], states after the last echo [..., 3, K]) of a CPMG train.

    `refocusing_flip_rad` is [..., N]. `t1_s`, `t2_s`, `b1` and `initial_mz` broadcast against its batch shape. `b1`
    scales every pulse, the 90 degree excitation included. `initial_mz` is the longitudinal magnetization the train
    starts from.
    """
    flips = torch.as_tensor(refocusing_flip_rad)
    dtype = flips.dtype if flips.is_floating_point() else torch.get_default_dtype()
    flips = flips.to(dtype)
    t1_s, t2_s, b1, initial_mz = (torch.as_tensor(x, dtype=dtype, device=flips.device) for x in (t1_s, t2_s, b1, initial_mz))
    batch_shape = torch.broadcast_shapes(flips.shape[:-1], t1_s.shape, t2_s.shape, b1.shape, initial_mz.shape)
    num_echoes = flips.shape[-1]
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64

    states = excited_states(batch_shape, 2 * num_echoes + 2, initial_mz, b1, complex_dtype, flips.device)
    flips = flips.expand(*batch_shape, num_echoes)
    echoes = []
    for n in range(num_echoes):
        states = echo_spacing_step(states, b1 * flips[..., n], t1_s, t2_s, echo_spacing_s)
        echoes.append(states[..., 0, 0])
    return torch.stack(echoes, dim=-1), states


def fse_echoes(refocusing_flip_rad, echo_spacing_s, t1_s, t2_s, b1=1.0, initial_mz=1.0):
    """Complex F+0 at each echo [..., N] of a CPMG train; arguments as `fse_train`."""
    return fse_train(refocusing_flip_rad, echo_spacing_s, t1_s, t2_s, b1, initial_mz)[0]
