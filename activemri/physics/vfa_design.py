"""Variable-flip-angle refocusing trains by prescribed signal evolution, and the TR steady state they reach.

Prescribed signal evolution (Busse et al., MRM 2006; used for SPACE/CUBE, Mugler JMRI 2014): pick the echo amplitudes a
reference tissue should follow, then choose each refocusing flip in turn so that tissue's next echo hits its target.
The usual target drops within a few echoes to a plateau (pseudo steady state) and holds it. Dropping early matters:
the low flips that pull the signal down park magnetization along z, and later stimulated echoes draw on it. A target
that first follows the full T2 decay needs 180 degree pulses, stores nothing, and cannot hold any plateau afterwards.
"""
import torch

from activemri.physics.epg import echo_spacing_step, excited_states, fse_train


def plateau_target(num_echoes, plateau, transition_echoes=3.0):
    """Target echo amplitudes [N]: from full signal down to `plateau`, exponentially over `transition_echoes` echoes."""
    echo_numbers = torch.arange(1, num_echoes + 1, dtype=torch.float64)
    return plateau + (1 - plateau) * torch.exp(-echo_numbers / transition_echoes)


def prescribe_flips(target, echo_spacing_s, t1_ref_s, t2_ref_s, max_flip_deg=180.0, resolution_deg=0.05):
    """(refocusing flips in degrees [N], echoes the reference tissue reaches [N]) for a `target` [N] from full Mz.

    Each flip is the smallest in (0, max_flip_deg] whose echo reaches the target (Busse's rule), found on a
    `resolution_deg` grid and refined by linear interpolation. The echo is not monotone in the flip, and picking the
    closest echo instead hops between the low-flip and near-180 branches. Where no flip reaches the target, the flip
    with the largest echo is used, so the returned echoes show where the target was infeasible.
    """
    candidates = torch.arange(resolution_deg, max_flip_deg + resolution_deg / 2, resolution_deg, dtype=torch.float64)
    num_echoes = target.numel()
    t1, t2 = torch.tensor(t1_ref_s, dtype=torch.float64), torch.tensor(t2_ref_s, dtype=torch.float64)
    one = torch.tensor(1.0, dtype=torch.float64)
    states = excited_states((), 2 * num_echoes + 2, one, one, torch.complex128)
    flips, echoes = [], []
    for n in range(num_echoes):
        trial = echo_spacing_step(states.expand(len(candidates), *states.shape), torch.deg2rad(candidates), t1, t2, echo_spacing_s)
        trial_echoes = trial[:, 0, 0].real
        reaching = (trial_echoes >= target[n]).nonzero().flatten()
        if len(reaching) == 0:
            flip = candidates[trial_echoes.argmax()]
        elif reaching[0] == 0:
            flip = candidates[0]
        else:
            above, below = int(reaching[0]), int(reaching[0]) - 1
            fraction = (target[n] - trial_echoes[below]) / (trial_echoes[above] - trial_echoes[below])
            flip = candidates[below] + fraction * (candidates[above] - candidates[below])
        states = echo_spacing_step(states, torch.deg2rad(flip), t1, t2, echo_spacing_s)
        flips.append(flip.item())
        echoes.append(states[0, 0].real.item())
    return torch.tensor(flips, dtype=torch.float64), torch.tensor(echoes, dtype=torch.float64)


def highest_feasible_plateau(num_echoes, echo_spacing_s, t1_ref_s, t2_ref_s, max_flip_deg, transition_echoes=3.0,
                             tolerance=1e-3, iterations=16):
    """The largest plateau the reference tissue can hold to the end of the train with flips <= `max_flip_deg`."""
    low, high = 0.0, 1.0
    for _ in range(iterations):
        plateau = (low + high) / 2
        target = plateau_target(num_echoes, plateau, transition_echoes)
        _, reached = prescribe_flips(target, echo_spacing_s, t1_ref_s, t2_ref_s, max_flip_deg, resolution_deg=0.25)
        if (reached - target).abs().max() <= tolerance:
            low = plateau
        else:
            high = plateau
    return low


def steady_state_initial_mz(refocusing_flip_rad, echo_spacing_s, repetition_time_s, t1_s, t2_s, b1=1.0):
    """Longitudinal magnetization [...] each train starts from once the TR steady state is reached.

    Transverse magnetization is spoiled after the last echo; Mz then recovers for TR minus the train length. The end
    Mz is affine in the start Mz, so two simulated trains (start Mz 0 and 1) give the fixed point exactly.
    """
    flips = torch.as_tensor(refocusing_flip_rad, dtype=torch.float64)
    t1_s = torch.as_tensor(t1_s, dtype=torch.float64)
    starts = torch.tensor([0.0, 1.0], dtype=torch.float64).reshape(2, *([1] * t1_s.dim()))
    _, final_states = fse_train(flips, echo_spacing_s, t1_s, t2_s, b1=b1, initial_mz=starts)
    end_from_zero, end_from_one = final_states[..., 2, 0].real
    slope, offset = end_from_one - end_from_zero, end_from_zero
    recovery = torch.exp(-(repetition_time_s - flips.shape[-1] * echo_spacing_s) / t1_s)
    return (1 - recovery + recovery * offset) / (1 - recovery * slope)
