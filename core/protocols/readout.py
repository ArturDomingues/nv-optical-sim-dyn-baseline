"""Readout contrast: the bright/dark reference signals (masters ``contrast()``)."""

from __future__ import annotations

import numpy as np
import qutip as qt
import scipy as scp

from ..models import B0, D_GS, MU_E


def readout_contrast(model, init_state, pl_operator, field: float, pump_prepare: float,
                     pump_readout: float, rabi: float, readtime: float = 3.0):
    """Reference signals ``s0`` (m_s=0, bright) and ``s1`` (m_s=±1, dark) for normalizing
    Ramsey/ODMR contrast as ``(S - s1)/(s0 - s1)`` (Barry et al., Rev. Mod. Phys. 92, 015004
    (2020), Sec. II.A: contrast from the bright/dark PL difference).

    Prepares m_s=0 with a 10 us laser pulse, reads the PL for ``readtime`` (us), then applies
    a pi pulse (``pi/rabi``, m_s=±1) and reads again. Integrates the PL operator over the
    readout window both as a plain sum and with Simpson quadrature (as in the masters
    ``contrast()``). Returns ``(s0, s1, s0_integrated, s1_integrated)``.
    """
    if readtime <= 0 or readtime > 10.0:
        raise ValueError(f"readtime must be in (0, 10] us (the readout pulse length), "
                         f"got {readtime}")
    if rabi <= 0:
        raise ValueError(f"rabi must be > 0 (sets the pi-pulse duration), got {rabi}")
    drive = D_GS - MU_E * field
    window = int(5000 * readtime / 10)  # masters: wind = int(5000*readtime/10)

    _, res = model(10.0, init_state, b=B0(field, 0.0, 0.0), w_p=pump_prepare, om_r=rabi,
                   om=drive, ti=0.0, mode="Laser", progress_bar="OFF")
    state, t = res.states[-1], res.times[-1]
    _, res = model(1.0, state, b=B0(field, 0.0, 0.0), w_p=pump_prepare, om_r=rabi,
                   om=drive, ti=t, mode="Free", progress_bar="OFF")
    state, t = res.states[-1], res.times[-1]
    _, res = model(10.0, state, b=B0(field, 0.0, 0.0), w_p=pump_readout, om_r=rabi,
                   om=drive, ti=t, mode="Laser", progress_bar="OFF")
    s0 = np.sum(qt.expect(pl_operator, res.states[:window]))
    s0_int = scp.integrate.simpson(qt.expect(pl_operator, res.states[:window]), res.times[:window])

    # Apply a pi pulse (-> m_s=±1, dark) and read out again.
    _, res = model(np.pi / rabi, state, b=B0(field, 0.0, 0.0), w_p=pump_prepare, om_r=rabi,
                   om=drive, ti=t, mode="MW", progress_bar="OFF")
    state, t = res.states[-1], res.times[-1]
    _, res = model(10.0, state, b=B0(field, 0.0, 0.0), w_p=pump_readout, om_r=rabi,
                   om=drive, ti=t, mode="Laser", progress_bar="OFF")
    s1 = np.sum(qt.expect(pl_operator, res.states[:window]))
    s1_int = scp.integrate.simpson(qt.expect(pl_operator, res.states[:window]), res.times[:window])
    return s0, s1, s0_int, s1_int
