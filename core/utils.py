################### Imports #############################

import numpy as np
import scipy as scp
import qutip as qt

###################### Definitions ######################


def B0(b_0:float, phi:float, theta:float) -> np.ndarray:
    """
    Calculate the magnetic field vector in Cartesian coordinates.
    Parameters:
    - b_0 (float): The magnitude of the magnetic field.
    - theta (float): The azimuthal angle in radians.
    - phi (float): The polar angle in radians.
    Returns:
    - np.array: The magnetic field vector in Cartesian coordinates np.array([Bx, By, Bz]).
    """
    return np.array(
        [
            b_0 * np.sin(theta) * np.cos(phi),
            b_0 * np.sin(theta) * np.sin(phi),
            b_0 * np.cos(theta),
        ]
    )  # type:ignore


def construct_spin_matrices(basis:list) -> qt.Qobj:
    """
    Constructs the spin matrices for a given basis.
    Parameters:
    - basis (list): A list of basis elements.
    Returns:
    - s_x (Qobj): The x-component of the spin matrix.
    - s_y (Qobj): The y-component of the spin matrix.
    - s_z (Qobj): The z-component of the spin matrix.
    Raises:
    - ValueError: If the number of basis elements is not 3.
    """
    if len(basis) == 3:
        # 3-level system (spin-1)
        s_x = (
            basis[0] * basis[1].dag()
            + basis[1] * basis[0].dag()
            + basis[1] * basis[2].dag()
            + basis[2] * basis[1].dag()
        ) / np.sqrt(2)

        s_y = (
            -1j
            * (
                basis[0] * basis[1].dag()
                - basis[1] * basis[0].dag()
                + basis[1] * basis[2].dag()
                - basis[2] * basis[1].dag()
            )
            / np.sqrt(2)
        )

        s_z = basis[0] * basis[0].dag() - basis[2] * basis[2].dag()
        return s_x, s_y, s_z

    else:
        raise ValueError("This function supports only 3 basis elements.")


################# Normalization Functions #####################


def normaliz(arr:np.ndarray) -> np.ndarray:
    """
    Normalize the input array to the range [0, 1].

    Parameters
    ----------
    arr : np.ndarray
        Input array to normalize.

    Returns
    -------
    np.ndarray
        Array with values scaled between 0 and 1.
    """
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr)).real


def stand(arr):
    """
    Standardize the input array to zero mean and unit variance.

    Parameters
    ----------
    arr : array-like
        Input array to standardize.

    Returns
    -------
    np.ndarray
        Standardized array with mean 0 and standard deviation 1.
    """
    return (arr - np.mean(arr)) / np.std(arr)


def max_reg(arr):
    """
    Normalize the input array by dividing by the maximum absolute value.

    Parameters
    ----------
    arr : np.ndarray
        Input array to normalize.

    Returns
    -------
    np.ndarray
        Normalized array with maximum absolute value scaled to 1.
    """
    return arr / np.max(np.abs(arr))


def l2_norm(arr):
    """
    Normalize the input array using the L2 norm.

    Parameters
    ----------
    arr : np.ndarray
        Input array to normalize.

    Returns
    -------
    np.ndarray
        Array normalized to unit L2 norm.
    """
    return arr / np.linalg.norm(arr)


#################### Fit Functions ##############################


def lorent(x, x0, gam, A, D):
    """Lorentzian function.
    Parameters:
    x (numpy.ndarray): Input array.
    x0 (float): Center of the Lorentzian peak.
    gam (float): Half-width at half-maximum (HWHM) of the Lorentzian peak.
    D (float): Offset value.
    Returns:
    numpy.ndarray: Lorentzian values.
    """
    return -A / (1 + ((x - x0) / gam) ** 2) * 1 / (gam * np.pi) + D


def gen_gauss(x, mu, alp, bet, A, D):
    """Generalized Gaussian function.
    Parameters:
    x (numpy.ndarray): Input array.
    mu (float): Mean of the distribution.
    alp (float): Scale parameter (related to the width).
    bet (float): Shape parameter (controls the "peakedness" of the distribution).
    D (float): Offset value.
    Returns:
    numpy.ndarray: Generalized Gaussian values.
    """
    return (
        -A
        * np.exp(-(np.abs((x - mu) / alp) ** bet))
        * bet
        / (2 * alp * np.sqrt(np.pi) * scp.special.gamma(1 / bet))
        + D
    )


def damp_sin(x, A, omega, phi, tau, D):
    """
    Damped sine function.

    Parameters:
    x (numpy.ndarray): Input array.
    A (float): Amplitude.
    omega (float): Angular frequency.
    phi (float): Phase shift.
    tau (float): Damping time constant.
    D (float): Offset value.

    Returns:
    numpy.ndarray: Damped sine values.
    """
    return A * np.exp(-x / tau) * np.sin(omega * x + phi) + D


def damp_cos(x, A, omega, phi, tau, D):
    """
    Damped sine function.

    Parameters:
    x (numpy.ndarray): Input array.
    A (float): Amplitude.
    omega (float): Angular frequency.
    phi (float): Phase shift.
    tau (float): Damping time constant.
    D (float): Offset value.

    Returns:
    numpy.ndarray: Damped sine values.
    """
    return A * np.exp(-x / tau) * np.cos(omega * x + phi) + D


def expo(x, A, tau, D):
    """
    Exponential decay function.

    Parameters:
    x (numpy.ndarray): Input array.
    A (float): Amplitude.
    tau (float): Time constant.
    D (float): Offset value.

    Returns:
    numpy.ndarray: Exponential decay values.
    """
    return A * np.exp(-x / tau) + D


def sinn(x, x0, A, omega, phi, D):
    """
    Sin function.

    Parameters:
    x (numpy.ndarray): Input array.
    A (float): Amplitude.
    tau (float): Time constant.
    D (float): Offset value.

    Returns:
    numpy.ndarray: Exponential decay values.
    """
    return A * np.sin(omega * (x - x0) + phi) + D


def beat2(x, A, om1, om2, tau, D):
    """Two-frequency damped beat: ``A*exp(-x/tau)*cos(om1*x)*cos(om2*x) + D``.

    Models a Ramsey fringe modulated by two close frequencies (e.g. hyperfine splitting beating
    against a Zeeman detuning), which a single damped cosine cannot capture.

    Parameters:
    x (numpy.ndarray): Input array.
    A (float): Amplitude.
    om1, om2 (float): Angular frequencies (rad/us) of the two beating components.
    tau (float): Damping time constant.
    D (float): Offset value.

    Returns:
    numpy.ndarray: Damped two-frequency beat values.
    """
    return A * np.exp(-x / tau) * np.cos(om1 * x) * np.cos(om2 * x) + D


def stretched_exp(x, A, tau, beta, D):
    """Stretched (Kohlrausch) exponential decay: ``A*exp(-(x/tau)**beta) + D``.

    Captures non-exponential coherence decay (``beta != 1``) seen in echo/Ramsey envelopes.

    Parameters:
    x (numpy.ndarray): Input array.
    A (float): Amplitude.
    tau (float): Decay time constant.
    beta (float): Stretch exponent.
    D (float): Offset value.

    Returns:
    numpy.ndarray: Stretched-exponential values.
    """
    return A * np.exp(-((x / tau) ** beta)) + D


def taylor_fit(x, y, degree: int = 8):
    """Least-squares polynomial (truncated Taylor/Maclaurin series) fit of ``y`` vs ``x``.

    Returns ``(coeffs, poly)`` where ``coeffs`` are the polynomial coefficients (highest power first,
    as from :func:`numpy.polyfit`) and ``poly`` is a callable ``numpy.poly1d`` evaluating the fitted
    series. This is a *global* approximation: fitting an order-``degree`` polynomial is equivalent to
    fitting a Taylor series truncated at that order, so it illustrates how well a finite power series
    captures an oscillatory/decaying coherence signal (poorly far from the expansion point, hence the
    contrast with the physically-motivated best-fit models).

    Parameters
    ----------
    x, y : array-like
        Sample points and values (equal length).
    degree : int
        Polynomial / Taylor order.

    Returns
    -------
    tuple[np.ndarray, np.poly1d]
        The fitted coefficients and a callable polynomial.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    degree = min(degree, max(x.size - 1, 1))  # avoid an under-determined fit on few points
    coeffs = np.polyfit(x, y, degree)
    return coeffs, np.poly1d(coeffs)


def nearest_idx(x_array, x):
    """Index of the array element closest to x."""
    x_array = np.asarray(x_array)
    return int(np.argmin(np.abs(x_array - x)))


def superposition_label(vec_qobj, basis_labels, kmax=3, prob_thresh=0.005, gap=0.15,
                        decimals=3):
    """Compact label for an eigenstate as a superposition in ``basis_labels``.

    Picks the dominant components (probability >= prob_thresh, or within ``gap`` of the max),
    up to ``kmax`` terms, after fixing the global phase. Returns a short string like
    ``0.707|0> + 0.707|+1>`` (or just ``|0>`` for a pure basis state).
    """
    v = np.asarray(vec_qobj.full()).ravel() if hasattr(vec_qobj, "full") else np.asarray(vec_qobj).ravel()
    if v.size == 0:
        return basis_labels[0]
    top = int(np.argmax(np.abs(v)))
    if np.abs(v[top]) > 0:
        v = v * np.exp(-1j * np.angle(v[top]))  # fix global phase
    probs = np.abs(v) ** 2
    order = np.argsort(probs)[::-1]
    pmax = probs[order[0]]
    sel = [i for i in order if (probs[i] >= prob_thresh) or (probs[i] >= pmax - gap)][:kmax]
    if not sel:
        sel = [int(order[0])]

    def fmt(i):
        amp = np.abs(v[i])
        s = f"{amp:.{decimals}f}"
        return basis_labels[i] if s == f"{1.0:.{decimals}f}" else f"{s}{basis_labels[i]}"

    return " + ".join(fmt(i) for i in sel)
