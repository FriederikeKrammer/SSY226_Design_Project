"""Hourly EV availability and distance model for SSY226.

Reference paper:
[1]: Y. Kobayashi, M. Taljegard, and F. Johnsson, “Assessment of real-world driving patterns for electric vehicles:
        an on-board measurements study from Sweden,” Applied Energy, 2025.
[2]: Trafikanalys, “Korstrackor 2024,” https://www.trafa.se/vagtrafik/korstrackor/, accessed: Oct. 29, 2025.


Dependencies: numpy, scipy, matplotlib (matplotlib is needed only for plotting).

Example from another Python script:
    from EV_availability_SSY226 import generate_ev_mobility, plot_ev_availability

    availability, departure_h, arrival_h, session_km, hourly_km = (generate_ev_mobility(n_days=365, seed=42))

    # availability[t] == 1: at home and assumed connected, available for charging.
    # availability[t] == 0: away from home, unavailable for charging.
    # session_km[d]: total distance for the departure-to-return session on day d.
    # hourly_km[t]: distance allocated to hourly interval t.

    # Plot the first week, including each session's distance:
    fig, ax = plot_ev_availability(availability[:168], session_km[:7])

Run this file directly to plot a reproducible seven-day example.
"""

import numpy as np
from scipy.stats import truncnorm


def generate_ev_availability(
    n_days=7,
    seed=42,
    *,
    departure_mu=6.7,
    departure_sigma=0.8,
    departure_low=5.0,
    departure_high=9.0,
    arrival_mu=17.0,
    arrival_sigma=1.2,
    arrival_low=15.0,
    arrival_high=20.0,
    use_truncation=False,
):
    """Generate one departure and one return per day at one-hour resolution.

    Parameters
    ----------
    n_days : int, default 7
        Number of complete days, starting at midnight.
    seed : int or None, default 42
        Random seed. The same seed reproduces the same schedule; None gives
        a new random realization. NumPy's global random state is unaffected.
    departure_mu, arrival_mu : float
        Means of the underlying normal distributions, in hours after midnight.
    departure_sigma, arrival_sigma : float
        Positive standard deviations, in hours.
    departure_low, departure_high, arrival_low, arrival_high : float
        Continuous sampling bounds in [0, 24], used only with truncation.
        Rounded hours can lie outside these bounds if they are non-integer.
    use_truncation : bool, default False
        Use truncated normal distributions instead of normal distributions.
        False matches the configuration in EV_driving_pattern.py's example.

    Returns
    -------
    availability : numpy.ndarray of int, shape (24 * n_days,)
        1 = at home and assumed connected; 0 = away. Entry t describes the
        interval [t, t + 1) hours from the start of the simulation.
    departure_hours : numpy.ndarray of int, shape (n_days,)
        Effective departure hour on each day, between 0 and 23.
    arrival_hours : numpy.ndarray of int, shape (n_days,)
        Effective return hour on each day, between departure + 1 and 24.
        A return at 24 means midnight at the end of that day.

    Model assumptions
    -----------------
    Departure and return times are sampled independently, then rounded to the
    nearest integer hour (NumPy rounds exact half-hours to the even integer).
    Departures are clipped to [0, 23] and returns to [0, 24]. If the rounded
    return is not after departure, it is set to departure + 1. Returned hours
    include these corrections and agree with the availability profile.

    The car is away on [departure, arrival), with at least one hour away per
    day. All days use the same distributions, including weekends. Overnight
    trips, skipped trips, travel distance and energy consumption are not modeled.
    """
    if isinstance(n_days, (bool, np.bool_)) or not isinstance(n_days, (int, np.integer)):
        raise ValueError("n_days must be a positive integer.")
    if n_days <= 0:
        raise ValueError("n_days must be a positive integer.")

    for name, mu, sigma, low, high in (
        ("departure", departure_mu, departure_sigma, departure_low, departure_high),
        ("arrival", arrival_mu, arrival_sigma, arrival_low, arrival_high),
    ):
        if not np.isfinite(mu) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(f"{name}: mean must be finite and sigma must be positive and finite.")
        if use_truncation and not (0 <= low < high <= 24):
            raise ValueError(f"{name}: bounds must satisfy 0 <= low < high <= 24.")

    rng = np.random.default_rng(seed)

    def sample_hours(mu, sigma, low, high):
        if use_truncation:
            a = (low - mu) / sigma
            b = (high - mu) / sigma
            return truncnorm.rvs(
                a, b, loc=mu, scale=sigma, size=n_days, random_state=rng
            )
        return rng.normal(loc=mu, scale=sigma, size=n_days)

    departure = sample_hours(departure_mu, departure_sigma, departure_low, departure_high)
    arrival = sample_hours(arrival_mu, arrival_sigma, arrival_low, arrival_high)

    departure_hours = np.clip(np.rint(departure), 0, 23).astype(int)
    arrival_hours = np.clip(np.rint(arrival), 0, 24).astype(int)
    arrival_hours = np.maximum(arrival_hours, departure_hours + 1)

    availability = np.ones(24 * n_days, dtype=int)
    for day in range(n_days):
        start = day * 24 + departure_hours[day]
        stop = day * 24 + arrival_hours[day]
        availability[start:stop] = 0

    return availability, departure_hours, arrival_hours


def generate_ev_mobility(
    n_days=7,
    seed=42,
    *,
    km_mu=31.2,
    km_sigma=10.0,
    km_low=0.0,
    km_high=150.0,
    use_km_truncation=False,
    integer_km=True,
    **availability_parameters,
):
    """Generate availability and kilometers for one away-from-home session/day.

    Returns (availability, departure_hours, arrival_hours, session_km, hourly_km).
    The first three outputs match generate_ev_availability(n_days, seed, ...).
    Additional time parameters, e.g. departure_mu or use_truncation, are passed
    to that function through availability_parameters.

    Distance parameters follow EV_driving_pattern.py: a normal distribution
    with mean 31.2 km and standard deviation 10 km, rounded to integer km by
    default. Nonpositive normal samples are replaced with 5 km as in the original.
    With use_km_truncation=True, use bounds km_low and km_high instead; rounded
    distances are kept within those bounds and at least 1 km. Bounds are ignored
    without truncation. Set integer_km=False to retain fractional kilometers.

    session_km has n_days entries and includes the ENTIRE distance between
    departure and return (e.g. outward + return travel), not distance per leg.
    Distances are sampled independently of the schedule using a separate random
    stream derived from seed. No distance-duration correlation is imposed.

    hourly_km has 24*n_days entries: each session's total is spread uniformly
    over its away hours, and is zero at home. This is a simplified allocation
    for energy calculations, not a claim that the car moves throughout the
    whole absence. Each day's hourly sum equals that day's session distance.
    """
    if not np.isfinite(km_mu) or not np.isfinite(km_sigma) or km_sigma <= 0:
        raise ValueError("Distance mean must be finite and km_sigma positive and finite.")
    if use_km_truncation:
        if not (np.isfinite(km_high) and 0 <= km_low < km_high):
            raise ValueError("Distance bounds must be finite and satisfy 0 <= km_low < km_high.")
        if integer_km and max(1, np.ceil(km_low)) > np.floor(km_high):
            raise ValueError("Distance bounds must contain at least one positive integer km.")

    availability, departure, arrival = generate_ev_availability(
        n_days, seed, **availability_parameters
    )
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    if use_km_truncation:
        session_km = truncnorm.rvs(
            (km_low - km_mu) / km_sigma, (km_high - km_mu) / km_sigma,
            loc=km_mu, scale=km_sigma, size=n_days, random_state=rng,
        )
    else:
        session_km = rng.normal(km_mu, km_sigma, size=n_days)

    if integer_km:
        session_km = np.rint(session_km).astype(int)
        if use_km_truncation:
            session_km = np.clip(session_km, max(1, int(np.ceil(km_low))), int(np.floor(km_high)))
    if not use_km_truncation:
        session_km = np.where(session_km <= 0, 5, session_km)

    hourly_km = np.zeros(24 * n_days, dtype=float)
    for day, (start, stop) in enumerate(zip(departure, arrival)):
        hourly_km[day * 24 + start:day * 24 + stop] = session_km[day] / (stop - start)

    return availability, departure, arrival, session_km, hourly_km


def plot_ev_availability(availability, session_km=None):
    """Plot an hourly profile; return (figure, axes) without calling show().

    Import matplotlib only here so importing or generating the model does not
    open windows or select a plotting backend.
    Optionally pass one session_km value per day to label away intervals.
    For readable labels, plot a short window (e.g. one week) of longer runs.
    """
    import matplotlib.pyplot as plt

    availability = np.asarray(availability)
    if (
        availability.ndim != 1
        or availability.size == 0
        or availability.size % 24 != 0
        or not np.isin(availability, [0, 1]).all()
    ):
        raise ValueError("availability must be a 1D binary array of complete 24-hour days.")

    if session_km is not None:
        session_km = np.asarray(session_km, dtype=float)
        if (
            session_km.shape != (availability.size // 24,)
            or not np.isfinite(session_km).all()
            or (session_km < 0).any()
        ):
            raise ValueError("session_km must contain one finite nonnegative distance per day.")
        if np.any((availability.reshape(-1, 24) == 1).all(axis=1) & (session_km > 0)):
            raise ValueError("A day with positive session_km must have away hours.")

    time_days = np.arange(availability.size + 1) / 24
    # Repeat the last value to draw the final hourly interval in full.
    values = np.append(availability, availability[-1])
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.step(time_days, values, where="post", color="tab:blue")
    ax.fill_between(time_days, values, step="post", alpha=0.2, color="tab:blue")
    if session_km is not None:
        for day, km in enumerate(session_km):
            away_hours = np.flatnonzero(availability[day * 24:(day + 1) * 24] == 0)
            if away_hours.size:
                start = day + away_hours[0] / 24
                stop = day + (away_hours[-1] + 1) / 24
                ax.axvspan(start, stop, color="tab:orange", alpha=0.12)
                ax.text(
                    (start + stop) / 2, 0.4, f"{km:g} km",
                    ha="center", va="center", fontsize=9, color="saddlebrown",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2),
                )
    ax.set(
        title=("EV availability and distance per away session" if session_km is not None
               else "EV availability at home (hourly model)"),
        xlabel="Time [days from start]",
        ylabel="Availability",
        xlim=(0, availability.size / 24),
        ylim=(-0.1, 1.1),
        yticks=[0, 1],
        yticklabels=["0: away", "1: available"],
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def main():
    """Generate and display an example; edit these parameters for exercises."""
    import matplotlib.pyplot as plt

    availability, departure_hours, arrival_hours, session_km, hourly_km = generate_ev_mobility(
        n_days=7,
        seed=42,
        use_truncation=False,
        km_mu=31.2,
        km_sigma=10.0,
        use_km_truncation=False,
    )

    print("Day | Departure [h] | Return [h] | Session [km]")
    for day, (departure, arrival, km) in enumerate(zip(departure_hours, arrival_hours, session_km), start=1):
        print(f"{day:3d} | {departure:13d} | {arrival:10d} | {km:12g}")
    print(f"\nAvailable for {100 * availability.mean():.1f}% of the simulated hours.")
    print(f"Total distance: {session_km.sum():g} km; mean per session: {session_km.mean():.1f} km.")
    plot_ev_availability(availability, session_km)
    plt.show()



if __name__ == "__main__":
    main()


