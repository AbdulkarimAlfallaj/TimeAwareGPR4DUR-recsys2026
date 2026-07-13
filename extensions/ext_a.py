"""Extension A: Time-Weighted Observations.

Replaces positional decay with timestamp-based decay.
Instead of exp(-position * 0.01), uses exp(-delta_t / tau_seconds).
"""

import numpy as np


def compute_time_decay(hist_timestamps: np.ndarray,
                       tau_seconds: float,
                       decay_type: str = 'exponential') -> np.ndarray:
    """Compute temporal decay weights from Unix timestamps.

    Args:
        hist_timestamps: Array of shape (num_users, maxlen) with Unix timestamps.
            Padded positions should have the same timestamp as the first real interaction.
        tau_seconds: Time constant in seconds controlling decay rate.
        decay_type: 'exponential', 'linear', or 'none'.

    Returns:
        decay: Array of shape (num_users, maxlen) with decay weights in [0, 1].
    """
    hist_timestamps = np.array(hist_timestamps, dtype=np.float64)

    if decay_type == 'none':
        return np.ones_like(hist_timestamps, dtype=np.float64)

    # t_now = most recent timestamp per user (last column)
    t_now = hist_timestamps[:, -1:] if hist_timestamps.ndim == 2 else hist_timestamps[-1:]
    delta_t = t_now - hist_timestamps  # seconds since most recent interaction

    # Clip to avoid negative values from padding artifacts
    delta_t = np.maximum(delta_t, 0.0)

    if decay_type == 'exponential':
        decay = np.exp(-delta_t / max(tau_seconds, 1.0))
    elif decay_type == 'linear':
        # Linear decay: 1 - delta_t / tau_seconds (clamped to [0, 1])
        decay = 1.0 - delta_t / max(tau_seconds, 1.0)
        decay = np.clip(decay, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown decay_type: {decay_type}")

    return decay.astype(np.float64)


# Canonical tau values for hyperparameter sweep (in seconds)
TAU_CANDIDATES = {
    '1day': 86400,
    '7days': 604800,
    '30days': 2592000,
    '90days': 7776000,
    '180days': 15552000,
    '365days': 31536000,
}

# Extended candidates for per-user grid search
TAU_GRID = np.array([
    86400,      # 1 day
    259200,     # 3 days
    604800,     # 7 days
    1209600,    # 14 days
    2592000,    # 30 days
    5184000,    # 60 days
    7776000,    # 90 days
    15552000,   # 180 days
    31536000,   # 365 days
    63072000,   # 730 days
], dtype=np.float64)
