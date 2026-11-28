"""Equally spaced all-H production traces, with one independent run per row."""

import numpy as np


def tau_int(values):
    """Estimate 1/2 + sum rho(t) in saved frames; a constant trace gives NaN.

    Use FFT autocovariances with a common denominator, followed by Geyer's
    initial positive, monotone sequence of sums of adjacent lag pairs. Use
    1/2 as a conservative lower bound for anticorrelated series.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 4 or not np.isfinite(values).all():
        raise ValueError("tau_int needs at least four finite samples in one dimension")
    if np.ptp(values) == 0:
        return float("nan")
    centered = values - values.mean()
    padded_length = 1 << (2 * len(values) - 1).bit_length()
    transform = np.fft.rfft(centered, n=padded_length)
    cov = np.fft.irfft(transform * transform.conj(), n=padded_length)[:len(values)]
    paired = cov[:2 * (len(cov) // 2)].reshape(-1, 2).sum(axis=1) / cov[0]
    stop = np.flatnonzero(paired <= 0)
    positive = paired[:stop[0]] if stop.size else paired
    return float(max(0.5, np.minimum.accumulate(positive).sum() - 0.5))


def _split_rhat(traces):
    """Classical split R-hat for between-start and within-run drift diagnostics."""
    half = traces.shape[1] // 2
    halves = np.concatenate((traces[:, :half], traces[:, -half:]))
    within = halves.var(axis=1, ddof=1).mean()
    between = halves.mean(axis=1).var(ddof=1)
    if within == 0:
        return float("inf") if between > 0 else float("nan")
    return float(np.sqrt((half - 1) / half + between / within))


def _observables(moments, count, center, n_beads, temperature):
    """Evaluate RMS radius, U/N and Cv/N from additive centered moments."""
    mean_rg2, mean_offset, mean_offset_sq = np.moveaxis(moments / count, -1, 0)
    variance = np.maximum(mean_offset_sq - mean_offset**2, 0.0)
    return np.stack((np.sqrt(mean_rg2), (center + mean_offset) / n_beads,
                     variance / (n_beads * temperature**2)), axis=-1)


def summarize(energy, rg2, n_beads, temperature, save_every_sweeps=1):
    """Pool equally long replicas and estimate errors using contiguous blocks.

    Supply arrays shaped (replicas, retained frames), or one 1-D run. Point
    estimates use every frame. Each delete-one-block replicate recomputes all
    three observables on the remaining data. For errors alone we drop a short
    tail from each run to make every block equal in length. Target blocks of
    at least 10 times the longest run-wise IAT in Rg², U or (U - mean U)².
    If the target exceeds half a run, use two blocks per run and flag it.
    `block_adequate` asks for at least eight target-length blocks per run.
    Inspect per-start estimates and split R-hat alongside these local errors.
    """
    energy = np.atleast_2d(np.asarray(energy, dtype=float))
    rg2 = np.atleast_2d(np.asarray(rg2, dtype=float))
    if energy.ndim != 2 or rg2.shape != energy.shape or min(energy.shape) == 0:
        raise ValueError("energy and rg2 must have matching, nonempty replica-by-frame shapes")
    if not np.isfinite(energy).all() or not np.isfinite(rg2).all() or (rg2 < 0).any():
        raise ValueError("energy and rg2 must be finite, and rg2 nonnegative")
    if (not isinstance(n_beads, (int, np.integer)) or n_beads < 1 or
            not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("n_beads must be a positive integer and temperature finite and positive")
    if not isinstance(save_every_sweeps, (int, np.integer)) or save_every_sweeps < 1:
        raise ValueError("save_every_sweeps must be a positive integer")
    n_runs, n_frames = energy.shape
    if n_frames < 4:
        raise ValueError("at least four production frames per replica are required")

    center = energy.mean()
    offset = energy - center
    moments = np.stack((rg2, offset, offset**2), axis=-1)
    run_sums = moments.sum(axis=1)
    pooled = _observables(run_sums.sum(axis=0), n_runs * n_frames, center, n_beads, temperature)
    per_run = _observables(run_sums, n_frames, center, n_beads, temperature)

    taus = np.array([[tau_int(series) for series in run.T] for run in moments])
    finite = taus[np.isfinite(taus)]
    target_frames = int(np.ceil(10 * finite.max())) if finite.size else n_frames
    blocks_per_run = max(2, n_frames // target_frames)
    block_frames = n_frames // blocks_per_run
    used = block_frames * blocks_per_run
    blocks = moments[:, :used, :].reshape(n_runs * blocks_per_run, block_frames, 3).sum(axis=1)
    remaining = blocks.sum(axis=0) - blocks
    deleted = _observables(remaining, n_runs * used - block_frames, center, n_beads, temperature)
    errors = np.sqrt((len(blocks) - 1) * deleted.var(axis=0))

    names = ("size", "energy_per_bead", "cv_per_bead")
    result = {name: float(value) for name, value in zip(names, pooled)}
    result.update({name + "_se": float(value) for name, value in zip(names, errors)})
    result.update({"replica_" + name: values.tolist() for name, values in zip(names, per_run.T)})
    tau_rg2 = taus[:, 0] * save_every_sweeps
    result.update(
        tau_rg2_sweeps=float(tau_rg2.max()),
        tau_rg2_by_replica_sweeps=tau_rg2.tolist(),
        split_rhat_rg2=_split_rhat(rg2),
        split_rhat_energy=_split_rhat(energy),
        block_frames=block_frames,
        blocks_per_replica=blocks_per_run,
        block_adequate=bool(blocks_per_run >= 8 and np.isfinite(taus).all()),
        discarded_tail_frames_per_replica=n_frames - used,
    )
    return result
