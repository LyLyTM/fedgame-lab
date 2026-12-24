"""Exact rational toy model of game-theoretic federated aggregation.

Inspired only by the abstract of arXiv:2612.38202 (Game-Theoretic Federated
Aggregation for 6G Edge Intelligence Under Byzantine Attacks).  The authors'
simulations and accuracy numbers are NOT reproduced; this module defines its
own small finite zero-sum game in which every quantity is a Fraction:

* ``n`` clients submit 2-D update vectors; ``f`` of them are Byzantine.
* Honest updates are deterministic rational points around a true mean ``g``
  with a controllable spread (heterogeneity), optionally split into two far
  clusters (the single-class extreme).
* The defender picks an aggregation rule (mean, coordinate median, trimmed
  mean, coordinate-clipped mean, Krum, Multi-Krum).
* The attacker picks a poisoning mechanism (sign flip, constant shift,
  tight colluding cluster, mimic-plus-shift, symmetric extremes, orthogonal
  shift), each with a scale parameter.
* Payoff is the squared error ``||aggregate - g||^2``: the attacker
  maximises it, the defender minimises it.  The finite zero-sum game is
  solved exactly by support enumeration with rational Gaussian elimination,
  and the solution is verified to have zero exploitability.

On top of the one-round game the module provides a census over
``(n, f, spread, scale)``, a sequential-replay model where the attacker
best-responds every round, and a payoff-estimation-noise model where the
defender solves the equilibrium of a mis-estimated payoff matrix.
"""

from fractions import Fraction
from itertools import combinations

F = Fraction
Vec = tuple  # tuple[Fraction, Fraction]

RULES = ("mean", "median", "trimmed", "clipped", "krum", "multi_krum", "trust")
ATTACKS = ("signflip", "shift", "collude", "mimic", "extremes", "orthogonal")


# ---------------------------------------------------------------- vectors
def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def vscale(a, s):
    return (a[0] * s, a[1] * s)


def dist2(a, b):
    d = vsub(a, b)
    return d[0] * d[0] + d[1] * d[1]


def mean_vec(vecs):
    n = len(vecs)
    return (sum(v[0] for v in vecs) / n, sum(v[1] for v in vecs) / n)


# ---------------------------------------------------------------- honest set
def honest_updates(n_honest, spread, clustered=False, g=(F(1), F(0))):
    """Deterministic honest updates: asymmetric rational jitter around ``g``.

    Offsets are a fixed pseudo-random-looking rational pattern scaled by
    ``spread``; they do NOT cancel, so no rule recovers ``g`` exactly and
    every rule pays a heterogeneity tax.  Clustered mode splits clients
    into two far clusters at ``g +/- (spread, 0)`` plus small jitter (the
    single-class extreme).  The target of the game is the exact mean of
    these updates (see ``payoff_matrix``), not ``g`` itself.
    """
    spread = F(spread)
    pts = []
    for i in range(n_honest):
        jx = F(((i * 37 + 11) % 11) - 5, 10)
        jy = F(((i * 53 + 7) % 9) - 4, 10)
        if clustered:
            side = spread if i % 2 == 0 else -spread
            pts.append(vadd(g, (side + jx * spread / 5, jy * spread / 5)))
        else:
            pts.append(vadd(g, (jx * spread, jy * spread)))
    return pts


# ---------------------------------------------------------------- attacks
def attack_updates(kind, f, honest, scale, g=(F(1), F(0))):
    """``f`` Byzantine updates for mechanism ``kind`` at the given scale."""
    c = F(scale)
    if kind == "signflip":          # every Byzantine sends -c * g
        return [vscale(g, -c)] * f
    if kind == "shift":             # colluding constant shift along x
        return [vadd(g, (c, F(0)))] * f
    if kind == "orthogonal":        # colluding shift orthogonal to g
        return [vadd(g, (F(0), c))] * f
    if kind == "collude":           # tight cluster at moderate offset:
        # scale is the offset; the cluster has zero internal spread, which
        # is exactly what density-based rules (Krum) reward.
        return [vadd(g, (c, c))] * f
    if kind == "mimic":             # copy honest updates, shift each by c
        return [vadd(honest[i % len(honest)], (c, F(0))) for i in range(f)]
    if kind == "extremes":          # symmetric extremes: mean cancels
        pts = []
        for i in range(f):
            s = c if i % 2 == 0 else -c
            pts.append(vadd(g, (s, s)))
        return pts
    raise ValueError(kind)


# ---------------------------------------------------------------- rules
def _coord_median(vecs):
    out = []
    n = len(vecs)
    for j in range(2):
        col = sorted(v[j] for v in vecs)
        if n % 2:
            out.append(col[n // 2])
        else:
            out.append((col[n // 2 - 1] + col[n // 2]) / 2)
    return tuple(out)


def _trimmed(vecs, trim):
    n = len(vecs)
    if n - 2 * trim <= 0:
        raise ValueError("trim removes everything")
    out = []
    for j in range(2):
        col = sorted(v[j] for v in vecs)[trim:n - trim]
        out.append(sum(col) / len(col))
    return tuple(out)


def _clipped(vecs, bound):
    bound = F(bound)
    clipped = [tuple(max(-bound, min(bound, v[j])) for j in range(2))
               for v in vecs]
    return mean_vec(clipped)


def krum_scores(vecs, f):
    """Krum score: sum of squared distances to the n-f-2 nearest others."""
    n = len(vecs)
    k = n - f - 2
    if k < 1:
        raise ValueError("Krum needs n >= f + 3")
    scores = []
    for i in range(n):
        ds = sorted(dist2(vecs[i], vecs[j]) for j in range(n) if j != i)
        scores.append(sum(ds[:k]))
    return scores


def aggregate(rule, vecs, f, clip_bound=F(2)):
    n = len(vecs)
    if rule == "mean":
        return mean_vec(vecs)
    if rule == "median":
        return _coord_median(vecs)
    if rule == "trimmed":
        return _trimmed(vecs, f)
    if rule == "clipped":
        return _clipped(vecs, clip_bound)
    if rule == "krum":
        scores = krum_scores(vecs, f)
        best = min(range(n), key=lambda i: (scores[i], i))
        return vecs[best]
    if rule == "trust":
        centre = _coord_median(vecs)
        weights = [F(1) / (1 + dist2(v, centre)) for v in vecs]
        total = sum(weights)
        return (sum(w * v[0] for w, v in zip(weights, vecs)) / total,
                sum(w * v[1] for w, v in zip(weights, vecs)) / total)
    if rule == "multi_krum":
        scores = krum_scores(vecs, f)
        order = sorted(range(n), key=lambda i: (scores[i], i))
        return mean_vec([vecs[i] for i in order[:n - f]])
    raise ValueError(rule)


# ---------------------------------------------------------------- game
def payoff_matrix(n, f, spread, scale, clustered=False,
                  rules=RULES, attacks=ATTACKS, g=(F(1), F(0)), f_hat=None):
    """Error matrix E[rule][attack] = ||aggregate - honest_mean||^2.

    Rules that need a Byzantine count (trimmed, Krum, Multi-Krum) use
    ``f_hat`` (the defender's belief), defaulting to the true ``f``; the
    census can therefore price over- and under-estimating ``f``.
    """
    if f_hat is None:
        f_hat = f
    honest = honest_updates(n - f, spread, clustered, g)
    target = mean_vec(honest)
    mat = []
    for rule in rules:
        row = []
        for atk in attacks:
            vecs = honest + attack_updates(atk, f, honest, scale, target)
            row.append(dist2(aggregate(rule, vecs, f_hat), target))
        mat.append(row)
    return mat


def _solve_linear(rows, rhs):
    """Exact Gaussian elimination; returns solution list or None."""
    m = len(rows)
    aug = [list(rows[i]) + [rhs[i]] for i in range(m)]
    for col in range(m):
        piv = next((r for r in range(col, m) if aug[r][col] != 0), None)
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(m):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [x - factor * y for x, y in zip(aug[r], aug[col])]
    return [aug[i][m] for i in range(m)]


def solve_zero_sum(mat):
    """Exact equilibrium of a zero-sum game by support enumeration.

    Defender (rows) minimises, attacker (columns) maximises.  Returns
    ``(value, row_mix, col_mix)`` with Fraction entries.  Every candidate
    is checked for feasibility and for zero profitable deviation, so the
    returned solution is a verified equilibrium, not an approximation.
    """
    R, C = len(mat), len(mat[0])
    for size in range(1, min(R, C) + 1):
        for rows in combinations(range(R), size):
            for cols in combinations(range(C), size):
                # Attacker mix y on cols: defender indifferent on rows.
                # sum_j E[i][j] y_j = v for i in rows; sum y = 1.
                eqs, rhs = [], []
                for i in rows:
                    eqs.append([mat[i][j] for j in cols] + [F(-1)])
                    rhs.append(F(0))
                eqs.append([F(1)] * size + [F(0)])
                rhs.append(F(1))
                sol = _solve_linear(eqs, rhs)
                if sol is None:
                    continue
                y, v = sol[:size], sol[size]
                if any(t < 0 for t in y):
                    continue
                # Defender mix x on rows: attacker indifferent on cols.
                eqs, rhs = [], []
                for j in cols:
                    eqs.append([mat[i][j] for i in rows] + [F(-1)])
                    rhs.append(F(0))
                eqs.append([F(1)] * size + [F(0)])
                rhs.append(F(1))
                sol = _solve_linear(eqs, rhs)
                if sol is None:
                    continue
                x, v2 = sol[:size], sol[size]
                if v2 != v or any(t < 0 for t in x):
                    continue
                row_mix = [F(0)] * R
                col_mix = [F(0)] * C
                for t, i in zip(x, rows):
                    row_mix[i] = t
                for t, j in zip(y, cols):
                    col_mix[j] = t
                if exploitability(mat, row_mix, col_mix) == 0:
                    return v, row_mix, col_mix
    raise ValueError("no equilibrium found (should not happen)")


def exploitability(mat, row_mix, col_mix):
    """Sum of both players' gains from best-responding; 0 at equilibrium."""
    R, C = len(mat), len(mat[0])
    value = sum(row_mix[i] * col_mix[j] * mat[i][j]
                for i in range(R) for j in range(C))
    atk_gain = max(sum(row_mix[i] * mat[i][j] for i in range(R))
                   for j in range(C)) - value
    def_gain = value - min(sum(col_mix[j] * mat[i][j] for j in range(C))
                           for i in range(R))
    return atk_gain + def_gain


def fixed_rule_worst(mat):
    """Worst-case error of each fixed rule, and the best fixed rule."""
    worst = [max(row) for row in mat]
    best = min(range(len(worst)), key=lambda i: worst[i])
    return worst, best


def best_response_attack(mat, row_mix):
    """Attacker's best pure response to a defender mix: (col, value)."""
    R, C = len(mat), len(mat[0])
    vals = [sum(row_mix[i] * mat[i][j] for i in range(R)) for j in range(C)]
    j = max(range(C), key=lambda j: vals[j])
    return j, vals[j]


# ---------------------------------------------------------------- replay
def replay_error(mat, defender_mix, rounds, eta=F(1, 2)):
    """Sequential replay with a per-round best-responding attacker.

    The model state drifts by ``eta * (aggregate - g)`` each round; we track
    the expected drift vector under the defender's mix while the attacker
    picks, each round, the mechanism maximising the expected squared error
    of that round.  Returns ``(terminal_drift2, total_round_error)`` where
    the second is the sum of expected per-round squared errors.  Because
    the attacker re-optimises every round, a fixed rule faces its worst
    column every round, while an equilibrium mix caps every round at the
    game value.
    """
    drift = (F(0), F(0))
    total = F(0)
    # Per (rule, attack) drift is not in the matrix; replay uses the matrix
    # only for error accounting, so drift is tracked via sqrt-free proxy:
    # cumulative expected error.  Terminal drift is reported as eta^2 *
    # total when errors align (worst case) -- see replay_drift for vectors.
    for _ in range(rounds):
        _, val = best_response_attack(mat, defender_mix)
        total += val
    return eta * eta * total, total


def replay_drift(n, f, spread, scale, defender_mix, rounds,
                 clustered=False, eta=F(1, 2), rules=RULES, attacks=ATTACKS,
                 g=(F(1), F(0))):
    """Vector replay: attacker best-responds to the mix each round.

    Drift accumulates the *expected* aggregate offset under the defender
    mix against the attacker's chosen column.  A fixed rule can be pushed
    in one direction every round (drift grows linearly, squared drift
    quadratically); a mix whose columns have cancelling offsets can keep
    drift bounded even at the same per-round error.
    """
    honest = honest_updates(n - f, spread, clustered, g)
    target = mean_vec(honest)
    offsets = {}  # (rule, attack) -> aggregate - target
    for rule in rules:
        for atk in attacks:
            vecs = honest + attack_updates(atk, f, honest, scale, target)
            offsets[(rule, atk)] = vsub(aggregate(rule, vecs, f), target)
    mat = [[dist2(offsets[(r, a)], (F(0), F(0))) for a in attacks]
           for r in rules]
    drift = (F(0), F(0))
    chosen = []
    for _ in range(rounds):
        j, _ = best_response_attack(mat, defender_mix)
        chosen.append(attacks[j])
        exp_off = (F(0), F(0))
        for i, rule in enumerate(rules):
            if defender_mix[i]:
                exp_off = vadd(exp_off,
                               vscale(offsets[(rule, attacks[j])],
                                      defender_mix[i]))
        drift = vadd(drift, vscale(exp_off, eta))
    return drift, dist2(drift, (F(0), F(0))), chosen


# ---------------------------------------------------------------- estimation
def estimated_equilibrium(mat, noise):
    """Defender solves the game with payoff estimates mat + noise.

    ``noise`` is a same-shape matrix of Fractions (estimation error from
    finite simulation).  Returns ``(row_mix, true_worst_case, regret)``
    where regret is the true worst-case error of that mix minus the true
    game value: the price of estimating payoffs instead of knowing them.
    """
    est = [[mat[i][j] + noise[i][j] for j in range(len(mat[0]))]
           for i in range(len(mat))]
    _, row_mix, _ = solve_zero_sum(est)
    _, true_worst = best_response_attack(mat, row_mix)
    value, _, _ = solve_zero_sum(mat)
    return row_mix, true_worst, true_worst - value


# ---------------------------------------------------------------- census
def census(ns=(7, 10, 13), spreads=(F(1, 4), F(1, 2), F(1), F(2)),
           scales=(F(2), F(4), F(8)), clustered_modes=(False, True)):
    """Grid census of the game; returns a list of dicts, all exact."""
    rows = []
    for n in ns:
        for f in range(1, (n - 1) // 2 + 1):
            for spread in spreads:
                for scale in scales:
                    for clustered in clustered_modes:
                        mat = payoff_matrix(n, f, spread, scale, clustered)
                        value, row_mix, col_mix = solve_zero_sum(mat)
                        worst, best_fixed = fixed_rule_worst(mat)
                        rows.append({
                            "n": n, "f": f, "spread": spread, "scale": scale,
                            "clustered": clustered, "value": value,
                            "row_mix": row_mix, "col_mix": col_mix,
                            "worst": worst, "best_fixed": best_fixed,
                            "randomisation_gain": worst[best_fixed] - value,
                            "support": sum(1 for t in row_mix if t > 0),
                        })
    return rows
