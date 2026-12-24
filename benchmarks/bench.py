"""Benchmark tables for fedgame-lab (all numbers exact Fractions)."""

from fractions import Fraction as F

from fedgame.core import (
    ATTACKS, RULES, best_response_attack, census, estimated_equilibrium,
    fixed_rule_worst, payoff_matrix, replay_drift, solve_zero_sum,
)


def fmt(x):
    return f"{float(x):.4f}"


def table_matrix():
    print("== 1. Payoff matrix, n=10 f=3 spread=1 scale=2 clustered ==")
    mat = payoff_matrix(10, 3, F(1), F(2), clustered=True)
    print("rule\\attack  " + " ".join(f"{a:>11}" for a in ATTACKS))
    for rule, row in zip(RULES, mat):
        print(f"{rule:>12} " + " ".join(f"{fmt(x):>11}" for x in row))
    v, x, y = solve_zero_sum(mat)
    worst, best = fixed_rule_worst(mat)
    print(f"value={fmt(v)} mix=" +
          str({RULES[i]: round(float(t), 3) for i, t in enumerate(x) if t}) +
          f" best fixed={RULES[best]} worst={fmt(worst[best])}")


def table_scale():
    print("\n== 2. Attack scale sweep, n=10 f=3 spread=1 ==")
    for clustered in (False, True):
        print(f"clustered={clustered}")
        for scale in (F(1, 4), F(1, 2), F(1), F(2), F(4), F(8)):
            mat = payoff_matrix(10, 3, F(1), scale, clustered)
            v, x, _ = solve_zero_sum(mat)
            worst, best = fixed_rule_worst(mat)
            print(f"  scale={str(scale):>4} value={fmt(v)} "
                  f"best_fixed={RULES[best]}({fmt(worst[best])}) "
                  f"mean_worst={fmt(worst[0])} support="
                  f"{sum(1 for t in x if t > 0)}")


def table_breakdown():
    print("\n== 3. Breakdown in f, n=13 spread=1 scale=4 clustered ==")
    for f in range(1, 7):
        mat = payoff_matrix(13, f, F(1), F(4), clustered=True)
        v, _, _ = solve_zero_sum(mat)
        worst, _ = fixed_rule_worst(mat)
        print(f"  f={f} k_krum={13 - f - 2} value={fmt(v)} " +
              " ".join(f"{RULES[i]}={fmt(worst[i])}" for i in range(len(RULES))))


def table_f_hat():
    print("\n== 4. Defender belief f_hat, true f=3, n=13 clustered scale=4 ==")
    for fh in range(0, 7):
        mat = payoff_matrix(13, 3, F(1), F(4), clustered=True, f_hat=fh)
        v, _, _ = solve_zero_sum(mat)
        worst, _ = fixed_rule_worst(mat)
        print(f"  f_hat={fh} value={fmt(v)} trimmed_worst={fmt(worst[2])} "
              f"multi_krum_worst={fmt(worst[5])}")


def table_census():
    print("\n== 5. Census over (n, f, spread, scale, clustered) ==")
    rows = census()
    sup = [r for r in rows if r["support"] > 1]
    print(f"  rows={len(rows)} support>1: {len(sup)} "
          f"({len(sup) / len(rows):.2%}) value=0 rows: "
          f"{sum(1 for r in rows if r['value'] == 0)}")
    for clustered in (False, True):
        sub = [r for r in rows if r["clustered"] == clustered]
        mean_v = sum(r["value"] for r in sub) / len(sub)
        print(f"  clustered={clustered} mean value={fmt(mean_v)} "
              f"support>1: {sum(1 for r in sub if r['support'] > 1)}/{len(sub)}")
    top = max(rows, key=lambda r: r["randomisation_gain"])
    print(f"  max randomisation gain={fmt(top['randomisation_gain'])} at "
          f"n={top['n']} f={top['f']} spread={top['spread']} "
          f"scale={top['scale']} clustered={top['clustered']}")


def table_replay():
    print("\n== 6. Sequential replay, 20 rounds, attacker best-responds ==")
    mat = payoff_matrix(10, 3, F(1), F(2), clustered=True)
    v, x, _ = solve_zero_sum(mat)
    mixes = [("mean", [F(1)] + [F(0)] * 6),
             ("trimmed", [F(0), F(0), F(1)] + [F(0)] * 4),
             ("krum", [F(0)] * 4 + [F(1), F(0), F(0)]),
             ("equilibrium", x)]
    for name, mix in mixes:
        _, drift2, chosen = replay_drift(10, 3, F(1), F(2), mix, 20,
                                         clustered=True)
        _, per_round = best_response_attack(mat, mix)
        print(f"  {name:>12} per-round worst={fmt(per_round)} "
              f"drift^2(20)={fmt(drift2)} attacks={sorted(set(chosen))}")


def table_estimation():
    print("\n== 7. Payoff estimation noise -> equilibrium regret ==")
    mat = payoff_matrix(10, 3, F(1), F(2), clustered=True)
    for eps in (F(0), F(1, 100), F(1, 20), F(1, 10), F(1, 4), F(1, 2)):
        noise = [[eps * F(((i * 7 + j * 13) % 5) - 2, 2)
                  for j in range(6)] for i in range(7)]
        _, worst, regret = estimated_equilibrium(mat, noise)
        print(f"  eps={str(eps):>5} true worst={fmt(worst)} "
              f"regret={fmt(regret)}")


def table_krum_condition():
    print("\n== 8. Krum neighbour condition f vs k=n-f-2, scale=4 ==")
    for n, f in ((13, 5), (13, 6), (10, 3), (10, 4), (7, 2), (7, 3)):
        mat = payoff_matrix(n, f, F(1, 2), F(4))
        worst, _ = fixed_rule_worst(mat)
        print(f"  n={n} f={f} k={n - f - 2} krum_worst={fmt(worst[4])} "
              f"multi_krum_worst={fmt(worst[5])} median_worst={fmt(worst[1])}")


if __name__ == "__main__":
    table_matrix()
    table_scale()
    table_breakdown()
    table_f_hat()
    table_census()
    table_replay()
    table_estimation()
    table_krum_condition()
