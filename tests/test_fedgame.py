import unittest
from fractions import Fraction as F

from fedgame.core import (
    ATTACKS, RULES, aggregate, attack_updates, best_response_attack,
    census, dist2, estimated_equilibrium, exploitability, fixed_rule_worst,
    honest_updates, krum_scores, mean_vec, payoff_matrix, replay_drift,
    solve_zero_sum,
)


class TestModel(unittest.TestCase):
    def test_honest_mean_is_target(self):
        honest = honest_updates(7, F(1, 2))
        self.assertEqual(len(honest), 7)
        self.assertTrue(all(isinstance(c, F) for v in honest for c in v))

    def test_clustered_two_sides(self):
        honest = honest_updates(8, F(2), clustered=True)
        xs = [v[0] for v in honest]
        self.assertTrue(any(x > 2 for x in xs))
        self.assertTrue(any(x < 0 for x in xs))

    def test_mean_error_grows_quadratically_in_scale(self):
        # Mean under signflip: offset is linear in scale, error quadratic.
        e1 = payoff_matrix(10, 2, F(1, 2), F(4))[0][0]
        e2 = payoff_matrix(10, 2, F(1, 2), F(16))[0][0]
        self.assertGreater(e2, 10 * e1)  # ~quadratic once scale dominates

    def test_extremes_cancel_for_mean(self):
        # Symmetric extremes with even f: mean error is the honest-only
        # shrinkage, far below the shift attack at the same scale.
        mat = payoff_matrix(10, 2, F(1, 2), F(8))
        self.assertLess(mat[0][ATTACKS.index("extremes")],
                        mat[0][ATTACKS.index("shift")] / 10)

    def test_multi_krum_recovers_honest_mean_when_separated(self):
        # Correct f + far attacks: Multi-Krum selects exactly the honest
        # set, so its error is exactly zero.
        mat = payoff_matrix(10, 3, F(1), F(4), clustered=True)
        row = mat[RULES.index("multi_krum")]
        self.assertTrue(all(x == 0 for x in row))

    def test_krum_catastrophe_when_f_exceeds_neighbours(self):
        # Krum scores use k = n-f-2 neighbours; a colluding cluster of
        # f > k identical points fills its own score with zeros and wins.
        mat = payoff_matrix(7, 3, F(1, 2), F(4))
        self.assertEqual(mat[RULES.index("krum")][ATTACKS.index("collude")],
                         F(32))
        mat_ok = payoff_matrix(10, 3, F(1, 2), F(4))
        self.assertLess(mat_ok[RULES.index("krum")][ATTACKS.index("collude")],
                        F(1, 10))

    def test_krum_scores_colluding_cluster_zero(self):
        honest = honest_updates(4, F(1, 2))
        vecs = honest + [(F(5), F(5))] * 3
        scores = krum_scores(vecs, 3)
        self.assertEqual(scores[-1], F(0))  # k=2 neighbours are fellow colluders

    def test_median_bounded_in_scale(self):
        for scale in (F(4), F(16), F(64)):
            mat = payoff_matrix(10, 3, F(1), scale, clustered=True)
            self.assertLess(mat[RULES.index("median")][0], F(2))

    def test_f_hat_underestimate_hurts_multi_krum(self):
        good = payoff_matrix(13, 3, F(1), F(4), clustered=True, f_hat=3)
        bad = payoff_matrix(13, 3, F(1), F(4), clustered=True, f_hat=1)
        i = RULES.index("multi_krum")
        self.assertEqual(max(good[i]), F(0))
        self.assertGreater(max(bad[i]), F(1, 2))

    def test_f_hat_overestimate_also_hurts(self):
        exact = payoff_matrix(13, 3, F(1), F(4), clustered=True, f_hat=3)
        over = payoff_matrix(13, 3, F(1), F(4), clustered=True, f_hat=5)
        v_exact, _, _ = solve_zero_sum(exact)
        v_over, _, _ = solve_zero_sum(over)
        self.assertEqual(v_exact, F(0))
        self.assertGreater(v_over, F(0))


class TestSolver(unittest.TestCase):
    def test_pure_saddle(self):
        mat = [[F(1), F(3)], [F(2), F(4)]]
        v, x, y = solve_zero_sum(mat)
        self.assertEqual(v, F(3))  # row 1, attacker column 2
        self.assertEqual(exploitability(mat, x, y), F(0))

    def test_matching_pennies(self):
        mat = [[F(1), F(-1)], [F(-1), F(1)]]
        v, x, y = solve_zero_sum(mat)
        self.assertEqual(v, F(0))
        self.assertEqual(x, [F(1, 2), F(1, 2)])
        self.assertEqual(y, [F(1, 2), F(1, 2)])

    def test_rock_paper_scissors(self):
        mat = [[F(0), F(-1), F(1)], [F(1), F(0), F(-1)], [F(-1), F(1), F(0)]]
        v, x, y = solve_zero_sum(mat)
        self.assertEqual(v, F(0))
        self.assertEqual(x, [F(1, 3)] * 3)

    def test_equilibrium_verified_on_game_matrices(self):
        for clustered in (False, True):
            for scale in (F(1, 2), F(1), F(2), F(4)):
                mat = payoff_matrix(10, 3, F(1), scale, clustered)
                v, x, y = solve_zero_sum(mat)
                self.assertEqual(exploitability(mat, x, y), F(0))
                self.assertEqual(sum(x), F(1))
                self.assertEqual(sum(y), F(1))
                worst, best = fixed_rule_worst(mat)
                self.assertLessEqual(v, worst[best])

    def test_randomisation_gain_in_clustered_stealth_regime(self):
        mat = payoff_matrix(10, 3, F(1), F(2), clustered=True)
        v, x, _ = solve_zero_sum(mat)
        worst, best = fixed_rule_worst(mat)
        self.assertGreater(sum(1 for t in x if t > 0), 1)
        self.assertLess(v, worst[best] * F(4, 5))  # >20% below best fixed

    def test_no_gain_when_multi_krum_exact(self):
        mat = payoff_matrix(10, 3, F(1), F(8), clustered=True)
        v, x, _ = solve_zero_sum(mat)
        self.assertEqual(v, F(0))
        self.assertEqual(x[RULES.index("multi_krum")], F(1))

    def test_best_response_attack(self):
        mat = payoff_matrix(10, 3, F(1), F(2), clustered=True)
        v, x, _ = solve_zero_sum(mat)
        _, val = best_response_attack(mat, x)
        self.assertEqual(val, v)


class TestReplayAndEstimation(unittest.TestCase):
    def test_replay_fixed_rule_faces_worst_column(self):
        mat = payoff_matrix(10, 3, F(1), F(2), clustered=True)
        v, x, _ = solve_zero_sum(mat)
        mean_mix = [F(1)] + [F(0)] * 6
        _, drift_mean, chosen = replay_drift(10, 3, F(1), F(2), mean_mix, 20,
                                             clustered=True)
        _, drift_eq, _ = replay_drift(10, 3, F(1), F(2), x, 20,
                                      clustered=True)
        self.assertEqual(set(chosen), {"signflip"})
        self.assertLess(drift_eq, drift_mean)

    def test_replay_drift_grows_quadratically(self):
        mean_mix = [F(1)] + [F(0)] * 6
        _, d10, _ = replay_drift(10, 3, F(1), F(2), mean_mix, 10,
                                 clustered=True)
        _, d20, _ = replay_drift(10, 3, F(1), F(2), mean_mix, 20,
                                 clustered=True)
        self.assertEqual(d20, 4 * d10)

    def test_estimation_noise_regret(self):
        mat = payoff_matrix(10, 3, F(1), F(2), clustered=True)
        zero = [[F(0)] * 6 for _ in range(7)]
        _, _, regret0 = estimated_equilibrium(mat, zero)
        self.assertEqual(regret0, F(0))
        eps = F(1, 4)
        noise = [[eps * F(((i * 7 + j * 13) % 5) - 2, 2)
                  for j in range(6)] for i in range(7)]
        _, _, regret = estimated_equilibrium(mat, noise)
        self.assertGreater(regret, F(1, 10))


class TestCensus(unittest.TestCase):
    def test_small_census_invariants(self):
        rows = census(ns=(7, 10), spreads=(F(1, 2), F(1)),
                      scales=(F(2), F(4)))
        self.assertTrue(rows)
        for r in rows:
            self.assertLessEqual(r["value"], r["worst"][r["best_fixed"]])
            self.assertEqual(sum(r["row_mix"]), F(1))
            self.assertGreaterEqual(r["randomisation_gain"], F(0))

    def test_aggregate_rules_smoke(self):
        honest = honest_updates(7, F(1, 2))
        vecs = honest + attack_updates("shift", 3, honest, F(4),
                                       mean_vec(honest))
        for rule in RULES:
            out = aggregate(rule, vecs, 3)
            self.assertEqual(len(out), 2)
            self.assertGreaterEqual(dist2(out, mean_vec(honest)), F(0))


if __name__ == "__main__":
    unittest.main()
