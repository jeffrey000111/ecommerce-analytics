"""
A/B Testing Framework
Statistical significance testing for recommendation system evaluation.
"""
import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower
from dataclasses import dataclass
from typing import Optional


@dataclass
class ABTestResult:
    metric: str
    control_mean: float
    treatment_mean: float
    lift_pct: float
    p_value: float
    t_statistic: float
    significant: bool
    alpha: float


class ABTest:
    def __init__(self, control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05):
        self.control = np.array(control)
        self.treatment = np.array(treatment)
        self.alpha = alpha

    def run(self, metric_name: str = 'metric') -> ABTestResult:
        t_stat, p_value = stats.ttest_ind(self.treatment, self.control)
        lift = (self.treatment.mean() - self.control.mean()) / self.control.mean() * 100
        return ABTestResult(
            metric=metric_name,
            control_mean=round(float(self.control.mean()), 4),
            treatment_mean=round(float(self.treatment.mean()), 4),
            lift_pct=round(lift, 2),
            p_value=round(float(p_value), 4),
            t_statistic=round(float(t_stat), 4),
            significant=bool(p_value < self.alpha),
            alpha=self.alpha
        )

    def power_analysis(self, power: float = 0.8) -> int:
        pooled_std = np.sqrt((self.control.std()**2 + self.treatment.std()**2) / 2)
        effect_size = abs(self.treatment.mean() - self.control.mean()) / pooled_std
        analysis = TTestIndPower()
        n = analysis.solve_power(effect_size=effect_size, alpha=self.alpha, power=power)
        return int(np.ceil(n))


def simulate_recommendation_ab_test(n_users: int = 5000, seed: int = 42) -> dict:
    """Simulate A/B test comparing keyword search vs recommendation system."""
    np.random.seed(seed)

    control_ctr = np.random.binomial(1, 0.08, n_users)
    treatment_ctr = np.random.binomial(1, 0.112, n_users)
    control_rev = np.where(control_ctr, np.random.lognormal(4.0, 0.6, n_users), 0)
    treatment_rev = np.where(treatment_ctr, np.random.lognormal(4.1, 0.6, n_users), 0)

    ctr_test = ABTest(control_ctr, treatment_ctr)
    rev_test = ABTest(control_rev, treatment_rev)

    ctr_result = ctr_test.run('CTR')
    rev_result = rev_test.run('Revenue per user')
    min_sample = ctr_test.power_analysis()

    return {
        'ctr': ctr_result,
        'revenue': rev_result,
        'min_sample_size': min_sample,
        'actual_sample_size': n_users
    }


if __name__ == '__main__':
    results = simulate_recommendation_ab_test()
    print("=== A/B Test: Keyword Search vs Recommendation System ===")
    for key in ['ctr', 'revenue']:
        r = results[key]
        sig = '✓ significant' if r.significant else '✗ not significant'
        print(f"\n{r.metric}:")
        print(f"  Control: {r.control_mean:.4f} | Treatment: {r.treatment_mean:.4f}")
        print(f"  Lift: +{r.lift_pct}% | p={r.p_value} | {sig}")
    print(f"\nMin sample size (80% power): {results['min_sample_size']} per group")
    print(f"Actual sample size: {results['actual_sample_size']} per group ✓")
