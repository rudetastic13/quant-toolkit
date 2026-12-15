"""
leg_construction expects - Regression Test
"""

ratios = """
| benchmark (str)            | impl (str)            |   ratio (float64) |
|:---------------------------|:----------------------|------------------:|
| Fixed bullet               | Leg                   |    0.653755602350 |
| Fixed bullet               | Leg, shared principal |    0.520593102381 |
| Fixed bullet               | Leg + adapter         |    1.893730776047 |
| Compounded SOFR            | Leg                   |    0.864037971185 |
| Compounded SOFR            | Leg, shared principal |    0.742785723289 |
| Compounded SOFR            | Leg + adapter         |    2.137543914983 |
| Straight-line amortization | Leg                   |    1.063464484944 |
| Straight-line amortization | Leg, shared principal |    0.720937046750 |
| Straight-line amortization | Leg + adapter         |    2.347184086409 |
| Dated coupons and balances | Leg                   |    1.272644927709 |
| Dated coupons and balances | Leg, shared principal |    0.980683252962 |
| Dated coupons and balances | Leg + adapter         |    2.292530927925 |
"""
