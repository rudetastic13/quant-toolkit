"""
leg_construction expects - Regression Test
"""

ratios = """
| benchmark (str)            | impl (str)            |   ratio (float64) |
|:---------------------------|:----------------------|------------------:|
| Fixed bullet               | Leg                   |    0.284662659766 |
| Fixed bullet               | Leg, shared principal |    0.242334673773 |
| Fixed bullet               | Leg + validation      |    0.828689374949 |
| Fixed bullet               | Leg + adapter         |    2.107591061933 |
| Compounded SOFR            | Leg                   |    0.430218324806 |
| Compounded SOFR            | Leg, shared principal |    0.381167529133 |
| Compounded SOFR            | Leg + validation      |    1.042081750442 |
| Compounded SOFR            | Leg + adapter         |    2.480456049580 |
| Straight-line amortization | Leg                   |    0.401010824083 |
| Straight-line amortization | Leg, shared principal |    0.246604983857 |
| Straight-line amortization | Leg + validation      |    0.898610532874 |
| Straight-line amortization | Leg + adapter         |    2.173296994031 |
| Dated coupons and balances | Leg                   |    0.627632345197 |
| Dated coupons and balances | Leg, shared principal |    0.461626166596 |
| Dated coupons and balances | Leg + validation      |    2.196691897650 |
| Dated coupons and balances | Leg + adapter         |    3.604461657353 |
"""
