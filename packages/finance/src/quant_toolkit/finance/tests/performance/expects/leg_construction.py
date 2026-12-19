"""
leg_construction expects - Regression Test
"""

ratios = '''
| benchmark (object)         | impl (object)           |   ratio (float64) |
|:---------------------------|:------------------------|------------------:|
| Fixed bullet               | Leg, shared principal   |    0.836575056420 |
| Fixed bullet               | Leg + validation        |    3.307833666157 |
| Fixed bullet               | Leg through compilation |   46.561006627944 |
| Compounded SOFR            | Leg, shared principal   |    0.902960961048 |
| Compounded SOFR            | Leg + validation        |    2.806688213209 |
| Compounded SOFR            | Leg through compilation |   61.286303422335 |
| Straight-line amortization | Leg, shared principal   |    0.639804724842 |
| Straight-line amortization | Leg + validation        |    2.662801170048 |
| Straight-line amortization | Leg through compilation |   69.379531026692 |
| Dated coupons and balances | Leg, shared principal   |    0.745580243748 |
| Dated coupons and balances | Leg + validation        |    4.771789931539 |
| Dated coupons and balances | Leg through compilation |   42.594444899508 |
'''
