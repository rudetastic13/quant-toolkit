"""
leg_compilation expects - Regression Test
"""

ratios = '''
| benchmark (object)                   | impl (object)   |   ratio (float64) |
|:-------------------------------------|:----------------|------------------:|
| Fixed bullet                         | Leg + adapter   |    1.167474603447 |
| Fixed bullet                         | Leg direct      |    0.923167079800 |
| Compounded SOFR                      | Leg + adapter   |    1.130462814832 |
| Compounded SOFR                      | Leg direct      |    0.964825318549 |
| Straight-line amortization           | Leg + adapter   |    1.081429194718 |
| Straight-line amortization           | Leg direct      |    0.943155165836 |
| Dated coupons and balances           | Leg + adapter   |    1.257663043323 |
| Dated coupons and balances           | Leg direct      |    1.223167155232 |
| Book of 50 fixed vs compounded swaps | Leg + adapter   |    1.063980214201 |
| Book of 50 fixed vs compounded swaps | Leg direct      |    0.981892182557 |
'''
