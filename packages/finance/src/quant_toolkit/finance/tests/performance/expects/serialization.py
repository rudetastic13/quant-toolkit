"""
serialization expects - Regression Test
"""

ratios = '''
| benchmark (object)               | impl (object)   |   ratio (float64) |
|:---------------------------------|:----------------|------------------:|
| document: swap                   | loads           |    8.889058988584 |
| document: swap                   | dumps           |    3.618032178693 |
| document: leg, 118 coupon events | loads           |    8.046466158027 |
| document: leg, 118 coupon events | dumps           |    4.880788204562 |
'''
