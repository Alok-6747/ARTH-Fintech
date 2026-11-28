import unittest
from arth_16_main import LoanApplication,build_features,calculate_emi,ArthCreditEngine
class TestFinance(unittest.TestCase):
    def test_zero_interest(self): self.assertEqual(calculate_emi(120000,0,12),10000)
    def test_features(self):
        a=LoanApplication('Retail',800000,560000,40000,600000,1000000,750,6,24,.18,1)
        x=build_features(a).iloc[0]
        self.assertEqual(x.operating_profit,240000)
        self.assertAlmostEqual(x.dscr_proxy,240000/x.total_monthly_emi)
    def test_invalid(self):
        a=LoanApplication('Retail',0,560000,40000,600000,1000000,750,6,24,.18,1)
        with self.assertRaises(ValueError): build_features(a)
if __name__=='__main__': unittest.main()
