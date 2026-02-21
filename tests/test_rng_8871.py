#Mohammadreza Zia
#400108871
from src.rng_8871 import LCG

def test_lcg_repeatable():
    a=LCG(123).sample(5)
    b=LCG(123).sample(5)
    assert (a==b).all()
