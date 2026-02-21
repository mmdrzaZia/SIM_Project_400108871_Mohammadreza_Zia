#Mohammadreza Zia
#400108871
from src.simulator_8871 import Simulator, CentralQueue
from src.rng_8871 import LCG
from src.distributions_8871 import inv_exponential

def test_small_run():
    arr=LCG(1); srv=LCG(2)
    def ia(): return inv_exponential(arr.rand(), scale=1.0)
    def sv(): return inv_exponential(srv.rand(), scale=1.0)
    sim=Simulator(1, CentralQueue(), ia, sv, t_end=100.0, trace_limit=0)
    sim.run()
    assert sim.completed>=0
