import sys
sys.path.insert(0, '.')
from methods.euler import euler_explicit, euler_semi, euler_implicit
from methods.verlet import verlet_step
from methods.analytical import solve_analytical