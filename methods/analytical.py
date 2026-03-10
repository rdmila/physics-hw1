import sys

sys.path.insert(0, ".")
import numpy as np
from sympy import symbols, Function, dsolve, Eq, Derivative, Matrix
import sympy as sp
sp.init_printing()
from model import Node
from forces import force_on_node
from energy import kinetic_energy, potential_energy


def get_F_sym(node: Node, x_sym: sp.Symbol, y_sym: sp.Symbol) -> sp.Matrix:
    Fx = 0
    Fy = 0
    connected_nodes = []
    for spring in node.springs:
        other = spring.node2 if spring.node1 == node else spring.node1
        if other not in connected_nodes:
            connected_nodes.append((other, spring))

    node_prefix = "b" if not node.is_fixed else "f"

    for other, spring in connected_nodes:
        other_prefix = "f" if other.is_fixed else "b"
        
        xo = sp.symbols(f"x_{other_prefix}{other.id}")
        yo = sp.symbols(f"y_{other_prefix}{other.id}")
        k = sp.symbols(f"k_{node_prefix}{node.id}_{other_prefix}{other.id}")
        l0 = sp.symbols(f"l_{node_prefix}{node.id}_{other_prefix}{other.id}")
        dx = x_sym - xo
        dy = y_sym - yo
        dist = sp.sqrt(dx**2 + dy**2)
        force_mag = -k * (dist - l0)
        unit_x = dx / dist
        unit_y = dy / dist
        Fx += force_mag * unit_x
        Fy += force_mag * unit_y
    return Matrix([Fx, Fy])


def get_force_with_fixed_anchors(
    node: Node, x_sym: sp.Symbol, y_sym: sp.Symbol
) -> sp.Matrix:
    F_sym = get_F_sym(node, x_sym, y_sym)

    subs_dict = {}
    node_prefix = "b" if not node.is_fixed else "f"
    
    for spring in node.springs:
        other = spring.node2 if spring.node1 == node else spring.node1
        other_prefix = "f" if other.is_fixed else "b"
        subs_dict[sp.symbols(f"k_{node_prefix}{node.id}_{other_prefix}{other.id}")] = spring.k
        subs_dict[sp.symbols(f"l_{node_prefix}{node.id}_{other_prefix}{other.id}")] = spring.rest_length
        other_x = sp.symbols(f"x_{other_prefix}{other.id}")
        other_y = sp.symbols(f"y_{other_prefix}{other.id}")
        subs_dict[other_x] = other.position[0]
        subs_dict[other_y] = other.position[1]

    return F_sym.subs(subs_dict)


def get_equations(node: Node, r0: np.ndarray, x, y, x_func, y_func, t):
    m = node.mass

    F_sym = get_force_with_fixed_anchors(node, x, y)

    subs_dict = {x: r0[0], y: r0[1]}
    F0_sym = F_sym.subs(subs_dict)

    J_sym = F_sym.jacobian([x, y])
    J_num_sym = J_sym.subs(subs_dict)

    eq1 = Eq(
        m * Derivative(x_func, t, 2),
        F0_sym[0]
        + J_num_sym[0, 0] * (x_func - r0[0])
        + J_num_sym[0, 1] * (y_func - r0[1]),
    )
    eq2 = Eq(
        m * Derivative(y_func, t, 2),
        F0_sym[1]
        + J_num_sym[1, 0] * (x_func - r0[0])
        + J_num_sym[1, 1] * (y_func - r0[1]),
    )

    return eq1, eq2, F_sym


def get_ics(r0: np.ndarray, v0: np.ndarray, x_func, y_func, t):
    return {
        x_func.subs(t, 0): r0[0],
        y_func.subs(t, 0): r0[1],
        Derivative(x_func, t).subs(t, 0): v0[0],
        Derivative(y_func, t).subs(t, 0): v0[1],
    }


def get_sol(eq1, eq2, ics):
    return dsolve([eq1, eq2], ics=ics)


def solve_analytical(
    node: Node, dt: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    r0 = node.position.copy()
    v0 = node.velocity.copy()

    x, y = symbols("x y", real=True)
    t = symbols("t")

    x_func = Function("x")(t)
    y_func = Function("y")(t)

    eq1, eq2, F_sym = get_equations(node, r0, x, y, x_func, y_func, t)

    ics = get_ics(r0, v0, x_func, y_func, t)

    sol = get_sol(eq1, eq2, ics)

    x_sol = sol[0].rhs
    y_sol = sol[1].rhs
    vx_sol = sp.diff(x_sol, t)
    vy_sol = sp.diff(y_sol, t)

    t_val = dt
    new_pos = np.array([float(x_sol.subs(t, t_val)), float(y_sol.subs(t, t_val))])
    new_vel = np.array([float(vx_sol.subs(t, t_val)), float(vy_sol.subs(t, t_val))])

    ke = kinetic_energy(node)
    pe = potential_energy(node)

    return new_pos, new_vel, ke, pe


def get_report(node: Node, dt: float, system_name: str = ""):
    if system_name:
        print(f"## {system_name}")
    
    sp.init_printing(use_latex=True)

    r0 = node.position.copy()
    v0 = node.velocity.copy()

    x, y = symbols("x y", real=True)
    t = symbols("t")

    x_func = Function("x")(t)
    y_func = Function("y")(t)

    F_sym = get_F_sym(node, x, y)

    eq1, eq2, _ = get_equations(node, r0, x, y, x_func, y_func, t)

    ics = get_ics(r0, v0, x_func, y_func, t)

    sol = get_sol(eq1, eq2, ics)

    from IPython.display import display

    print("Symbolic force:")
    display(F_sym)
    print("Linearized equation 1:")
    display(eq1.evalf(1))
    print("Linearized equation 2:")
    display(eq2.evalf(1))
    print("Initial conditions:")
    ics_num = {}
    for k, v in ics.items():
        try:
            ics_num[k] = v.evalf(1)
        except AttributeError:
            ics_num[k] = float(v)
    display(ics_num)
    print("Solution:")
    display([s.evalf(1) for s in sol])
