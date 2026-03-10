from dataclasses import dataclass
from typing import Callable
import numpy as np
from model import System, Node

MethodFunc = Callable[[Node, float], tuple[np.ndarray, np.ndarray, float, float]]

@dataclass
class State:
    positions: dict[int, tuple[float, float]]
    velocities: dict[int, tuple[float, float]]
    KE: float
    PE: float

def simulate(system: System, dt: float, steps: int, method: MethodFunc) -> list[State]:
    history = []
    
    for _ in range(steps):
        ke_total = 0.0
        pe_total = 0.0
        
        new_states = {}
        
        for node in system.movable_nodes():
            new_pos, new_vel, ke, pe = method(node, dt)
            new_states[node.id] = (new_pos, new_vel)
            ke_total += ke
            pe_total += pe
        
        for node_id, (new_pos, new_vel) in new_states.items():
            node = system.nodes[node_id]
            node.position = new_pos
            node.velocity = new_vel
        
        positions = {n.id: tuple(n.position) for n in system.nodes.values()}
        velocities = {n.id: tuple(n.velocity) for n in system.nodes.values()}
        history.append(State(positions, velocities, ke_total, pe_total / 2))
    
    return history