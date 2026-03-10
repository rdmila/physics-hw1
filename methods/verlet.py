import sys
sys.path.insert(0, '.')
import numpy as np
from model import Node
from forces import force_on_node
from energy import kinetic_energy, potential_energy

def verlet_step(node: Node, dt: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    pos = node.position.copy()
    vel = node.velocity.copy()
    old_pos = node.old_position if node.old_position is not None else pos - dt * vel
    
    acc = force_on_node(node) / node.mass
    new_pos = 2 * pos - old_pos + dt ** 2 * acc
    new_vel = (new_pos - old_pos) / (2 * dt)
    
    node.position = new_pos
    ke = 0.5 * node.mass * np.dot(new_vel, new_vel)
    pe = potential_energy(node)
    node.position = pos
    
    node.old_position = pos
    
    return new_pos, new_vel, ke, pe