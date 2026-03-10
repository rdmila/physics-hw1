import sys
sys.path.insert(0, '.')
import numpy as np
from model import Node
from forces import force_on_node
from energy import kinetic_energy, potential_energy

def euler_explicit(node: Node, dt: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    pos = node.position.copy()
    vel = node.velocity.copy()
    acc = force_on_node(node) / node.mass
    
    new_vel = vel + dt * acc
    new_pos = pos + dt * vel
    
    node.position = new_pos
    ke = 0.5 * node.mass * np.dot(new_vel, new_vel)
    pe = potential_energy(node)
    node.position = pos
    
    return new_pos, new_vel, ke, pe

def euler_semi(node: Node, dt: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    pos = node.position.copy()
    vel = node.velocity.copy()
    
    acc = force_on_node(node) / node.mass
    new_vel = vel + dt * acc
    new_pos = pos + dt * new_vel
    
    node.position = new_pos
    ke = 0.5 * node.mass * np.dot(new_vel, new_vel)
    pe = potential_energy(node)
    node.position = pos
    
    return new_pos, new_vel, ke, pe

def euler_implicit(node: Node, dt: float, tol: float = 1e-8, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray, float, float]:
    pos = node.position.copy()
    vel = node.velocity.copy()
    
    new_pos = pos + dt * vel
    new_vel = vel
    
    for _ in range(max_iter):
        node.position = new_pos
        acc = force_on_node(node) / node.mass
        candidate_vel = vel + dt * acc
        candidate_pos = pos + dt * candidate_vel
        
        if np.linalg.norm(candidate_pos - new_pos) < tol:
            new_pos = candidate_pos
            new_vel = candidate_vel
            break
        new_pos = candidate_pos
        new_vel = candidate_vel
    
    node.position = new_pos
    ke = 0.5 * node.mass * np.dot(new_vel, new_vel)
    pe = potential_energy(node)
    node.position = pos
    
    return new_pos, new_vel, ke, pe