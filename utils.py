import numpy as np
import torch
import torch.nn as nn


def inverse_softplus(y):
    """
    Inverse of softplus: w = ln(exp(y) - 1)
    y must be > 0
    """
    # Clamp to prevent log(0) or negative inputs
    y = torch.clamp(y, min=1e-6)
    return torch.log(torch.exp(y) - 1.0)


def initialize_primitive_scales(point_cloud, num_primitives):
    """
    point_cloud: (N, 3) the observed sensor data
    num_primitives: M (e.g., 6)
    """
    # Find the physical size of the object
    # bbox_min, bbox_max: (3,)
    bbox_min, _ = torch.min(point_cloud, dim=0)
    bbox_max, _ = torch.max(point_cloud, dim=0)
    
    # Total span in X, Y, Z
    span = bbox_max - bbox_min 
    
    # Target Scale: ~15% of the total span
    # This makes the primitives small enough to fit into local features (like handles)
    target_scale = span * 0.05
    
    # Add a tiny bit of random noise
    # We don't want all 6 primitives to be the exact same size, 
    # otherwise their gradients might be perfectly identical.
    # noise shape: (M, 3) between 0.9 and 1.1
    noise = 0.9 + 0.2 * torch.rand((num_primitives, 3)).to(point_cloud.device)
    
    # Broadcast target_scale to (M, 3) and apply noise
    target_scales_m = target_scale.unsqueeze(0) * noise
    
    # Get the raw logits for the optimizer
    raw_scale_weights = inverse_softplus(target_scales_m)
    

    return torch.nn.Parameter(raw_scale_weights) # (M, 3)



def safe_pow(t, exponent, eps=1e-6):
    return t.clamp(eps).pow(exponent)



def get_initial_shape_logits(target_eps):
    """
    Inverts the equation: eps = 0.1 + 1.8 * sigmoid(w)
    target_eps: Tensor of target shape parameters in range [0.1, 1.9]
    """
    # 1. Reverse the scaling and shifting
    y = (target_eps - 0.1) / 1.8
    
    # 2. Clamp for mathematical safety (prevents log(0) at exact 0.1 boundaries)
    y = torch.clamp(y, min=1e-6, max=1.0 - 1e-6)
    
    # 3. Apply the inverse sigmoid (logit function)
    return torch.log(y / (1.0 - y))


def initialize_primitive_shapes(M):
    """
    Initializes a mixed batch of M primitives.
    Adjust the mix based on your specific drawer parts.
    """
    # Define our target (eps1, eps2) pairs
    cuboid   = [0.1, 0.1]
    cylinder = [0.1, 1.0]
    sphere   = [1.0, 1.0]
    
    # Example: Create a balanced mix for M=6
    # (2 Cuboids, 2 Cylinders, 2 Spheres)
    target_matrix = torch.tensor([
        cuboid, cuboid, cuboid,
        cylinder, cylinder, cylinder, #cylinder, cylinder,
        sphere, sphere, #sphere, sphere,
    ])
    
    # Get the raw values for self._shape
    raw_shape_weights = get_initial_shape_logits(target_matrix)
    
    return nn.Parameter(raw_shape_weights) # (M, 2)




def skew_symmetric(w):
    """
    w: (..., 3)
    returns: (..., 3, 3) skew-symmetric matrices
    """
    wx, wy, wz = w.unbind(-1)
    zero = torch.zeros_like(wx)
    W = torch.stack([
        torch.stack([zero, -wz, wy], dim=-1),
        torch.stack([wz, zero, -wx], dim=-1),
        torch.stack([-wy, wx, zero], dim=-1)
    ], dim=-2)
    return W  # (...,3,3)




def exp_so3(w: torch.Tensor, theta: float) -> torch.Tensor:
    """Exponential map from Lie algebra so3 to Lie group SO3.

    Modern Robotics Eqn 3.51, a.k.a. Rodrigues' formula.

    Args:
      w: (3,) An axis of rotation.
      theta: An angle of rotation.

    Returns:
      R: (3, 3) An orthonormal rotation matrix representing a rotation of
        magnitude theta about axis w.
    """
    W = skew_symmetric(w)
    identity = torch.eye(3).unsqueeze(0).repeat(W.shape[0], 1, 1).to(W.device)
    W_sqr = torch.bmm(W, W) 
    
    R = identity + torch.sin(theta.unsqueeze(-1)[..., None]) * W + (1.0 - torch.cos(theta.unsqueeze(-1)[..., None])) * W_sqr
    return R


class LinearAnnealer:
    def __init__(self, start_step, end_step, start_val=0.0, end_val=1.0):
        """
        Args:
            start_step: The training step (or epoch) to begin increasing the weight.
            end_step: The training step where the weight reaches its maximum.
            start_val: Initial weight (usually 0.0).
            end_val: Maximum weight to apply.
        """
        self.start_step = start_step
        self.end_step = end_step
        self.start_val = start_val
        self.end_val = end_val

    def get_value(self, current_step):
        if current_step < self.start_step:
            return self.start_val
        elif current_step >= self.end_step:
            return self.end_val
        else:
            # Calculate the linear interpolation
            progress = (current_step - self.start_step) / (self.end_step - self.start_step)
            return self.start_val + progress * (self.end_val - self.start_val)
        








