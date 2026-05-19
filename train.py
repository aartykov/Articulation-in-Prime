from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from pytorch3d.ops.knn import knn_gather, knn_points
from pytorch3d.transforms import rotation_6d_to_matrix
from torch.utils.tensorboard import SummaryWriter
from utils import get_camera_data, project_cam_to_pixels_custom, skew_symmetric, LinearAnnealer
import os
import nvdiffrast.torch as dr
import argparse
from pytorch3d.utils import ico_sphere
from PIL import Image
import tyro
from dataclasses import dataclass, asdict
import yaml



@dataclass
class TrainConfig:
    run_id: str = "1"
    scene_id: str = "scene_din080"
    data_id: str = "microwave"
    exp_name: str = "microwave"
    num_frames: int = 120
    
    num_epochs: int = 10_000 #20_000 #10_000

    lr: float = 5e-3 #1e-4 #5e-3 #5e-3
    log_interval: int = 100

    # Loss configs
    w_sparse_part : float = 0.1
    w_exist_part : float = 0.05 #0.05 #0.1 #0.05
    w_sparse_pr : float = 0.01
    eps_exist_pr : float = 0.025 #0.015 #0.025
    w_exist_pr : float = 0.05 #0.01 #0.05
    w_temp : float = 0.01
    w_flow : float = 1.0
    w_point_to_sq : float = 2.0 #1.0#2.0 #1.0 #2.0
    w_sq_to_point : float = 2.0 #1.0 #2.0 #1.0 #2.0
    
    w_smooth : float = 0.1 #0.1
    w_entropy : float = 0.1 #0.1 #0.5 #0.1

    # Optimization configs
    warmup_iters: int = 500 #1000 #3000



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
    # 1. Find the physical size of the object
    # bbox_min, bbox_max: (3,)
    bbox_min, _ = torch.min(point_cloud, dim=0)
    bbox_max, _ = torch.max(point_cloud, dim=0)
    
    # Total span in X, Y, Z
    span = bbox_max - bbox_min 
    
    # 2. Target Scale: ~15% of the total span
    # This makes the primitives small enough to fit into local features (like handles)
    target_scale = span * 0.05
    
    # 3. Add a tiny bit of random noise
    # We don't want all 6 primitives to be the exact same size, 
    # otherwise their gradients might be perfectly identical.
    # noise shape: (M, 3) between 0.9 and 1.1
    noise = 0.9 + 0.2 * torch.rand((num_primitives, 3)).to(point_cloud.device)
    
    # Broadcast target_scale to (M, 3) and apply noise
    target_scales_m = target_scale.unsqueeze(0) * noise
    
    # 4. Get the raw logits for the optimizer
    raw_scale_weights = inverse_softplus(target_scales_m)
    

    return torch.nn.Parameter(raw_scale_weights) # (M, 3)


class Pipeline(nn.Module):
    def __init__(self, point_cloud: torch.Tensor, cfg: TrainConfig, seq_len: int = 11):
        super().__init__()

        self.ctx = dr.RasterizeGLContext()

        self.cfg = cfg

        self._tau = 0.0
        self.alpha_annealer = LinearAnnealer(start_step=0, end_step=50_000, start_val=0.0, end_val=0.05)

        self.hard_assign_joint_types = False

        self.static_frozen = False
        self.static_primitive_idx = 0

        # learnable primitive parameters
        num_instances = 8 #8 #6 #2
        self._num_instances = num_instances
        seq_length = seq_len

        # Init Part Features
        dim_p = 16
        self._part_feat = nn.Parameter(torch.randn(num_instances, dim_p) * 0.1)  # (P, D_p)
        # self.twist_encoder = nn.Sequential(
        #                     nn.Linear(6, 64),
        #                     nn.ReLU(),
        #                     nn.Linear(64, dim_p)
        #                 )  # (6,) -> (D_p)
        
        # Existence probability for parts
        self._alpha_part = nn.Parameter(torch.ones(num_instances) * 0.9)  # (P,) existence probability for each part


        # Init SQ as cylinders
        #init_shape_1 = torch.tensor([0.1, 1.0]) 
        #init_scale_1 = torch.tensor([1.0, 1.0, 2.0])
        #init_shape_2 = torch.tensor([1.0, 1.0]) 
        #init_scale_2 = torch.tensor([0.1, 0.1, 0.1])
        #self._scale = nn.Parameter(torch.stack([init_scale_1, init_scale_2]))  # (M, 3)
        #self._shape = nn.Parameter(torch.stack([init_shape_1, init_shape_2]))  # (M, 2)
        
        #self._scale = nn.Parameter(torch.ones(num_instances, 3) * 0.01)  # (M, 3)
        #self._shape = nn.Parameter(torch.ones(num_instances, 2))  # (M, 2)
        self._scale = initialize_primitive_scales(point_cloud.reshape(-1, 3), num_instances) # dummy point cloud for scale initialization, will be overridden by actual point cloud stats in the first optimization step
        self._shape = initialize_primitive_shapes(num_instances) # (M, 2)
        
        min_scale = 0.2#0.01
        max_scale = 0.8 #0.5
        #random_sizes = torch.ones(num_instances, 3) * 0.3 #torch.rand(num_instances, 3) * (max_scale - min_scale) + min_scale
        #self._scale = nn.Parameter(random_sizes.log()) # (M, 3)
        #self._shape = nn.Parameter(torch.zeros(num_instances, 2)) # (M, 2)

        # NOTE: Initialize static base at the center, and the dynamic one with some offset to make optimization easier.
        # point_cloud = pcd_sequence[..., :3] # (T, N, 3)
        # pcd_min = np.percentile(point_cloud, 1, axis=(0,1))
        # pcd_max = np.percentile(point_cloud, 99, axis=(0,1))
        # center = (pcd_max + pcd_min) / 2
        #scale = (pcd_max - pcd_min).max()
        
        #init_translation_base = torch.zeros(1, 3)
        #init_translation_rest = torch.randn(num_instances-1, 3) * 0.1 + torch.tensor([0.5, 0, 0]) # offset the dynamic primitive from the static one
        #self._init_translation = nn.Parameter(torch.cat([init_translation_base, init_translation_rest], dim=0))  # (M, 3)
        self._init_translation = nn.Parameter(torch.randn(num_instances, 3) * 0.1)  # (M, 3)
        
        # joints (prismatic for now)
        #self._prismatic_axis = nn.Parameter(torch.randn(num_instances, 3))  # (M, 3)
        #self._prismatic_amount = nn.Parameter(
        #    torch.randn(seq_length - 1, num_instances, 1) * 0.1
        #)  # (S-1, M, 1)

        
        # Twist parameters
        # Set the first primitive as static one
        T_static = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(seq_length, 1, 1, 1)  # (S, 1, 4, 4)
        self.register_buffer('_T_static', T_static)

        #self._omega = nn.Parameter(torch.randn(num_instances, 3))    # start static
        #self._v = nn.Parameter(torch.randn(num_instances, 3))    # start static
        self._screw = nn.Parameter(torch.randn((num_instances), 6) * 0.1)    
        #self._theta = nn.Parameter(torch.zeros(seq_length, (num_instances), 1))    # per-frame motion scalar
        #self._theta = nn.Parameter(torch.ones(seq_length, (num_instances), 1) * 0.01)
        #self._theta = nn.Parameter(torch.tensor(list(range(seq_length))).repeat(num_instances, 1).T.unsqueeze(-1) * 0.01) # (S, P, 1) increasing motion over time to help optimization escape local minima
        
        self._theta = nn.Parameter(torch.zeros(seq_length-1, (num_instances), 1)) # (S-1, P, 1)
        
        self._delta_theta = nn.Parameter(torch.zeros(seq_length, (num_instances), 1)) # (S, P, 1)

        #self._pivot = nn.Parameter(torch.zeros(num_instances, 3))                        # learnable or fixed
        #self._logits_joint = torch.nn.Parameter(0 * torch.ones(num_instances, ))  # revolute, prismatic
        self._logits_joint = torch.nn.Parameter(0 * torch.ones(num_instances, 3)) # static, revolute, prismatic
        #self._logits_joint = torch.nn.Parameter(torch.tensor([1.0, 0.0, 1.0]).repeat(num_instances, 1)) # (M, 3) 
        #self._d = nn.Parameter(torch.zeros(seq_length, num_instances, 1)) # per-frame prismatic translation amount

        # Existence probability
        self._alpha = nn.Parameter(torch.ones(num_instances) * 0.9)  # (M,) existence probability for each primitive

        
        # learnable orientation (6D representation)
        self._init_rotation = nn.Parameter(torch.randn(num_instances, 6))  # (M, 6)
        
        # allocation matrix
        dim = 16
        dim_hidden = 32
        self._instance_feat = nn.Parameter(torch.randn(num_instances, dim) * 0.1)  # (M, D)

        self._alloc_pr_part = nn.Parameter(torch.randn(num_instances, num_instances) * 0.1)  # (M, P)
        self._mlp_point_feat = nn.Sequential(
            nn.Linear(3, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_hidden),
            nn.ReLU(),
            #nn.LayerNorm(dim_hidden),
            nn.Linear(dim_hidden, dim),
        )  # (3,) -> (D,)
    
    @staticmethod
    def _sample_superquadric(
        shape: torch.Tensor,
        K: int = 100,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Sample points on superquadrics

        Args:
            shape (torch.Tensor): Superquadric shape parameters of
                shape (S, M, 2).
            K (int, optional): Number of points to sample per superquadric.
                Defaults to 100.
            eps (float, optional): Small value to avoid division by zero.
                Defaults to 1e-6.

        Returns:
            torch.Tensor: Sampled points of shape (S, M, K, 3).
        """
        S = shape.shape[0]
        M = shape.shape[1]
        eps1, eps2 = shape[..., 0:1], shape[..., 1:2]  # (S, M, 1)

        # sample the unit sphere
        v = torch.randn(
            S, M, K, 3,
            device=shape.device,
        )  # (S, M, K, 3)
        v = v / torch.norm(v, dim=-1, keepdim=True)

        # analytic projection to superquadric surface
        vx, vy, vz = v.unbind(-1)
        term_xy = safe_pow(
            safe_pow(vx.abs(), 2 / eps2) + safe_pow(vy.abs(), 2 / eps2),
            eps2 / eps1,
        )
        term_z  = safe_pow(vz.abs(), 2 / eps1)
        t = safe_pow(term_xy + term_z, -eps1 / 2)
        coord = v * t[..., None]
        return coord

    @staticmethod
    def _superquadric_normal(
        coord: torch.Tensor,  # (S, M, K, 3)
        shape: torch.Tensor,  # (S, M, 2)
        scale: torch.Tensor,  # (S, M, 3)
        eps: float = 1e-6,
    ) -> torch.Tensor:

        eps1, eps2 = shape[..., 0:1], shape[..., 1:2]  # (S, M, 1)
        sx, sy, sz = scale[..., 0:1], scale[..., 1:2], scale[..., 2:3]  # (S, M, 1)

        x, y, z = coord.unbind(-1)  # (S, M, K)

        k_xy = safe_pow(
            safe_pow((x / sx).abs(), 2 / eps2) + safe_pow((y / sy).abs(), 2 / eps2),
            eps2 / eps1 - 1,
        )

        normal = torch.empty_like(coord)
        normal[..., 0] = x.sign() * k_xy * safe_pow((x / sx).abs(), 2 / eps2 - 1) / sx
        normal[..., 1] = y.sign() * k_xy * safe_pow((y / sy).abs(), 2 / eps2 - 1) / sy
        normal[..., 2] = z.sign() * safe_pow((z / sz).abs(), 2 / eps1 - 1) / sz
        normal = normal / (normal.norm(dim=-1, keepdim=True) + eps)
        return normal  # (S, M, K, 3)
    
    @staticmethod
    def _superquadic_implicit(
        coord: torch.Tensor,  # (S, M, K, M, T, 3)
        shape: torch.Tensor,  # (S, M, 2)
        scale: torch.Tensor,  # (S, M, 3)
    ) -> torch.Tensor:  # (S, M, K, M, T)
        x, y, z = coord.unbind(-1)  # (S, M, K, M, T)

        eps1, eps2 = shape[..., 0], shape[..., 1]  # (S, M)
        sx, sy, sz = scale[..., 0], scale[..., 1], scale[..., 2] # (S, M)
        eps1, eps2 = (
            eps1[:, None, None, :, None],
            eps2[:, None, None, :, None],
        )  # (S, 1, 1, M, 1)
        sx, sy, sz = (
            sx[:, None, None, :, None],
            sy[:, None, None, :, None],
            sz[:, None, None, :, None],
        )  # (S, 1, 1, M, 1)
        
        # we use abs() because x ** y is not defined for negative x and float y
        term_x = safe_pow((x / sx).abs(), 2 / eps2)
        term_y = safe_pow((y / sy).abs(), 2 / eps2)
        term_z = safe_pow((z / sz).abs(), 2 / eps1)
        # (S, M, K, M, T)

        return safe_pow(term_x + term_y, eps2 / eps1) + term_z  # (S, M, K, M, T)
    
    @staticmethod
    def _parametric_superquadric(
        eta: torch.Tensor,  # (V,)
        omega: torch.Tensor,  # (V,)
        shape: torch.Tensor,  # (S, M, 2)
    ) -> torch.Tensor:
        """Compute 3D vertices on the surface of a superquadric given its
        parametric angles and shape parameters.

        Args:
            eta (torch.Tensor): Parametric angle in [-pi/2, pi/2] of shape
                (V,).
            omega (torch.Tensor): Parametric angle in [0, 2*pi] of shape
                (V,).
            shape (torch.Tensor): Shape parameters of the superquadric of shape
                (S, M, 2).

        Returns:
            torch.Tensor: Vertices of shape (S, M, V, 3).
        """
        def signed_pow(t, exponent):
            return t.sign() * t.abs().pow(exponent)

        eta, omega = (
            eta[None, None],
            omega[None, None],
        )  # (1, 1, V)
        cos_eta, sin_eta, cos_omega, sin_omega = (
            signed_pow(eta.cos(), shape[..., 0:1]),
            signed_pow(eta.sin(), shape[..., 0:1]),
            signed_pow(omega.cos(), shape[..., 1:2]),
            signed_pow(omega.sin(), shape[..., 1:2]),
        )  # (S, M, V)
        verts = cos_eta.new_empty(*cos_eta.shape, 3)
        verts[..., 0] = cos_eta * cos_omega
        verts[..., 1] = cos_eta * sin_omega
        verts[..., 2] = sin_eta
        return verts


    @staticmethod
    def _superquadric_visibility(
        coord: torch.Tensor,  # (S, M, K, 3)
        normal: torch.Tensor,  # (S, M, K, 3)
        primitive_params: dict,  # dict of (S, M, ...)
        intrinsics: torch.Tensor,  # (3, 3)
        poses: torch.Tensor,  # (S, 4, 4)
        image_size: Tuple[int, int],
        ctx: dr.RasterizeGLContext,
        eps: float = 1e-6,
        epoch: int = 0,
    ) -> torch.Tensor:
        
        S, M, K, _ = coord.shape

        # transform points to camera coordinate system
        cam_rotation, cam_translation = poses[..., :3, :3], poses[..., :3, 3]  # (S, 3, 3), (S, 3) 
        coord_cam = (
            cam_rotation.transpose(-1, -2)[:, None, None]  # (S, 1, 1, 3, 3)
            @ (coord - cam_translation[:, None, None])[..., None]  # (S, M, K, 3, 1)
        )[..., 0]  # (S, M, K, 3)


        
        #coord_full = torch.cat([coord.reshape(S, -1, 3), torch.ones(S, M*K, 1, device=coord.device)], dim=-1)  # (S, M*K, 4)
        #coord_cam = torch.bmm(coord_full, torch.linalg.inv(poses)).reshape(S, M, K, 4)[..., :3] 
        
        x_cam, y_cam, z_cam = coord_cam.unbind(-1)  # (S, M, K) --> M is the num of primitives !!!
        
        # if epoch == 0:
        #     np.save("./coord_cam_0.npy", coord_cam[0].reshape(-1, 3).detach().cpu().numpy())
        #import ipdb; ipdb.set_trace()

        # make sure points are in front of the camera
        mask_front = z_cam > 0  # (S, M, K)
        

        
        # project points to image plane and check if they are within the image boundaries
        fu, fv = intrinsics[0, 0], intrinsics[1, 1]
        cu, cv = intrinsics[0, 2], intrinsics[1, 2]
        u = fu * x_cam / z_cam + cu  # (S, M, K)
        v = fv * y_cam / z_cam + cv  # (S, M, K)
        
        # u, v = [], []
        # for s in range(poses.shape[0]):
        #     uv, _ = project_cam_to_pixels_custom(coord_cam[s].reshape(-1, 3), intrinsics, width=image_size[1], height=image_size[0])
        #     u.append(uv[:, 0].reshape(M, K))
        #     v.append(uv[:, 1].reshape(M, K))
        # u = torch.stack(u, dim=0)  # (S, M, K)
        # v = torch.stack(v, dim=0)  # (S, M, K)
            
        
        
        H, W = image_size
        mask_image = (u >= 0) & (u < W) & (v >= 0) & (v < H)  # (S, M, K)
        
        # check self-occlusions based on normals
        ray_dir = (
            coord  # (S, M, K, 3)
            - poses[..., :3, 3][:, None, None]  # (S, 1, 1, 3)
        )  # (S, M, K, 3)
        mask_intra_occlusion = (normal * ray_dir).sum(dim=-1) < 0  # (S, M, K)
        
        # merge binary visibility masks
        mask = mask_front & mask_image & mask_intra_occlusion  # (S, M, K)
         
        """
        # check occlusions between primitives
        # sample points along rays connecting camera center to primitive points
        T = 300  # num points to sample along each ray
        ray_len = ray_dir.norm(dim=-1, keepdim=True)  # (S, M, K, 1)
        ray_dir = ray_dir / (ray_len + eps)  # (S, M, K, 3)
        t = torch.linspace(0, 1, T, device=coord.device)  # (T,)
        ray_points = (
            cam_translation[:, None, None, None]  # (S, 1, 1, 1, 3)
            + ray_dir[:, :, :, None]  # (S, M, K, 1, 3)
            * ray_len[..., None]  # (S, M, K, 1, 1)
            * t[None, None, None, :, None]  # (1, 1, 1, T, 1)
        )  # (S, M, K, T, 3)
        
        # expand for all superquadrics
        M = coord.shape[1]  # number of primitives
        ray_points = ray_points[:, :, :, None].expand(-1, -1, -1, M, -1, -1)
        # (S, M, K, M, T, 3)
        
        # transform ray points to superquadric local frames
        rotation = primitive_params["rotation"]  # (S, M, 3, 3)
        translation = primitive_params["translation_base"]  # (S, M, 3)
        R_twist = primitive_params["R_twist"] # (S, M, 3, 3)
        t_twist = primitive_params["t_twist"] # (S, M, 3)
        #pivot_twist = primitive_params["pivot_twist"] # (1, M, 3)
        # ray_points = (
        #     rotation.transpose(-1, -2)[:, None, None, :, None]  # (S, 1, 1, M, 1, 3, 3)
        #     @ (ray_points - translation[:, None, None, :, None])[..., None]
        #     # (S, M, K, M, T, 3, 1)
        # )[..., 0]  # (S, M, K, M, T, 3)
        #ray_points = (R_twist.transpose(-1, -2)[:, None, None, :, None]  @ (ray_points - pivot_twist[:, None, None, :, None] - t_twist[:, None, None, :, None])[..., None]).squeeze(-1) + pivot_twist[:, None, None, :, None] # (S, M, K, M, T, 3)
        ray_points = (R_twist.transpose(-1, -2)[:, None, None, :, None]  @ (ray_points - t_twist[:, None, None, :, None])[..., None]).squeeze(-1) # (S, M, K, M, T, 3)
        ray_points = (rotation.transpose(-1, -2)[:, None, None, :, None] @ (ray_points - translation[:, None, None, :, None])[..., None]).squeeze(-1) # (S, M, K, M, T, 3)

        

        # evaluate superquadric implicit function along rays
        f_val = Pipeline._superquadic_implicit(
            coord=ray_points,  # (S, M, K, M, T, 3)
            shape=primitive_params["shape"], # (S, M, 2)
            scale=primitive_params["scale"], # (S, M, 3)
        )  # (S, M, K, M, T)
        
        # detect if rays intersect any other superquadric, ignoring self-occlusion
        mask_self = torch.eye(M, device=coord.device, dtype=torch.bool)  # (M, M)
        mask_self = mask_self[None, :, None, :]  # (1, M, 1, M)
        intersects = (f_val <= 1).any(dim=-1)  # (S, M, K, M)
        intersects = intersects & ~mask_self  # (S, M, K, M) ignore self-occlusion
        visibility_inter_occlusion = ~(intersects.any(dim=-1))  # (S, M, K)
        
        
        
        # Calculate beta
        beta = Pipeline._calculate_beta(f_val, ray_points, intersects, mask_self, primitive_params, poses, coord) # (S, M, K)
        
        
        # final visibility
        #visibility = mask & visibility_inter_occlusion  # (S, M, K)
        visibility = mask * beta # (S, M, K)
        """

        # alpha_m = primitive_params["alpha"]  # (M, )
        # visibility = []
        # for s in range(coord_cam.shape[0]):
        #     depth_maps_t, rast_out, f_quads = Pipeline._render_primitive_masks(coord_cam[s], ctx, image_size, intrinsics, point_size=0.005)
        #     vis_prob_t = Pipeline._calculate_visibility_probabilities(coord_cam[s], depth_maps_t, alpha_m, intrinsics, image_size, rast_out, f_quads, gamma=0.01)
        #     visibility.append(vis_prob_t)
        # visibility = torch.stack(visibility, dim=0).reshape(S, M, K) # (S, M, K)
        visibility = Pipeline._calculate_visibility(
                        coord, 
                        primitive_params,
                        intrinsics,
                        poses,
                        ctx,
                        image_size) # (S, M, K)
                        
        
        return visibility #* mask

    @staticmethod
    def _calculate_visibility(
        coord: torch.Tensor,  # (S, M, K, 3)
        primitive_params: dict,  # dict of (S, M, ...)
        intrinsics: torch.Tensor,  # (3, 3)
        poses: torch.Tensor,  # (S, 4, 4)
        ctx: dr.RasterizeGLContext,
        image_size: Tuple[int, int],
        eps: float = 1e-6,
        ) -> Tuple[torch.Tensor, torch.Tensor]:  # (S, M, K), (S, M, K)

        device = coord.device
        z_near, z_far = 0.1, 10.0
        depth_error_threshold = 0.02

        with torch.no_grad():
            # create a mesh for each primitive
            scale, rotation, translation, shape = (
                primitive_params["scale"],  # (S, M, 3)
                primitive_params["rotation"],  # (S, M, 3, 3)
                primitive_params["translation_base"],  # (S, M, 3)
                primitive_params["shape"],  # (S, M, 2)
            )
            
            # use sphere parametrization to create superquadric meshes
            verts, faces = ico_sphere(level=2).to(device).get_mesh_verts_faces(0)
            # (V, 3), (F, 3)
            
            eta, omega = (
                torch.asin(verts[..., 1]),
                torch.atan2(verts[..., 0], verts[..., 2]),
            )  # (V,), (V,)
            verts = Pipeline._parametric_superquadric(eta, omega, shape)
            # (S, M, V, 3)

            # apply the transformation to the vertices
            # scale point coordinates
            verts = verts * scale[:, :, None]
            # (S, M, V, 3)
            
            # transform superquadric points to world coordinate system
            verts = (
                (rotation[:, :, None]  # (S, M, 1, 3, 3)
                @ verts[..., None]  # (S, M, V, 3, 1)
                )[..., 0]  # (S, M, V, 3)
                + translation[:, :, None]  # (S, M, 1, 3)
            )  # (S, M, V, 3)
        
            # # create a batch of faces
            S = verts.shape[0]
            M = verts.shape[1]
            V = verts.shape[2]
            # offsets = (torch.arange(M, device=device) * V)[:, None, None]  # (M, 1, 1)
            # faces_per_instance = faces[None] + offsets  # (M, F, 3)
            # # reshape
            # num_faces = faces_per_instance.shape[1]
            # faces_per_instance = faces_per_instance.reshape(M * num_faces, 3)  # (M*F, 3)
            
            # world to camera transformation
            cam_rotation, cam_translation = poses[..., :3, :3], poses[..., :3, 3]
            # (S, 3, 3), (S, 3)
            verts_cam = (
                cam_rotation.transpose(-1, -2)[:, None, None]  # (S, 1, 1, 3, 3)
                @ (verts - cam_translation[:, None, None])[..., None]  # (S, M, V, 3, 1)
            )[..., 0]  # (S, M, V, 3)
            
            # project points to image plane
            fu, fv = intrinsics[0, 0], intrinsics[1, 1]
            cu, cv = intrinsics[0, 2], intrinsics[1, 2]
            x_cam, y_cam, z_cam = verts_cam.unbind(-1)  # (S, M, V)
            u = fu * x_cam / z_cam.clamp(min=eps) + cu  # (S, M, V)
            v = fv * y_cam / z_cam.clamp(min=eps) + cv  # (S, M, V)
            
            # normalize to NDC space [-1, 1]
            H, W = image_size
            x_ndc = u / (W - 1) * 2 - 1  # (S, M, V)
            y_ndc = v / (H - 1) * 2 - 1  # (S, M, V)
            # z is used to determine visibility
            z_ndc = (z_cam - z_near) / (z_far - z_near) * 2 - 1  # (S, M, V)
            w_ndc = torch.ones_like(x_ndc)
            verts_clip = torch.stack([x_ndc, y_ndc, z_ndc, w_ndc], dim=-1)
            # (S, M, V, 4)
            # reshape
            verts_clip = verts_clip.reshape(S * M, V, 4)
            # (S*M, V, 4)

            # render depth
            rast, _ = dr.rasterize(
                glctx=ctx,
                pos=verts_clip.contiguous(),  # vertices in clip space, (S*M, V, 4)
                tri=faces.int().contiguous(),  # faces, (F, 3) same for all instances
                resolution=image_size,
                ranges=None,
                grad_db=False,
            )  # (S*M, H, W, 4)
            
            
            z_cam = z_cam.reshape(S * M, V, 1)  # (S*M, V, 1)
            depth, _ = dr.interpolate(
                attr=z_cam.contiguous(),  # (S*M, V, 1)
                rast=rast,
                tri=faces.int().contiguous(),
            )  # (S*M, H, W, 1)
            depth = depth[..., 0]  # (S*M, H, W)
            depth = depth.view(S, M, H, W)  # (S, M, H, W)

            # determine visibility by comparing points depth with rasterized depth
            # transform points to camera coordinate system
            coord_cam = (
                cam_rotation.transpose(-1, -2)[:, None, None]  # (S, 1, 1, 3, 3)
                @ (coord - cam_translation[:, None, None])[..., None]  # (S, M, K, 3, 1)
            )[..., 0]  # (S, M, K, 3)
            
            # project points to image plane
            x_cam, y_cam, z_cam = coord_cam.unbind(-1)  # (S, M, K)
            u = fu * x_cam / z_cam.clamp(min=eps) + cu  # (S, M, K)
            v = fv * y_cam / z_cam.clamp(min=eps) + cv  # (S, M, K)
            # normalize image coordinates
            K = coord.shape[2]
            grid = torch.empty(S, M, K, 2, device=coord.device)
            grid[..., 0] = u / (W - 1) * 2 - 1
            grid[..., 1] = v / (H - 1) * 2 - 1
            grid = grid.reshape(S * M, K, 2)
            grid = grid.reshape(S * M, 1, K, 2)  # (S*M, 1, K, 2)
            
            # expand depth maps and query grid for sampling
            depth_exp = depth[:, None]  # (S, 1, M, H, W)
            depth_exp = depth_exp.expand(-1, M, -1, -1, -1) # (S, M, M, H, W)
            depth_exp = depth_exp.reshape(S * M, M, H, W)   # (S*M, M, H, W)
            depth_exp = depth_exp.reshape(S * M * M, 1, H, W)  # (S*M*M, 1, H, W)
            grid_exp = grid.expand(-1, M, -1, -1)  # (S*M, M, K, 2)
            grid_exp = grid_exp.reshape(S * M * M, 1, K, 2)  # (S*M*M, 1, K, 2)

            # gather rasterized depth at projected pixel locations for each instance
            rendered_depth = F.grid_sample(
                input=depth_exp,  # (S*M*M, 1, H, W)
                grid=grid_exp,  # (S*M*M, 1, K, 2)
                mode="nearest",
                padding_mode="zeros",
                align_corners=True,
            )[:, 0, 0]  # (S*M*M, K)
            rendered_depth = rendered_depth.reshape(S, M, M, K)  # (S, M, M, K)
            rendered_depth = rendered_depth.permute(0, 1, 3, 2)  # (S, M, K, M)

            # self-occlusion
            m_idx = torch.arange(M, device=device)
            self_rendered = rendered_depth[:, m_idx, :, m_idx]  # (M, S, K)
            self_rendered = self_rendered.permute(1, 0, 2)  # (S, M, K)
            
            is_self_occluded = (z_cam > self_rendered + depth_error_threshold) & (self_rendered > 0)
            # (S, M, K)
            
            # inter-primitive occlusions
            is_occluded_by = (
                (z_cam[..., None] > rendered_depth + depth_error_threshold)
                & (rendered_depth > 0)
            )  # (S, M, K, M)
            # mask out self-occlusion
            mask_self = torch.eye(M, device=device, dtype=torch.bool)  # (M, M)
            mask_self = mask_self[m_idx].reshape(1, M, 1, M)  # (1, M, 1, M)
            is_occluded_by = is_occluded_by & ~mask_self  # (S, M, K, M)
        
        # get the existence probability of the occluding primitives
        exist = primitive_params["alpha"].view(1, M)  # (S, M)
        exist_exp = exist[:, None, :]  # (S, 1, 1, M)
        exist_exp = exist_exp.expand_as(is_occluded_by)  # (S, M, K, M)
        # non-intersected primitives do not occlude
        exist_exp = exist_exp.masked_fill(~is_occluded_by, 0)  # (S, M, K, M)
        
        # compose existence probabilities along the ray to get visibility
        visibility_inter_occlusion = (
            exist[..., None]  # (S, M, 1)
            * (1 - exist_exp).prod(dim=-1)  # (S, M, K)
        )  # (S, M, K)

        # final visibility
        visibility = (~is_self_occluded) * visibility_inter_occlusion  # (S, M, K)

        return visibility
        
    
    @staticmethod
    def _calculate_visibility_probabilities(pts_cam, depth_maps, sigma, intrinsics, image_size, rast_out, f_quads, gamma=0.01):
        """
        pts_cam: (M, K, 3) - Raw camera-space points of the primitives
        depth_maps: (M, H, W) - The batched masks you just created
        sigma: (M,) - Existence probability for each primitive
        """
        M, K, _ = pts_cam.shape
        H, W = image_size
        device = pts_cam.device

        # 1. Project all points to pixel coordinates (u, v)
        # This tells us where each point "lands" on the depth maps
        v_pix_homo = torch.matmul(pts_cam, intrinsics.t()) 
        u = (v_pix_homo[..., 0] / v_pix_homo[..., 2]).long().clamp(0, W-1)
        v = (v_pix_homo[..., 1] / v_pix_homo[..., 2]).long().clamp(0, H-1)
        z_points = v_pix_homo[..., 2] # Actual depth of the points

        

        """
        # 2. Initialize visibility with the primitive's own existence
        # vis_prob: (M, K)
        vis_prob = sigma.unsqueeze(1).repeat(1, K)

        
        # 3. Inter-Primitive Occlusion
        # We loop through each "potential occluder" j
        for j in range(M):
            # Get the depth of primitive j at the pixels where ALL points land
            # depth_at_pixels: (M, K)
            depth_j_at_pixels = depth_maps[j, v, u]

            # Calculate soft occlusion: Is depth_j < z_point?
            # Using a sigmoid makes this differentiable for the optimizer
            # occlusion_weight is ~1.0 if primitive j is in front of the point
            occlusion_weight = torch.sigmoid((z_points - depth_j_at_pixels) / gamma)
            
            # Prob that j exists AND is actually occluding the point
            p_occluding = sigma[j] * occlusion_weight
            
            # If j == m, we don't want the primitive to occlude itself 
            # (unless you want to handle self-occlusion specifically)
            self_mask = (torch.arange(M, device=device) != j).float().unsqueeze(1)
            
            # Update visibility: V = V * (1 - P_occluding)
            vis_prob = vis_prob * (1.0 - p_occluding * self_mask)
        """

        # Vectorized Depth Lookup
        all_depths_ndc = depth_maps[:, v, u] # (M, M, K) in NDC space between [0, 1]

        near, far = 0.1, 10.0 
        # Inverse depth mapping
        denominator = (far + near) - all_depths_ndc * (far - near)
        linear_depths_at_pixels = (2.0 * far * near) / denominator.clamp(min=1e-6)

        # 3. Vectorized Soft Occlusion Weight
        # Compare z_points (M, K) against all_depths_at_pixels (M, M, K)
        # z_points needs to broadcast to (1, M, K)
        depth_diff = z_points.unsqueeze(0) - linear_depths_at_pixels
        occlusion_weight = torch.sigmoid(depth_diff / gamma) # (M, M, K)

        # 4. Prob that occluder j exists AND is in front
        # sigma is (M,), unsqueeze to (M, 1, 1) to multiply against (M, M, K)
        p_occluding = sigma.view(M, 1, 1) * occlusion_weight

        # 5. Handle the "Self-Occlusion" Mask (j != m)
        # Create an identity matrix of shape (M, M) to mask out j == m
        mask = (1.0 - torch.eye(M, device=device)).view(M, M, 1)
        p_occluding = p_occluding * mask

        # 6. Accumulate Visibility (Product of (1 - p_occluding))
        # Product across the occluder dimension (dim 0)
        # Result is (M, K)
        vis_prob_occlusion = torch.prod(1.0 - p_occluding, dim=0)

        # 7. Final Visibility: Occlusion Prob * Self-Existence Prob
        vis_prob = sigma.unsqueeze(1) * vis_prob_occlusion # (M, K)

        # log_vis = torch.sum(torch.log(1.0 - p_occluding + 1e-8), dim=0)
        # vis_prob = sigma.unsqueeze(1) * torch.exp(log_vis)
        #import ipdb; ipdb.set_trace()

        return vis_prob
        
    
    @staticmethod
    def _render_primitive_masks(pts_cam, ctx, image_size, intrinsics, point_size=0.005):
        """
        pts_cam: (M, K, 3) - M primitives, each with K points in camera space
        f_quads: (2*K, 3) - Face indices for a single primitive's billboards
        """
        M, K, _ = pts_cam.shape
        H, W = image_size
        
        
        device = pts_cam.device

        # 1. Flatten primitives into a single point cloud
        #pts_flat = pts_cam.view(-1, 3) # [M*K, 3]
        #num_pts = pts_flat.shape[0]

        
        # 2. Create Faces for the Quads
        # Each quad has 2 triangles: (0,1,2) and (0,2,3)
        base_idx = torch.arange(0, K, device=device).unsqueeze(1) * 4
        f_quads = torch.cat([
            base_idx + torch.tensor([0, 1, 2], device=device),
            base_idx + torch.tensor([0, 2, 3], device=device)
        ], dim=0).view(-1, 3).int() # (2*K, 3) indices for one primitive, will be reused for all M primitives with an offset during rasterization
        
        
        
        """
        # 1. Project to Clip Space (Batch size = M)
        # Project X, Y using intrinsics
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        
        x, y, z = pts_cam[..., 0], pts_cam[..., 1], pts_cam[..., 2]
        x_c = (2.0 * fx * x / z) / W
        y_c = 1.0 - (2.0 * fy * y / z) / H  # Flip for OpenGL
        
        # Depth mapping (Z clip)
        near, far = 0.1, 10.0
        z_c = (far + near) / (far - near) - (2.0 * far * near) / (z * (far - near))
        
        # v_clip: (M, K, 4) -> Each primitive is its own batch item
        v_clip = torch.stack([x_c, y_c, z_c, torch.ones_like(z_c)], dim=-1)
        """

        offsets = torch.tensor([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]], device=device) * point_size
        
        # Expand points to 4 vertices each: [M, K, 4, 3]
        v_quads = pts_cam.unsqueeze(2) + offsets.view(1, 1, 4, 3) # (M, K, 4, 3)

        # Flatten K and 4 for nvdiffrast batching: (M, 4*K, 3)
        v_quads_flat = v_quads.reshape(M, -1, 3)
        
        x_cam, y_cam, z_cam = v_quads_flat.unbind(-1)  # (M, K, 4, 3)
        fu, fv = intrinsics[0, 0], intrinsics[1, 1]
        cu, cv = intrinsics[0, 2], intrinsics[1, 2]
        x_pix = fu * x_cam / z_cam + cu  # (M, K, 4)
        y_pix = fv * y_cam / z_cam + cv  # (M, K, 4)
        z_depth = z_cam  # (M, K, 4)


        # Normalize to [-1, 1]
        # Note: nvdiffrast/OpenGL +Y is UP. 
        # Most CV camera models have +Y as DOWN. If so, flip the Y sign.
        x_c = (x_pix / W) * 2.0 - 1.0
        y_c = 1.0 - (y_pix / H) * 2.0  # Flipped to account for CV vs Graphics Y-axis

        # Handle Depth (z_c)
        # nvdiffrast clips anything where z is not within [-w, w]. 
        # Since we set w=1, we map z to a small range (e.g., 0 to 1) 
        # OR use a proper near/far mapping.
        near, far = 0.1, 10.0
        z_c = (far + near) / (far - near) - (2.0 * far * near) / (z_depth * (far - near))

        # v_clip must be [M, 4*K, 4]
        v_clip = torch.stack([x_c, y_c, z_c, torch.ones_like(z_c)], dim=-1)


        # 2. Rasterize all M primitives in parallel
        # nvdiffrast handles the M batch dimension automatically
        rast_out, _ = dr.rasterize(ctx, v_clip, f_quads, image_size)
        
        # 3. Extract M depth maps
        # depth_maps shape: (M, H, W)
        depth_maps = rast_out[..., 2] 

        # 4. Extract Triangle IDs
        triangle_ids = rast_out[..., 3]    # (M, H, W)

        # 8. Clean the Background
        # If triangle_id == 0, set depth to 1.0 (Far Plane)
        # This prevents empty space from "occluding" points
        is_background = (triangle_ids == 0) # (triangle_ids == 0) → no triangle (empty pixel)
        depth_maps = torch.where(is_background, torch.ones_like(depth_maps), depth_maps)

        
        # Render masks for debugging
        # import matplotlib.pyplot as plt
        # masks = (triangle_ids > 0) # (M, H, W)
        # for m in range(M):
        #     plt.imsave(f"./debug_masks/mask_{m}.png", masks[m].cpu().numpy(), cmap='gray')
        
        # import ipdb; ipdb.set_trace()

        return depth_maps, rast_out, f_quads #, x_c, y_c, z_c

    
    
    @staticmethod
    def _render_visible_points(coord_cam, ctx, intrinsics_mat, image_size, point_size=0.005):
        """
        coord_cam: (M, K, 3) points in camera coordinate system
        image_size: (H, W)


        """

        H, W = image_size
        M, K, _ = coord_cam.shape
        device = coord_cam.device

        # 1. Flatten primitives into a single point cloud
        pts_flat = coord_cam.view(-1, 3) # [M*K, 3]
        num_pts = pts_flat.shape[0]

        # 2. Create Billboards (Quads) per point
        # Offset points in camera-facing plane or just XYZ
        offsets = torch.tensor([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]], device=device) * point_size
        
        # Expand points to 4 vertices each: [M*K, 4, 3]
        v_quads = pts_flat.unsqueeze(1) + offsets.unsqueeze(0)
        v_quads = v_quads.view(-1, 3) # [M*K*4, 3]

        # 3. Create Faces for the Quads
        # Each quad has 2 triangles: (0,1,2) and (0,2,3)
        base_idx = torch.arange(0, num_pts, device=device).unsqueeze(1) * 4
        f_quads = torch.cat([
            base_idx + torch.tensor([0, 1, 2], device=device),
            base_idx + torch.tensor([0, 2, 3], device=device)
        ], dim=0).view(-1, 3).int()

        # 4. Transform to Clip Space
        v_homo = (intrinsics_mat @ v_quads.T).T # [N, 3]
        v_pix = v_homo[:, :2] / v_homo[:, 2:3]
        # Extract components
        x_pix = v_pix[:, 0]
        y_pix = v_pix[:, 1]
        z_depth = v_homo[:, 2]

        # Normalize to [-1, 1]
        # Note: nvdiffrast/OpenGL +Y is UP. 
        # Most CV camera models have +Y as DOWN. If so, flip the Y sign.
        x_c = (x_pix / W) * 2.0 - 1.0
        y_c = 1.0 - (y_pix / H) * 2.0  # Flipped to account for CV vs Graphics Y-axis

        # Handle Depth (z_c)
        # nvdiffrast clips anything where z is not within [-w, w]. 
        # Since we set w=1, we map z to a small range (e.g., 0 to 1) 
        # OR use a proper near/far mapping.
        near, far = 0.1, 10.0
        z_c = (far + near) / (far - near) - (2.0 * far * near) / (z_depth * (far - near))

        # v_clip must be [1, N, 4]
        v_clip = torch.stack([x_c, y_c, z_c, torch.ones_like(z_c)], dim=-1).unsqueeze(0)


        # 5. Rasterize
        # rast_out: [1, H, W, 4] -> (u, v, z, triangle_id)
        rast_out, _ = dr.rasterize(ctx, v_clip, f_quads, image_size)

        # 6. Map Triangle IDs back to Point IDs
        # triangle_id is 1-based, 0 is background
        tri_ids = rast_out[..., 3].unique().long()
        tri_ids = tri_ids[tri_ids > 0] - 1
        
        # Since 2 triangles per point, point_id = tri_id // 2
        visible_point_ids = torch.unique(tri_ids // 2)

        visibility_mask = torch.zeros(num_pts, device=device, dtype=torch.bool)
        visibility_mask[visible_point_ids] = True


        return visibility_mask



    @staticmethod
    def _calculate_beta(f_val, ray_points, intersects, mask_self, primitive_params, poses, coord):
        S, M, K, _ = coord.shape

        alpha_m = primitive_params["alpha"]  # (M, )
        alpha_ext = alpha_m[None, None, None, :].repeat(S, M, K, 1)  # (S, M, K, M)
        alpha_bar = alpha_ext * intersects.float() # (S, M, K, M)
        #torch.cumprod(1 - alpha_bar, dim=-1)

        # Sort by depth --> Debug !!!
        hit_mask = (f_val <= 1) & ~mask_self[..., None] # (S, M, K, M, T)
        # first intersection index along ray
        first_hit_idx = hit_mask.float().argmax(dim=-1)  # (S, M, K, M)    
        # gather hit point
        ray_hit_points = torch.gather(
                        ray_points,
                        dim=-2,
                        index=first_hit_idx[..., None, None].expand(-1, -1, -1, -1, 1, 3)
                    ).squeeze(-2)  # (S, M, K, M, 3)       
        # distance from camera
        vec = ray_hit_points - poses[..., :3, 3][:, None, None, None, :]  # (S, 1, 1, 1, 3)
        depth = vec.norm(dim=-1)  # (S, M, K, M)   
        # ignore non-intersecting primitives
        depth = depth.masked_fill(~intersects, float("inf")) 
        depth_sorted, sort_idx = depth.sort(dim=-1)  # true front-to-back distances per occluder
        alpha_sorted = torch.gather(alpha_ext, -1, sort_idx) # (S, M, K, M) sorted by depth

        # Calculate visibility
        one_minus = 1 - alpha_sorted.clamp(1e-4, 1-1e-4)
        trans = torch.cumprod(one_minus, dim=-1)
        # trans_before = torch.cat([
        #                         torch.ones_like(trans[..., :1]),
        #                         trans[..., :-1]
        #                     ], dim=-1)
        beta = alpha_m[None, :, None] * trans[..., -1] # (S, M, K)

        return beta

    


    @staticmethod
    def _rec_loss(
        point_coord: torch.Tensor,  # (S, N, 3)
        primitive_params: dict,  # dict of (S, M, ...)
        alloc_matrix: torch.Tensor,  # (S, N, M)
        intrinsics: torch.Tensor,  # (3, 3)
        poses: torch.Tensor,  # (S, 4, 4)
        image_size: Tuple[int, int],
        ctx: dr.RasterizeGLContext,
        cfg : dict,
        epoch: int = 0,
    ):
        S, N = point_coord.shape[:2]
        M = primitive_params["scale"].shape[1]
        
        # sample points and normals on superquadrics (in world coordinate system)
        K = 500  # num points to sample per superquadric

        # sample points on (unit scale) superquadrics
        point_coord_sq = Pipeline._sample_superquadric(
            shape=primitive_params["shape"],
            K=K,
        )  # (S, M, K, 3)

        # compute normals for points on (scaled) superquadrics
        point_normal_sq = Pipeline._superquadric_normal(
            coord=point_coord_sq,
            shape=primitive_params["shape"],
            scale=primitive_params["scale"],
        )  # (S, M, K, 3)

        # scale point coordinates
        point_coord_sq = point_coord_sq * primitive_params["scale"][:, :, None]
        # (S, M, K, 3)

        # transform superquadric points to world coordinate system
        rotation = primitive_params["rotation"]  # (S, M, 3, 3)
        translation = primitive_params["translation_base"]  # (S, M, 3)

        point_coord_sq_world = (
            (rotation[:, :, None]  # (S, M, 1, 3, 3)
            @ point_coord_sq[..., None]  # (S, M, K, 3, 1)
            )[..., 0]  # (S, M, K, 3)
            + translation[:, :, None]  # (S, M, 1, 3)
        )  # (S, M, K, 3)


        # Transform SQ points using twist parameters
        R_twist = primitive_params["R_twist"] # (S, M, 3, 3)
        t_twist = primitive_params["t_twist"] # (S, M, 3)
        #pivot_twist = primitive_params["pivot_twist"] # (1, M, 3)
        
        #import ipdb; ipdb.set_trace()
        #point_coord_sq = point_coord_sq - pivot_twist[:, :, None] # (S, M, K, 3)
        point_coord_sq = R_twist[:, :, None, :, :] @ point_coord_sq_world[..., None] + t_twist[:, :, None, :, None] # (S, M, K, 3, 1)
        point_coord_sq = point_coord_sq.squeeze(-1) #+ pivot_twist[:, :, None] # (S, M, K, 3)



        # # 2. The Physical Distance Routing (Point -> Primitive)
        # # distance_matrix shape: (S, N, M)
        # distance_matrix = torch.cdist(point_coord, point_coord_sq_world.mean(dim=2))
        # # Convert distance to soft probabilities. 
        # # (Close points get ~1.0, far points get ~0.0)
        # current_tau_dist = 0.3
        # min_tau_dist = 0.02
        # decay_rate = 0.95  # Adjust based on your total epochs
        # alloc_matrix = torch.softmax(-distance_matrix / current_tau_dist, dim=-1)
        # L_pr = -distance_matrix / current_tau_dist
        # # Cool down the temperature at the end of the epoch
        # current_tau_dist = max(min_tau_dist, current_tau_dist * decay_rate)



        """
        # Calculate CD with Mahalanobis Distance
        dist_mahalanobis = Pipeline._calculate_cd_mahalanobis(
                                point_coord=point_coord,
                                point_coord_sq=point_coord_sq,
                                primitive_params=primitive_params,
                                ) # (S, N, M)
        dist_mahalanobis = torch.clamp(dist_mahalanobis, max=100.0)
        #with torch.no_grad():
        #    alloc_matrix = torch.softmax(-10.0 * dist_mahalanobis, dim=2) # (S, N, M) # Reduce beta=10 to beta=1.0
        #loss_mahalanobis = torch.sum(weights * dist_mahalanobis, dim=-1).mean()
        #loss_mahalanobis = torch.sum(dist_mahalanobis * alloc_matrix, dim=-1).mean() * 0.1
        loss_mahalanobis = -torch.logsumexp(-1.0 * dist_mahalanobis, dim=-1).mean() * 0.01 #0.05
        
        """


        # transform normals to world coordinate system
        point_normal_sq = (
            rotation[:, :, None]  # (S, M, 1, 3, 3)
            @ point_normal_sq[..., None]  # (S, M, K, 3, 1)
        )[..., 0]  # (S, M, K, 3)

        # Apply predicted per primitive rigid rotation to normals
        point_normal_sq = R_twist[:, :, None, :, :] @ point_normal_sq[..., None]
        point_normal_sq = point_normal_sq.squeeze(-1) # (S, M, K, 3)

        

        # 1. distance from points to primitives
        # expand the point cloud to match the number of primitives
        point_coord_exp = (
            point_coord[:, None]  # (S, 1, N, 3)
            .expand(-1, M, -1, -1)
            .reshape(S * M, N, 3)
        )  # (S*M, N, 3)

        # compute the minimum (squared) distance from each point to each primitive
        dist2 = knn_points(
            point_coord_exp,  # (S*M, N, 3)
            point_coord_sq.reshape(S * M, K, 3),  # (S*M, K, 3)
            lengths1=None,
            norm=2,
            K=1,
        ).dists[..., 0]  # (S*M, N)
        dist2 = dist2.view(S, M, N).permute(0, 2, 1)  # (S, N, M)
        
        loss_point_to_primitive = (
            (alloc_matrix * dist2)  # (S, N, M)
            .sum(dim=-1)  # (S, N)
            .mean()
        )

        # 2. distance from primitives to points
        # compute the minimum (squared) distance from each primitive point to the point cloud
        dist2 = knn_points(
            point_coord_sq.reshape(S * M, K, 3),  # (S*M, K, 3)
            point_coord_exp,  # (S*M, N, 3)
            norm=2,
            K=1,
        ).dists[..., 0]  # (S*M, K)
        dist2 = dist2.view(S, M, K)  # (S, M, K)
        
        # get visibility of each primitive point based on the camera viewpoint
        # and occlusions
        visibility = Pipeline._superquadric_visibility(
            coord=point_coord_sq,  # (S, M, K, 3)
            normal=point_normal_sq,  # (S, M, K, 3)
            primitive_params=primitive_params,  # dict of (S, M, ...)
            intrinsics=intrinsics,  # (S, 3, 3)
            poses=poses,  # (S, M, 4, 4)
            image_size=image_size,
            ctx=ctx,
            epoch=epoch,
        )  # (S, M, K)
        
        loss_primitive_to_point = (
            (visibility * dist2)  # (S, M, K)
            .sum()
        ) / visibility.sum()


        

        
        # 3. final loss
        loss = (
            loss_point_to_primitive * cfg.w_point_to_sq #2.0
            + loss_primitive_to_point * cfg.w_sq_to_point # 2.0 
            #+ loss_mahalanobis
        )

        
        
        losses = {
            "total": loss,
            "point_to_primitive": loss_point_to_primitive,
            "primitive_to_point": loss_primitive_to_point,
            #"loss_mahalanobis": loss_mahalanobis,
        }
        
        # mask non visible points for visualization/debugging
        with torch.no_grad():
            point_coord_sq_viz = torch.zeros_like(point_coord_sq)  # (S, M, K, 3)
            point_coord_sq_viz[visibility >= 0.5] = point_coord_sq[visibility >= 0.5]
            
        
        return losses, point_coord_sq_viz, point_coord_sq_world
        
    def forward(
        self,
        point_coord: torch.Tensor,
        scene_flow: torch.Tensor,
        #point_normal: torch.Tensor,
        intrinsics: torch.Tensor,
        poses: torch.Tensor,
        image_size: Tuple[int, int],
        return_outputs: bool = False,
        epoch: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Forward pass.

        Args:
            point_coord (torch.Tensor): Input point cloud coordinates of shape (S, N, 3).
            scene_flow (torch.Tensor): Scene flow of shape (S, N, 3).
            intrinsics (torch.Tensor): Camera intrinsics of shape (3, 3).
            poses (torch.Tensor): Camera poses relative to the world coordinate system
                of shape (S, 4, 4).
            image_size (Tuple[int, int]): Image size as (H, W).
            return_outputs (bool, optional): Whether to return additional outputs
                (e.g., for visualization or debugging) along with the loss.
                Defaults to False.

        Returns:
            torch.Tensor | tuple[torch.Tensor, dict]: Loss tensor or tuple of loss
                and additional outputs.
        """
        # prepare primitive parameters
        S, N = point_coord.shape[:2]
        M = self._scale.shape[0]
        
        """
        # accumulate prismatic joint translations over time
        prismatic_amount = self._prismatic_amount.tanh()  # (S-1, M, 1)
        prismatic_amount = torch.cat(
            [
                prismatic_amount.new_zeros(1, M, 1),  # (1, M, 1)
                prismatic_amount,  # (S-1, M, 1)
            ],
            dim=0,
        )  # (S, M, 1)
        prismatic_amount = prismatic_amount.cumsum(dim=0)  # (S, M, 1)
        
        # normalize prismatic axis
        prismatic_axis = self._prismatic_axis / (
            self._prismatic_axis.norm(dim=-1, keepdim=True) + 1e-6
        )  # (M, 3)
        
        # compute translation from prismatic joint parameters
        prismatic_translation = (
            prismatic_axis[None]  # (1, M, 3)
            * prismatic_amount  # (S, M, 1)
        )  # (S, M, 3)
        

        translation = (
            self._init_translation[None]  # (1, M, 3)
            + prismatic_translation  # (S, M, 3)
        )  # (S, M, 3)
        """

        
        
        
        # Calculate twist transformation for each primitive at each time step
        # if self.static_frozen:
        #     R_twist, t_twist = self.calculate_twist_transform()
        #     R_twist[:, self.static_primitive_idx] = torch.eye(3, device=R_twist.device)  # No rotation for static primitive
        #     t_twist[:, self.static_primitive_idx] = torch.zeros(3, device=t_twist.device)  # No translation for static primitive
        # else:
        #     R_twist, t_twist = self.calculate_twist_transform()
        
        
        
    
        
        
        #alloc_matrix_part = (self._instance_feat @ self._part_feat.T).softmax(dim=-1)  # (M, P) P is number of parts
        alloc_matrix_part = torch.softmax(self._alloc_pr_part, dim=-1)  # (M, P) P is number of parts
        #hard_indices = torch.argmax(self._alloc_pr_part, dim=-1)
        #num_parts = alloc_matrix_part.shape[-1]
        #alloc_hard_argmax = F.one_hot(hard_indices, num_classes=num_parts).float() # Shape: (M, P)
        
        
        # if epoch == 800:
        #     import ipdb; ipdb.set_trace()

        #alloc_matrix_part = torch.nn.functional.gumbel_softmax(self._alloc_pr_part, tau=self._tau, hard=True, dim=-1)  # (M, P) P is number of parts
        #"""
        # Implement STE for hard assignment
        hard_indices = torch.argmax(self._alloc_pr_part, dim=-1)
        alloc_hard = torch.nn.functional.one_hot(hard_indices, num_classes=alloc_matrix_part.shape[-1]).float()
        # 4. The STE Magic: 
        # Forward Pass behaves EXACTLY like alloc_hard.
        # Backward Pass behaves EXACTLY like alloc_soft.
        alloc_ste = alloc_hard.detach() - alloc_matrix_part.detach() + alloc_matrix_part

        
        motion_amount = self._theta #.tanh()
        motion_amount = torch.cat(
            [
                
                motion_amount.new_zeros(1, self._num_instances, 1),  # (1, P)
                motion_amount,  # (S-1, P, 1)
                
            ],
            dim=0,
        )  # (S, P, 1)
        _theta = motion_amount.cumsum(dim=0) # (S, P, 1)

        # NOTE: The implementation of global motion amounts below migth be correct as well!!!
        """
        v = self._theta # (S-1, P, 1)
        # Mask the last velocity to prevent the end-of-sequence jitter
        v_masked = torch.cat([v[:-1], torch.zeros_like(v[-1:]).to('cuda')], dim=0) 
        # Pad the FRONT with a zero so Frame 0 is ALWAYS the Rest Pose
        motion_amount = torch.cat([
            torch.zeros(1, 6, 1).to('cuda'),  # (1, P, 1)
            v_masked
        ], dim=0)
        # Cumulative sum
        _theta = motion_amount.cumsum(dim=0)
        """
        R_twist_part, t_twist_part, R_twist, t_twist = self.calculate_twist_transform_3(alloc_matrix_part, _theta)

        #R_twist = R_twist_part
        #t_twist = t_twist_part
        #R_twist = torch.einsum("mp, spkj -> smkj", alloc_matrix_part, R_twist_part)
        #t_twist = torch.einsum("mp, spk -> smk", alloc_matrix_part, t_twist_part)
        #"""
        
        #import ipdb; ipdb.set_trace()
        
        # Calculate primitive transformation at each time step based on part allocation matrix
        # R_twist = torch.einsum("mp, spkj -> smkj", alloc_matrix_part, R_twist_part) # (S, M, 3, 3)
        # t_twist = torch.einsum("mp, spk -> smk", alloc_matrix_part, t_twist_part) # (S, M, 3)
        
        # hard_indices = torch.argmax(alloc_matrix_part, dim=-1)
        # num_parts = alloc_matrix_part.shape[-1]
        # alloc_hard_argmax = F.one_hot(hard_indices, num_classes=num_parts).float() # Shape: (M, P)
        # R_twist = torch.einsum("mp, spkj -> smkj", alloc_hard_argmax, R_twist_part) # (S, M, 3, 3)
        # t_twist = torch.einsum("mp, spk -> smk", alloc_hard_argmax, t_twist_part) # (S, M, 3)
        
        # Calculate existence and sparsity losses for parts
        # During your training loop:
        current_iter = epoch
        warmup_iters = 3000 # 5000 # Let it learn pure motion for the first 5k iters

        # Compute the sparsity weight (0.0 for the first 5k iters, then linearly up to 0.1)
        if current_iter < self.cfg.warmup_iters:
            sparsity_weight = 0.0
            existence_weight = 0.0
            flow_weight = 0.0
            cd_weight = 0.0
        else:
            # Ramp up over the next 5000 iterations, then cap at 0.1
            progress = (current_iter - self.cfg.warmup_iters) / self.cfg.warmup_iters #5000.0
            sparsity_weight = min(0.1, progress * 0.1)  # Linearly increase to 0.1
            existence_weight = min(0.05, progress * 0.05)  # Linearly increase to 0.05
            flow_weight = min(1.0, progress * 1.0)  # Linearly increase to 1.0
            cd_weight = min(1.0, progress * 1.0)  # Linearly increase to 1.0
        

        primitive_params = {
            "scale": 0.1 + 0.9 * self._scale.expand(S, -1, -1).sigmoid(),  # (S, M, 3)
            #"scale": self._scale.expand(S, -1, -1).exp(),  # (S, M, 3)
            # ensure shape parameters are in valid range so that superquadrics are convex
            "shape": 0.1 + 1.8 * self._shape.expand(S, -1, -1).sigmoid(),  # (S, M, 2)
            "rotation": rotation_6d_to_matrix(self._init_rotation.expand(S, -1, -1)),
            # (S, M, 3, 3)
            "translation_base": self._init_translation[None],  # (1, M, 3)
            "R_twist": R_twist, # (S, M, 3, 3)
            "t_twist": t_twist, # (S, M, 3)
            #"pivot_twist": self._pivot[None], # (1, M, 3)
            #"omega": self._omega, # (M, 3)
            "screw": self._screw, # (2*M, 6)
            "theta": self._theta, # (S, P, 1)
            "logits_joint": self._logits_joint, # (P, 3)
            'tau': torch.tensor(self._tau), 
            "alpha": self._alpha.sigmoid(), # (M,)
            'delta_theta': self._delta_theta, # (S, M, 1)
            
            #"d": self._d, # (S, M, 1)
        }
        
        # allocation matrix computation
        point_feat = self._mlp_point_feat(point_coord)  # (S, N, D)
        #point_feat_norm = F.normalize(point_feat, p=2, dim=-1)
        #instance_feat_norm = F.normalize(self._instance_feat, p=2, dim=-1)
        alloc_matrix = (point_feat @ self._instance_feat.T).softmax(dim=-1)  # (S, N, M)

        
        

        losses, point_coord_sq, point_coord_sq_world = self._rec_loss(
            point_coord=point_coord,  # (S, N, 3)
            primitive_params=primitive_params,
            alloc_matrix=alloc_matrix,  # (S, N, M)
            intrinsics=intrinsics,
            poses=poses,
            image_size=image_size,
            ctx=self.ctx,
            cfg=self.cfg,
            epoch=epoch,
        )



        # Calculate Sparsity Loss 
        
        w_m = torch.sum(torch.sum(alloc_matrix, dim=1) / alloc_matrix.shape[1], dim=0) / alloc_matrix.shape[0]  # (M, ) sum of allocation weights for each primitive across all points
        eps_sparsity = 1e-2
        loss_sparsity = (torch.sqrt(w_m + eps_sparsity).mean().pow(2)) 
        losses['total'] += loss_sparsity * self.cfg.w_sparse_pr #0.01 #0.1
        losses['loss_sparsity'] = loss_sparsity * self.cfg.w_sparse_pr #0.01
        

        """
        num_points = alloc_matrix.shape[1]
        loss_sparsity = (alloc_matrix.sum(1)/num_points + 0.01).sqrt().mean(1).pow(2)
        loss_sparsity = torch.mean(loss_sparsity)
        losses['total'] += loss_sparsity * 0.1 # 0.1
        losses['loss_sparsity'] = loss_sparsity
        """
        
        
        # Calculate Primitive Existence Loss
        #"""
        eps_ext = self.cfg.eps_exist_pr #0.025 #0.05 #0.015 
        alpha_gt = (w_m.detach() > eps_ext).float() # (M, ) binary existence labels based on allocation weights, detached to prevent gradients flowing through w_m
        alpha_m = torch.sigmoid(self._alpha)  # (M, ) predicted existence probabilities
        #loss_exist = -1 * torch.sum(alpha_gt * torch.log(alpha_m) + (1.0 - alpha_gt) * torch.log(1.0 - alpha_m)) / w_m.shape[0]
        loss_exist = F.binary_cross_entropy(alpha_m, alpha_gt)
        losses['total'] += loss_exist * self.cfg.w_exist_pr #0.05
        losses['loss_existence'] = loss_exist * self.cfg.w_exist_pr
        #"""
        
        
        """
        thred = 24.0
        gt = (alloc_matrix.sum(dim=1).mean(dim=0) > thred).to(torch.float32).detach() # (M, )
        loss_exist = F.binary_cross_entropy(self._alpha.sigmoid(), gt)
        losses['total'] += loss_exist * 0.05 # 0.01
        losses['loss_existence'] = loss_exist
        """


        # if epoch == 5_000:
        #     import ipdb; ipdb.set_trace()



        # if epoch == 10_000:
        #     import ipdb; ipdb.set_trace()

        
        # Parallel Motion Test to Detect Correct Joint Type
        dx = point_coord_sq[1:, ...] - point_coord_sq[:-1, ...] # (S-1, M, K, 3)
        dx_norm = dx / (dx.norm(dim=-1, keepdim=True) + 1e-8)
        # compare directions across points
        cos_sim = (dx_norm[..., None, :] * dx_norm[..., :, None, :]).sum(-1)
        #import ipdb; ipdb.set_trace()
        #parallel_score = cos_sim.mean()
        #losses['parallel_score_1'] = cos_sim[:, 0, :, :].mean()
        #losses['parallel_score_2'] = cos_sim[:, 1, :, :].mean()

        """
        # NOTE: Not reliable. Because for laptop the parallel score immeadiately becomes higher than 0.7 at early epochs !!!
        if epoch > 20_000 and self.hard_assign_joint_types == False and (cos_sim[:, 0, :, :].mean() > 0.7 or cos_sim[:, 1, :, :].mean() > 0.7):
            #self._logits_joint.data = torch.tensor([-10.0, -10.0], device=self._logits_joint.device)  # Set first primitive to static, second to revolute
            print("Hard assigning joint types based on parallel motion test...")
            with torch.no_grad():
                self._logits_joint.copy_(
                    torch.tensor([-10.0, -10.0], device=self._logits_joint.device)
                )
            self.hard_assign_joint_types = True
        """
        # NOTE: Select correct joint type with BIC.
        # if epoch > 20_000 and self.hard_assign_joint_types == False:
        #     print('Selecting joint types based on BIC...')
        #     bic_vals, best_motion_type = self.calculate_bic(alloc_matrix, point_coord, primitive_params, intrinsics, poses, image_size, epoch)
        #     print(f"BIC values: {bic_vals}, selected motion type: {best_motion_type}")
        #     with torch.no_grad():
        #         if best_motion_type == 'revolute':
        #             self._logits_joint.copy_(torch.tensor([10.0], device=self._logits_joint.device))  # Set first primitive to static, second to revolute
        #         elif best_motion_type == 'prismatic':
        #             self._logits_joint.copy_(torch.tensor([-10.0], device=self._logits_joint.device))  # Set first primitive to prismatic, second to static
        #     self.hard_assign_joint_types == True
        #     import ipdb; ipdb.set_trace()


        """
        if epoch >= 5_000 and not self.static_frozen:
            disp = ((point_coord_sq - point_coord_sq_world)**2).mean(dim=(0, 2, 3))
            self.static_primitive_idx = disp.argmin().item()
            
            print(f"Freezing primitive {self.static_primitive_idx} as static.")
            # self._omega[self.static_primitive_idx].requires_grad = False
            # self._theta[:, self.static_primitive_idx].requires_grad = False
            # self._d[:, self.static_primitive_idx].requires_grad = False
            # self._pivot[self.static_primitive_idx].requires_grad = False

            # with torch.no_grad():
            #     self._theta[:, self.static_primitive_idx].data.zero_()
            #     self._d[:, self.static_primitive_idx].data.zero_()

            self.static_frozen = True

            def zero_static_grad(grad):
                grad = grad.clone()
                grad[self.static_primitive_idx] = 0
                return grad

            self._omega.register_hook(zero_static_grad)
            self._pivot.register_hook(zero_static_grad)

            idx_tensor = torch.tensor([self.static_primitive_idx], device=self._theta.device)

            self._theta.register_hook(
                lambda g: g.index_fill(1, idx_tensor, 0)
            )

            self._d.register_hook(
                lambda g: g.index_fill(1, idx_tensor, 0)
            )
        """


        


        
        outputs = {
            "point_coord_sq": point_coord_sq.reshape(S, -1, 3),  # (S, M*K, 3)
            "alloc_matrix": alloc_matrix,  # (S, N, M)
            'alloc_matrix_part': alloc_matrix_part, # (M, P)
            "primitive_params": primitive_params,  # dict of (S, M, ...)
            'screw': self._screw, # (M, 6)
            'alpha_joint': torch.softmax(self._logits_joint / self._tau, dim=-1), # (P, 3)
            'theta': self._theta, # (S, M, 1)
        }

        # Add regularization to encourage distinct joint parameters
        lambda_omega = 0.01  # encourages omega=0 if not needed
        lambda_v = 0.01      # encourages v=0 if not needed
        #loss_exclusive = (torch.mean(torch.abs(self._theta), dim=0) * torch.mean(torch.abs(self._d), dim=0)).sum() * 0.01 
        
        #theta_diff = self._theta[1:] - self._theta[:-1]
        #d_diff     = self._d[1:] - self._d[:-1]     
        # NOTE: Replace this loss term with another one which penalizes actual motion differences.
        #loss_temp = ((theta_diff**2).mean() + (d_diff**2).mean()) * 0.01
        
        #loss_temp = ((point_coord_sq[1:, :, :, :] - point_coord_sq[:-1, :, :, :])**2).mean() * self.cfg.w_temp #0.01
        
        velocity = (_theta[1:] - _theta[:-1])[..., 0] # (S-1, P)

        # Calculate the acceleration (change in velocity)
        # Shape: (S-2, P)
        acceleration = (velocity[1:] - velocity[:-1]).sum(dim=-1) # Sum over primitives to get overall acceleration magnitude at each time step

        # Penalize sudden jerks or stops in motion
        #loss_temp = torch.mean(acceleration ** 2) * 0.1
        loss_temp = torch.mean(velocity.sum(dim=-1) ** 2) * cfg.w_smooth

        #import ipdb; ipdb.set_trace()


        #import ipdb; ipdb.set_trace()
        #loss_screw = (torch.sum(self._screw[:, :3] * self._screw[:, 3:], dim=-1)**2).mean() * 0.01  # encourages screw to be either revolute or prismatic
        omega, v = self._screw[:, :3], self._screw[:, 3:] # (M, 3), (M, 3)
        omega_norm = torch.norm(omega, dim=-1, keepdim=True) + 1e-8
        v_norm = torch.norm(v, dim=-1, keepdim=True) + 1e-8
        cosine_sim = torch.sum((omega / omega_norm) * (v / v_norm), dim=-1) ** 2
        loss_screw = cosine_sim.mean() * 0.01  # encourages screw to be either revolute or prismatic

        loss_prismatic = torch.mean(torch.abs(omega)) * 0.01
        #losses['total'] += loss_prismatic
        #losses['loss_prismatic'] = loss_prismatic 

        #q = self._screw[:1, 3:] # The position vector of the axis
        #pivot_penalty = torch.mean(torch.norm(q, dim=1)) * 0.01
        #losses['total'] += pivot_penalty
        #losses['loss_pivot'] = pivot_penalty

        """
        lmda_alpha = self.alpha_annealer.get_value(epoch)
        alpha_joint = self._logits_joint.sigmoid()  
        loss_alpha_joint = (alpha_joint * (1.0 - alpha_joint)).mean() * lmda_alpha  # encourages alpha to be close to 0 or 1
        """

        #alpha = torch.nn.functional.gumbel_softmax(self._logits_joint, tau=1.0, hard=True, dim=-1)  # (M, 3) probability of being revolute
        
        #import ipdb; ipdb.set_trace()

        joint_probs = torch.softmax(self._logits_joint / self._tau, dim=-1) # (M, 3)

        #L_rot_small = 0.01 * (torch.norm(w_final, dim=-1).mean(dim=0) ** 2).mean()

        # This smoothly drops tau from 1.0 down to 0.01
        start_tau = 1.0 #10.0
        end_tau = 0.05
        num_iterations = 10_000 #50_000
        self._tau = start_tau * (end_tau / start_tau) ** (epoch / num_iterations)




        # thred = 1.0
        # gt = (alloc_matrix_part.sum(dim=0) > thred).to(torch.float32).detach() # (P, )
        # loss_exist_part = F.binary_cross_entropy_with_logits(self._alpha_part, gt)
        # losses['total'] += loss_exist_part * existence_weight #0.05 # 0.01
        # losses['loss_existence_part'] = loss_exist_part

        
        
        # L2 Scene Flow Loss
        # Transform the observed points using the preicted twist parameters
        # alloc_matrix : (S, N, M) --> soft assignment of points to primitives
        # alloc_matrix_part : (M, P) --> soft assignment of primitives to parts
        # Gate the allocation matrix! 
        # If a part's existence drops to 0, it zeros out all primitive allocations to it.
        #alloc_matrix_part = alloc_matrix_part * self._alpha_part.sigmoid().unsqueeze(0)

        # Fix primitive culling issue
        # alloc_matrix = alloc_matrix * self._alpha.sigmoid().unsqueeze(0).unsqueeze(0)
        # alloc_matrix = alloc_matrix / (alloc_matrix.sum(dim=-1, keepdim=True) + 1e-6)



        
        point_feat_norm = F.normalize(point_feat, p=2, dim=-1)
        instance_feat_norm = F.normalize(self._instance_feat, p=2, dim=-1)
        part_feat_norm = F.normalize(self._part_feat, p=2, dim=-1)
        W_combined = alloc_matrix @ alloc_matrix_part # (S, N, P)
        L_pr = (point_feat @ self._instance_feat.T) # (S, N, M)
        L_p = self._alloc_pr_part #self._instance_feat @ self._part_feat.T # (M, P)
        #"""
        combined_logits = L_pr.unsqueeze(2) + L_p.unsqueeze(0) # (S, N, M) + (M, P) --> (S, N, M, P)
        # Apply LogSumExp across the M (primitive) dimension
        # This acts as the log-space equivalent of matrix multiplication, giving us a soft assignment of points to parts that accounts for all possible primitive assignments.  
        W_comb_logits = torch.logsumexp(combined_logits, dim=2) # Shape: (S, N, P)
        #W_combined = torch.softmax(W_comb_logits, dim=-1) # (S, N, P)
        #"""
        #W_combined = torch.softmax(L_pr @ L_p, dim=-1) # (S, N, P)

        outputs['W_comb'] = W_combined


        # if epoch == 1000:
        #     import ipdb; ipdb.set_trace()
        
        
        
        
        #"""
        num_pr = alloc_matrix_part.shape[0]
        loss_sparsity_part = (alloc_matrix_part.sum(0)/num_pr + 0.01).sqrt().mean().pow(2)
        loss_sparsity_part = loss_sparsity_part * self.cfg.w_sparse_part #0.1
        losses['total'] += loss_sparsity_part 
        losses['loss_sparsity_part'] = loss_sparsity_part 

        eps_ext = 0.5 #0.5
        #alpha_gt = ((alloc_matrix_part.sum(dim=0) / alloc_matrix_part.shape[0]).detach() > eps_ext).float() # (P, ) binary existence labels based on allocation weights, detached to prevent gradients flowing through w_m
        alpha_gt = (alloc_matrix_part.sum(dim=0).detach() > eps_ext).float()
        alpha_m = torch.sigmoid(self._alpha_part)  # (P, ) predicted existence probabilities
        loss_exist = F.binary_cross_entropy(alpha_m, alpha_gt)
        loss_exist = loss_exist * self.cfg.w_exist_part #0.05
        losses['total'] += loss_exist 
        losses['loss_existence_part'] = loss_exist 

        """
        w_p = torch.sum(torch.sum(W_combined, dim=1) / W_combined.shape[1], dim=0) / W_combined.shape[0]  # (P, ) sum of allocation weights for each primitive across all points
        eps_sparsity = 1e-2
        loss_sparsity_part = (torch.sqrt(w_p + eps_sparsity).mean().pow(2)) 
        losses['total'] += loss_sparsity_part * sparsity_weight 
        losses['loss_sparsity_part'] = loss_sparsity_part * sparsity_weight 
        

        eps_ext = 0.25 #0.025 #0.05 #0.015 
        alpha_gt = (w_p.detach() > eps_ext).float() # (P, ) binary existence labels based on allocation weights, detached to prevent gradients flowing through w_m
        alpha_m = torch.sigmoid(self._alpha_part)  # (P, ) predicted existence probabilities
        loss_exist = F.binary_cross_entropy(alpha_m, alpha_gt)
        losses['total'] += loss_exist * existence_weight 
        losses['loss_existence_part'] = loss_exist * existence_weight
        """
        

        
        """
        # Transform points using predicted twist parameters    
        points_t_prime = torch.einsum('spij,snj->snpi', R_twist_part, point_coord) + t_twist_part[:, None] # (S, N, P, 3)
        #points_t_prime = torch.einsum('smij, snj->snmi', R_twist, point_coord) + t_twist[:, None] # (S, N, M, 3)


        # Calculate predicted scene flow
        flow_pred = points_t_prime - point_coord.unsqueeze(2)  # (S, N, P, 3)
        
        #weight_flow = 1.0 #1.0 #2.0 #4.0 #2.0 
        
        loss_scene_flow = (W_combined * torch.norm((flow_pred - scene_flow.unsqueeze(2)), p=1, dim=-1)).sum(dim=-1).mean(dim=1).mean()
        #loss_scene_flow = (alloc_matrix * torch.norm((flow_pred - scene_flow.unsqueeze(2)), p=1, dim=-1)).sum(dim=-1).mean()
        #if epoch > 500:
        losses['total'] += loss_scene_flow * self.cfg.w_flow 
        losses['loss_scene_flow'] = loss_scene_flow * self.cfg.w_flow 

        outputs['flow_pred'] = (W_combined[..., None] * flow_pred).sum(dim=2)  # (S, N, 3) weighted average of part-wise predicted flow for each point
        """
        # 1. Get Absolute Transforms (already from your cumsum)
        # R_abs: (S, P, 3, 3), t_abs: (S, P, 3)

        # 2. Calculate the Inverse of the Current Frame
        # Transpose the rotation, and invert the translation
        R_inv = R_twist_part.transpose(-1, -2) # (S, P, 3, 3)
        t_inv = -torch.einsum('spij,spj->spi', R_inv, t_twist_part) # (S, P, 3)

        # 3. Calculate the Relative Delta Transform (t -> t+1)
        # R_rel = R_next @ R_curr_inv
        # t_rel = (R_next @ t_curr_inv) + t_next
        R_next = R_twist_part[1:] # Frames 1 to S
        t_next = t_twist_part[1:]
        R_curr_inv = R_inv[:-1] # Frames 0 to S-1
        t_curr_inv = t_inv[:-1]

        R_rel = torch.einsum('spij,spjk->spik', R_next, R_curr_inv)
        t_rel = torch.einsum('spij,spj->spi', R_next, t_curr_inv) + t_next

        # 4. Apply to the observed (randomly sampled) points P_t
        # point_coord[:-1] is P_t (Shape: S-1, N, 3)
        p_t_plus_1_pred = torch.einsum('spij,snj->snpi', R_rel, point_coord[:-1]) + t_rel[:, None]

        # 5. Predicted Flow
        flow_pred = p_t_plus_1_pred - point_coord[:-1].unsqueeze(2) # (S-1, N, P, 3)

        loss_scene_flow = (W_combined[:-1] * torch.norm((flow_pred - scene_flow[:-1].unsqueeze(2)), p=1, dim=-1)).sum(dim=-1).mean(dim=1).mean()
        losses['total'] += loss_scene_flow * self.cfg.w_flow 
        losses['loss_scene_flow'] = loss_scene_flow * self.cfg.w_flow 

        ##### Exp #####
        # raw_error = torch.nn.functional.l1_loss(
        #                      flow_pred, scene_flow[:-1].unsqueeze(2), reduction='none').sum(dim=-1) # Sum over the XYZ channels -> (S, N, P)                
        # part_total_error = (W_combined[:-1] * raw_error).sum(dim=1) # (S, N)
        # part_mass = W_combined[:-1].sum(dim=1) + 1e-8
        # normalized_part_error = part_total_error / part_mass
        # # # average across parts and time
        # loss_scene_flow = normalized_part_error.mean()
        # losses['total'] += loss_scene_flow * self.cfg.w_flow 
        # losses['loss_scene_flow'] = loss_scene_flow * self.cfg.w_flow
        # ##### Exp #####

        outputs['flow_pred'] = (W_combined[:-1, :, :, None] * flow_pred).sum(dim=2)

        #import ipdb; ipdb.set_trace()



        """
        raw_error = torch.nn.functional.l1_loss(
                            flow_pred, scene_flow.unsqueeze(2), reduction='none').sum(dim=-1) # Sum over the XYZ channels -> (S, N, P)                
        part_total_error = (W_combined * raw_error).sum(dim=1) # (S, N)
        part_mass = W_combined.sum(dim=1) + 1e-8
        normalized_part_error = part_total_error / part_mass
        # average across parts and time
        loss_scene_flow = normalized_part_error.mean()
        losses['total'] += loss_scene_flow * self.cfg.w_flow 
        losses['loss_scene_flow'] = loss_scene_flow * self.cfg.w_flow
        """
        # NOTE: Alternative way of calculating scene flow loss
        

        # rigidity_loss = torch.mean(self._delta_theta ** 2) * 0.1 #self._tau
        # losses['total'] += rigidity_loss 
        # losses['loss_rigidity'] = rigidity_loss


        #reg = lambda_omega * torch.sum(self._omega**2, dim=-1).mean() + lambda_v * torch.sum(self._v**2, dim=-1).mean()
        #losses['total'] += loss_screw
        #losses['loss_screw'] = loss_screw
        #losses['total'] += L_rot_small
        #losses['loss_rot_small'] = L_rot_small
        losses['total'] += loss_temp
        losses['loss_temporal_smooth'] = loss_temp

        # Entropy loss
        loss_entropy = -1 * torch.mean(torch.sum(alloc_matrix_part * torch.log(alloc_matrix_part + 1e-8), dim=-1))  
        losses['total'] += loss_entropy * cfg.w_entropy #0.01 #0.05 #0.1 # 0.01
        losses['loss_entropy'] = loss_entropy * cfg.w_entropy #0.01 #0.05 #0.1
        
        #losses['total'] += loss_alpha_joint
        #losses['loss_alpha_joint'] = loss_alpha_joint
        #losses['total'] += loss_exclusive
        #losses['loss_exclusive'] = loss_exclusive
        #losses['theta_1'] = torch.mean(torch.abs(self._theta), dim=0)[0]
        #losses['d_1'] = torch.mean(torch.abs(self._d), dim=0)[0]
        #losses['theta_2'] = torch.mean(torch.abs(self._theta), dim=0)[1]
        #losses['alpha_1'] = alpha[0]
        #losses['alpha_2'] = alpha[1]
        #losses['omega_norm_1'] = torch.norm(omega, dim=-1)[0]
        #losses['v_norm_1'] = torch.norm(v, dim=-1)[0]
        #losses['omega_norm_2'] = torch.norm(omega, dim=-1)[1]
        #losses['v_norm_2'] = torch.norm(v, dim=-1)[1] 
        #losses['d_2'] = torch.mean(torch.abs(self._d), dim=0)[1]
        #losses['omega_2'] = torch.norm(self._omega, dim=-1)[1]
        #losses['v_2'] = torch.norm(self._v, dim=-1)[1]
        #losses['omega_1'] = torch.norm(self._omega, dim=-1)[0]
        #losses['v_1'] = torch.norm(self._v, dim=-1)[0]
        #losses['p_rev_1'] = torch.softmax(self._logits_joint, dim=-1)[0, 1]
        #losses['p_pris_1'] = torch.softmax(self._logits_joint, dim=-1)[0, 2]
        #losses['p_rev_2'] = torch.softmax(self._logits_joint, dim=-1)[1, 1]
        #losses['p_pris_2'] = torch.softmax(self._logits_joint, dim=-1)[1, 2]

        return losses, outputs

    @staticmethod
    def _calculate_cd_mahalanobis(
                                point_coord: torch.Tensor,  # (S, N, 3)
                                point_coord_sq: torch.Tensor,  # (S, M, K, 3)
                                primitive_params: dict,  # dict of (S, M, ...)
                                ):
        """
            Calculated point-to-primitive CD with Mahalanobis distance.
        """        
        sq_scale = primitive_params["scale"]  # (S, M, 3)
        sq_rotation = primitive_params["rotation"]  # (S, M, 3, 3)

        S, M, K = point_coord_sq.shape[:3]

        sq_mean = point_coord_sq.mean(dim=2) # (S, M, 3)
        #eye = torch.eye(3, device=point_coord_sq.device)[None, None, ...].repeat(S, M, 1, 1) # (S, M, 3, 3)
        #sq_cov = sq_rotation @ (eye * sq_scale[..., None]**2) @ sq_rotation.transpose(-1, -2) # (S, M, 3, 3)

        delta = point_coord[:, :, None] - sq_mean[:, None] # (S, N, M, 3) --> in World Space
        delta_cano = (sq_rotation[:, :, None, :, :].transpose(-1, -2) @ delta[..., None].permute(0, 2, 1, 3, 4)).squeeze(-1).permute(0, 2, 1, 3) # (S, N, M, 3) --> transform to canonical SQ space

        # delta_cano is already (S, N, M, 3)
        # sq_scale is (S, M, 3) -> reshape to (S, 1, M, 3)
        scaled_delta = delta_cano / (sq_scale[:, None, :] + 1e-6)

        # dist^2 = (x/a)^2 + (y/b)^2 + (z/c)^2
        dist = torch.sqrt(torch.sum(scaled_delta**2, dim=-1) + 1e-8)

        #sq_cov_inv = torch.linalg.inv(sq_cov + 1e-6 * torch.eye(3, device=sq_cov.device)[None, None]) # (S, M, 3, 3)
        
        # distance = delta^T * inv_sigma * delta
        #dist = torch.einsum('snmi,smij,snmi->snm', delta_cano, sq_cov_inv, delta_cano) # (S, N, M)
        
        #dist = torch.sqrt(dist + 1e-8) # (S, N, M)
        
        return dist # (S, N, M)
    
    def calculate_bic(self, alloc_matrix, point_coord, primitive_params, intrinsics, poses, image_size, epoch):
        lmbda = 1.0
        bic_vals = {}
        smallest_bic = 10_000
        best_motion_type = None
        with torch.no_grad():
            for motion_type in ['revolute', 'prismatic']:
                R_twist, t_twist, _ = self.calculate_twist_transform_3(motion_type=motion_type)

                primitive_params['R_twist'] = R_twist
                primitive_params['t_twist'] = t_twist
            
                # Calculate CD loss 
                losses, _, _ = self._rec_loss(
                    point_coord=point_coord,  # (S, N, 3)
                    primitive_params=primitive_params,
                    alloc_matrix=alloc_matrix,  # (S, N, M)
                    intrinsics=intrinsics,
                    poses=poses,
                    image_size=image_size,
                    epoch=epoch,
                )

                # Calculate number of parameters for each motion type
                if motion_type == 'revolute':
                    num_params = 4 + 1  
                elif motion_type == 'prismatic':
                    num_params = 2 + 1  

                seq_len = point_coord.shape[0]
                num_points = point_coord.shape[1]
                
                # Calculate BIC
                bic = lmbda * losses['total'] + 1.0 * num_params * torch.log(torch.tensor(seq_len * num_points, dtype=torch.float32, device=losses['total'].device))

                bic_vals[motion_type] = bic.item()

                if bic < smallest_bic:
                    smallest_bic = bic
                    best_motion_type = motion_type
            
        return bic_vals, best_motion_type
        


    def calculate_twist_transform_3(self, alloc_pr_part, _theta, eps=1e-8):
        # screw: (2*M,6)
        # theta: (S,M,1)

        #alloc_pr_part = torch.nn.functional.gumbel_softmax(self._alloc_pr_part, tau=self._tau, hard=True, dim=-1) # (P, 3) probability of being static vs revolute vs prismatic for each primitive

        device = self._screw.device

        # Make screw vector
        n_revol = self._num_instances // 2 #2
        # Pure Rotation case
        w_revol = self._screw[:n_revol, :3] # (M, 3)
        w_revol = w_revol / (torch.norm(w_revol, dim=1, keepdim=True) + eps) # normalize to get unit rotation axis
        q_raw = self._screw[:n_revol, 3:]
        # The projection below gives unique pivot on the axis.
        q_ortho = q_raw - torch.sum(q_raw * w_revol, dim=1, keepdim=True) * w_revol
        v_revol = - torch.cross(w_revol, q_ortho, dim=1)
        #v_revol = - torch.cross(w_revol, self._screw[:n_revol, 3:], dim=1) # (M, 3) compute v for revolute joints based on the pivot point (assuming pivot at origin)
        # Pure Translation case
        v_pris = self._screw[n_revol:, :3]
        v_pris = v_pris / (torch.norm(v_pris, dim=1, keepdim=True) + eps) # normalize to get unit translation direction for prismatic joints
        #screws = torch.cat([torch.cat([w_revol, v_revol], dim=1), 
        #           torch.cat([torch.zeros(n_revol, 3).to(device), v_pris], dim=1)], dim=0) # (2*M, 6)
        screw_axis_revol = torch.cat([w_revol, v_revol], dim=1) # (P//2, 6)
        screw_axis_pris = torch.cat([torch.zeros(n_revol, 3).to(device), v_pris], dim=1) # (P//2, 6)
        
        # Normalize screw axes before blending
        #screws[:n_revol, :] = screws[:n_revol, :] / (torch.norm(screws[:n_revol, :3], dim=1, keepdim=True) + eps) # normalize revolute screws
        #screws[n_revol:, 3:] = screws[n_revol:, 3:] / (torch.norm(screws[n_revol:, 3:], dim=1, keepdim=True) + eps) # normalize prismatic screws
        """ # NOTE: screw_axis_revol and screw_axis_pris are already normalized by construction.
        screw_axis_revol = screw_axis_revol / (torch.norm(screw_axis_revol[:, :3], dim=1, keepdim=True) + eps) # normalize revolute screws (M, 6)
        v_pris = v_pris / (torch.norm(v_pris, dim=1, keepdim=True) + eps) # normalize prismatic screws
        screw_axis_pris = torch.cat([torch.zeros(n_revol, 3).to(device), v_pris], dim=1) # (M, 6)
        """
        
        """
        # Blend the screw parameters for the general case
        #w_rot, w_pris = 1.0, 1.0 # Optimize !!!!
        #w_rot = torch.sigmoid(self._logits_joint) # (M,) probability of being revolute
        #w_pris = 1.0 - w_rot # (M,) probability of being prismatic
        #joint_probs = torch.nn.functional.gumbel_softmax(self._logits_joint, tau=1.0, hard=True, dim=-1) #torch.softmax(self._logits_joint, dim=-1) # (M, 3) probability of being revolute vs prismatic for each primitive
        joint_probs = torch.softmax(self._logits_joint / self._tau, dim=-1) # (M, 3) probability of being static vs revolute vs prismatic for each primitive
        if motion_type == 'revolute':
            screw = screw_axis_revol  # (M, 6)
        elif motion_type == 'prismatic':
            screw = screw_axis_pris  # (M, 6)
        else:
            #screw = screw_axis_revol * w_rot[..., None] + screw_axis_pris * w_pris[..., None] # (P, 6)
            screw = screw_axis_revol * joint_probs[:, 1][..., None] + screw_axis_pris * joint_probs[:, 2][..., None] #+ torch.zeros_like(screw_axis_revol) * joint_probs[:, 0][..., None]
        """

        screw_part = torch.cat([screw_axis_revol, screw_axis_pris], dim=0) # (P, 6)
        
        twist_part = screw_part.unsqueeze(0) * _theta # (S, P, 6)

        # Route screw and theta from part to primitive level using the allocation matrix
        #screw_sq = alloc_pr_part @ screw_part # (M, P) @ (P, 6) --> (M, 6)
        screw_sq = torch.einsum('mp,pj->mj', alloc_pr_part, screw_part) # (M, P) @ (P, 6) --> (M, 6)
        theta_sq = torch.einsum('mp,spj->smj', alloc_pr_part, _theta) #+ self._delta_theta # (M, P) @ (S, P, 1) --> (S, M, 1)

        twist_sq = screw_sq.unsqueeze(0) * theta_sq # (S, M, 6) then multiply by theta (broadcasting over M)
        #twist_sq = torch.einsum('mp,spj->smj', alloc_pr_part, twist_part)  # (S, M, 6) then multiply by theta (broadcasting over M)

        R_part, t_part = self.exp_se3(twist_part) # (S, P, 3, 3), (S, P, 3)

        R_sq, t_sq = self.exp_se3(twist_sq) # (S, M, 3, 3), (S, M, 3)

        #R_part, t_part = self.exp_se3(screw_part) # (P, 3, 3), (P, 3)
        
        #R, t = self.exp_se3(screw_sq) # (M, 3, 3), (M, 3)

        return R_part, t_part, R_sq, t_sq # (S, P, 3, 3), (S, P, 3), (S, M, 3, 3), (S, M, 3)

    def exp_se3(self, x, eps=1e-8):
        #unit_w, unit_v = screw[..., :3], screw[..., 3:] # (M, 3), (M, 3)

        
        # Multiply by theta
        #w_final = unit_w.unsqueeze(0) * self._theta # (S, P, 3)
        #v_final = unit_v.unsqueeze(0) * self._theta     # (S, P, 3)


        
        #x = torch.cat([w_final, v_final], dim=-1) # (S, M, 6)
        

        w = x[..., :3] # (S, M, 3)
        v = x[..., 3:] 
        W = skew_symmetric(w) # (S, M, 3, 3)
        

        eps = 1e-8
        wnorm = torch.norm(w, dim=-1)
        idx = wnorm < eps                   # (S, M) boolean mask for small angles where we use Taylor expansion

        wnorm = wnorm.unsqueeze(-1).unsqueeze(-1) # (S, M, 1, 1)
        wnorm_clip = torch.clip(wnorm, min=eps)
        sw = torch.sin(wnorm)
        cw = torch.cos(wnorm)

        
        
        #Id = torch.eye(3).unsqueeze(0).unsqueeze(1).to(x) # (1, 1, 3, 3)
        Id = torch.eye(3).to(x)
        W_squared = W @ W                                 # (S, M, 3, 3)
        W_idx = W[idx]
        W_squared_idx = W_squared[idx]                    # (-1, 3, 3)

        #import ipdb; ipdb.set_trace()
        
        # compute R
        R = Id + sw * W / wnorm_clip + (1 - cw) * W_squared / (wnorm_clip**2) # (S, M, 3, 3)
        R[idx] = Id + W_idx + 0.5 * W_squared_idx                             # (-1, 3, 3) --> assign the Taylor expansion result for small angles
        
        
        # compute G(wnorm)
        G = Id  + (1 - cw) * W / (wnorm_clip**2) + (wnorm - sw) * W_squared / (wnorm_clip**3)
        G[idx] = Id + 0.5 * W_idx + 1/6 * W_squared_idx
        t = (G @ v.unsqueeze(-1)).squeeze(-1) # (S, M, 3)

        return R, t # (S, M, 3, 3), (S, M, 3)



    def calculate_twist_transform_2(self, eps=1e-8):
        # screw: (M,6)
        # v: (M,3)
        # theta: (S,M,1)

        device = self._screw.device

        # Make screw vector
        #w_revol = self._omega / torch.norm(self._omega[:self.n_revol], dim=1, keepdim=True)
        #v_revol = - torch.cross(w_revol, self._v[:self.n_revol, 3:], dim=1) 
        
        #v_pris = self._v / torch.norm(self._v, dim=-1, keepdim=True)

        #x = torch.cat([torch.zeros(2, 3, device=device), v_pris], dim=-1) # (M, 6)

        # General case assumption
        # x = self._screw # (M, 6)
        w, v = self._screw[..., :3], self._screw[..., 3:] # (M, 3), (M, 3)

        # Normalize the screw based on w
        w_norm = torch.norm(w, dim=-1, keepdim=True)
        is_revolute = w_norm > eps
        unit_w = torch.where(is_revolute, w / w_norm, torch.zeros_like(w))
        unit_v = torch.where(is_revolute, v / w_norm, v / torch.norm(v, dim=-1, keepdim=True))

        # Multiply by theta
        w_final = unit_w.unsqueeze(0) * self._theta # (S, M, 3)
        v_final = unit_v.unsqueeze(0) * self._theta     # (S, M, 3)

        
        x = torch.cat([w_final, v_final], dim=-1) # (S, M, 6)
        

        w = x[..., :3] # (S, M, 3)
        v = x[..., 3:] 
        W = skew_symmetric(w) # (S, M, 3, 3)
        

        eps = 1e-8
        wnorm = torch.norm(w, dim=-1)
        idx = wnorm < eps                   # (S, M) boolean mask for small angles where we use Taylor expansion

        wnorm = wnorm.unsqueeze(-1).unsqueeze(-1) # (S, M, 1, 1)
        wnorm_clip = torch.clip(wnorm, min=eps)
        sw = torch.sin(wnorm)
        cw = torch.cos(wnorm)

        
        
        Id = torch.eye(3).unsqueeze(0).unsqueeze(1).to(x) # (1, 1, 3, 3)
        W_squared = W @ W                                 # (S, M, 3, 3)
        W_idx = W[idx]
        W_squared_idx = W_squared[idx]                    # (-1, 3, 3)

        
        
        # compute R
        R = Id + sw * W / wnorm_clip + (1 - cw) * W_squared / (wnorm_clip**2) # (S, M, 3, 3)
        R[idx] = Id + W_idx + 0.5 * W_squared_idx                             # (-1, 3, 3) --> assign the Taylor expansion result for small angles
         
        
        # compute G(wnorm)
        G = Id  + (1 - cw) * W / (wnorm_clip**2) + (wnorm - sw) * W_squared / (wnorm_clip**3)
        G[idx] = Id + 0.5 * W_idx + 1/6 * W_squared_idx
        t = (G @ v.unsqueeze(-1)).squeeze(-1) # (S, M, 3)





        # M = self._omega.shape[0]
        # S = self._theta.shape[0]

        # w_norm = self._omega.norm(dim=-1, keepdim=True) + eps
        # w_hat = self._omega / w_norm

        # W = skew_symmetric(w_hat)   # (M,3,3)
        # I = torch.eye(3, device=device).view(1,1,3,3)

        # th = self._theta[...,None]        # (S,M,1,1)
        # wn = w_norm[None,...,None]        # (1, M, 1, 1)

        # R = I + torch.sin(wn*th)*W[None] + (1-torch.cos(wn*th))*(W@W)[None]

        # term1 = (I - R) @ torch.cross(w_hat, self._v, dim=-1)[None,...,None]
        # term2 = w_hat[None,:,:] * (w_hat*self._v).sum(-1,keepdim=True)[None,:,:] * self._theta[...,None]

        # t = term1.squeeze(-1) + term2

        return R, t # (S, M, 3, 3), (S, M, 3)

    
    def calculate_twist_transform(self, eps=1e-8):
        """
        omega: (M, 3) rotation axis
        v: (M, 3) translation component
        theta: (S, M, 1) per-frame motion scalar
        d: (S, M, 1) prismatic translation amount
        pivot: (M, 3) optional pivot
        returns: 
        """

        device = self._omega.device
        
        S, M = self._theta.shape[:2]
        
        #if pivot is None:
        #    pivot = torch.zeros(3, device=points.device, dtype=points.dtype)

        #probs_joint = torch.softmax(self._logits_joint, dim=-1) # (M, 3)
        #p_rev = probs_joint[..., 1] # (M, 1)
        #p_pris = probs_joint[..., 2] # (M, 1)
        
        
        norm_omega = torch.norm(self._omega, dim=-1, keepdim=True) + eps # (M, 1)
        w_hat = self._omega / norm_omega # (M, 3)
        W = skew_symmetric(w_hat)  # (M, 3, 3)
        
        theta = self._theta #* p_rev[None, :, None] # (S, M, 1)

        theta_expand = theta[..., None] # (S, M, 1, 1)
        norm_expand = norm_omega[None, ..., None] # (1, M, 1, 1)

        # Rotation
        # Rodrigues rotation formula 
        I = torch.eye(3, device=device).view(1,1,3,3) # (1, 1, 3, 3)
        sin_term = torch.sin(theta_expand) #torch.sin(norm_expand * theta_expand)
        cos_term = torch.cos(theta_expand) #torch.cos(norm_expand * theta_expand)

        R = I + sin_term * W[None, ...] + \
            (1 - cos_term) * (W @ W)[None, ...] # (S, M, 3, 3)
        

        #import ipdb; ipdb.set_trace()

        t_rev = (I - R) @ self._pivot[None, :, :, None]
        t_rev = t_rev.squeeze(-1) # (S, M, 3)
        
        
        # Translation
        t_pris = w_hat[None, :, :] * (self._d) #* p_pris[None, :, None]) # (S, M, 3)
        t = t_rev + t_pris # (S, M, 3)

        """
        cross_w_v = torch.cross(w_hat, self._v, dim=-1)[None, ...]  # (1, M, 3)

        term1 = (I - R) @ cross_w_v[..., None]  # (S,M,3,1)
        term1 = term1.squeeze(-1)

        dot_w_v = torch.sum(w_hat * self._v, dim=-1, keepdim=True)  # (M,1)

        term2 = w_hat[None,:,:] * dot_w_v[None,:, :] * \
                (norm_omega[None,:,:] * self._theta) #[...,None]

        
        # Pure prismatic component 
        term3 = self._v[None,:,:] * self._theta  # (S,M,3)


        t = term1 + term2 + term3  # (S,M,3)
        """

        # # Augment wih static primitive transformation
        # R = torch.cat([self._T_static[..., :3, :3], R], dim=1) # (S, M, 3, 3)
        # t = torch.cat([self._T_static[..., :3, 3], t], dim=1) # (S, M, 3)

        
        return R, t  # (S, M, 3, 3), (S, M, 3)



if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument('--run_id', default='1', help='exp run id')
    # parser.add_argument('--data_id', default='oven_101917', help='data id')
    # parser.add_argument('--exp_name', default='oven_exp', help='name of the experiment')
    # parser.add_argument('--num_frames', default=50, type=int, help='number of frames to use')
    # args = parser.parse_args()


    

    cfg = tyro.cli(TrainConfig)

    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # params
    num_epochs = cfg.num_epochs #20_000 #100000
    lr = cfg.lr #5e-3 #5e-4 #1e-3 #5e-4
    
    exp_name = cfg.exp_name

    # logging
    log_path = (
        Path(f"logs_twist/nips_experiments/ablations/ab_entropy") 
        / exp_name / cfg.run_id #datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    visualization_log_path = log_path / "visualization"
    visualization_log_path.mkdir(parents=True, exist_ok=True)
    (visualization_log_path /"point_coord_sq").mkdir(parents=True, exist_ok=True)
    (visualization_log_path /"point_part_seg").mkdir(parents=True, exist_ok=True)
    (visualization_log_path /"primitive_params").mkdir(parents=True, exist_ok=True)
    (visualization_log_path /"sq_part_seg").mkdir(parents=True, exist_ok=True)
    (visualization_log_path /"point_sq_seg").mkdir(parents=True, exist_ok=True)
    (visualization_log_path /"joint_params").mkdir(parents=True, exist_ok=True)
    (visualization_log_path /"flow_pred").mkdir(parents=True, exist_ok=True)
    visualization_log_freq = 100

    # save config
    with open(f"{log_path}/cfg.yaml", "w") as f:
        yaml.dump(asdict(cfg), f, default_flow_style=False)
    
    
    tensorboard_log_path = log_path / "tensorboard"
    tensorboard_log_path.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_log_path)
    
    # prepare data
    # num_frames = cfg.num_frames
    data_path = Path("../custom_project_6/data/rendered_data/nips_data") / cfg.data_id
    #data_path = Path(f"../../video2articulation/partnet_mobility/{cfg.data_id}/joint_1_bg/view_0") 
    #data_path = Path(f"../../PST-Transformer/data/arti4d_processed/{cfg.scene_id}") / cfg.data_id
    point_coord = np.load(data_path / "points_world_normalized.npy")
    #num_frames = 50
    start_frame, end_frame = 0, 50 #point_coord.shape[0]
    point_coord = point_coord[start_frame:end_frame, :, :3]  # (S, N, 3)
    num_frames = point_coord.shape[0]
    scene_flow = np.load(data_path / "scene_flow.npy")[start_frame:end_frame]  # (S, N, 3)
    #point_normal = np.load(data_path / "point_normals.npy")[start_frame:end_frame]  # (S, N, 3)
    intrinsics = np.load(data_path / "intrinsic_matrix.npy")  # (3, 3)
    poses = np.load(data_path / "cam_poses.npy")[start_frame:end_frame]  # (S, 4, 4)
    #poses, _, projMats = get_camera_data(data_path, T=num_frames)  # (S, 4, 4)
    # Normalize the camera poses to ensure the scene fits within a unit cube centered at the origin.
    scale_center = np.load(os.path.join(data_path, "scale_center.npz")) 
    scale, center = scale_center['scale'], scale_center['center']
    poses_norm = []
    for pose in poses:
        pose_norm = np.copy(pose)
        pose_norm[:3, 3] = (pose[:3, 3] - center) / (scale / 2)
        poses_norm.append(pose_norm)
    poses = np.stack(poses_norm, axis=0)  # (S, 4, 4) 

    image_size = np.array([512, 512]) 
    #image_size = np.array(Image.open(data_path / 'images/0000.jpg')).shape[:2]
    
    # visualization logging
    np.save(visualization_log_path /"point_coord.npy", point_coord)  # (S, N, 3)
    #np.save(visualization_log_path /"point_normal.npy", point_normal)  # (S, N, 3)
    
    # to torch
    point_coord = torch.from_numpy(point_coord).float().to(device)
    scene_flow = torch.from_numpy(scene_flow).float().to(device)
    #point_normal = torch.from_numpy(point_normal).float().to(device)
    intrinsics = torch.from_numpy(intrinsics).float().to(device)
    #projMats = torch.from_numpy(projMats[0]).float().to(device)
    poses = torch.from_numpy(poses).float().to(device)
    #image_size = tuple(image_size.tolist())
    
    # model and optimizer
    model = Pipeline(point_coord, cfg, seq_len=num_frames)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # base_params = [
    #             p for n, p in model.named_parameters()
    #             if n not in ['_screw']
    #         ]
    # optimizer = torch.optim.Adam([
    #             {'params': base_params},
    #             {'params': model._screw, 'lr': 5e-4},
    #             #{'params': model._instance_feat, 'lr': 5e-3}
    #         ], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    pbar = tqdm(range(num_epochs))
    #min_loss_value = 1e10
    for epoch in pbar:
        optimizer.zero_grad()
        
        losses, outputs = model(
            point_coord=point_coord,
            scene_flow=scene_flow,
            #point_normal=point_normal,
            intrinsics=intrinsics,
            poses=poses,
            image_size=image_size,
            epoch=epoch,
        )
        
        loss = losses["total"]
        loss.backward()

        #1. Check if Theta is receiving gradients
        # if model._theta.grad is not None:
        #     print(f"Theta Grad Norm: {model._alloc_pr_part.grad.norm().item():.6f}")
        # else:
        #     print("Theta Grad: None (GRAPH DETACHED)")

        # 2. Check if the primitive allocation is receiving gradients
        # (Replace 'self.alloc_mlp' with whatever layer generates alloc_matrix_part)
        #print(f"Alloc Layer Grad Norm: {list(model.twist_encoder.parameters())[-1].grad.norm().item():.6f}")
                
        optimizer.step()
        scheduler.step()
        
        pbar.set_description(f"Loss: {loss.item():.6f}")
        
        # tensorboard logging
        for loss_name, loss_value in losses.items():
            #print(loss_name)
            writer.add_scalar(f"loss/{loss_name}", loss_value.item(), epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        #writer.add_scalar("_alloc_pr_part_grad", model._alloc_pr_part.grad.norm().item(), epoch)
        writer.add_scalar("_instance_feat_grad", model._instance_feat.grad.norm().item(), epoch)
        writer.add_scalar("_point_mlp_grad", list(model._mlp_point_feat.parameters())[-1].grad.norm().item(), epoch)
         
        # if loss.item() < min_loss_value:
        #     min_loss_value = loss.item()
        
        # visualization logging
        if epoch % visualization_log_freq == 0:
            # points sampled on superquadrics
            np.save(
                visualization_log_path /"point_coord_sq" / f"epoch_{epoch}.npy",
                outputs["point_coord_sq"].detach().cpu().numpy(),  # (S, M*K, 3)
            )
            # point part segmentation
            np.save(
                visualization_log_path /"point_part_seg" / f"epoch_{epoch}.npy",
                outputs["W_comb"].detach().cpu().numpy(),  # (S, N, M)
            )
            # sq part segmentation
            np.save(
                visualization_log_path /"sq_part_seg" / f"epoch_{epoch}.npy",
                outputs["alloc_matrix_part"].detach().cpu().numpy(),  # (S, M, M)
            )

            # point sq segmentation
            np.save(
                visualization_log_path /"point_sq_seg" / f"epoch_{epoch}.npy",
                outputs["alloc_matrix"].detach().cpu().numpy(),  # (S, M, M)
            )

            # flow pred
            np.save(
                visualization_log_path /"flow_pred" / f"epoch_{epoch}.npy",
                outputs["flow_pred"].detach().cpu().numpy(),  # (S, N, 3)
            )

            # joint parameters
            joint_params = {'screw': outputs["screw"].detach().cpu().numpy(), 'theta': outputs["theta"].detach().cpu().numpy(), 'alpha_joint': outputs["alpha_joint"].detach().cpu().numpy()}
            np.savez(
                visualization_log_path /"joint_params" / f"epoch_{epoch}.npz",
                **joint_params
            )

            # superquadric parameters
            primitive_params = {
                k: v.detach().cpu().numpy() for k, v in outputs["primitive_params"].items()
            }
            primitive_params_path = (
                visualization_log_path / "primitive_params" / f"epoch_{epoch}.npz"
            )
            np.savez(primitive_params_path, **primitive_params)  # dict of (S, M, ...)

            # log the loss values in a text file for easier reference
            with open(log_path / "min_loss.txt", "w") as f:
                for k, v in losses.items():
                    f.write(f"{k}: {v.item():.6f}\n")
    
    
    
    writer.close()
