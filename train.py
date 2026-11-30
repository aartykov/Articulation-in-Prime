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
from utils import skew_symmetric, initialize_primitive_shapes, safe_pow, initialize_primitive_scales
import os
import sys
import nvdiffrast.torch as dr
from pytorch3d.utils import ico_sphere
from PIL import Image
import tyro
from dataclasses import dataclass, asdict
import yaml



@dataclass
class TrainConfig:
    run_id: str = "0"
    #scene_id: str = "scene_din080"
    data_root: str = "data"
    data_id: str = "oven_101917"
    exp_name: str = "oven"
    num_frames: int = 120
    start_frame: int = 0
    end_frame: int = 50
    img_H: int = 512
    img_W: int = 512
    num_epochs: int = 10_000 #20_000 #10_000
    num_primitives: int = 10
    num_parts: int = 8

    lr: float = 5e-3 #1e-4 #5e-3 #5e-3
    log_interval: int = 100

    # Loss configs
    w_sparse_part : float = 0.1
    w_exist_part : float = 0.05 #0.05 #0.1 #0.05
    w_sparse_pr : float = 0.01
    eps_exist_pr : float = 0.015 #0.015 #0.025
    w_exist_pr : float = 0.05 #0.01 #0.05
    w_flow : float = 1.0
    w_point_to_sq : float = 2.0 #1.0#2.0 #1.0 #2.0
    w_sq_to_point : float = 2.0 #1.0 #2.0 #1.0 #2.0
    
    w_smooth : float = 0.1 #0.1
    w_entropy : float = 0.1 #0.1 #0.5 #0.1



class Pipeline(nn.Module):
    def __init__(self, point_cloud: torch.Tensor, cfg: TrainConfig, seq_len: int = 11):
        super().__init__()

        self.ctx = dr.RasterizeGLContext()

        self.cfg = cfg

        self._tau = 0.0
        

        # learnable primitive parameters
        #num_instances = 8 
        self._num_instances = cfg.num_primitives
        seq_length = seq_len

        #num_parts = 8
        self._num_parts = cfg.num_parts

       
        # Existence probability for parts
        self._alpha_part = nn.Parameter(torch.ones(self._num_parts) * 0.9)  # (P,) existence probability for each part


        # Init SQ as cylinders
        self._scale = initialize_primitive_scales(point_cloud.reshape(-1, 3), self._num_instances) # dummy point cloud for scale initialization, will be overridden by actual point cloud stats in the first optimization step
        self._shape = initialize_primitive_shapes(self._num_instances) # (M, 2)
        
        self._init_translation = nn.Parameter(torch.randn(self._num_instances, 3) * 0.1)  # (M, 3)
        
        
        # Twist parameters
        self._screw = nn.Parameter(torch.randn((self._num_parts), 6) * 0.1)    
        
        self._theta = nn.Parameter(torch.zeros(seq_length-1, (self._num_parts), 1)) # (S-1, P, 1)
        
        #self._delta_theta = nn.Parameter(torch.zeros(seq_length, (num_instances), 1)) # (S, P, 1)


        #self._logits_joint = torch.nn.Parameter(0 * torch.ones(num_instances, 3)) # static, revolute, prismatic
        
        # Existence probability
        self._alpha = nn.Parameter(torch.ones(self._num_instances) * 0.9)  # (M,) existence probability for each primitive

        
        # learnable orientation (6D representation)
        self._init_rotation = nn.Parameter(torch.randn(self._num_instances, 6))  # (M, 6)
        
        # allocation matrix
        dim = 16
        dim_hidden = 32
        self._instance_feat = nn.Parameter(torch.randn(self._num_instances, dim) * 0.1)  # (M, D)

        self._alloc_pr_part = nn.Parameter(torch.randn(self._num_instances, self._num_parts) * 0.1)  # (M, P)
        self._mlp_point_feat = nn.Sequential(
            nn.Linear(3, dim_hidden),
            nn.ReLU(),
            nn.Linear(dim_hidden, dim_hidden),
            nn.ReLU(),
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
       
        
        
    
        point_coord_sq = R_twist[:, :, None, :, :] @ point_coord_sq_world[..., None] + t_twist[:, :, None, :, None] # (S, M, K, 3, 1)
        point_coord_sq = point_coord_sq.squeeze(-1) #+ pivot_twist[:, :, None] # (S, M, K, 3)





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
        visibility = Pipeline._calculate_visibility(
                                point_coord_sq, 
                                primitive_params,
                                intrinsics,
                                poses,
                                ctx,
                                image_size) # (S, M, K)
                                

        loss_primitive_to_point = (
            (visibility * dist2)  # (S, M, K)
            .sum()
        ) / visibility.sum()


        

        
        # 3. final loss
        loss = (
            loss_point_to_primitive * cfg.w_point_to_sq #2.0
            + loss_primitive_to_point * cfg.w_sq_to_point # 2.0 
            
        )

        
        
        losses = {
            "total": loss,
            "point_to_primitive": loss_point_to_primitive,
            "primitive_to_point": loss_primitive_to_point,
            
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
        
    

        alloc_matrix_part = torch.softmax(self._alloc_pr_part, dim=-1)  # (M, P) P is number of parts
        
        motion_amount = self._theta 
        motion_amount = torch.cat(
            [
                
                motion_amount.new_zeros(1, self._num_parts, 1),  # (1, P)
                motion_amount,  # (S-1, P, 1)
                
            ],
            dim=0,
        )  # (S, P, 1)
        _theta = motion_amount.cumsum(dim=0) # (S, P, 1)

        
        R_twist_part, t_twist_part, R_twist, t_twist = self.calculate_twist_transform_3(alloc_matrix_part, _theta)

    

        primitive_params = {
            "scale": 0.1 + 0.9 * self._scale.expand(S, -1, -1).sigmoid(),  # (S, M, 3)
            # ensure shape parameters are in valid range so that superquadrics are convex
            "shape": 0.1 + 1.8 * self._shape.expand(S, -1, -1).sigmoid(),  # (S, M, 2)
            "rotation": rotation_6d_to_matrix(self._init_rotation.expand(S, -1, -1)),
            # (S, M, 3, 3)
            "translation_base": self._init_translation[None],  # (1, M, 3)
            "R_twist": R_twist, # (S, M, 3, 3)
            "t_twist": t_twist, # (S, M, 3)
            "screw": self._screw, # (2*M, 6)
            "theta": self._theta, # (S, P, 1)
            #"logits_joint": self._logits_joint, # (P, 3)
            'tau': torch.tensor(self._tau), 
            "alpha": self._alpha.sigmoid(), # (M,)
            #'delta_theta': self._delta_theta, # (S, M, 1)
            
        }
        
        # allocation matrix computation
        point_feat = self._mlp_point_feat(point_coord)  # (S, N, D)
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
        losses['total'] += loss_sparsity * self.cfg.w_sparse_pr 
        losses['loss_sparsity'] = loss_sparsity * self.cfg.w_sparse_pr 
      
        
        
        # Calculate Primitive Existence Loss
        eps_ext = self.cfg.eps_exist_pr 
        alpha_gt = (w_m.detach() > eps_ext).float() # (M, ) binary existence labels based on allocation weights, detached to prevent gradients flowing through w_m
        alpha_m = torch.sigmoid(self._alpha)  # (M, ) predicted existence probabilities
        loss_exist = F.binary_cross_entropy(alpha_m, alpha_gt)
        losses['total'] += loss_exist * self.cfg.w_exist_pr 
        losses['loss_existence'] = loss_exist * self.cfg.w_exist_pr
       
        
        
       
        


        
        outputs = {
            "point_coord_sq": point_coord_sq.reshape(S, -1, 3),  # (S, M*K, 3)
            "alloc_matrix": alloc_matrix,  # (S, N, M)
            'alloc_matrix_part': alloc_matrix_part, # (M, P)
            "primitive_params": primitive_params,  # dict of (S, M, ...)
            'screw': self._screw, # (M, 6)
            #'alpha_joint': torch.softmax(self._logits_joint / self._tau, dim=-1), # (P, 3)
            'theta': self._theta, # (S, M, 1)
        }

       
        

        
        # Penalize sudden jerks or stops in motion
        velocity = (_theta[1:] - _theta[:-1])[..., 0] # (S-1, P)
        loss_temp = torch.mean(velocity.sum(dim=-1) ** 2) * cfg.w_smooth
        losses['total'] += loss_temp
        losses['loss_temporal_smooth'] = loss_temp


        num_pr = alloc_matrix_part.shape[0]
        loss_sparsity_part = (alloc_matrix_part.sum(0)/num_pr + 0.01).sqrt().mean().pow(2)
        loss_sparsity_part = loss_sparsity_part * self.cfg.w_sparse_part 
        losses['total'] += loss_sparsity_part 
        losses['loss_sparsity_part'] = loss_sparsity_part 

        eps_ext = 0.5 
        alpha_gt = (alloc_matrix_part.sum(dim=0).detach() > eps_ext).float()
        alpha_m = torch.sigmoid(self._alpha_part)  # (P, ) predicted existence probabilities
        loss_exist = F.binary_cross_entropy(alpha_m, alpha_gt)
        loss_exist = loss_exist * self.cfg.w_exist_part 
        losses['total'] += loss_exist 
        losses['loss_existence_part'] = loss_exist 

        
        # Calculate Flow Loss
        W_combined = alloc_matrix @ alloc_matrix_part # (S, N, P)
        outputs['W_comb'] = W_combined

        # Calculate the Inverse of the Current Frame
        # Transpose the rotation, and invert the translation
        R_inv = R_twist_part.transpose(-1, -2) # (S, P, 3, 3)
        t_inv = -torch.einsum('spij,spj->spi', R_inv, t_twist_part) # (S, P, 3)

        # Calculate the Relative Delta Transform (t -> t+1)
        R_next = R_twist_part[1:] # Frames 1 to S
        t_next = t_twist_part[1:]
        R_curr_inv = R_inv[:-1] # Frames 0 to S-1
        t_curr_inv = t_inv[:-1]

        R_rel = torch.einsum('spij,spjk->spik', R_next, R_curr_inv)
        t_rel = torch.einsum('spij,spj->spi', R_next, t_curr_inv) + t_next

        # Apply to the observed points P_t
        p_t_plus_1_pred = torch.einsum('spij,snj->snpi', R_rel, point_coord[:-1]) + t_rel[:, None]

        # Predicted Flow
        flow_pred = p_t_plus_1_pred - point_coord[:-1].unsqueeze(2) # (S-1, N, P, 3)

        loss_scene_flow = (W_combined[:-1] * torch.norm((flow_pred - scene_flow[:-1].unsqueeze(2)), p=1, dim=-1)).sum(dim=-1).mean(dim=1).mean()
        losses['total'] += loss_scene_flow * self.cfg.w_flow 
        losses['loss_scene_flow'] = loss_scene_flow * self.cfg.w_flow 

       
        outputs['flow_pred'] = (W_combined[:-1, :, :, None] * flow_pred).sum(dim=2)

    
        
        # Entropy loss
        loss_entropy = -1 * torch.mean(torch.sum(alloc_matrix_part * torch.log(alloc_matrix_part + 1e-8), dim=-1))  
        losses['total'] += loss_entropy * cfg.w_entropy 
        losses['loss_entropy'] = loss_entropy * cfg.w_entropy 
        

        return losses, outputs

   


    def calculate_twist_transform_3(self, alloc_pr_part, _theta, eps=1e-8):
        # screw: (2*M,6)
        # theta: (S,M,1)

        device = self._screw.device

        # Make screw vector
        n_revol = self._num_parts // 2 
        # Pure Rotation case
        w_revol = self._screw[:n_revol, :3] # (M, 3)
        w_revol = w_revol / (torch.norm(w_revol, dim=1, keepdim=True) + eps) # normalize to get unit rotation axis
        q_raw = self._screw[:n_revol, 3:]
        # The projection below gives unique pivot on the axis.
        q_ortho = q_raw - torch.sum(q_raw * w_revol, dim=1, keepdim=True) * w_revol
        v_revol = - torch.cross(w_revol, q_ortho, dim=1)
        
        # Pure Translation case
        v_pris = self._screw[n_revol:, :3]
        v_pris = v_pris / (torch.norm(v_pris, dim=1, keepdim=True) + eps) # normalize to get unit translation direction for prismatic joints
        
        screw_axis_revol = torch.cat([w_revol, v_revol], dim=1) # (P//2, 6)
        screw_axis_pris = torch.cat([torch.zeros(n_revol, 3).to(device), v_pris], dim=1) # (P//2, 6)
        

        screw_part = torch.cat([screw_axis_revol, screw_axis_pris], dim=0) # (P, 6)
        
        twist_part = screw_part.unsqueeze(0) * _theta # (S, P, 6)

        # Route screw and theta from part to primitive level using the allocation matrix
        screw_sq = torch.einsum('mp,pj->mj', alloc_pr_part, screw_part) # (M, P) @ (P, 6) --> (M, 6)
        theta_sq = torch.einsum('mp,spj->smj', alloc_pr_part, _theta) # (M, P) @ (S, P, 1) --> (S, M, 1)

        twist_sq = screw_sq.unsqueeze(0) * theta_sq # (S, M, 6) then multiply by theta (broadcasting over M)
        
        R_part, t_part = self.exp_se3(twist_part) # (S, P, 3, 3), (S, P, 3)

        R_sq, t_sq = self.exp_se3(twist_sq) # (S, M, 3, 3), (S, M, 3)

        return R_part, t_part, R_sq, t_sq # (S, P, 3, 3), (S, P, 3), (S, M, 3, 3), (S, M, 3)

    def exp_se3(self, x, eps=1e-8):
        
        w = x[..., :3] # (S, M, 3)
        v = x[..., 3:] 
        W = skew_symmetric(w) # (S, M, 3, 3)
        

        eps = 1e-8
        wnorm = torch.norm(w, dim=-1)
        idx = wnorm < eps                   # (S, M) 
        wnorm = wnorm.unsqueeze(-1).unsqueeze(-1) # (S, M, 1, 1)
        wnorm_clip = torch.clip(wnorm, min=eps)
        sw = torch.sin(wnorm)
        cw = torch.cos(wnorm)

        
        Id = torch.eye(3).to(x)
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

        return R, t # (S, M, 3, 3), (S, M, 3)




def _coerce_config_value(value, annotation):
    """Cast a YAML value to the dataclass field type.

    PyYAML leaves bare scientific notation such as ``5e-3`` as a string.
    """
    if value is None:
        return None
    if annotation in (str, "str"):
        return str(value)
    if annotation in (bool, "bool"):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes")
        return bool(value)
    if annotation in (int, "int"):
        return int(value)
    if annotation in (float, "float"):
        return float(value)
    return value


def load_train_config(argv: Optional[list] = None) -> TrainConfig:
    """Load TrainConfig from an optional YAML file, then apply CLI overrides.

    YAML uses the dataclass field names. Flags still use tyro's hyphenated form
    and win over the file:

        python train.py --config configs/oven.yaml --lr 1e-4
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    base = TrainConfig()

    config_path = None
    remaining = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--config":
            if i + 1 >= len(argv):
                raise SystemExit("--config requires a path")
            config_path = Path(argv[i + 1])
            i += 2
            continue
        if arg.startswith("--config="):
            config_path = Path(arg.split("=", 1)[1])
            i += 1
            continue
        remaining.append(arg)
        i += 1

    if config_path is not None:
        loaded = yaml.safe_load(config_path.read_text()) or {}
        if not isinstance(loaded, dict):
            raise SystemExit(f"{config_path} must be a YAML mapping")
        fields = TrainConfig.__dataclass_fields__
        unknown = sorted(set(loaded) - set(fields))
        if unknown:
            raise SystemExit(f"Unknown fields in {config_path}: {unknown}")
        values = asdict(base)
        for key, value in loaded.items():
            values[key] = _coerce_config_value(value, fields[key].type)
        base = TrainConfig(**values)

    return tyro.cli(TrainConfig, default=base, args=remaining)


if __name__ == "__main__":
    cfg = load_train_config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # params
    num_epochs = cfg.num_epochs 
    lr = cfg.lr 
    exp_name = cfg.exp_name

    # logging
    log_path = (
        Path(f"logs") 
        / exp_name / cfg.run_id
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
    
    # prepare data (download HF dataset into ./data — see README)
    data_path = Path(cfg.data_root) / cfg.data_id
    point_coord = np.load(data_path / "points_world_normalized.npy")
    start_frame, end_frame = cfg.start_frame, cfg.end_frame
    point_coord = point_coord[start_frame:end_frame, :, :3]  # (S, N, 3)
    num_frames = point_coord.shape[0]
    scene_flow = np.load(data_path / "scene_flow.npy")[start_frame:end_frame]  # (S, N, 3)
    intrinsics = np.load(data_path / "intrinsic_matrix.npy")  # (3, 3)
    poses = np.load(data_path / "cam_poses.npy")[start_frame:end_frame]  # (S, 4, 4)
    # Normalize the camera poses to ensure the scene fits within a unit cube centered at the origin.
    scale_center = np.load(os.path.join(data_path, "scale_center.npz")) 
    scale, center = scale_center['scale'], scale_center['center']
    poses_norm = []
    for pose in poses:
        pose_norm = np.copy(pose)
        pose_norm[:3, 3] = (pose[:3, 3] - center) / (scale / 2)
        poses_norm.append(pose_norm)
    poses = np.stack(poses_norm, axis=0)  # (S, 4, 4) 

    image_size = np.array([cfg.img_H, cfg.img_W]) 
    
    # visualization logging
    np.save(visualization_log_path /"point_coord.npy", point_coord)  # (S, N, 3)
    
    # to torch
    point_coord = torch.from_numpy(point_coord).float().to(device)
    scene_flow = torch.from_numpy(scene_flow).float().to(device)
    intrinsics = torch.from_numpy(intrinsics).float().to(device)
    poses = torch.from_numpy(poses).float().to(device)

    
    # model and optimizer
    model = Pipeline(point_coord, cfg, seq_len=num_frames)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    pbar = tqdm(range(num_epochs))
    for epoch in pbar:
        optimizer.zero_grad()
        
        losses, outputs = model(
            point_coord=point_coord,
            scene_flow=scene_flow,
            intrinsics=intrinsics,
            poses=poses,
            image_size=image_size,
            epoch=epoch,
        )
        
        loss = losses["total"]
        loss.backward()
      
        optimizer.step()
        scheduler.step()
        
        pbar.set_description(f"Loss: {loss.item():.6f}")
        
        # tensorboard logging
        for loss_name, loss_value in losses.items():
            #print(loss_name)
            writer.add_scalar(f"loss/{loss_name}", loss_value.item(), epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        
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
            joint_params = {'screw': outputs["screw"].detach().cpu().numpy(), 'theta': outputs["theta"].detach().cpu().numpy()}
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
