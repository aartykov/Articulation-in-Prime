
import os
import yaml
import numpy as np
import torch


def get_camera_data(data_path, T=11):
    with open(os.path.join(data_path, 'gt.yml'), 'r') as meta_file:
        meta_data   = yaml.unsafe_load(meta_file)
    
    poses = []
    intrinsics = []
    T_0 = 0.0
    image_width = 512
    image_height = 512
    project_matrices = []
    for t in range(T):
        pose_dict = meta_data['frame_{}'.format(t)]
        viewMat   = np.array(pose_dict['viewMat']).reshape(4, 4).T # w2c
        projMat   = np.array(pose_dict['projMat']).reshape(4, 4).T
        camera_pose_mat = np.linalg.pinv(viewMat.T)
        camera_pose_mat[:3, :] = - camera_pose_mat[:3, :] # c2w
        #camera_pose_mat = np.linalg.inv(viewMat)
        poses.append(camera_pose_mat)
        #fx, fy, cx, cy = projMat[0, 0], projMat[1, 1], projMat[0, 2], projMat[1, 2]

        fx = projMat[0,0] * image_width / 2
        fy = projMat[1,1] * image_height / 2
        # NOTE: Not sure which one is correct !!!
        #cx = image_width / 2
        #cy = image_height / 2
        cx = (projMat[0,2] + 1) * image_width / 2
        cy = (1 - projMat[1,2]) * image_height / 2

        int_mat = np.ones((3, 3))
        int_mat[0, 0] = fx
        int_mat[1, 1] = fy
        int_mat[0, 2] = cx
        int_mat[1, 2] = cy
        intrinsics.append(int_mat)

        project_matrices.append(projMat)
        
    poses = np.stack(poses, axis=0)  # (T, 4, 4)

    #T_w2c_0 = np.linalg.inv(T_0)  # (4, 4)
    #poses = T_w2c_0 @ poses  # transform all poses to the first frame's coordinate system

    intrinsics = np.array(intrinsics)  # (T, 3, 3)
    project_matrices = np.array(project_matrices)  # (T, 4, 4)
    return poses, intrinsics, project_matrices





def project_cam_to_pixels_custom(points_3d, projMat, width=512, height=512):
    """
    Reverse the specific back-projection code provided by the user.
    
    Args:
        points_3d: (N, 3) Points in camera space [X, Y, Z]
                   (Ensure Z is negative, consistent with OpenGL convention)
        projMat: (4, 4) The Projection Matrix (already transposed/corrected)
        width, height: Image dimensions (e.g. 512, 512)
    Returns:
        pixel_coords: (N, 2) Array of [row, col] (or [y, x] based on your variable names)
    """
    
    # 1. Extract necessary Intrinsics from projMat
    # P00 is fx_scaled, P11 is fy_scaled
    # P02 is cx_offset, P12 is cy_offset
    P00 = projMat[0, 0]
    P11 = projMat[1, 1]
    P02 = projMat[0, 2]
    P12 = projMat[1, 2]

    X = points_3d[:, 0]
    Y = points_3d[:, 1]
    Z = points_3d[:, 2] # Should be negative for points in front of camera

    #print(P00 == P11)

    # 2. Forward Projection to NDC (Normalized Device Coordinates)
    # Based on: X = (u_ndc * (-Z) - P02 * Z) / P00
    # Reverse:  u_ndc * (-Z) = X * P00 + P02 * Z
    #           u_ndc = (X * P00 + P02 * Z) / (-Z)
    
    # We use -Z as the denominator because your code defined w_channel = -depth
    # and depth is usually positive magnitude (-Z).
    w_channel = -Z 
    
    # Avoid division by zero
    w_channel[w_channel == 0] = 1e-5

    u_ndc = (X * P00 + Z * P02) / w_channel
    v_ndc = (Y * P11 + Z * P12) / w_channel

    # 3. Viewport Transform (Reversing your specific grid logic)
    
    # Your code: u_map = ymap * 2 / w - 1  (where ymap was the Column index 0..511)
    # Reverse:   ymap = (u_ndc + 1) * w / 2
    pixel_col = (u_ndc + 1) * width / 2.0 

    # Your code: v_map = (512 - xmap) * 2 / h - 1 (where xmap was the Row index 0..511)
    # Reverse:   v_ndc + 1 = (512 - xmap) * 2 / h
    #            (v_ndc + 1) * h / 2 = 512 - xmap
    #            xmap = 512 - ((v_ndc + 1) * h / 2)
    
    # Note: Replace '512' with 'height' to be generic
    pixel_row = height - ((v_ndc + 1) * height / 2.0) 
    #pixel_row = (v_ndc + 1) * height / 2.0 - 0.5

    # 4. Stack and Clean up
    # Your original grid had indices as integers.
    # pixel_row corresponds to your 'xmap' variable (Rows)
    # pixel_col corresponds to your 'ymap' variable (Columns)
    
    #uv = torch.stack([pixel_row, pixel_col], dim=1) # (N, 2)
    uv = torch.stack([pixel_col, pixel_row], dim=1) # (N, 2)
    
    return uv, (u_ndc, v_ndc)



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
    W_sqr = torch.bmm(W, W)  # batch matrix multiplication
    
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
        






# import torch
import torch.nn as nn
import torch.nn.functional as F
# from utils.rigid_utils import exp_se3


def get_embedder(multires, i=1):
    if i == -1:
        return nn.Identity(), 3

    embed_kwargs = {
        'include_input': True,
        'input_dims': i,
        'max_freq_log2': multires - 1,
        'num_freqs': multires,
        'log_sampling': True,
        'periodic_fns': [torch.sin, torch.cos],
    }

    embedder_obj = Embedder(**embed_kwargs)
    embed = lambda x, eo=embedder_obj: eo.embed(x)
    return embed, embedder_obj.out_dim


class Embedder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.create_embedding_fn()

    def create_embedding_fn(self):
        embed_fns = []
        d = self.kwargs['input_dims']
        out_dim = 0
        if self.kwargs['include_input']:
            embed_fns.append(lambda x: x)
            out_dim += d

        max_freq = self.kwargs['max_freq_log2']
        N_freqs = self.kwargs['num_freqs']

        if self.kwargs['log_sampling']:
            freq_bands = 2. ** torch.linspace(0., max_freq, steps=N_freqs)
        else:
            freq_bands = torch.linspace(2. ** 0., 2. ** max_freq, steps=N_freqs)

        for freq in freq_bands:
            for p_fn in self.kwargs['periodic_fns']:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))
                out_dim += d

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs):
        return torch.cat([fn(inputs) for fn in self.embed_fns], -1)


class DeformNetwork(nn.Module):
    def __init__(self, D=8, W=256, input_ch=3, output_ch=59, multires=10, is_blender=False, is_6dof=False):
        super(DeformNetwork, self).__init__()
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.output_ch = output_ch
        self.t_multires = 6 if is_blender else 10
        self.skips = [D // 2]

        self.embed_time_fn, time_input_ch = get_embedder(self.t_multires, 1)
        self.embed_fn, xyz_input_ch = get_embedder(multires, 3)
        self.input_ch = xyz_input_ch + time_input_ch

        # if is_blender:
        #     # Better for D-NeRF Dataset
        #     self.time_out = 30

        #     self.timenet = nn.Sequential(
        #         nn.Linear(time_input_ch, 256), nn.ReLU(inplace=True),
        #         nn.Linear(256, self.time_out))

        #     self.linear = nn.ModuleList(
        #         [nn.Linear(xyz_input_ch + self.time_out, W)] + [
        #             nn.Linear(W, W) if i not in self.skips else nn.Linear(W + xyz_input_ch + self.time_out, W)
        #             for i in range(D - 1)]
        #     )

        # else:
        self.linear = nn.ModuleList(
            [nn.Linear(self.input_ch, W)] + [
                nn.Linear(W, W) if i not in self.skips else nn.Linear(W + self.input_ch, W)
                for i in range(D - 1)]
        )

        

        # if is_6dof:
        #     self.branch_w = nn.Linear(W, 3)
        #     self.branch_v = nn.Linear(W, 3)
        # else:
        #     self.gaussian_warp = nn.Linear(W, 3)
        # self.gaussian_rotation = nn.Linear(W, 4)
        # self.gaussian_scaling = nn.Linear(W, 3)
        self.point_label = nn.Linear(W, 3)

    def forward(self, x, t):
        t_emb = self.embed_time_fn(t)
        
        x_emb = self.embed_fn(x)
        h = torch.cat([x_emb, t_emb], dim=-1)
        for i, l in enumerate(self.linear):
            h = self.linear[i](h)
            h = F.relu(h)
            if i in self.skips:
                h = torch.cat([x_emb, t_emb, h], -1)

        labels_xyz = torch.softmax(self.point_label(h), dim=-1) # (N, M)

        return labels_xyz