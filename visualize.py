from pathlib import Path
import time
import random
import colorsys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, InitVar
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import viser
import viser.transforms as tf
from pytorch3d.utils import ico_sphere
from trimesh import Trimesh
from trimesh.visual import ColorVisuals
import trimesh

def detect_static_part(motion_amounts, thresh=0.15):
    """
        motion_amounts: (T, P)

    """

    # Calculate net displacement amount for each part
    net_disp = np.abs(motion_amounts[-1, :] - motion_amounts[0, :]) # (P,)

    return net_disp < thresh




def create_arrow(start, end, radius=0.01, head_radius=0.02, head_length=0.05, cylinder_length=0.05):
    start = np.array(start)
    end = np.array(end)

    direction = end - start
    length = np.linalg.norm(direction)
    direction /= length

    shaft_length = cylinder_length #max(length - head_length, 1e-6)

    # Create cylinder: spans from [-L/2, +L/2] → move to [0, L]
    shaft = trimesh.creation.cylinder(radius=radius, height=shaft_length)
    shaft.apply_translation([0, 0, shaft_length / 2])

    # Create cone: spans [0, head_length]
    head = trimesh.creation.cone(radius=head_radius, height=head_length)
    head.apply_translation([0, 0, shaft_length])  # attach to cylinder end

    arrow = trimesh.util.concatenate([shaft, head])

    # Orient to direction
    z = np.array([0, 0, 1])
    axis = np.cross(z, direction)
    angle = np.arccos(np.clip(np.dot(z, direction), -1, 1))

    if np.linalg.norm(axis) > 1e-6:
        R = trimesh.transformations.rotation_matrix(angle, axis)
        arrow.apply_transform(R)

    # Move to start
    T = np.eye(4)
    T[:3, 3] = start
    arrow.apply_transform(T)

    return arrow

@dataclass
class PrimitiveScene(ABC):
    """
    Base class for primitive scenes. It stores a batch of B scene meshes made of
    N primitives.
    """

    verts: torch.Tensor = field(init=False)  # (B, N, V, 3)
    faces: torch.Tensor = field(init=False)  # (B, N, F, 3)

    # transformation parameters, used to create the scenes only
    primitive_params: InitVar[dict]

    def __post_init__(self, primitive_params: dict) -> None:
        self.verts, self.faces = self._create_scene(**primitive_params)

    @abstractmethod
    def _create_scene(self, **primitive_params) -> tuple[torch.Tensor, torch.Tensor]:
        """Create a batch of scene meshes composed of transformed primitives.

        Args:
            **primitive_params: Primitive-specific parameters.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Vertices and faces of the scene.
        """
        pass

    def trimesh(
        self,
        sample_idx: int = 0,
        color: Optional[np.ndarray] = None,
    ) -> Trimesh:
        """Get a single sample of the scene meshes as a Trimesh object.

        Args:
            sample_idx (int): Index of the sample to retrieve. Defaults to 0.
            color (Optional[list[int, int, int] | np.ndarray]): Primitive color
                information. If a single color is provided, it will be applied to all
                primitives. Defaults to None.

        Returns:
            Trimesh: Scene mesh.
        """
        _, N, V, _ = self.verts.shape
        _, _, F, _ = self.faces.shape

        # combine primitives belonging to the same scene
        verts = self.verts[sample_idx].reshape(N * V, 3).cpu().numpy()
        faces = self.faces[sample_idx].reshape(N * F, 3).cpu().numpy()

        if color is None:
            return Trimesh(vertices=verts, faces=faces)

        #print('N : ', N)
        if color.shape == (3,):
            face_color = np.array(color)[None, :].repeat(N * F, axis=0)
        elif color.shape == (N, 3):
            face_color = color.repeat(F, axis=0)

        visual = ColorVisuals(face_colors=face_color)
        return Trimesh(vertices=verts, faces=faces, visual=visual)


@dataclass
class SuperquadricScene(PrimitiveScene):
    """
    Store a batch of B scene meshes made of N superquadrics.
    """

    @staticmethod
    def _parametric_superquadric(
        eta: torch.Tensor,
        omega: torch.Tensor,
        shape: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 3D vertices on the surface of a superquadric given its
        parametric angles and shape parameters.

        Args:
            eta (torch.Tensor): Parametric angle in [-pi/2, pi/2] of shape
                (V,).
            omega (torch.Tensor): Parametric angle in [0, 2*pi] of shape
                (V,).
            shape (torch.Tensor): Shape parameters of the superquadric of shape
                (B, N, 2).

        Returns:
            torch.Tensor: Vertices of shape (B, N, V, 3).
        """
        def signed_pow(t, exponent):
            return t.sign() * t.abs().pow(exponent)

        eta, omega = eta[None, None], omega[None, None]  # (1, 1, V)
        cos_eta, sin_eta, cos_omega, sin_omega = (
            signed_pow(eta.cos(), shape[..., 0:1]),
            signed_pow(eta.sin(), shape[..., 0:1]),
            signed_pow(omega.cos(), shape[..., 1:2]),
            signed_pow(omega.sin(), shape[..., 1:2]),
        )  # (B, N, V)
        verts = cos_eta.new_empty(*cos_eta.shape, 3)
        verts[..., 0] = cos_eta * cos_omega
        verts[..., 1] = cos_eta * sin_omega
        verts[..., 2] = sin_eta
        return verts

    def _create_scene(self, **primitive_params) -> tuple[torch.Tensor, torch.Tensor]:
        """Create a batch of scene meshes composed of transformed superquadrics.

        Args:
            **primitive_params: Primitive-specific parameters, including:
                - scale (torch.Tensor): Anisotropic scaling factors for each
                superquadric of shape (B, N, 3).
                - rotation (torch.Tensor): Rotation matrices for each superquadric of
                shape (B, N, 3, 3).
                - translation (torch.Tensor): Translation vectors for each superquadric
                of shape (B, N, 3).
                - shape (torch.Tensor): Shape parameters for each superquadric of shape
                (B, N, 2).
                - R_twist (torch.Tensor): Rotation matrices for the twist transformation

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Vertices and faces of the superquadric
                scene.
        """
        scale, rotation, translation, shape, R_twist, t_twist = (
            primitive_params["scale"],
            primitive_params["rotation"],
            primitive_params["translation_base"],
            primitive_params["shape"],
            primitive_params["R_twist"],
            primitive_params["t_twist"],
            
            #primitive_params["R_twist"],
            #primitive_params["t_twist"],
            #primitive_params["pivot_twist"],
        )
        device = scale.device
        B, N, _ = scale.shape

        # use sphere parametrization to create superquadric meshes
        verts, faces = ico_sphere(level=2).to(device).get_mesh_verts_faces(0)
        V = verts.shape[0]
        eta, omega = (
            torch.asin(verts[..., 1]),
            torch.atan2(verts[..., 0], verts[..., 2]),
        )  # (V,), (V,)
        verts = self._parametric_superquadric(eta, omega, shape)  # (B, N, V, 3)

        # apply the transformation to the vertices
        verts = verts * scale[:, :, None]
        verts = torch.einsum("bnij,bnvj->bnvi", rotation, verts)
        verts = verts + translation[:, :, None]
        # (B, N, V, 3)

        # Transform the vertices according to the twist transformation
        #verts = (R_twist[:, :, None, :, :] @ (verts - pivot_twist[:, :, None, :])[..., None]).squeeze(-1) + t_twist[:, :, None, :] + pivot_twist[:, :, None, :]
        verts = (R_twist[:, :, None, :, :] @ (verts)[..., None]).squeeze(-1) + t_twist[:, :, None, :]
        #verts = (T_all[:, :, :3, :3][:, :, None, :, :] @ (verts)[..., None]).squeeze(-1) + T_all[:, :, :3, 3][:, :, None, :]

        # create a batch of faces
        offsets = (torch.arange(N, device=device) * V)[:, None, None]  # (N, 1, 1)
        faces_per_scene = faces[None] + offsets  # (N, F, 3)
        faces = faces_per_scene[None].expand(B, -1, -1, -1)  # (B, N, F, 3)

        # Return only the primitives with high confidence for visualization
        V = verts.shape[-2]
        F = faces.shape[-2]
        #primitive_conf = torch.cat([torch.ones(1, 1).to(primitive_conf.device), primitive_conf], dim=1)  # (1, N+1)
        #conf_mask = primitive_alpha[None] > 0.5  # (1, N)
        #print(conf_mask.shape)
        #verts = verts[conf_mask[:, :, None, None].expand_as(verts)].view(B, -1, V, 3)  # (B, N_visible*V, 3)
        #faces = faces[conf_mask[:, :, None, None].expand_as(faces)].view(B, -1, F, 3)  # (B, N_visible*F, 3)

        #print(verts.shape, faces.shape)

        return verts, faces


def generate_ncolors(num):
    """
    Source:
    https://github.com/elisabettafedele/superdec/blob/main/superdec_planner/superdec.py#L6
    """
    def get_n_hls_colors(num):
        hls_colors = []
        i = 0
        step = 360.0 / num
        while i < 360:
            h = i
            s = 90 + random.random() * 10
            l = 50 + random.random() * 10
            _hlsc = [h / 360.0, l / 100.0, s / 100.0]
            hls_colors.append(_hlsc)
            i += step
        return hls_colors
    rgb_colors = np.zeros((0,3), dtype=np.uint8)
    if num < 1:
        return rgb_colors
    hls_colors = get_n_hls_colors(num)
    for hlsc in hls_colors:
        _r, _g, _b = colorsys.hls_to_rgb(hlsc[0], hlsc[1], hlsc[2])
        r, g, b = [int(x * 255.0) for x in (_r, _g, _b)]
        rgb_colors = np.concatenate((rgb_colors,np.array([r,g,b])[np.newaxis,:]))
    return rgb_colors


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_id', default='3', help='exp run id')
    parser.add_argument('--exp_name', default='nips_experiments/ablations/ab_temp_consist/bottle', help='name of the experiment')
    parser.add_argument('--num_frames', default=120, type=int, help='number of frames to use')
    args = parser.parse_args()


    NUM_INSTANCE = 6 #8 #6 #7
    COLORS = generate_ncolors(NUM_INSTANCE)



    # params
    log_dir = Path("logs_twist")
    experiment_name = f"{args.exp_name}/{args.run_id}" #"2026-02-13_16-26-29"
    if experiment_name is None:
        # use the latest experiment
        experiment_name = sorted(log_dir.iterdir())[-1].name
    experiment_dir = log_dir / experiment_name / "visualization"
    epochs = [
        int(p.stem.split("_")[-1]) for p in (experiment_dir / "primitive_params").iterdir()
    ]
    num_epochs = max(epochs)
    epoch_step = num_epochs // (len(epochs) - 1)

    SEQ_LENGTH = np.load(experiment_dir / "point_coord.npy").shape[0] #args.num_frames #30

    # visualization setup
    server = viser.ViserServer(port=8080)

    # gui
    epoch_slider = server.gui.add_slider(
        "Epoch",
        min=0,
        max=num_epochs,
        step=epoch_step,
        initial_value=0,
    )
    timestep_slider = server.gui.add_slider(
        "Timestep",
        min=0,
        max=SEQ_LENGTH - 1,
        step=1,
        initial_value=0,
    )
    mesh_checkbox = server.gui.add_checkbox(
        "Show mesh",
        initial_value=True,
    )
    point_seg_checkbox = server.gui.add_checkbox(
        "Show point segmentation",
        initial_value=False,
    )


    def update_point():
        point_coord = np.load(experiment_dir / "point_coord.npy")[timestep_slider.value]
        #point_normal = np.load(experiment_dir / "point_normal.npy")[timestep_slider.value]
        # (N, 3)
        
        # color by segmentation
        if point_seg_checkbox.value:
            point_seg = np.load(
                experiment_dir / "point_sq_seg" / f"epoch_{epoch_slider.value}.npy"
            )[timestep_slider.value]  # (N, P)
            part_seg = np.load(
                experiment_dir / "sq_part_seg" / f"epoch_{epoch_slider.value}.npy"
            )  # (M, P)
            joint_params = np.load(
                    experiment_dir / "joint_params" / f"epoch_{epoch_slider.value}.npz"
                )
            theta = joint_params['theta'] # (S, P, 1)
            #static_part_mask = detect_static_part(theta[:, :, 0], thresh=0.15)

            
            W_combined = point_seg @ part_seg  # (N, P)
            point_seg = np.argmax(W_combined, axis=-1)  # (N,)

            # Detect and combine the static parts into a single segment
            # static_parts = np.where(static_part_mask)[0]  # indices of static parts
            # if len(static_parts) > 0:
            #     static_mask = np.isin(point_seg, static_parts)  # (N,) boolean mask for points belonging to static parts
            #     point_seg[static_mask] = NUM_INSTANCE - 1  # assign a new segment index for all static points


            point_color = COLORS[point_seg]  # (N, 3)
        # default color
        else:
            point_color = np.zeros_like(point_coord)
        
        global point
        point = server.scene.add_point_cloud(
            "/point_cloud",
            points=point_coord,
            colors=point_color,
            wxyz=(1.0, 0.0, 0.0, 0.0),
            position=(0.0, 0.0, 0.0),
            point_shape="circle",
            point_size=0.01,
            visible=True,
        )

        
        # # display point normals
        # normal_extremities = np.concatenate([
        #     point_coord[:, None],
        #     point_coord[:, None] + 0.05 * point_normal[:, None]
        # ], axis=1)  # (N, 2, 3)
        # normal = server.scene.add_line_segments(
        #     "/point_normal",
        #     points=normal_extremities,
        #     line_width=0.5,
        #     colors=(0.0, 1.0, 0.0),
        # )
            

    def update_mesh():
        # display superquadric meshes
        primitive_params = np.load(
            experiment_dir / "primitive_params" / f"epoch_{epoch_slider.value}.npz"
        )
        
        #pivot_twist = torch.from_numpy(primitive_params['pivot_twist']) # (1, N, 3)
        #omega = torch.from_numpy(primitive_params['omega'])[None, ...] # (1, N, 3)
        translation_base = torch.from_numpy(primitive_params['translation_base']) # (1, N, 3)
        logits = torch.from_numpy(primitive_params['logits_joint']) # (1, N)
        alpha = torch.from_numpy(primitive_params['alpha']) # (1, N)
        tau = torch.from_numpy(primitive_params['tau']) # (1,)
        theta = torch.from_numpy(primitive_params['theta']) # (S, N, 1)
        #primitive_conf = torch.from_numpy(primitive_params['primitive_conf']) # (1, N)
        primitive_screw = torch.from_numpy(primitive_params['screw']) # (N, 6)
        primitive_params = {
            k: torch.from_numpy(v)[None, timestep_slider.value]
            for k, v in primitive_params.items() if k not in ["pivot_twist", "translation_base", "omega", "primitive_conf", 'alpha', 'screw', 'logits_joint', 'tau', 'theta', 'alloc_sq_part']
        }
        #primitive_params['pivot_twist'] = pivot_twist
        primitive_params['translation_base'] = translation_base
        primitive_params['logits'] = logits
        primitive_params['alpha'] = alpha
        primitive_params['tau'] = tau
        primitive_params['theta'] = theta
        #primitive_params['primitive_conf'] = primitive_conf
        #primitive_params['omega'] = omega
        #primitive_params['screw'] = primitive_screw
        

        # Keep only the visible primitives for visualization
        valid_mask = alpha >= 0.5
        

        for k, v in primitive_params.items():
            if k in ['theta', 'alloc_sq_part']:
                continue
            if len(v.shape) >= 3:  # (B, N, dim)
                print(k)
                primitive_params[k] = v[:, valid_mask]
            elif len(v.shape) == 2:  # (B, N)
                #print(v.shape)
                print(k)
                primitive_params[k] = v[valid_mask]
            else:
                continue
            #import ipdb; ipdb.set_trace()
            #break


        primitive_scene = SuperquadricScene(primitive_params)
        primitive_color = COLORS  # (K, 3)

        print('Active Colors: ', primitive_color[(alpha >= 0.4)])

        part_seg = np.load(
            experiment_dir / "sq_part_seg" / f"epoch_{epoch_slider.value}.npy"
        )  # (M, P)
        primitive_col = part_seg.argmax(axis=-1)  # (M,)
        primitive_color = COLORS[primitive_col]  # (M, 3)
        #primitive_color = part_seg @ COLORS


        
        global mesh
        mesh = server.scene.add_mesh_trimesh(
            "/mesh",
            mesh=primitive_scene.trimesh(color=primitive_color[valid_mask]),
            wxyz=(1.0, 0.0, 0.0, 0.0),
            position=(0.0, 0.0, 0.0),
            visible=mesh_checkbox.value,
        )


        #"""
        point_seg = np.load(
                experiment_dir / "point_sq_seg" / f"epoch_{epoch_slider.value}.npy"
            )[timestep_slider.value]  # (N, M)
        
        W_combined = point_seg @ part_seg  # (N, P)
        point_seg = np.argmax(W_combined, axis=-1)  # (N,)
        active_parts = np.unique(primitive_col)

        joint_params = np.load(
                    experiment_dir / "joint_params" / f"epoch_{epoch_slider.value}.npz"
                )
        screw_pred = joint_params['screw'] # (2P, 6)
        alpha_joints = joint_params['alpha_joint'] # (P, 3)
        print('Alpha joints: ', alpha_joints.shape)

        n_revol = W_combined.shape[1] // 2
        print('Revolute joints: ', n_revol)
        eps = 1e-8
        w_revol = torch.from_numpy(screw_pred[:n_revol, :3]) # (P, 3)
        axis_revol = w_revol / (torch.norm(w_revol, dim=1, keepdim=True) + eps) # normalize to get unit rotation axis

        q_raw = torch.from_numpy(screw_pred[:n_revol, 3:]) # (P, 3)
        q_ortho = q_raw - torch.sum(q_raw * w_revol, dim=1, keepdim=True) * w_revol 
        pivot_revol = q_ortho 

        v_pris = torch.from_numpy(screw_pred[n_revol:, :3]) # (P, 3)
        axis_pris = v_pris / (torch.norm(v_pris, dim=1, keepdim=True) + eps) # normalize to get unit translation axis

        

        # Visualize the twist axis for each active part
        active_parts = [0, 1, 2, 3, 4, 5, ] #np.unique(primitive_col)
        for part in active_parts:
            #w_revol = alpha_joints[part, 1]  # Get the probability of being a revolute joint
            if part <= 2: #if w_revol >= 0.5: # Revolute joint
                axis = axis_revol[part].cpu().numpy()  # (3,)
                pivot = pivot_revol[part].cpu().numpy()  # (3,)
                # if part == 2:
                #     print('pivot: ', pivot)
                start = pivot
                end = pivot + axis * 0.6  # controls shaft length
                arrow_mesh = create_arrow(start, end, radius=0.02, head_radius=0.04, head_length=0.08, cylinder_length=0.5)
                mesh = server.scene.add_mesh_simple(
                                            name=f"axis_{part}",
                                            vertices=np.asarray(arrow_mesh.vertices).astype(np.float32),
                                            faces=np.asarray(arrow_mesh.faces).astype(np.int32),
                                            color=(255, 0, 0),
                                        )
            elif part > 2: #alpha_joints[part, 2] >= 0.5:  # Prismatic joint
                j_prism = part - W_combined.shape[1] // 2
                axis = axis_pris[j_prism].cpu().numpy()  # (3,)
                pivot = (0, 0, 0)  # (3,)
                start = pivot
                end = pivot + axis * 0.6  # controls shaft length
                arrow_mesh = create_arrow(start, end, radius=0.02, head_radius=0.04, head_length=0.08, cylinder_length=0.5)
                mesh = server.scene.add_mesh_simple(
                                            name=f"axis_{part}",
                                            vertices=np.asarray(arrow_mesh.vertices).astype(np.float32),
                                            faces=np.asarray(arrow_mesh.faces).astype(np.int32),
                                            color=(0, 255, 0),
                                        )

        #"""

        
        # # display points sampled on superquadric surfaces
        # point_coord_sq = np.load(
        #     experiment_dir / "point_coord_sq" / f"epoch_{epoch_slider.value}.npy"
        # )[timestep_slider.value]  # (N, 3)
        
        # global point_sq
        # point_sq = server.scene.add_point_cloud(
        #     "/point_cloud_sq",
        #     points=point_coord_sq,
        #     colors=np.ones_like(point_coord_sq) * np.array([[1.0, 0.0, 1.0]]),
        #     wxyz=(1.0, 0.0, 0.0, 0.0),
        #     position=(0.0, 0.0, 0.0),
        #     point_shape="circle",
        #     point_size=0.01,
        #     visible=mesh_checkbox.value,
        # )


    @epoch_slider.on_update
    def on_epoch_change(_):
        update_point()
        update_mesh()

    @timestep_slider.on_update
    def on_timestep_change(_):
        update_point()
        update_mesh()

    @mesh_checkbox.on_update
    def on_mesh_change(_):
        mesh.visible = mesh_checkbox.value
        # point_sq.visible = mesh_checkbox.value

    @point_seg_checkbox.on_update
    def on_point_seg_change(_):
        # update point colors only
        if point_seg_checkbox.value:
            point_seg = np.load(
                experiment_dir / "sq_point_seg" / f"epoch_{epoch_slider.value}.npy"
            )[timestep_slider.value]  # (N, M)
            part_seg = np.load(
                experiment_dir / "sq_part_seg" / f"epoch_{epoch_slider.value}.npy"
            )  # (M, P)
            joint_params = np.load(
                    experiment_dir / "joint_params" / f"epoch_{epoch_slider.value}.npz"
                )
            theta = joint_params['theta'] # (S, P, 1)
            #static_part_mask = detect_static_part(theta[:, :, 0], thresh=0.15)
            
            W_combined = point_seg @ part_seg  # (N, P)
            point_seg = np.argmax(W_combined, axis=-1)  # (N,)

            print('Active parts: ', np.unique(point_seg))

            # Detect and combine the static parts into a single segment
            # static_parts = np.where(static_part_mask)[0]  # indices of static parts
            # if len(static_parts) > 0:
            #     static_mask = np.isin(point_seg, static_parts)  # (N,) boolean mask for points belonging to static parts
            #     point_seg[static_mask] = NUM_INSTANCE - 1  # assign a new segment index for all static points

            #point_seg = np.argmax(point_seg, axis=-1)  # (N,)
            point_color = COLORS[point_seg]  # (N, 3)
        else:
            point_color = np.zeros_like(point.colors)
        point.colors = point_color



    server.scene.world_axes.visible = True

    # point_cam = np.load("./coord_cam_0.npy") # (N, 3)
    import matplotlib.pyplot as plt
    dists = np.load("./debug_dists.npy")#[:, 1]
    points = np.load("./debug_pts.npy")
    norms = (dists - dists.min()) / (dists.max() - dists.min() + 1e-6)

    cmap = plt.get_cmap('viridis')
    colors = cmap(norms)[:, :3]
    #print(colors.shape)
    #colors = np.zeros_like(points)
    #colors[dists == 0] = np.array([255, 0.0, 0.0])
    #colors[dists == 1] = np.array([0.0, 255, 0.0])

    # point_cam = server.scene.add_point_cloud(
    #         "/point_cam",
    #         points=points,
    #         colors=colors,
    #         wxyz=(1.0, 0.0, 0.0, 0.0),
    #         position=(0.0, 0.0, 0.0),
    #         point_shape="circle",
    #         point_size=0.01,
    #         visible=True,
    #     )

    # server.scene.add_frame(
    #             f"/p2",
    #             axes_length=0.1,
    #             axes_radius=0.1,
    #             position=np.array([0.6207,  0.0022, -0.7207]),
    #             origin_color = (0.0, 1.0, 0.0)
    #         )

    # server.scene.add_frame(
    #             f"/p1",
    #             axes_length=0.1,
    #             axes_radius=0.1,
    #             position=np.array([0.3907, -2.8225, -2.9091]),
    #             origin_color = (1.0, 0.0, 0.0)
    #         )



        

    update_point()
    update_mesh()

    while True:
        time.sleep(0.5)
