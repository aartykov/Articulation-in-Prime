import numpy as np
import torch
import os
from glob import glob
import tyro
from dataclasses import dataclass
from utils import  calculate_point2Line_distance, calculate_axis_error, confusion_matrix, compute_IoU_from_cmatrix

@dataclass
class EvalConfig:
    run_id: str = "1"
    epoch: int = 9900
    exp_name: str = "oven"
    output_path: str = "./logs/nips_experiments"
    data_path: str = f"/home/aartykov/project4/custom_project_6/data/rendered_data/nips_data/oven_101917"
    save_pred_joints: bool = True
    motion_th: float = 0.2 # motion amount threshold to detect dynamic part (in cm/rad)


def calculate_joints(screw):
    n_revol = screw.shape[0] // 2

    eps = 1e-8
    w_revol = torch.from_numpy(screw[:n_revol, :3]) # (P, 3)
    axis_revol = w_revol / (torch.norm(w_revol, dim=1, keepdim=True) + eps) # normalize to get unit rotation axis

    q_raw = torch.from_numpy(screw[:n_revol, 3:]) # (P, 3)
    q_ortho = q_raw - torch.sum(q_raw * w_revol, dim=1, keepdim=True) * w_revol 
    pivot_revol = q_ortho 

    v_pris = torch.from_numpy(screw[n_revol:, :3]) # (P, 3)
    axis_pris = v_pris / (torch.norm(v_pris, dim=1, keepdim=True) + eps) # normalize to get unit translation axis
        
    return axis_revol.numpy(), pivot_revol.numpy(), axis_pris.numpy()



def main(cfg: EvalConfig):
    joints_pred = np.load(os.path.join(cfg.output_path, cfg.exp_name, cfg.run_id, "visualization", "joint_params", f"epoch_{cfg.epoch}.npz"))

    screw = joints_pred['screw'] # (P, 6)
    theta = joints_pred['theta'] # (S, P, 1)
    S, P, _ = theta.shape

    # Calculate motion amounts
    motion_amount = torch.from_numpy(theta)
    motion_amount = torch.cat(
        [
            
            motion_amount.new_zeros(1, P, 1),  # (1, P)
            motion_amount,  # (S-1, P, 1)
            
        ],
        dim=0,
    )  # (S, P, 1)
    motion_amounts = motion_amount.cumsum(dim=0) # (S, P, 1)

    # Caldulate predicted joint parameters
    axis_rev, pivot_rev, axis_pris = calculate_joints(screw)

    sq_params = np.load(os.path.join(cfg.output_path, cfg.exp_name, cfg.run_id, "visualization", "primitive_params", f"epoch_{cfg.epoch}.npz"))
    alloc_matrix_part = np.load(os.path.join(cfg.output_path, cfg.exp_name, cfg.run_id, "visualization", "sq_part_seg", f"epoch_{cfg.epoch}.npy"))
    alloc_matrix = np.load(os.path.join(cfg.output_path, cfg.exp_name, cfg.run_id, "visualization", "point_sq_seg", f"epoch_{cfg.epoch}.npy"))
    W_comb = alloc_matrix @ alloc_matrix_part # (M, P)
    joint_ids = np.unique(W_comb.argmax(axis=-1)) # (P, )
    
    print('Predicted Joint IDs: ', joint_ids)
    # Detect the dynamic joint
    joint_dynamic = 0
    joint_type = 'static'
    for j in joint_ids:
        states = motion_amounts[:, j, 0] 
        if ( states.abs().max() - states.abs().min() ) > cfg.motion_th: # motion threshold ~ 10 degrees
            print(f"Joint {j} is dynamic with motion range {states.abs().max() - states.abs().min():.4f}")
            joint_dynamic = j
            if j < P // 2:
                joint_type = 'revolute'
                axis_dynamic = axis_rev[joint_dynamic]
                pivot_dynamic = pivot_rev[joint_dynamic]
            else:
                joint_type = 'prismatic'
                axis_dynamic = axis_pris[abs(P//2 - joint_dynamic)]
                pivot_dynamic = None


    # Calculate joint errors
    gt_joints = np.load(os.path.join(cfg.data_path, "joint_data_gt_renamed.npz"), allow_pickle=True)['joint_1'].item()
    
    axis_gt = np.array(gt_joints['axis_world'], dtype=np.float32)
    pivot_gt = np.array(gt_joints['pivot_world'], dtype=np.float32)
    states_gt = np.array(gt_joints['joint_states'], dtype=np.float32)
    scale_center = np.load(os.path.join(cfg.data_path , "scale_center.npz"))
    scale, center = scale_center['scale'], scale_center['center']



    if isinstance(pivot_dynamic, np.ndarray) and pivot_dynamic.any() != None:
        pivot_gt_unscaled = pivot_gt * (scale / 2) + center
        pivot_pred_unscaled = pivot_dynamic * (scale / 2) + center
        pivot_error = calculate_point2Line_distance(pivot_pred_unscaled, pivot_gt_unscaled, axis_gt)
        motion_amounts_predicted = motion_amounts[:, joint_dynamic, 0 ]
    else:
        pivot_error = None

        # Unnormalize the predicted translation amounts
        motion_amounts_predicted = motion_amounts[:, joint_dynamic, 0 ] * (scale / 2)  # Assuming the motion amounts are normalized to [-1, 1], scale them to actual units

    axis_error = calculate_axis_error(axis_dynamic, axis_gt)

    # Calculate state errors
    # Assuming angle_gt and angle_pred are in radians
    state_error = np.abs(np.abs(states_gt) - np.abs(motion_amounts_predicted.numpy())).mean()
    if joint_type == 'revolute':
        state_error = np.degrees(state_error)
    else:
        state_error = state_error * 100  # convert to cm for prismatic joints

    
    
    # Calculate segmentation error
    point_labels_gt = np.load(os.path.join(cfg.data_path, "points_world_normalized.npy"))[..., 3] # (S, N)
    labels_pred = W_comb.argmax(axis=-1).astype(np.int64) # (S, N)
    
    #import ipdb; ipdb.set_trace()
    # NOTE: GT labels are {0, 1}. 0 for static part, 1 for dynamic part.
    # labels_pred[labels_pred == 1] = 10
    # labels_pred[labels_pred == joint_dynamic] = 1
    # labels_pred[labels_pred != 1] = 0
    labels_pred = (labels_pred == joint_dynamic).astype(np.int64)


    pred_masks_flat = torch.from_numpy(labels_pred).flatten()
    target_mask_flat = torch.from_numpy(point_labels_gt.astype(np.int64)).flatten()

    hist = confusion_matrix(pred_masks_flat, target_mask_flat, 10)
    avg_mIoU, _, _, = compute_IoU_from_cmatrix(hist, ignore_index=None)

    
    # Save predicted parameters
    if cfg.save_pred_joints:
        joints_pred = {'axis': axis_dynamic, 'pivot': pivot_pred_unscaled, 'type': joint_type, 'motion_amount': motion_amounts_predicted}
        np.savez(os.path.join(cfg.output_path, cfg.exp_name, cfg.run_id, "pred_joints.npz"), **joints_pred)
        np.save(os.path.join(cfg.output_path, cfg.exp_name, cfg.run_id, "pred_labels.npy"), labels_pred)

    with open(os.path.join(cfg.output_path, cfg.exp_name, cfg.run_id, "joint_errors.txt"), 'w') as f:
        f.write(f"Pivot Error (cm): {pivot_error}\n")
        f.write(f"Axis Error (degrees): {axis_error}\n")
        f.write(f"State Error (deg/cm): {state_error}\n")
        f.write(f"Joint Type: {joint_type}\n")
        f.write(f"Segmentation mIoU: {avg_mIoU}\n")


    print('pivot err: ', pivot_error) 
    print('axis err: ' + str(axis_error))      
    print('joint_type: ', joint_type)     
    print('state error (deg/cm) : ', state_error)    
    print('Segmentation mIoU: ', avg_mIoU)


if __name__ == "__main__":
    cfg = tyro.cli(EvalConfig)
    
    main(cfg)
