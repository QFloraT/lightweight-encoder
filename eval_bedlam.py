import torch, sys, glob, numpy as np
from torch.utils.data import DataLoader
sys.path.insert(0, '/data/users/qft/ECON')
from apps.encoder.mobilenet_encoder import SMPLXEncoder
from apps.encoder.train_encoder import BEDLAMDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SMPLXEncoder().to(device)
ckpt = torch.load('/data/users/qft/ECON/apps/encoder/best_encoder.pth', map_location=device)
model.load_state_dict(ckpt)
model.eval()
print("Model loaded.")

npz_dir = '/data/users/qft/bedlam/all_npz_12_training'
ds = BEDLAMDataset(npz_dir, max_samples=7000)
from torch.utils.data import Subset
val_ds = Subset(ds, list(range(6000, min(7000, len(ds)))))
dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)
print(f"Val samples: {len(val_ds)}")

shape_errors, pose_errors = [], []

with torch.no_grad():
    for img, shape_gt, pose_gt, trans_gt in dl:
        img      = img.to(device)
        shape_gt = shape_gt.to(device)  # (B, 11)
        pose_gt  = pose_gt.to(device)   # (B, 165)

        beta, theta, trans, disp = model(img)
        # beta is (B,10), shape_gt is (B,11) — compare first 10 dims only
        shape_err = torch.norm(beta - shape_gt[:, :10], dim=1).mean().item()
        pose_err  = torch.norm(theta - pose_gt, dim=1).mean().item()
        shape_errors.append(shape_err)
        pose_errors.append(pose_err)

print(f"\n=== Validation Results ===")
print(f"Mean Shape Error (L2, first 10 dims): {np.mean(shape_errors):.4f}")
print(f"Mean Pose Error  (L2, axis-angle):    {np.mean(pose_errors):.4f}")
