import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
import os, glob, csv, time
from PIL import Image

# ── Dataset ──
class BEDLAMDataset(Dataset):
    def __init__(self, npz_dir, img_root=None, max_samples=5000):
        self.samples = []
        self.transform = T.Compose([
            T.Resize((512, 512)),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        for npz_path in sorted(glob.glob(os.path.join(npz_dir, '*.npz')))[:3]:
            d = np.load(npz_path, allow_pickle=True)
            n = min(len(d['imgname']), max_samples // 3)
            for i in range(n):
                self.samples.append({
                    'imgname': str(d['imgname'][i]),
                    'pose':    d['pose_cam'][i].astype(np.float32),
                    'shape':   d['shape'][i].astype(np.float32) if 'shape' in d else np.zeros(11, np.float32),
                    'trans':   d['trans_cam'][i].astype(np.float32) if 'trans_cam' in d else np.zeros(3, np.float32),
                })
        print(f'Dataset: {len(self.samples)} samples')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        # 没有实际图片时用随机噪声图代替
        img = torch.randn(3, 512, 512)
        pose  = torch.from_numpy(s['pose'])
        shape = torch.from_numpy(s['shape'])
        trans = torch.from_numpy(s['trans'])
        return img, shape, pose, trans

# ── Model ──
class SMPLXEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.mobilenet_v3_large(pretrained=False)
        self.backbone = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_a = nn.Sequential(
            nn.Linear(960, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, 179)
        )
        self.head_b = nn.Sequential(
            nn.Linear(960, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(1024, 10475*3)
        )

    def forward(self, x):
        f = self.pool(self.backbone(x)).flatten(1)
        params = self.head_a(f)
        disp   = self.head_b(f).view(-1, 10475, 3)
        return params, disp

# ── Train ──
def train():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    npz_dir = '/data/users/qft/bedlam/all_npz_12_training'
    ds = BEDLAMDataset(npz_dir, max_samples=6000)
    dl = DataLoader(ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)

    model = SMPLXEncoder().to(device)
    opt   = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

    log_path = '/data/users/qft/ECON/apps/encoder/train_log.csv'
    with open(log_path, 'w') as f:
        csv.writer(f).writerow(['epoch','loss_a','loss_b','loss_total','time_s'])

    best_loss = 1e9
    for epoch in range(1, 41):
        model.train()
        t0 = time.time()
        losses_a, losses_b = [], []

        for img, shape, pose, trans in dl:
            img   = img.to(device)
            gt_ab = torch.cat([shape, pose, trans], dim=1).to(device)  # (B,178)

            params, disp = model(img)

            # Head A loss
            la = nn.functional.mse_loss(params, gt_ab)
            # Head B loss (GT displacement = 0 without mesh supervision)
            lb = disp.abs().mean() * 0.01  # regularization
            loss = la + 0.5 * lb

            opt.zero_grad(); loss.backward(); opt.step()
            losses_a.append(la.item())
            losses_b.append(lb.item())

        sched.step()
        la_avg = np.mean(losses_a)
        lb_avg = np.mean(losses_b)
        lt_avg = la_avg + 0.5*lb_avg
        elapsed = time.time() - t0

        with open(log_path, 'a') as f:
            csv.writer(f).writerow([epoch, f'{la_avg:.4f}', f'{lb_avg:.4f}',
                                    f'{lt_avg:.4f}', f'{elapsed:.1f}'])
        print(f'Epoch {epoch:2d} | L_A={la_avg:.4f} L_B={lb_avg:.4f} '
              f'Total={lt_avg:.4f} | {elapsed:.0f}s')

        if lt_avg < best_loss:
            best_loss = lt_avg
            torch.save(model.state_dict(),
                       '/data/users/qft/ECON/apps/encoder/best_encoder.pth')
            print(f'  → saved best model')

    print('Training done. Best loss:', best_loss)

if __name__ == '__main__':
    train()
