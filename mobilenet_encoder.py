import torch
import torch.nn as nn
import torchvision.models as models
import time
import numpy as np


class SMPLXEncoder(nn.Module):
    def __init__(self, num_betas=10, num_theta=165, num_trans=4):
        # num_trans=4 because checkpoint head_a output is 179 = 10+165+4
        super().__init__()
        backbone = models.mobilenet_v3_large(pretrained=True)
        self.backbone = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        feat_dim = 960

        # Match checkpoint key names exactly: head_a, head_b
        self.head_a = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_betas + num_theta + num_trans)  # 179
        )
        self.head_b = nn.Sequential(
            nn.Linear(feat_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, 10475 * 3)
        )
        self.num_betas = num_betas
        self.num_theta = num_theta
        self.num_trans = num_trans

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.avgpool(feat)
        feat = feat.flatten(1)

        smplx_params = self.head_a(feat)
        beta  = smplx_params[:, :self.num_betas]
        theta = smplx_params[:, self.num_betas:self.num_betas + self.num_theta]
        trans = smplx_params[:, self.num_betas + self.num_theta:]

        disp = self.head_b(feat).view(-1, 10475, 3)
        return beta, theta, trans, disp


def measure_inference_time(model, device="cuda", n_runs=100, warmup=10):
    model = model.to(device).eval()
    dummy = torch.randn(1, 3, 512, 512).to(device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
    torch.cuda.synchronize()
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.time()
            _ = model(dummy)
            torch.cuda.synchronize()
            times.append((time.time() - t0) * 1000)
    times = np.array(times)
    print(f"Latency: mean={times.mean():.2f}ms  std={times.std():.2f}ms  "
          f"min={times.min():.2f}ms  max={times.max():.2f}ms")
    return times


if __name__ == "__main__":
    model = SMPLXEncoder()
    measure_inference_time(model)
