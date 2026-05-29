import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

epochs, la, lb, lt = [], [], [], []
with open('/data/users/qft/ECON/apps/encoder/train_log.csv') as f:
    for row in list(csv.DictReader(f)):
        epochs.append(int(row['epoch']))
        la.append(float(row['loss_a']))
        lb.append(float(row['loss_b']))
        lt.append(float(row['loss_total']))

fig, ax1 = plt.subplots(figsize=(7, 4))
ax2 = ax1.twinx()

l1, = ax1.plot(epochs, la, 'o-',  color='#7B68EE', label=r'$\mathcal{L}_A$ (SMPL-X params)', linewidth=2, markersize=4)
l2, = ax1.plot(epochs, lt, 's--', color='#50A080', label=r'$\mathcal{L}_{total}$',            linewidth=2, markersize=4)
l3, = ax2.plot(epochs, lb, '^:',  color='#E87040', label=r'$\mathcal{L}_B$ (disp. reg)',      linewidth=2, markersize=4)

ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss ($\mathcal{L}_A$, $\mathcal{L}_{total}$)', fontsize=11)
ax2.set_ylabel('Loss ($\mathcal{L}_B$)', fontsize=11, color='#E87040')
ax2.tick_params(axis='y', labelcolor='#E87040')
ax1.set_title('Training Loss Curve', fontsize=13, fontweight='bold')

lines = [l1, l2, l3]
ax1.legend(lines, [l.get_label() for l in lines], fontsize=10, loc='upper right')
ax1.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/data/users/qft/ECON/apps/encoder/loss_curve.png',
            dpi=200, bbox_inches='tight', facecolor='white')
print('saved: loss_curve.png')
