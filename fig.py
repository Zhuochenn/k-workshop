import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

dt = 0.01  # Time step
T = 6.0
times = np.arange(0, T+dt, dt)

pos_jump = [1, -1, 1, -1, 1, -1, 1]
vel_jump = [2, -2, 2, -2, 2, -2, 2]
change_interval = 0.5
max_acc = 8
Kp = 8

# --- Position Control Simulation ---
vel_pos = []
pos_pos = []
curr_pos = 0.0
curr_vel = 0.0
for idx, t in enumerate(times):
    curr_step = int(t // change_interval)
    if curr_step >= len(pos_jump):
        curr_step = len(pos_jump)-1
    target_pos = pos_jump[curr_step]
    err = target_pos - curr_pos
    des_vel = Kp * err
    acc = np.clip(des_vel - curr_vel, -max_acc*dt, max_acc*dt)
    curr_vel += acc
    curr_pos += curr_vel*dt
    vel_pos.append(curr_vel)
    pos_pos.append(curr_pos)

# --- Velocity Control Simulation ---
vel_vel = []
pos_vel = []
curr_pos = 0.0
curr_vel = 0.0
for idx, t in enumerate(times):
    curr_step = int(t // change_interval)
    if curr_step >= len(vel_jump):
        curr_step = len(vel_jump)-1
    target_vel = vel_jump[curr_step]
    acc = np.clip(target_vel - curr_vel, -max_acc*dt, max_acc*dt)
    curr_vel += acc
    curr_pos += curr_vel*dt
    vel_vel.append(curr_vel)
    pos_vel.append(curr_pos)

# Step signals for reference
steps_pos = np.repeat(pos_jump, int(change_interval/dt))
if len(steps_pos) < len(times): steps_pos = np.append(steps_pos, [steps_pos[-1]]*(len(times)-len(steps_pos)))
steps_vel = np.repeat(vel_jump, int(change_interval/dt))
if len(steps_vel) < len(times): steps_vel = np.append(steps_vel, [steps_vel[-1]]*(len(times)-len(steps_vel)))

fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
fig.suptitle('Position vs Velocity Control with Rapid Target Switching')

# === Annotate oscillation after each setpoint change ===
vel_pos_arr = np.array(vel_pos)
pos_pos_arr = np.array(pos_pos)
setpoint_jumps = [int(k*change_interval/dt) for k in range(1, len(pos_jump))]
window = int(0.25 / dt)  # 0.25s window after each jump

for idx in setpoint_jumps:
    # Annotate velocity oscillation (peaks and troughs after jump)
    section_v = vel_pos_arr[idx:idx+window]
    section_t = times[idx:idx+window]
    peaks, _ = find_peaks(section_v)
    troughs, _ = find_peaks(-section_v)
    # Only highlight the largest peak & trough (if present, and not at very end)
    exts = []
    if len(peaks) > 0:
        max_p = peaks[np.argmax(section_v[peaks])]
        exts.append(max_p)
    if len(troughs) > 0:
        max_t = troughs[np.argmin(section_v[troughs])]
        exts.append(max_t)
    for eidx in exts:
        axes[0,0].annotate("Oscillation", xy=(section_t[eidx], section_v[eidx]), 
                           xytext=(section_t[eidx]+0.08, section_v[eidx]+2*np.sign(section_v[eidx])), 
                           textcoords='data', fontsize=11,
                           arrowprops=dict(facecolor='magenta', shrink=0.05, width=1.5, headwidth=7),
                           ha='center', color='magenta')
        axes[0,0].plot(section_t[eidx], section_v[eidx], 'o', color='magenta', markersize=8)
    # Optionally annotate position swings
    section_p = pos_pos_arr[idx:idx+window]
    peaks_p, _ = find_peaks(section_p)
    troughs_p, _ = find_peaks(-section_p)
    exts_p = []
    if len(peaks_p) > 0:
        max_pp = peaks_p[np.argmax(section_p[peaks_p])]
        exts_p.append(max_pp)
    if len(troughs_p) > 0:
        max_tt = troughs_p[np.argmin(section_p[troughs_p])]
        exts_p.append(max_tt)
    for eidx in exts_p:
        axes[1,0].annotate("Oscillation", xy=(section_t[eidx], section_p[eidx]), 
                           xytext=(section_t[eidx]+0.08, section_p[eidx]+0.3*np.sign(section_p[eidx])),
                           textcoords='data', fontsize=11,
                           arrowprops=dict(facecolor='magenta', shrink=0.05, width=1.2, headwidth=7),
                           ha='center', color='magenta')
        axes[1,0].plot(section_t[eidx], section_p[eidx], 'o', color='magenta', markersize=8)

# --- Plot curves ---
axes[0,0].plot(times, vel_pos, label='Actual Velocity', c='royalblue')
for k in range(1, len(pos_jump)):
    axes[0,0].axvline(k*change_interval, color='gray', linestyle='--', linewidth=0.5)
axes[0,0].set_ylabel('Velocity [m/s]')
axes[0,0].set_title('Velocity (Position Control)')
axes[0,0].grid(True)
axes[0,0].legend()

axes[1,0].plot(times, pos_pos, label='Actual Position', c='darkorange')
axes[1,0].plot(times, steps_pos, '--', alpha=0.6, c='red', label='Target Position')
for k in range(1, len(pos_jump)):
    axes[1,0].axvline(k*change_interval, color='gray', linestyle='--', linewidth=0.5)
axes[1,0].set_ylabel('Position [m]')
axes[1,0].set_xlabel('Time [s]')
axes[1,0].set_title('Position (Position Control)')
axes[1,0].grid(True)
axes[1,0].legend()

axes[0,1].plot(times, vel_vel, label='Actual Velocity', c='royalblue')
axes[0,1].plot(times, steps_vel, '--', alpha=0.6, c='red', label='Target Velocity')
for k in range(1, len(vel_jump)):
    axes[0,1].axvline(k*change_interval, color='gray', linestyle='--', linewidth=0.5)
axes[0,1].set_ylabel('Velocity [m/s]')
axes[0,1].set_title('Velocity (Velocity Control)')
axes[0,1].grid(True)
axes[0,1].legend()

axes[1,1].plot(times, pos_vel, label='Actual Position', c='darkorange')
for k in range(1, len(vel_jump)):
    axes[1,1].axvline(k*change_interval, color='gray', linestyle='--', linewidth=0.5)
axes[1,1].set_ylabel('Position [m]')
axes[1,1].set_xlabel('Time [s]')
axes[1,1].set_title('Position (Velocity Control)')
axes[1,1].grid(True)
axes[1,1].legend()

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.show()