import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from scipy import signal

gamma = 1.0
theta = 1.0
mu0 = 5.0
mu1 = 1.25 * mu0
kappa_x = 1e-5


def saif_state_space(a, nyq=False):
    u_bar = gamma * mu1 / theta
    u_bar0 = gamma * mu0 / theta
    n = 2

    Wo = 3*a - gamma
    KI = a**3 / (theta*(3*a - gamma))
    KP = (3*a**2 - gamma*(3*a - gamma)) / (theta*(3*a - gamma))

    r = KI / KP
    eta = 1 / mu1 * r * (Wo - r)
    alpha = u_bar / (1 - mu1 / (n * u_bar) * Wo * KP / (Wo - r))
    k = mu1 / (Wo - r) * (n * u_bar / mu1 * (Wo - r) / (Wo * KP) - 1)**(1 / n)
    z2_bar = k * (alpha / u_bar0 - 1)**(1 / n)
    z1_bar = mu0 / (eta * z2_bar)
    A_13 = -alpha * n/k * (z2_bar/k)**(n-1) / (1 + (z2_bar/k)**n)**2

    A = np.array([[-gamma, 0, A_13],
                  [0, -eta*z2_bar, -eta*z1_bar],
                  [theta, -eta*z2_bar, -eta*z1_bar]])
    B = np.array([[0],
                  [1],
                  [0]])
    C = np.array([[1, 0, 0]])
    D = np.array([[0]])
    if nyq:
        A_nyq = A.copy()
        A_nyq[0, 2] = 0
        B_nyq = np.array([[1], [0], [0]])
        C_nyq = np.array([0, 0, -A_13])
        return A_nyq, B_nyq, C_nyq, D
    return A, B, C, D


a_vals = np.linspace(0.8, 2.1, 20)
w = np.logspace(-1, 2, 1000)

fig, ax = plt.subplots()
line_pos, = ax.plot([], [], color='blue', label='Nyquist path')
line_neg, = ax.plot([], [], color='blue', label='_nolegend_')
ax.plot(-1 + 0.5*np.cos(np.linspace(0, 2*np.pi, 100)),
        0.5*np.sin(np.linspace(0, 2*np.pi, 100)),
        color='red', label='Keepout circle')

ax.set_aspect('equal', adjustable='box')
ax.set_xlim(-3, 1)
ax.set_ylim(-2, 2)
ax.grid()
ax.legend(loc='upper left')


def update(frame):
    a = a_vals[frame]
    A_nyq, B_nyq, C_nyq, D_nyq = saif_state_space(a, nyq=True)
    nyq_ss = signal.StateSpace(A_nyq, B_nyq, C_nyq, D_nyq)
    _, nyq = signal.freqresp(nyq_ss, w=w)

    line_pos.set_data(nyq.real, nyq.imag)
    line_neg.set_data(nyq.real, -nyq.imag)
    ax.set_title(f'Nyquist Plot (a = {a:.2f})')
    return line_pos, line_neg


ani = FuncAnimation(fig, update, frames=len(a_vals), interval=300, blit=False)
ani.save('nyquist_sweep.gif', writer='pillow')  # Uncomment to export as GIF



w_bode = np.logspace(-2, 2, 1000)

mags, phases = [], []
for a in a_vals:
    A, B, C, D = saif_state_space(a, nyq=False)
    sys_linear = signal.StateSpace(A, B, C, D)
    _, mag, phase = signal.bode(sys_linear, w=w_bode)
    mags.append(mag)
    phases.append(phase)

bode, bode_axs = plt.subplots(nrows=2, ncols=1, sharex=True)

line_mag, = bode_axs[0].semilogx(w_bode, mags[0])
bode_axs[0].grid(True, which='both')
bode_axs[0].set_ylabel('Magnitude (dB)')
bode_axs[0].set_ylim(np.min(mags) - 5, np.max(mags) + 5)

line_phase, = bode_axs[1].semilogx(w_bode, phases[0])
bode_axs[1].grid(True, which='both')
bode_axs[1].set_ylabel('Phase (deg)')
bode_axs[1].set_xlabel('Frequency (rad/s)')
bode_axs[1].set_ylim(np.min(phases) - 10, np.max(phases) + 10)
bode_axs[1].set_xlim(w_bode[0], w_bode[-1])


def update_bode(frame):
    line_mag.set_ydata(mags[frame])
    line_phase.set_ydata(phases[frame])
    bode_axs[0].set_title(f'Closed Loop Bode Plot (a = {a_vals[frame]:.2f})')
    return line_mag, line_phase


ani_bode = FuncAnimation(bode, update_bode, frames=len(a_vals), interval=300, blit=False)
ani_bode.save('bode_sweep.gif', writer='pillow')  # Uncomment to export as GIF


poles_all = np.array([
    signal.StateSpace(*saif_state_space(a, nyq=False)).poles
    for a in a_vals
]) 

fig, ax = plt.subplots()

ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax.axvline(0, color='black', linewidth=0.8, linestyle='--')

trail, = ax.plot([], [], '.', color='tab:blue', alpha=0.35, markersize=5, label='Trajectory')
curr_poles, = ax.plot([], [], 'x', color='red', markersize=10, markeredgewidth=2, label='Current poles')
target_pole, = ax.plot([], [], 'x', color='blue', markersize=10, markeredgewidth=2, label='Target pole (-a)')

x_min = min(np.min(poles_all.real), -np.max(a_vals)) - 0.5
x_max = max(np.max(poles_all.real) + 0.5, 0.5)
y_lim = max(np.max(np.abs(poles_all.imag)) + 0.5, 1.0)

ax.set_xlim(x_min, x_max)
ax.set_ylim(-y_lim, y_lim)
ax.set_aspect('equal', adjustable='box')
ax.grid(True, linestyle=':', alpha=0.7)
ax.legend()


def update_poles(frame):
    a = a_vals[frame]
    p = poles_all[frame]
    p_hist = poles_all[:frame + 1]

    trail.set_data(p_hist.real.ravel(), p_hist.imag.ravel())
    curr_poles.set_data(p.real, p.imag)
    target_pole.set_data([-a], [0])
    ax.set_title(f'Closed-Loop Poles (a = {a:.2f})')
    return trail, curr_poles, target_pole


ani_poles = FuncAnimation(fig, update_poles, frames=len(a_vals), interval=300, blit=False)
ani_poles.save('poles_sweep.gif', writer='pillow')
plt.show()