from scipy import signal
import matplotlib.pyplot as plt
import numpy as np
from Model import closed_loop

H = closed_loop(gamma1=1.0, omega0=2.0, Kp=0.0, Ki=1.0)  # sAIF (Kf = 0)
t, y = signal.step(H, N=1000)
poles = H.poles
print("poles:", poles.imag)
print(f"final value: {y[-1]:.3f} (expect 1/Ks = 1)")

plt.figure()
plt.plot(t, y)
plt.grid()
plt.xlabel('Time (s)')
plt.ylabel('Output')
plt.title('Step Response')


rl_poles = []
rl_num_gains = 1000
rl_kps = np.linspace(0, 1000, rl_num_gains)
rl_kis = np.linspace(0, 4, rl_num_gains)
rl_kfs = np.linspace(0, 10, rl_num_gains)
for i in range(rl_num_gains):
    H = closed_loop(gamma1=1.0, omega0=1.5, Kp=0, Ki=rl_kis[i], Kf=0)
    rl_poles.append(H.poles)

plt.figure()

for i in range(len(rl_poles[0])):
    reals = []
    imags = []
    for j in range(len(rl_poles)):
        reals.append(rl_poles[j][i].real)
        imags.append(rl_poles[j][i].imag)
    sc = plt.scatter(reals, imags, c=rl_kis, cmap='viridis', marker='x', s=10,
                     vmin=rl_kis.min(), vmax=rl_kis.max())
plt.colorbar(sc, label='Ki')
plt.grid()
plt.xlabel('Real')
plt.ylabel('Imaginary')
plt.title('Root Locus')
# plt.show()


gamma = 1.0
theta = 1.0
mu0 = 5.0
mu1 = 1.5 * mu0
kappa_x = 1e-5
# pole location is a
a = 2.0

def saif_state_space(nyq=False):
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
        A_nyq = A[:]
        A_nyq[0, 2] = 0
        B_nyq = np.array([[1], [0], [0]])
        C_nyq = np.array([0, 0, -A_13])
        return A_nyq, B_nyq, C_nyq, D
    return A, B, C, D

A, B, C, D = saif_state_space()
rep_tf_num, rep_tf_den = signal.ss2tf(A, B, C, D)

A_nyq, B_nyq, C_nyq, D_nyq = saif_state_space(nyq=True)

nyq_ss = signal.StateSpace(A_nyq, B_nyq, C_nyq, D_nyq)
w_nyq, nyq = signal.freqresp(nyq_ss, w=np.logspace(-1, 2, 1000))

plt.figure()
plt.plot(nyq.real, nyq.imag, color='blue')
plt.plot(nyq.real, -nyq.imag, color='blue', label='_nolegend_')
plt.plot(-1 + 0.5*np.cos(np.linspace(0, 2*np.pi, 100)), 0.5*np.sin(np.linspace(0, 2*np.pi, 100)), color='red')
plt.axis('equal')
plt.xlim(-3, 1)
plt.ylim(-2, 2)
plt.grid()
plt.title('Nyquist Plot')
plt.legend(['Nyquist path', 'Keepout circle'])

sys_linear = signal.StateSpace(A, B, C, D)
print("Poles:", sys_linear.poles)

w_bode, mag, phase = signal.bode(sys_linear, w=np.logspace(-2, 2, 1000))

bode, bode_axs = plt.subplots(nrows=2, ncols=1)
bode_axs[0].semilogx(w_bode, mag)
bode_axs[0].grid()
bode_axs[0].set_ylabel('Magnitude')
bode_axs[0].set_xlabel('Frequency (rad/s)')
bode_axs[1].semilogx(w_bode, phase)
bode_axs[1].grid()
bode_axs[1].set_ylabel('Phase (deg)')
bode_axs[1].set_xlabel('Frequency (rad/s)')
bode_axs[0].set_title('Closed Loop Bode Plot')
plt.show()