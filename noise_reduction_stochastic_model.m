% Visualizes the direct effect of Proportional Gain (Kp) and Integral Gain (Ki)
% on stochastic noise reduction (CV^2 / CV_open_loop^2) from Equation 64.

clear; clc; close all;

%% 1. Fixed System Parameters
gamma   = 0.1;   % Output degradation rate
theta   = 1.0;   % Sensing rate constant
omega_0 = 2.0;   % Effective filter cutoff frequency

%% 2. Create 2D Grid of Control Gains (Kp and Ki)
Kp_vals = linspace(0.01, 2.0, 300);
Ki_vals = linspace(0.0,  1.5, 300);
[Kp, Ki] = meshgrid(Kp_vals, Ki_vals);

%% 3. Calculate Relative Noise Ratio: CV^2 / CV_open_loop^2 (Equation 64)
% Note: Since CV_open_loop^2 = 1 / E[X], dividing by it isolates the bracketed term!
num = Kp .* omega_0 .* (Kp ./ theta - 1) + Ki .* (omega_0 + gamma + theta);
den = (gamma + omega_0) .* (gamma + Kp) - theta .* Ki;

Noise_Ratio = 1 + (num ./ den);

% Mask out unstable regions (Routh-Hurwitz stability requires den > 0)
Noise_Ratio(den <= 0.05) = NaN;
% Cap extreme noise amplification near instability boundary for clean coloring
Noise_Ratio(Noise_Ratio > 2.5) = 2.5;

%% 4. Plot 2D Design Space Heatmap
figure();
hold on;

% Filled contour plot of relative noise
contourf(Kp, Ki, Noise_Ratio, 40, 'LineStyle', 'none');

% Diverging colormap: Blue = Noise Reduction (<1), White = Neutral (1), Red = Amplification (>1)
n = 128;
blue_to_white = [linspace(0.15, 1, n)', linspace(0.45, 1, n)', linspace(0.85, 1, n)'];
white_to_red  = [linspace(1, 0.85, n)', linspace(1, 0.20, n)', linspace(1, 0.20, n)'];
colormap([blue_to_white; white_to_red]);
clim([0.5, 1.5]);

cb = colorbar;
cb.Label.String = 'Relative Noise:  CV^2_{sAIF} / CV^2_{Open Loop}';
cb.Label.FontSize = 11;
cb.Label.FontWeight = 'bold';

xlabel('Proportional Gain  K_P', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Integral Gain  K_I', 'FontSize', 12, 'FontWeight', 'bold');
title('sAIF Noise Reduction Design Space (K_P vs. K_I)', 'FontSize', 13);
xlim([0, 2.0]);
ylim([0, 1.2]);
grid on;
box on;
hold off;