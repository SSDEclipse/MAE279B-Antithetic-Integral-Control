% Symbolic Derivation of Stationary Variance Var[X] for the sAIF Controller
% Requires MATLAB Symbolic Math Toolbox

clear; clc;

%% 1. Define Symbolic Variables & State Vector
syms X Z1 Z2 real
syms gamma theta eta mu sigma2 omega0 positive
syms X_bar Z1_bar Z2_bar positive
syms h(Z2) % General actuation repression function

Y = [X; Z1; Z2];

%% 2. Stoichiometry Matrix (S) and Propensity Vector (lambda)
S = [ 1, -1,  0,  0,  0;
    0,  0,  1,  0, -1;
    0,  0,  0,  1, -1 ];

lambda = [ h(Z2);
    gamma * X;
    mu;
    theta * X;
    eta * Z1 * Z2 ];

%% 3. Compute LNA Matrices A and W Symbolically
% Jacobian Matrix: A = S * (d_lambda / d_Y) evaluated at steady state
J_lambda = jacobian(lambda, Y);
A = subs(S * J_lambda, ...
    {X, Z1, Z2, diff(h(Z2), Z2)}, ...
    {X_bar, Z1_bar, Z2_bar, -sigma2});

% Steady-state reaction flux balance:
% h(Z2_bar) = gamma * X_bar, and mu = eta * Z1_bar * Z2_bar = theta * X_bar
lambda_ss = [ gamma * X_bar;
    gamma * X_bar;
    theta * X_bar;
    theta * X_bar;
    theta * X_bar ];

% Noise Diffusion Matrix: W = S * diag(lambda_ss) * S^T
W = S * diag(lambda_ss) * S.';

disp('--- Jacobian Matrix A ---');
pretty(A);

disp('--- Noise Diffusion Matrix W ---');
pretty(W);

%% 4. Set Up Symmetric Covariance Matrix Sigma & Lyapunov Equation
syms s11 s12 s13 s22 s23 s33 real

Sigma = [ s11, s12, s13;
    s12, s22, s23;
    s13, s23, s33 ];

% Continuous-time Algebraic Lyapunov Equation: A*Sigma + Sigma*A^T + W = 0
Lyap_Matrix = A * Sigma + Sigma * A.' + W;

% Extract the 6 unique upper-triangular scalar equations
eqns = [ Lyap_Matrix(1,1) == 0;
    Lyap_Matrix(1,2) == 0;
    Lyap_Matrix(1,3) == 0;
    Lyap_Matrix(2,2) == 0;
    Lyap_Matrix(2,3) == 0;
    Lyap_Matrix(3,3) == 0 ];

%% 5. Solve the Linear System for All 6 Covariance Terms
vars = [s11, s12, s13, s22, s23, s33];
sol = solve(eqns, vars);

Var_X_raw = simplify(sol.s11);
disp('--- Raw Symbolic Solution for Var[X] (Sigma_11) ---');
pretty(Var_X_raw);

%% 6. Substitute Cutoff Frequency omega_0 = eta * (Z1_bar + Z2_bar)
% Eliminate Z1_bar using Z1_bar = (omega_0 / eta) - Z2_bar
Var_X_omega0 = simplify(subs(Var_X_raw, Z1_bar, (omega0 / eta) - Z2_bar));

% Verify exact equivalence with the paper's factored expression
Var_X_paper = X_bar * (1 + (sigma2*theta*(sigma2 - omega0) + eta*Z2_bar*sigma2*(omega0 + gamma + theta)) / ...
    ((gamma + omega0)*(gamma*omega0 + sigma2*theta) - eta*Z2_bar*sigma2*theta));

check_diff = simplify(Var_X_omega0 - Var_X_paper);
fprintf('\nVerification check (Var_X_solved - Var_X_paper): %s\n', char(check_diff));

%% 7. Convert to CV^2 in Terms of Control Gains (Kp, Ki)
syms Kp Ki positive
% Recall: sigma2 * theta = Kp * omega0, and eta * Z2_bar * sigma2 = Ki * omega0
CV2_raw = Var_X_paper / X_bar^2;
CV2_gains = subs(CV2_raw, {sigma2, eta}, {Kp * omega0 / theta, Ki * omega0 / (Z2_bar * sigma2)});
CV2_gains = simplify(subs(CV2_gains, sigma2, Kp * omega0 / theta));

disp('--- Final CV^2 in Terms of Kp and Ki ---');
pretty(CV2_gains);