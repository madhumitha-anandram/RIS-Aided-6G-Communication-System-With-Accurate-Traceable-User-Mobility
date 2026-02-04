clear; clc;
%% 1. Simulation parameters
SIMULATION_ITER = 3000;
N_time_slot = 100;
N_bs = 16;
N_ris = 16;
N_ue = 1;
d = 0.5;
k_d = 2*pi*d;
SNR = 10^(0/10);
sigma_v = 1/sqrt(SNR);
theta_g = pi/6;
rho = 0.995;
sigma_phi_vec = [0.5*pi/180, 0.25*pi/180]; % in radians
sigma_theta_h = 0.5*pi/180;                % or set as desired for AoA

MSE_phi_h_RIS = zeros(2, N_time_slot);
MSE_phi_h_NoRIS = zeros(2, N_time_slot);

for si = 1:2
    sigma_phi_h = sigma_phi_vec(si);
    % 4-state process noise covariance
    Q = diag([(1-rho^2)/2, (1-rho^2)/2, sigma_phi_h^2, sigma_theta_h^2]);
    sqrt_Q = sqrt(Q);
    F = diag([rho, rho, 1, 1]); % 4x4 state transition

    err_phi_h_RIS = zeros(SIMULATION_ITER, N_time_slot);
    err_phi_h_NoRIS = zeros(SIMULATION_ITER, N_time_slot);

    for iter = 1:SIMULATION_ITER
        alpha = sqrt(1/2)*(randn + 1i*randn);
        phi_init = pi/4;
        theta_init = pi/6;

        % 4-state initialization
        x = zeros(4, N_time_slot);
        x(:,1) = [real(alpha); imag(alpha); phi_init; theta_init];

        for t = 2:N_time_slot
            x(:,t) = F*x(:,t-1) + sqrt_Q*randn(4,1); % 4x4 propagation
        end

        noise = sqrt(1/2)*(randn(N_ue,N_time_slot) + 1i*randn(N_ue,N_time_slot)) / sqrt(SNR);

        % --- RIS EKF ---
        x_hat_EKF = zeros(size(x));
        x_hat_EKF(:,1) = x(:,1) + sqrt_Q*randn(4,1); % 4 states
        P_k = Q;
        for t = 2:N_time_slot
            x_hat_k = F*x_hat_EKF(:,t-1);
            y = h_ris_4(x(:,t), theta_g, k_d, N_ris); % strictly 4-param
            J_h = Jacobian_h_4(N_ris, k_d, x_hat_k, theta_g); % strictly 4-param
            y_tilde = [real(y); imag(y)];
            J_h_tilde = [real(J_h); imag(J_h)];

            h_est = h_ris_4(x_hat_k, theta_g, k_d, N_ris);
            h_tilde = [real(h_est); imag(h_est)];
            R = sigma_v^2 / 2 * eye(2*N_ue);
            S = J_h_tilde*P_k*J_h_tilde' + R;
            K = P_k*J_h_tilde'/S;

            x_hat_EKF(:,t) = x_hat_k + K*(y_tilde - h_tilde);
            P_k = (eye(4) - K*J_h_tilde)*P_k*(eye(4) - K*J_h_tilde)' + K*R*K';
        end
        err_phi_h_RIS(iter,:) = wrapToPi(x(3,:) - x_hat_EKF(3,:)); % 3rd entry is phi_h

        % --- No RIS EKF ---
        x_hat_EKF_noRIS = zeros(size(x));
        x_hat_EKF_noRIS(:,1) = x(:,1) + sqrt_Q*randn(4,1);
        P_k = Q;
        for t = 2:N_time_slot
            x_hat_k = F*x_hat_EKF_noRIS(:,t-1);
            y = h_noris_4(x(:,t), theta_g, k_d); % strictly 4-param
            J_h = Jacobian_h_NoRIS_4(k_d, x_hat_k, theta_g); % strictly 4-param
            y_tilde = [real(y); imag(y)];
            J_h_tilde = [real(J_h); imag(J_h)];

            h_est = h_noris_4(x_hat_k, theta_g, k_d);
            h_tilde = [real(h_est); imag(h_est)];
            R = sigma_v^2 / 2 * eye(2*N_ue);
            S = J_h_tilde*P_k*J_h_tilde' + R;
            K = P_k*J_h_tilde'/S;

            x_hat_EKF_noRIS(:,t) = x_hat_k + K*(y_tilde - h_tilde);
            P_k = (eye(4) - K*J_h_tilde)*P_k*(eye(4) - K*J_h_tilde)' + K*R*K';
        end
        err_phi_h_NoRIS(iter,:) = wrapToPi(x(3,:) - x_hat_EKF_noRIS(3,:));
    end

    MSE_phi_h_RIS(si,:) = mean(err_phi_h_RIS.^2, 1);
    MSE_phi_h_NoRIS(si,:) = mean(err_phi_h_NoRIS.^2, 1);
end
%% Plotting
time = 1:N_time_slot;
figure; hold on;
plot(time, MSE_phi_h_RIS(1,:), 'b', 'LineWidth',1.5)
plot(time, MSE_phi_h_NoRIS(1,:), 'r', 'LineWidth',1.5)
plot(time, MSE_phi_h_RIS(2,:), 'b--', 'LineWidth',1.5)
plot(time, MSE_phi_h_NoRIS(2,:), 'r--', 'LineWidth',1.5)
xlabel('Time index', 'FontName', 'Times')
ylabel('$\mathbf{E}[|\hat{\phi}-\phi|^2]$', 'Interpreter', 'latex')
legend({'RIS, $\sigma_\phi^2=(0.5^\circ)^2$', 'No RIS, $\sigma_\phi^2=(0.5^\circ)^2$', ...
    'RIS, $\sigma_\phi^2=(0.25^\circ)^2$', 'No RIS, $\sigma_\phi^2=(0.25^\circ)^2$'}, ...
    'Interpreter','latex', 'Location', 'northwest', 'FontSize',14)
set(gca,'FontName','Times','FontSize',14,'LineWidth',1.5)
ylim([0 0.008])
grid on; hold off

%% --- Helper Functions ---
function y = h_ris_4(x, theta_g, k_d, N_ris)
    % x is 4x1: [Re(alpha); Im(alpha); phi_h; theta_h]
    alpha = x(1) + 1i*x(2);
    phi_h = x(3);
    y = alpha / sqrt(N_ris) * sum(exp(-1i*k_d*(0:N_ris-1)'*(cos(phi_h) - cos(theta_g))));
end

function y = h_noris_4(x, theta_g, k_d)
    alpha = x(1) + 1i*x(2);
    phi_h = x(3);
    y = alpha * exp(-1i*k_d*(cos(phi_h) - cos(theta_g)));
end

function J_h = Jacobian_h_4(N_ris, k_d, x, theta_g)
    alpha = x(1) + 1i*x(2);
    phi_h = x(3);
    theta_h = x(4);

    exp_vec = exp(-1i*k_d*(0:N_ris-1)'*(cos(phi_h) - cos(theta_g)));

    dRe = sum(exp_vec) / sqrt(N_ris);
    dIm = 1i * sum(exp_vec) / sqrt(N_ris);

    % Partial w.r.t phi_h (matches formulas with summation)
    dPhi = alpha / sqrt(N_ris) * sum(1i * k_d * sin(phi_h) * (0:N_ris-1)' .* exp_vec);

    % Partial w.r.t theta_h (if required by output formulas)
    % If your measurement function does not depend on theta_h, dTheta = 0.
    dTheta = 0;

    J_h = [dRe, dIm, dPhi, dTheta];
end

function J_h = Jacobian_h_NoRIS_4(k_d, x, theta_g)
    alpha = x(1) + 1i*x(2);
    phi_h = x(3);
    theta_h = x(4);

    e = exp(-1i*k_d*(cos(phi_h) - cos(theta_g)));
    dRe = e;
    dIm = 1i*e;
    dPhi = alpha * 1i * k_d * sin(phi_h) * e;
    dTheta = 0; % If measurement does not depend on theta_h

    J_h = [dRe, dIm, dPhi, dTheta];
end
