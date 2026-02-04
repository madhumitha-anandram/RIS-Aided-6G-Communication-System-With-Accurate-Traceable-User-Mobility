clear; clc;

%% Simulation Parameters
SIMULATION_ITER = 500;    % Increase for smoother results
N_time_slot = 100;
N_bs = 16;
N_ue = 1;
d = 0.5;
k_d = 2*pi*d;
theta_g = pi/6;
rho = 0.995;
SNR_dB = 0;   % As in paper Fig. 3
SNR = 10^(SNR_dB/10);
sigma_v = 1/sqrt(SNR);
sigma_phi_deg = 0.6;   % You can set as in your main results
sigma_phi = sigma_phi_deg * pi / 180;

N_RIS_range = 8:1:64;       % Sweep over RIS elements for X axis
MSE_matrix = zeros(N_time_slot, length(N_RIS_range)); % Will be [Time x NW_RIS]

%% Main Loop: For each RIS element number
for k = 1:length(N_RIS_range)
    N_ris = N_RIS_range(k);
    fprintf('Processing N_RIS = %d (%d/%d)\n', N_ris, k, length(N_RIS_range));

    Q = diag([(1-rho^2)/2, (1-rho^2)/2, sigma_phi^2]);
    sqrt_Q = chol(Q, 'lower');
    F = diag([rho, rho, 1]);
    ris_vec_f = @(x) exp(1i*k_d*x.*(0:N_ris-1))';
    ris_vec_fixed = ris_vec_f(0.3); % Fixed phase for measurement vector

    % Channel and Jacobian functions
    h_ris = @(x) (x(1) + 1i*x(2))/sqrt(N_ris) * sum(ris_vec_fixed .* exp(-1i*k_d*(0:N_ris-1)'*(cos(x(3))-cos(theta_g))));
    % You may also use your own Jacobian code
    % as in your previous scripts

    all_phi_errors = zeros(SIMULATION_ITER, N_time_slot);

    for iter = 1:SIMULATION_ITER
        % True state trajectory
        alpha = sqrt(0.5) * (randn + 1i*randn);
        phi_init = pi/4 + 0.1 * randn;
        x = zeros(3, N_time_slot);
        x(:,1) = [real(alpha); imag(alpha); phi_init];
        for t = 2:N_time_slot
            x(:,t) = F * x(:,t-1) + sqrt_Q * randn(3,1);
        end
        noise = sqrt(0.5)*(randn(1,N_time_slot) + 1i*randn(1,N_time_slot))/sqrt(SNR);

        % EKF Initialization
        x_hat = zeros(3, N_time_slot);
        x_hat(:,1) = x(:,1) + sqrt_Q * randn(3,1);
        P = Q;

        for t = 2:N_time_slot
            x_pred = F * x_hat(:, t-1);
            P_pred = F * P * F' + Q;
            y = h_ris(x(:,t)) + noise(:,t);

            % Jacobian for current x_pred
            J_h = jacobian_RIS(x_pred, N_ris, ris_vec_fixed, k_d, theta_g);

            y_tilde = [real(y); imag(y)];
            h_pred = h_ris(x_pred);
            h_tilde = [real(h_pred); imag(h_pred)];
            J_tilde = [real(J_h); imag(J_h)];
            R = sigma_v^2 / 2 * eye(2);

            S = J_tilde * P_pred * J_tilde' + R;
            K = P_pred * J_tilde' / S;

            x_hat(:, t) = x_pred + K * (y_tilde - h_tilde);
            P = (eye(3) - K * J_tilde) * P_pred * (eye(3) - K * J_tilde)' + K * R * K';
        end

        all_phi_errors(iter, :) = wrapToPi(x(3, :) - x_hat(3, :));
    end

    % Fill in the average MSE versus time for this N_RIS
    MSE_matrix(:, k) = mean(all_phi_errors.^2, 1)';
end

%% Plot MSE Heatmap

figure('Position', [120, 130, 710, 520]);
imagesc(N_RIS_range, 1:N_time_slot, MSE_matrix);
axis xy;
xlabel('N_{RIS}', 'FontName', 'Times', 'FontSize', 16);
ylabel('Time slot', 'FontName', 'Times', 'FontSize', 16);
title('MSE of AoD vs. Time Slot and N_{RIS} at SNR = 0 dB', 'FontName', 'Times', 'FontSize', 16);
set(gca, 'FontName', 'Times', 'FontSize', 14, 'LineWidth', 1.5);
colormap(jet);
c = colorbar;
c.Label.String = 'MSE';
c.Label.FontName = 'Times';
c.Label.FontSize = 14;

%% Jacobian for RIS channel (same as your own code)

function J_h = jacobian_RIS(x, N_ris, ris_vec, k_d, theta_g)
    alpha = x(1) + 1i*x(2);
    phi = x(3);
    indices = (0:N_ris-1)';
    exp_vec = exp(-1i*k_d*indices*(cos(phi)-cos(theta_g)));
    dRe = sum(ris_vec .* exp_vec) / sqrt(N_ris);
    dIm = 1i * dRe;
    dPhi = alpha / sqrt(N_ris) * sum(1i * k_d * sin(phi) .* indices .* ris_vec .* exp_vec);
    J_h = [dRe, dIm, dPhi];
end

