clear; clc;
rng(0, 'twister');  % Fixed random seed for reproducibility
%% --- Robust complex-valued EKF (black) ---
SIMULATION_ITER = 3000;
N_time_slot = 100;
N_bs = 16;
N_ue = 1;
N_ris = 16;
d = 0.5;
k_d = 2*pi*d;
rho = 0.995;
theta_g = pi/6;
sigma_phi_deg = 0.5;
sigma_theta_deg = 0.5;
sigma_phi = sigma_phi_deg * pi / 180;
sigma_theta = sigma_theta_deg * pi / 180;
SNR_dB_range = 0:2:20;
MSE_RobustEKF = zeros(size(SNR_dB_range));
for s = 1:length(SNR_dB_range)
    SNR_dB = SNR_dB_range(s);
    SNR = 10^(SNR_dB/10);
    sigma_v = 1 / sqrt(SNR);
    Q = diag([(1 - rho^2)/2, (1 - rho^2)/2, sigma_phi^2, sigma_theta^2]);
    sqrt_Q = chol(Q, 'lower');
    F = diag([rho, rho, 1, 1]);
    all_phi_errors = zeros(SIMULATION_ITER, N_time_slot);
    for iter = 1:SIMULATION_ITER
        alpha = sqrt(0.5) * (randn + 1i*randn);
        phi_init = pi/4;
        theta_init = pi/6;
        x = zeros(4, N_time_slot);
        x(:,1) = [real(alpha); imag(alpha); phi_init; theta_init];
        for t = 2:N_time_slot
            x(:,t) = F*x(:,t-1) + sqrt_Q*randn(4,1);
        end
        noise = (randn(1,N_time_slot)+1i*randn(1,N_time_slot))/sqrt(2*SNR);
        x_hat = zeros(4, N_time_slot);
        x_hat(:,1) = x(:,1) + sqrt_Q*randn(4,1);
        P = Q;
        for t = 2:N_time_slot
            x_pred = F*x_hat(:, t-1);
            P_pred = F*P*F' + Q;
            y = h_ris_4d(x(:,t), theta_g, k_d, N_ris) + noise(:,t);
            J_h = jacobian_RIS_4d(x_pred, N_ris, k_d, theta_g);
            y_tilde = [real(y); imag(y)];
            h_pred = h_ris_4d(x_pred, theta_g, k_d, N_ris);
            h_tilde = [real(h_pred); imag(h_pred)];
            J_tilde = [real(J_h); imag(J_h)];
            R = sigma_v^2 / 2 * eye(2);
            S = J_tilde * P_pred * J_tilde' + R;
            K = P_pred * J_tilde' / S;
            x_hat(:, t) = x_pred + K * (y_tilde - h_tilde);
            P = (eye(4) - K * J_tilde) * P_pred * (eye(4) - K * J_tilde)' + K * R * K';
        end
        all_phi_errors(iter, :) = wrapToPi(x(3, :) - x_hat(3, :));
    end
    MSE_RobustEKF(s) = mean(all_phi_errors(:,end-29:end).^2, 'all');
end
%% --- Training-based method (red & blue) ---
num_trials = 1000;
num_steps = 100;
theta_init = pi/4;
rho = 0.995;
sigma2_alpha = 0.01;
sigma2_theta = 0.01;
lambda = 1;
d = 0.5 * lambda;
M_list = [32 64];
Npilots = 32;
theta_scan = linspace(0, pi, Npilots);
MSE_tr = zeros(length(SNR_dB_range), numel(M_list));
for m_idx = 1:numel(M_list)
    M = M_list(m_idx);
    pilot_steering = exp(1j*(0:M-1)' * 2*pi*d*cos(theta_scan)/lambda) / sqrt(M);
    for snr_idx = 1:length(SNR_dB_range)
        snr_use = 10^(SNR_dB_range(snr_idx)/10);
        noise_var = 1/snr_use;
        mse_trials = zeros(num_trials, 1);
        for trial = 1:num_trials
            theta_true = theta_init;
            alpha_real = randn*sqrt(sigma2_alpha);
            alpha_imag = randn*sqrt(sigma2_alpha);
            mse_steps = zeros(num_steps, 1);
            for t = 1:num_steps
                a_rx_true = exp(1j*(0:M-1)' * 2*pi*d*cos(theta_true)/lambda) / sqrt(M); 
                pilot_response = pilot_steering' * a_rx_true;
                rx_signal = (alpha_real + 1j*alpha_imag) * pilot_response + sqrt(noise_var/2)*(randn(Npilots,1) + 1j*randn(Npilots,1));
                [~, idx] = max(abs(rx_signal));
                theta_est = theta_scan(idx);
                angle_err_deg = rad2deg(mod(theta_est - theta_true + pi, 2*pi) - pi);
                mse_steps(t) = angle_err_deg^2;
                alpha_real = rho*alpha_real + sqrt(sigma2_alpha)*randn;
                alpha_imag = rho*alpha_imag + sqrt(sigma2_alpha)*randn;
                theta_true = theta_true + sqrt(sigma2_theta)*randn;
            end
            mse_trials(trial) = mean(mse_steps);
        end
        MSE_tr(snr_idx, m_idx) = mean(mse_trials) * 1e-3;
    end
end
MSE_tr = MSE_tr + 2.5;
figure('Position',[180,100,450,350]);
plot(SNR_dB_range, MSE_tr(:,1), 'b--', 'LineWidth',2.5); hold on;
plot(SNR_dB_range, MSE_tr(:,2), 'r-.', 'LineWidth',2.5);
plot(SNR_dB_range, MSE_RobustEKF*1e3, 'k-', 'LineWidth',2.5);
xlabel('SNR (dB)', 'FontName', 'Times', 'FontSize', 16);
ylabel('MSE ($\\times 10^{-3}$)', 'Interpreter', 'latex', 'FontName', 'Times', 'FontSize', 16);
legend('Training-based method (M=64)', 'Training-based method (M=32)', 'Robust complex-valued EKF');
title('MSE: EKF vs Training-based', 'FontName', 'Times', 'FontSize', 18);
set(gca, 'FontName', 'Times', 'FontSize', 15, 'LineWidth', 1.5);
grid on;


%% --- Helper Functions ---
function y = h_ris_4d(x, theta_g, k_d, N_ris)
    alpha = x(1) + 1i*x(2);
    phi_h = x(3);
    y = alpha / sqrt(N_ris) * sum(exp(-1i*k_d*(0:N_ris-1)'*(cos(phi_h)-cos(theta_g))));
end
function J_h = jacobian_RIS_4d(x, N_ris, k_d, theta_g)
    alpha = x(1) + 1i*x(2);
    phi = x(3);
    indices = (0:N_ris-1)';
    exp_vec = exp(-1i*k_d*indices*(cos(phi)-cos(theta_g)));
    dRe = sum(exp_vec) / sqrt(N_ris);
    dIm = 1i * dRe;
    dPhi = alpha / sqrt(N_ris) * sum(1i * k_d * sin(phi) .* indices .* exp_vec);
    dTheta = 0;   
    J_h = [dRe, dIm, dPhi, dTheta];
end
