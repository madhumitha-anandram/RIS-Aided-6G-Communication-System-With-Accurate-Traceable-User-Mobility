% Parameters
Nslot = 100;         % Number of time slots
MC = 1000;           % Monte Carlo runs
Nmin_RIS = 8;        % Minimum RIS elements
Nmax_RIS = 32;       % Maximum RIS elements
Nstep_RIS = 2;       % Step for RIS elements
N_BS = 16;           % Number of BS antennas
N_UE = 1;            % Number of UE antennas
phi0_deg = 45;       % Initial AoD in deg
phi0 = deg2rad(phi0_deg);
rho = 0.995;         % Correlation coefficient
sigma_phi_vals = [0.4, 0.6, 0.8, 1.0];  % Standard deviation (not squared!)
SNR_dB_vals = [-10, 0, 10, 20, 30];     % SNRs (dB)
dRIS = 0.5;          % RIS element spacing
lambda = 1;          % Normalized wavelength
rng(42);             % For reproducibility

N_ris_grid = zeros(numel(sigma_phi_vals), numel(SNR_dB_vals));
for idx_phi = 1:numel(sigma_phi_vals)
    sigma_phi = sigma_phi_vals(idx_phi);
    sigma2_phi = sigma_phi^2;
    for idx_snr = 1:numel(SNR_dB_vals)
        SNR_dB = SNR_dB_vals(idx_snr);
        SNR = 10.^(SNR_dB/10);
        sigma2_w = 1 / SNR;
        N_RIS_candidate = Nmin_RIS:Nstep_RIS:Nmax_RIS;
        mse_over_ris = zeros(1, numel(N_RIS_candidate));
        for r_idx = 1:numel(N_RIS_candidate)
            N_RIS = N_RIS_candidate(r_idx);
            mse_runs = zeros(1, MC);
            for mc = 1:MC
                phi_true = zeros(1, Nslot);
                phi_hat = zeros(1, Nslot);
                phi_true(1) = phi0;
                phi_hat(1) = phi0 + sigma_phi * randn; % Initial estimate
                P = sigma2_phi;
                for n = 2:Nslot
                    phi_true(n) = rho*phi_true(n-1) + sqrt(1-rho^2)*sigma_phi*randn;
                    s = 1;
                    theta_elem = zeros(1, N_RIS);
                    for l = 1:N_RIS
                        theta_elem(l) = (2*pi/lambda)*dRIS*(l - 1)*(cos(phi_true(n))-cos(phi0));
                    end
                    RIS_phase = exp(1j * theta_elem);
                    y = sum(RIS_phase) * s / sqrt(N_RIS) + sqrt(sigma2_w)*randn + 1j*sqrt(sigma2_w)*randn;
                    measured_phi = phi_hat(n-1) + angle(y);
                    K = P / (P + sigma2_w);
                    phi_hat(n) = phi_hat(n-1) + K * (measured_phi - phi_hat(n-1));
                    P = (1-K)*P + sigma2_phi;
                end
                mse_runs(mc) = mean((phi_hat - phi_true).^2);
            end
            mse_over_ris(r_idx) = mean(mse_runs);
        end
        [~, min_idx] = min(mse_over_ris);
        N_ris_grid(idx_phi, idx_snr) = N_RIS_candidate(min_idx);
    end
end

% Create mesh for plotting, SNR runs left-right, sigma_phi runs front-back
[X, Y] = meshgrid(SNR_dB_vals, sigma_phi_vals);

figure;
surf(X, Y, N_ris_grid, ...
    'FaceColor', 'flat', ...
    'EdgeColor', 'k', ...
    'LineWidth', 2);
xlabel('SNR (dB)', 'FontSize', 15, 'FontWeight', 'bold');
ylabel('\sigma_\phi', 'FontSize', 15, 'FontWeight', 'bold');
zlabel('N_{RIS}^{opt}', 'FontSize', 15, 'FontWeight', 'bold');
title('Optimal number of RIS elements vs \sigma_\phi and SNR', 'FontSize', 16, 'FontWeight', 'bold');
set(gca, 'FontSize', 13, 'LineWidth', 2, 'Box', 'on');
set(gca, 'XTick', SNR_dB_vals);
set(gca, 'YTick', sigma_phi_vals);
xlim([min(SNR_dB_vals) max(SNR_dB_vals)]);
ylim([min(sigma_phi_vals) max(sigma_phi_vals)]);
zlim([10 32]);
view([37 25]);
grid on;
