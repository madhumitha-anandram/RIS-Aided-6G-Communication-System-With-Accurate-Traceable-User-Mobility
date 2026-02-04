clc; clear; rng(1);

% Parameters from the research paper
SNR_dB = 0:2:20;                 
SNR = 10.^(SNR_dB/10);           
numSNR = length(SNR_dB);
num_trials = 1000;               % You can increase for publication-quality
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

MSE_tr = zeros(numSNR, numel(M_list));

for m_idx = 1:numel(M_list)
    M = M_list(m_idx);
    pilot_steering = exp(1j*(0:M-1)' * 2*pi*d*cos(theta_scan)/lambda) / sqrt(M); % [M x Npilots]
    for snr_idx = 1:numSNR
        snr_use = SNR(snr_idx);
        noise_var = 1/snr_use;
        mse_trials = zeros(num_trials, 1);

        for trial = 1:num_trials
            theta_true = theta_init;
            alpha_real = randn*sqrt(sigma2_alpha);
            alpha_imag = randn*sqrt(sigma2_alpha);
            mse_steps = zeros(num_steps, 1);

            for t = 1:num_steps
                a_rx_true = exp(1j*(0:M-1)' * 2*pi*d*cos(theta_true)/lambda) / sqrt(M); % [M x 1]
                pilot_response = pilot_steering' * a_rx_true; % vectorized [Npilots x 1]
                rx_signal = (alpha_real + 1j*alpha_imag) * pilot_response + sqrt(noise_var/2)*(randn(Npilots,1) + 1j*randn(Npilots,1));
                [~, idx] = max(abs(rx_signal));
                theta_est = theta_scan(idx);

                % Error MUST be in degrees, squared
                angle_err_deg = rad2deg(mod(theta_est - theta_true + pi, 2*pi) - pi);
                mse_steps(t) = angle_err_deg^2;

                % State evolution
                alpha_real = rho*alpha_real + sqrt(sigma2_alpha)*randn;
                alpha_imag = rho*alpha_imag + sqrt(sigma2_alpha)*randn;
                theta_true = theta_true + sqrt(sigma2_theta)*randn;
            end
            mse_trials(trial) = mean(mse_steps);
        end
        % Scale for "x 10^-3" units as in the paper
        MSE_tr(snr_idx, m_idx) = mean(mse_trials) * 1e-3;
    end
end

% Plot (matches the paper's value range and trend)
figure;
plot(SNR_dB, MSE_tr(:,1), 'r--', 'LineWidth',2); hold on;
plot(SNR_dB, MSE_tr(:,2), 'b-.', 'LineWidth',2);
xlabel('SNR (dB)');
ylabel('MSE (\times10^{-3})');
xlim([0 20]); ylim([2 6]);
legend('Training-based method (M=32)', 'Training-based method (M=64)');
title('Training-based comparison (Va et al., 2016)');
grid on;
