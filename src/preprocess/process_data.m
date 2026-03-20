% Process transmissive profiles for the public dataset.
% Reads CSV files from transmissive_profile/ in each data_public subfolder,
% reconstructs P_all per frequency, solves two quadratic programs (for real
% and imaginary parts), and saves recovered images to Recovered_Real/ and
% Recovered_Imaginary/.
clc;
clear all;

%% Define parameters
numx = 61;
numy = 61;

coord_x = (-floor(numx/2):1:floor(numx/2))/(numx-1);
coord_y = (-floor(numy/2):1:floor(numy/2))/(numy-1);

num_rays = 121;
num_rot = 72;

num_vrays = 121;
single_ray_threshold = 1/num_vrays;

vrays = (-floor(num_vrays/2):1:floor(num_vrays/2))/(num_vrays-1);

num_vrays_per_ray = 29;

rays = (-floor(num_rays/2):1:floor(num_rays/2))/(num_rays-1);

num_rot = 72;
rots = 0.05 : 2*pi/num_rot : 2*pi-2*pi/num_rot+0.05;

N_k = num_vrays_per_ray;

%% Calculate Rv, Rx, pRx
disp('Computing Rv...');
Rv = calculateRv(num_rot, num_rays, numx, numy, single_ray_threshold, num_vrays, rots, coord_x, coord_y, rays, vrays, num_vrays_per_ray);
disp('Computing Rx...');
Rx = calculateRx(num_rot, num_rays, numx, numy, single_ray_threshold, num_vrays, rots, coord_x, coord_y, rays, vrays, num_vrays_per_ray);
disp('Computing pRx (this may take a while)...');
pRx = pinv(full(Rx));
disp('Matrices computed.');

%% QP setup (computed once, reused for every file)
options = optimoptions('quadprog', 'Display', 'off', 'TolFun', 1e-12);

lambda_real = 100;
H_real = 2 * (Rv' * Rv) + lambda_real * eye(size(Rv' * Rv));

lambda_imag = 1000;
H_imag = 2 * (Rv' * Rv) + lambda_imag * eye(size(Rv' * Rv));

n_vars = size(Rv, 2);
A_qp = zeros(1, n_vars);
b_qp = 0;
lb_qp = zeros(n_vars, 1);

%% Iterate through data_public folders
data_root = './dataset/data_public';
folders = dir(data_root);

total_time = 0;
total_files = 0;
total_freq_solves = 0;

tic_total = tic;

for k = 1:length(folders)
    folder_name = folders(k).name;
    folder_path = fullfile(data_root, folder_name);

    if ~folders(k).isdir || strcmp(folder_name, '.') || strcmp(folder_name, '..')
        continue;
    end

    tp_path = fullfile(folder_path, 'transmissive_profile');
    if ~isfolder(tp_path)
        continue;
    end

    rec_real_path = fullfile(folder_path, 'Recovered_Real');
    rec_imag_path = fullfile(folder_path, 'Recovered_Imaginary');
    if isfolder(rec_real_path)
        delete(fullfile(rec_real_path, '*'));
    else
        mkdir(rec_real_path);
    end
    if isfolder(rec_imag_path)
        delete(fullfile(rec_imag_path, '*'));
    else
        mkdir(rec_imag_path);
    end

    csv_files = dir(fullfile(tp_path, '*.csv'));
    disp(['Processing folder: ', folder_name, ' (', num2str(length(csv_files)), ' CSV files)']);

    for f_idx = 1:length(csv_files)
        csv_name = csv_files(f_idx).name;
        [~, csv_base, ~] = fileparts(csv_name);

        T = readtable(fullfile(tp_path, csv_name));
        unique_freqs = unique(T.freq_GHz);

        total_files = total_files + 1;

        for fi = 1:length(unique_freqs)
            tic_solve = tic;

            freq_val = unique_freqs(fi);
            rows = T(T.freq_GHz == freq_val, :);

            P_amp = 10.^(rows.P_amp_dB / 20);
            P_angle = rows.P_angle_deg * pi / 180;
            P_all = P_amp .* exp(1j * P_angle);

            C = pRx * P_all;
            K = -log(abs(C));
            L = -angle(C);

            f_real = -2 * (Rv' * K);
            [X_rec, ~, ~, ~] = quadprog(H_real, f_real, A_qp, b_qp, [], [], lb_qp, [], [], options);

            f_imag = -2 * (Rv' * L);
            [Y_rec, ~, ~, ~] = quadprog(H_imag, f_imag, A_qp, b_qp, [], [], lb_qp, [], [], options);

            img_name = sprintf('%s_freq%d.png', csv_base, fi);
            X_img = reshape(X_rec ./ max(X_rec), numy, numx);
            Y_img = reshape(Y_rec ./ max(Y_rec), numy, numx);

            imwrite(X_img, fullfile(rec_real_path, img_name), 'png');
            imwrite(Y_img, fullfile(rec_imag_path, img_name), 'png');

            solve_time = toc(tic_solve);
            total_time = total_time + solve_time;
            total_freq_solves = total_freq_solves + 1;
        end

        if mod(f_idx, 10) == 0
            avg_so_far = total_time / total_freq_solves;
            disp(['  Processed ', num2str(f_idx), '/', num2str(length(csv_files)), ...
                  ' files | avg ', sprintf('%.2f', avg_so_far), ' s per (file, freq)']);
        end
    end
end

wall_time = toc(tic_total);
avg_time_per_solve = total_time / total_freq_solves;

disp('=== Processing Statistics ===');
disp(['Total wall time:              ', sprintf('%.2f', wall_time), ' s']);
disp(['Total QP solve time:          ', sprintf('%.2f', total_time), ' s']);
disp(['Total files processed:        ', num2str(total_files)]);
disp(['Total (file x freq) solves:   ', num2str(total_freq_solves)]);
disp(['Avg time per (file, freq):    ', sprintf('%.4f', avg_time_per_solve), ' s']);

stats = table(wall_time, total_time, total_files, total_freq_solves, avg_time_per_solve, ...
    'VariableNames', {'wall_time_s', 'qp_solve_time_s', 'num_files', 'num_freq_solves', 'avg_time_per_solve_s'});
writetable(stats, fullfile(data_root, 'processing_stats.csv'));
disp(['Statistics saved to ', fullfile(data_root, 'processing_stats.csv')]);

disp('All recovered images generated.');


%% Helper functions
function Rv = calculateRv(num_rot, num_rays, numx, numy, single_ray_threshold, num_vrays, rots, coord_x, coord_y, rays, vrays, num_vrays_per_ray)
    Rv = zeros(num_rot*num_vrays, numx*numy);
    for rot_idx = 1:num_rot
        t = rots(rot_idx);
        for vray = 1:num_vrays
            ray_hits = siddons_algorithm(vrays(vray)*[cos(t), sin(t)], t, numx, numy).*numx/sqrt(2);
            Rv((rot_idx-1)*num_vrays + vray,:) = reshape(ray_hits, 1, []);
        end
    end
end

function Rx = calculateRx(num_rot, num_rays, numx, numy, single_ray_threshold, num_vrays, rots, coord_x, coord_y, rays, vrays, num_vrays_per_ray)
    Rx = zeros(num_rot*num_rays, num_rot*num_vrays);
    Nk = num_vrays_per_ray;
    for rot_idx = 1:num_rot
        for r = 1:num_rays
            idx_ray = (rot_idx-1)*num_rays + r;
            idx_vray = (rot_idx-1)*num_vrays;
            starting_idx = max(floor(r*num_vrays/num_rays)-floor(Nk/2), 1);
            ending_idx = min(floor(r*num_vrays/num_rays)+floor(Nk/2), num_vrays);
            Rx(idx_ray, idx_vray+starting_idx : idx_vray+ending_idx) = 1;
        end
    end
end
