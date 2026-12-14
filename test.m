clear all
global initial_flag

countterm = 10;
initial_flag = 0;
dim = 1000;
MaxFEs = 10000;
populationsize_num = 100;
phi = 0.4;
timeOfRun = 5;
funNum = 3;
FunRunNum = [1,2,3];
max_archive_size_num = 500;

warning('off', 'all');

itear=0;

record_set_size = 20;
record_FV_set = linspace(0, MaxFEs, record_set_size);
record = 5e5 * (1:countterm);
final_result = zeros(1, countterm);

output = 'output_surrogate_2013/';
if ~exist(output, 'dir')
    mkdir(output);
end
file_name = strcat(output, 'Fitness_result_for_function_');

for mas_idx = 1:length(max_archive_size_num)
    for ps_idx = 1:length(populationsize_num)
        populationsize = populationsize_num(ps_idx);
        max_archive_size= max_archive_size_num(mas_idx);

        for k = 1:funNum
            fprintf('Function %d starts running!\n', FunRunNum(k));
            filename_record = strcat('./output_surrogate_2013_1/function_', num2str(FunRunNum(k)), '_', num2str(populationsize),'_', num2str(max_archive_size), '_', num2str(dim), '.txt');
            fid = fopen(filename_record, 'w');
            if fid == -1
                error('Cannot open file');
            end

            record_set = zeros(timeOfRun, record_set_size);

            for t = 1:timeOfRun
                disp(['Run ', num2str(t), ' starts']);
                fprintf(fid, 'Run %d\n', t);

                FEs = 0;
                initial_flag = 0;

                position = zeros(populationsize, dim);
                velocity = zeros(populationsize, dim);
                results = zeros(1, populationsize);
                predicted_winner = zeros(1, populationsize);
                predicted_loser = zeros(1, populationsize);
                gbest = zeros(1, dim);
                database = struct('position', [], 'fitness', []);

                [xmax, xmin] = getXBounds(FunRunNum(k));

                % Initialize the population by Latin hypercube sampling.
                position = lhsdesign(populationsize, dim) * (xmax - xmin) + xmin;
                for i = 1:populationsize
                    results(i) = benchmark_func(position(i,:)', FunRunNum(k));
                    FEs = FEs + 1;
                    database.position = [database.position; position(i,:)];
                    database.fitness = [database.fitness; results(i)];
                    if i == 1 || results(i) < final_val
                        final_val = results(i);
                        gbest = position(i, :);
                    end
                end

                % Split the database into winners and losers by random pairwise competition.
                db_size = size(database.position, 1);
                winner_data = [];
                winner_fitness = [];
                loser_data = [];
                loser_fitness = [];
                rand_idx = randperm(db_size);
                remaining_pos = database.position(rand_idx, :);
                remaining_fit = database.fitness(rand_idx);

                for i = 1:2:db_size-1
                    if i+1 <= db_size
                        pos1 = remaining_pos(i, :);
                        fit1 = remaining_fit(i);
                        pos2 = remaining_pos(i+1, :);
                        fit2 = remaining_fit(i+1);
                        if fit1 < fit2
                            winner_data = [winner_data; pos1];
                            winner_fitness = [winner_fitness; fit1];
                            loser_data = [loser_data; pos2];
                            loser_fitness = [loser_fitness; fit2];
                        else
                            winner_data = [winner_data; pos2];
                            winner_fitness = [winner_fitness; fit2];
                            loser_data = [loser_data; pos1];
                            loser_fitness = [loser_fitness; fit1];
                        end
                    end
                end

                if mod(db_size, 2) == 1
                    last_pos = remaining_pos(end, :);
                    last_fit = remaining_fit(end);
                    avg_fit = mean(database.fitness);
                    if last_fit < avg_fit
                        winner_data = [winner_data; last_pos];
                        winner_fitness = [winner_fitness; last_fit];
                    else
                        loser_data = [loser_data; last_pos];
                        loser_fitness = [loser_fitness; last_fit];
                    end
                end

                winner_data_sq = sum(winner_data.^2, 2);
                ghxd_winner = real(sqrt(winner_data_sq + winner_data_sq' - 2 * winner_data * winner_data'));
                spr_winner = max(ghxd_winner(:)) / (dim * size(winner_data, 1))^(1/dim);
                if spr_winner < 1
                    spr_winner = 1;
                end

                loser_data_sq = sum(loser_data.^2, 2);
                ghxd_loser = real(sqrt(loser_data_sq + loser_data_sq' - 2 * loser_data * loser_data'));
                spr_loser = max(ghxd_loser(:)) / (dim * size(loser_data, 1))^(1/dim);
                if spr_loser < 1
                    spr_loser = 1;
                end

                winner_model = rbf_train(winner_data', winner_fitness', spr_winner);
                loser_model = rbf_train(loser_data', loser_fitness', spr_loser);

                winner_model_Fun = @(x) rbf_predict(winner_model, x')';
                loser_model_Fun = @(x) rbf_predict(loser_model, x')';

                predicted_winner = winner_model_Fun(position);
                predicted_loser = loser_model_Fun(position);

                final_val = min(results);
                disp(['Best fitness: ', num2str(final_val), ', Evaluations: ', num2str(FEs)]);
                count_record = 1;
                N = 0;
                final_val_prev = final_val;
                last_output_FEs = -1;
                itear = 0;

                while FEs <= MaxFEs
                    predicted_winner = winner_model_Fun(position);
                    predicted_loser = loser_model_Fun(position);

                    for i = 1:populationsize
                        exemplar1 = randi([1, populationsize]);
                        while exemplar1 == i
                            exemplar1 = randi([1, populationsize]);
                        end
                        exemplar2 = randi([1, populationsize]);
                        while exemplar2 == i || exemplar2 == exemplar1
                            exemplar2 = randi([1, populationsize]);
                        end

                        % Both exemplars must qualify under the same surrogate.
                        winner_condition = predicted_winner(exemplar1) <= predicted_winner(i) && predicted_winner(exemplar2) <= predicted_winner(i);
                        loser_condition = predicted_loser(exemplar1) <= predicted_loser(i) && predicted_loser(exemplar2) <= predicted_loser(i);

                        if winner_condition || loser_condition
                            % If both models qualify, use the winner predictions.
                            if winner_condition
                                pred_i = predicted_winner(i);
                                pred_e1 = predicted_winner(exemplar1);
                                pred_e2 = predicted_winner(exemplar2);
                            else
                                pred_i = predicted_loser(i);
                                pred_e1 = predicted_loser(exemplar1);
                                pred_e2 = predicted_loser(exemplar2);
                            end

                            if pred_e2 < pred_e1
                                temp = exemplar2;
                                exemplar2 = exemplar1;
                                exemplar1 = temp;
                                temp_pred = pred_e2;
                                pred_e2 = pred_e1;
                                pred_e1 = temp_pred;
                            end

                            phi = 0.5 - 0.2 * exp(-(pred_i - pred_e2 + 1e-50) / (pred_i - pred_e1 + 1e-50));
                            for j = 1:dim
                                velocity(i,j) = rand() * velocity(i,j) + rand() * (position(exemplar1,j) - position(i,j)) + phi * rand() * (position(exemplar2,j) - position(i,j));
                                position(i,j) = position(i,j) + velocity(i,j);
                                if position(i,j) < xmin
                                    position(i,j) = xmin;
                                end
                                if position(i,j) > xmax
                                    position(i,j) = xmax;
                                end
                            end
                           
                        end
                    end
                    itear = itear + 1;

                    if itear >= 20
                        N = 1;
                        final_val_prev = final_val;
                    end

                    if N == 1
                        predicted_winner = winner_model_Fun(position);
                        predicted_loser = loser_model_Fun(position);
                        [~, sorted_winner_idx] = sort(predicted_winner);

                        % Evaluate only the best candidate predicted by the winner model.
                        best_winner_idx = sorted_winner_idx(1);
                        candidate = position(best_winner_idx, :);
                        
                        candidate_fitness = benchmark_func(candidate', FunRunNum(k));
                        
                        if candidate_fitness < final_val
                            final_val = candidate_fitness;
                            gbest = candidate;
                        end
                        FEs = FEs + 1;

                        % Once the database is full, replace the worst sample only on improvement.
                        if size(database.position, 1) < max_archive_size
                            database.position = [database.position; candidate];
                            database.fitness = [database.fitness; candidate_fitness];
                        else
                            [worst_fit, worst_idx] = max(database.fitness);
                            if candidate_fitness < worst_fit
                                database.position(worst_idx, :) = candidate;
                                database.fitness(worst_idx) = candidate_fitness;
                            end
                        end
                        
                        disp(['Best fitness: ', num2str(final_val), ', Evaluations: ', num2str(FEs)]);

                        % Repeat the competition and retrain both RBF models.
                        db_size = size(database.position, 1);
                        winner_data = [];
                        winner_fitness = [];
                        loser_data = [];
                        loser_fitness = [];
                        rand_idx = randperm(db_size);
                        remaining_pos = database.position(rand_idx, :);
                        remaining_fit = database.fitness(rand_idx);

                        for i = 1:2:db_size-1
                            if i+1 <= db_size
                                pos1 = remaining_pos(i, :);
                                fit1 = remaining_fit(i);
                                pos2 = remaining_pos(i+1, :);
                                fit2 = remaining_fit(i+1);
                                if fit1 < fit2
                                    winner_data = [winner_data; pos1];
                                    winner_fitness = [winner_fitness; fit1];
                                    loser_data = [loser_data; pos2];
                                    loser_fitness = [loser_fitness; fit2];
                                else
                                    winner_data = [winner_data; pos2];
                                    winner_fitness = [winner_fitness; fit2];
                                    loser_data = [loser_data; pos1];
                                    loser_fitness = [loser_fitness; fit1];
                                end
                            end
                        end

                        if mod(db_size, 2) == 1
                            last_pos = remaining_pos(end, :);
                            last_fit = remaining_fit(end);
                            avg_fit = mean(database.fitness);
                            if last_fit < avg_fit
                                winner_data = [winner_data; last_pos];
                                winner_fitness = [winner_fitness; last_fit];
                            else
                                loser_data = [loser_data; last_pos];
                                loser_fitness = [loser_fitness; last_fit];
                            end
                        end

                        winner_data_sq = sum(winner_data.^2, 2);
                        ghxd_winner = real(sqrt(winner_data_sq + winner_data_sq' - 2 * winner_data * winner_data'));
                        spr_winner = max(ghxd_winner(:)) / (dim * size(winner_data, 1))^(1/dim);
                        if spr_winner < 1
                            spr_winner = 1;
                        end

                        loser_data_sq = sum(loser_data.^2, 2);
                        ghxd_loser = real(sqrt(loser_data_sq + loser_data_sq' - 2 * loser_data * loser_data'));
                        spr_loser = max(ghxd_loser(:)) / (dim * size(loser_data, 1))^(1/dim);
                        if spr_loser < 1
                            spr_loser = 1;
                        end

                        winner_model = rbf_train(winner_data', winner_fitness', spr_winner);
                        loser_model = rbf_train(loser_data', loser_fitness', spr_loser);

                        winner_model_Fun = @(x) rbf_predict(winner_model, x')';
                        loser_model_Fun = @(x) rbf_predict(loser_model, x')';

                        % Restart from the best truly evaluated samples with zero velocity.
                        [~, db_sorted_idx] = sort(database.fitness, 'ascend');
                        position = database.position(db_sorted_idx(1:populationsize), :);  % top populationsize
                        velocity = zeros(populationsize, dim);
                        itear = 0;
                        N=0;
                    end

                    if FEs >= record_FV_set(count_record) && count_record < record_set_size
                        record_set(t, count_record) = final_val;
                        count_record = count_record + 1;
                    end

                    if mod(FEs, 1000) == 0 && FEs ~= last_output_FEs
                        fprintf(fid, 'FEs: %d, Fitness: %.4e\n', FEs, final_val);
                        disp(['FEs: ', num2str(FEs), ' Fitness: ', num2str(final_val)]);
                        last_output_FEs = FEs;
                    end
                end

                record_set(t, end) = final_val;
                fprintf(fid, '\n');
            end

            fclose(fid);

            clear position velocity results predicted_winner predicted_loser database gbest
            clear winner_model loser_model
        end
    end
end