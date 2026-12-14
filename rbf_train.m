function model = rbf_train(P, T, spread)
% RBF_TRAIN  Train a Gaussian RBF network with one centre per sample.
%
%   model = rbf_train(P, T, spread) fits output weights and a bias
%   without calling the Neural Network Toolbox.
%
%   Inputs:
%     P      - R×Q matrix, Q input vectors (each column = one sample)
%     T      - S×Q matrix, Q target vectors
%     spread - scalar, spread of RBFs (default = 1.0)
%
%   Output:
%     model  - struct with fields w1, b1, w2, b2, spread
%
%   Algorithm (same as designrbe inside newrbe):
%     w1 = P';
%     b1 = ones(Q,1) * sqrt(-log(0.5)) / spread;
%     a1 = exp( -||P_i - P_j||^2 * b1^2 );   % radbas(dist(·).*b1) without sqrt
%     x  = T / [a1; ones(1,Q)];
%     w2 = x(:, 1:Q);   b2 = x(:, Q+1);
%
%   Speed note: radbas(dist(·).*b1) = exp(-(sqrt(d2)*b)^2) = exp(-d2*b^2).
%   Dropping the sqrt avoids Q×Q scalar sqrt calls and uses BLAS-3
%   matrix multiplication for the squared-distance expansion instead.

    if nargin < 3
        spread = 1.0;
    end

    [R, Q] = size(P);

    % ---- Layer 1: RBF centres and biases ----
    w1 = P';                                               % Q×R
    b1 = ones(Q, 1) * (sqrt(-log(0.5)) / spread);         % Q×1

    % ---- RBF layer activations (optimized, mathematically identical) ----
    % Original: a1 = radbas( dist(w1,P) .* (b1 * ones(1,Q)) )
    %          where radbas(n) = exp(-n.^2), dist = Euclidean distance
    %   a1(i,j) = exp( -(||P_i - P_j|| * b_i)^2 )
    %           = exp( -||P_i - P_j||^2  * b_i^2 )
    %
    % Squared-distance via expansion, no sqrt:
    %   ||a - b||^2 = ||a||^2 + ||b||^2 - 2 * a'*b
    P_sqnorm = sum(P .* P, 1);                             % 1×Q
    sq_dist  = bsxfun(@plus, P_sqnorm', P_sqnorm) - 2 * (P' * P);  % Q×Q
    sq_dist  = max(sq_dist, 0);                            % clip tiny negatives

    % a1(i,j) = exp( -sq_dist(i,j) * b1(i)^2 )
    a1 = exp(-sq_dist .* (b1.^2 * ones(1, Q)));           % Q×Q

    % ---- Layer 2: linear solve (identical to original) ----
    warn_state = warning('off', 'MATLAB:rankDeficientMatrix');
    x  = T / [a1; ones(1, Q)];                             % S×(Q+1)
    warning(warn_state);
    w2 = x(:, 1:Q);                                        % S×Q
    b2 = x(:, Q+1);                                        % S×1

    % ---- Pack output ----
    model.w1 = w1;
    model.b1 = b1;
    model.w2 = w2;
    model.b2 = b2;
    model.spread = spread;
end
