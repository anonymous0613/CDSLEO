function Y = rbf_predict(model, X)
% RBF_PREDICT  Predict the output of a Gaussian RBF network.
%
%   Y = rbf_predict(model, X) evaluates the model returned by rbf_train.
%
%   Inputs:
%     model - struct from rbf_train (fields: w1, b1, w2, b2)
%     X     - R×M matrix, M input vectors (each column = one sample)
%
%   Output:
%     Y     - S×M matrix, M output vectors
%
%   Forward pass (same math as newrbe simulation):
%     a1 = radbas( dist(w1, X) .* (b1 * ones(1,M)) )
%     Y  = w2 * a1 + b2
%
%   Speed note: radbas(dist(·).*b1) → exp(-d2*b^2), skipping sqrt.

    w1 = model.w1;  % Q×R    (centres)
    b1 = model.b1;  % Q×1    (RBF biases)
    w2 = model.w2;  % S×Q    (linear weights)
    b2 = model.b2;  % S×1    (linear bias)

    M = size(X, 2);         % number of test points

    % ---- RBF layer activations (optimized, mathematically identical) ----
    % Original: a1 = radbas( dist(w1, X) .* (b1 * ones(1,M)) )
    %   a1(k,j) = exp( -(||centre_k - X_j|| * b_k)^2 )
    %           = exp( -||centre_k - X_j||^2  * b_k^2 )
    %
    % Squared-distance via expansion:
    %   ||w1(k,:)' - X(:,j)||^2 = ||w1(k,:)||^2 + ||X(:,j)||^2 - 2*w1(k,:)*X(:,j)
    w1_sqnorm = sum(w1 .* w1, 2);                          % Q×1
    X_sqnorm  = sum(X  .* X,  1);                          % 1×M

    sq_dist = bsxfun(@plus, w1_sqnorm, X_sqnorm) - 2 * (w1 * X);  % Q×M
    sq_dist = max(sq_dist, 0);                             % clip tiny negatives

    % a1 = exp( -sq_dist .* (b1.^2 * ones(1,M)) )
    a1 = exp(-sq_dist .* (b1.^2 * ones(1, M)));            % Q×M

    % ---- Linear output layer ----
    Y = w2 * a1 + b2;                                      % S×M
end
