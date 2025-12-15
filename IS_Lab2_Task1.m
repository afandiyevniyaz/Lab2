% IS-Lab2 Task 1: Multi-Layer Perceptron for Function Approximation
clear all;
clc;

% 1. Data Generation
x = 0.1:1/22:1;
d = (1 + 0.6 * sin(2 * pi * x / 0.7) + 0.3 * sin(2 * pi * x)) / 2;

% 2. Network Structure Initialization
% Hidden layer (6 neurons) - weights from input to each hidden neuron
w11_1 = randn; w21_1 = randn; w31_1 = randn;
w41_1 = randn; w51_1 = randn; w61_1 = randn;

% Biases for hidden layer (6 neurons)
b1_1 = randn; b2_1 = randn; b3_1 = randn;
b4_1 = randn; b5_1 = randn; b6_1 = randn;

% Output layer - weights from each hidden neuron to output
w11_2 = randn; w12_2 = randn; w13_2 = randn;
w14_2 = randn; w15_2 = randn; w16_2 = randn;
b1_2 = randn; % bias for output

eta = 0.1;

% 3. Training Algorithm (Backpropagation)
for j = 1:100000
    for i = 1:length(x)
        % feed-forward
        % Weighted sum for all 6 hidden neurons
        v1_1 = x(i)*w11_1+b1_1;
        v2_1 = x(i)*w21_1+b2_1;
        v3_1 = x(i)*w31_1+b3_1;
        v4_1 = x(i)*w41_1+b4_1;
        v5_1 = x(i)*w51_1+b5_1;
        v6_1 = x(i)*w61_1+b6_1;
        
        % Activation for all 6 hidden neurons
        y1_1 = tanh(v1_1);
        y2_1 = tanh(v2_1);
        y3_1 = tanh(v3_1);
        y4_1 = tanh(v4_1);
        y5_1 = tanh(v5_1);
        y6_1 = tanh(v6_1);
        
        % Output layer (sum of all hidden outputs × weights)
        v1_2 = y1_1*w11_2 + y2_1*w12_2 + y3_1*w13_2 + y4_1*w14_2 + y5_1*w15_2 + y6_1*w16_2 + b1_2;
        y = v1_2;
        
        % Backpropagation
        e = d(i) - y;
        delta1_2 = e;
        
        % Error gradient for all 6 hidden neurons
        delta1_1 = (1-(tanh(v1_1))^2)*delta1_2*w11_2;
        delta2_1 = (1-(tanh(v2_1))^2)*delta1_2*w12_2;
        delta3_1 = (1-(tanh(v3_1))^2)*delta1_2*w13_2;
        delta4_1 = (1-(tanh(v4_1))^2)*delta1_2*w14_2;
        delta5_1 = (1-(tanh(v5_1))^2)*delta1_2*w15_2;
        delta6_1 = (1-(tanh(v6_1))^2)*delta1_2*w16_2;
        
        % Update output layer weights
        w11_2 = w11_2 + eta*delta1_2*y1_1;
        w12_2 = w12_2 + eta*delta1_2*y2_1;
        w13_2 = w13_2 + eta*delta1_2*y3_1;
        w14_2 = w14_2 + eta*delta1_2*y4_1;
        w15_2 = w15_2 + eta*delta1_2*y5_1;
        w16_2 = w16_2 + eta*delta1_2*y6_1;
        b1_2 = b1_2 + eta*delta1_2;
        
        % Update hidden layer weights
        w11_1 = w11_1 + eta*delta1_1*x(i);
        w21_1 = w21_1 + eta*delta2_1*x(i);
        w31_1 = w31_1 + eta*delta3_1*x(i);
        w41_1 = w41_1 + eta*delta4_1*x(i);
        w51_1 = w51_1 + eta*delta5_1*x(i);
        w61_1 = w61_1 + eta*delta6_1*x(i);
        
        b1_1 = b1_1 + eta*delta1_1;
        b2_1 = b2_1 + eta*delta2_1;
        b3_1 = b3_1 + eta*delta3_1;
        b4_1 = b4_1 + eta*delta4_1;
        b5_1 = b5_1 + eta*delta5_1;
        b6_1 = b6_1 + eta*delta6_1;
    end
end

%% Testing the network
x_test = 0.1:1/220:1;
d_test = (1 + 0.6 * sin(2 * pi * x_test / 0.7) + 0.3 * sin(2 * pi * x_test)) / 2;

y_pred = zeros(size(x_test));
for i = 1:length(x_test)
    v1_1 = x_test(i)*w11_1+b1_1;
    v2_1 = x_test(i)*w21_1+b2_1;
    v3_1 = x_test(i)*w31_1+b3_1;
    v4_1 = x_test(i)*w41_1+b4_1;
    v5_1 = x_test(i)*w51_1+b5_1;
    v6_1 = x_test(i)*w61_1+b6_1;
    
    y1_1 = tanh(v1_1);
    y2_1 = tanh(v2_1);
    y3_1 = tanh(v3_1);
    y4_1 = tanh(v4_1);
    y5_1 = tanh(v5_1);
    y6_1 = tanh(v6_1);
    
    v1_2 = y1_1*w11_2 + y2_1*w12_2 + y3_1*w13_2 + y4_1*w14_2 + y5_1*w15_2 + y6_1*w16_2 + b1_2;
    y_pred(i) = v1_2;
end

figure(1);
plot(x_test, d_test, 'b-', x_test, y_pred, 'r-');
legend('Target (Desired)', 'Approximation (Output)');
title('MLP Function Approximation');
xlabel('x');
ylabel('y');
grid on;
