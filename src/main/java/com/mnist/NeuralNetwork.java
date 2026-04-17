package com.mnist;

import java.util.Random;

public class NeuralNetwork {

    // 网络结构：784 -> 128 -> 10
    private final int inputSize;
    private final int hiddenSize;
    private final int outputSize;

    // 权重和偏置
    private double[][] weightsIH; // input -> hidden
    private double[]   biasH;
    private double[][] weightsHO; // hidden -> output
    private double[]   biasO;

    private final Random random;

    public NeuralNetwork(int inputSize, int hiddenSize, int outputSize, long seed) {
        this.inputSize  = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.random     = new Random(seed);
        initWeights();
    }

    // Xavier初始化
    private void initWeights() {
        weightsIH = new double[hiddenSize][inputSize];
        biasH     = new double[hiddenSize];
        weightsHO = new double[outputSize][hiddenSize];
        biasO     = new double[outputSize];

        double scaleIH = Math.sqrt(2.0 / inputSize);
        double scaleHO = Math.sqrt(2.0 / hiddenSize);

        for (int i = 0; i < hiddenSize; i++)
            for (int j = 0; j < inputSize; j++)
                weightsIH[i][j] = random.nextGaussian() * scaleIH;

        for (int i = 0; i < outputSize; i++)
            for (int j = 0; j < hiddenSize; j++)
                weightsHO[i][j] = random.nextGaussian() * scaleHO;
    }

    // ReLU激活函数
    public double relu(double x) { return Math.max(0, x); }
    public double reluDerivative(double x) { return x > 0 ? 1.0 : 0.0; }

    // Softmax
    public double[] softmax(double[] z) {
        double max = Double.NEGATIVE_INFINITY;
        for (double v : z) if (v > max) max = v;
        double sum = 0;
        double[] out = new double[z.length];
        for (int i = 0; i < z.length; i++) {
            out[i] = Math.exp(z[i] - max);
            sum += out[i];
        }
        for (int i = 0; i < z.length; i++) out[i] /= sum;
        return out;
    }

    // 前向传播，返回输出概率
    public double[] forward(double[] input) {
        // Hidden layer
        double[] hiddenZ = new double[hiddenSize];
        for (int i = 0; i < hiddenSize; i++) {
            hiddenZ[i] = biasH[i];
            for (int j = 0; j < inputSize; j++)
                hiddenZ[i] += weightsIH[i][j] * input[j];
        }
        double[] hiddenA = new double[hiddenSize];
        for (int i = 0; i < hiddenSize; i++)
            hiddenA[i] = relu(hiddenZ[i]);

        // Output layer
        double[] outputZ = new double[outputSize];
        for (int i = 0; i < outputSize; i++) {
            outputZ[i] = biasO[i];
            for (int j = 0; j < hiddenSize; j++)
                outputZ[i] += weightsHO[i][j] * hiddenA[j];
        }
        return softmax(outputZ);
    }

    // 预测类别
    public int predict(double[] input) {
        double[] probs = forward(input);
        int best = 0;
        for (int i = 1; i < probs.length; i++)
            if (probs[i] > probs[best]) best = i;
        return best;
    }

    // 反向传播训练（单样本SGD）
    public void train(double[] input, int label, double lr) {
        // --- 前向 ---
        double[] hiddenZ = new double[hiddenSize];
        for (int i = 0; i < hiddenSize; i++) {
            hiddenZ[i] = biasH[i];
            for (int j = 0; j < inputSize; j++)
                hiddenZ[i] += weightsIH[i][j] * input[j];
        }
        double[] hiddenA = new double[hiddenSize];
        for (int i = 0; i < hiddenSize; i++)
            hiddenA[i] = relu(hiddenZ[i]);

        double[] outputZ = new double[outputSize];
        for (int i = 0; i < outputSize; i++) {
            outputZ[i] = biasO[i];
            for (int j = 0; j < hiddenSize; j++)
                outputZ[i] += weightsHO[i][j] * hiddenA[j];
        }
        double[] outputA = softmax(outputZ);

        // --- 输出层误差 (softmax + cross-entropy) ---
        double[] deltaO = new double[outputSize];
        for (int i = 0; i < outputSize; i++)
            deltaO[i] = outputA[i] - (i == label ? 1.0 : 0.0);

        // --- 隐藏层误差 ---
        double[] deltaH = new double[hiddenSize];
        for (int j = 0; j < hiddenSize; j++) {
            double err = 0;
            for (int i = 0; i < outputSize; i++)
                err += deltaO[i] * weightsHO[i][j];
            deltaH[j] = err * reluDerivative(hiddenZ[j]);
        }

        // --- 更新权重 ---
        for (int i = 0; i < outputSize; i++) {
            biasO[i] -= lr * deltaO[i];
            for (int j = 0; j < hiddenSize; j++)
                weightsHO[i][j] -= lr * deltaO[i] * hiddenA[j];
        }
        for (int i = 0; i < hiddenSize; i++) {
            biasH[i] -= lr * deltaH[i];
            for (int j = 0; j < inputSize; j++)
                weightsIH[i][j] -= lr * deltaH[i] * input[j];
        }
    }

    // 供测试访问
    public double[][] getWeightsIH() { return weightsIH; }
    public double[][] getWeightsHO() { return weightsHO; }
    public int getHiddenSize()       { return hiddenSize; }
    public int getInputSize()        { return inputSize; }
    public int getOutputSize()       { return outputSize; }
}