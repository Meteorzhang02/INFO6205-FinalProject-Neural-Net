package com.mnist;

import org.junit.jupiter.api.Test;
import java.util.Random;
import static org.junit.jupiter.api.Assertions.*;

public class NeuralNetworkTest {

    @Test
    void testOutputSize() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10, 0L);
        double[] input = new double[784];
        double[] output = nn.forward(input);
        assertEquals(10, output.length);
    }

    @Test
    void testSoftmaxSumsToOne() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10, 1L);
        Random rng = new Random(42);
        double[] input = new double[784];
        for (int i = 0; i < 784; i++) input[i] = rng.nextDouble();
        double[] probs = nn.forward(input);
        double sum = 0;
        for (double p : probs) sum += p;
        assertEquals(1.0, sum, 1e-6);
    }

    @Test
    void testPredictInRange() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10, 2L);
        Random rng = new Random(99);
        for (int t = 0; t < 100; t++) {
            double[] input = new double[784];
            for (int i = 0; i < 784; i++) input[i] = rng.nextDouble();
            int pred = nn.predict(input);
            assertTrue(pred >= 0 && pred <= 9);
        }
    }

    @Test
    void testTrainingReducesLoss() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10, 3L);
        Random rng = new Random(7);
        double[] input = new double[784];
        for (int i = 0; i < 784; i++) input[i] = rng.nextDouble();
        int label = 5;

        // 训练前loss
        double[] before = nn.forward(input);
        double lossBefore = -Math.log(before[label] + 1e-10);

        for (int i = 0; i < 200; i++) nn.train(input, label, 0.01);

        // 训练后loss
        double[] after = nn.forward(input);
        double lossAfter = -Math.log(after[label] + 1e-10);

        assertTrue(lossAfter < lossBefore, "Loss should decrease after training");
    }

    @Test
    void testWeightDimensions() {
        NeuralNetwork nn = new NeuralNetwork(784, 128, 10, 4L);
        assertEquals(128, nn.getWeightsIH().length);
        assertEquals(784, nn.getWeightsIH()[0].length);
        assertEquals(10,  nn.getWeightsHO().length);
        assertEquals(128, nn.getWeightsHO()[0].length);
    }
}