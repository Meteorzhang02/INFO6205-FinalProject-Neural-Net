package com.mnist;

public class Main {
    public static void main(String[] args) throws Exception {
        // 修改为你的实际路径
        String basePath = "src/main/resources/";
        double[][] trainImages = MnistLoader.loadImages(basePath + "train-images-idx3-ubyte.gz");
        int[]      trainLabels = MnistLoader.loadLabels(basePath + "train-labels-idx1-ubyte.gz");
        double[][] testImages  = MnistLoader.loadImages(basePath + "t10k-images-idx3-ubyte.gz");
        int[]      testLabels  = MnistLoader.loadLabels(basePath + "t10k-labels-idx1-ubyte.gz");

        NeuralNetwork nn = new NeuralNetwork(784, 128, 10, 42L);

        // 训练 5 个 epoch
        double lr = 0.01;
        for (int epoch = 1; epoch <= 5; epoch++) {
            for (int i = 0; i < trainImages.length; i++)
                nn.train(trainImages[i], trainLabels[i], lr);
            System.out.println("Epoch " + epoch + " done.");
        }

        // 评估 + 混淆矩阵
        int[][] confusion = new int[10][10];
        int correct = 0;
        for (int i = 0; i < testImages.length; i++) {
            int pred = nn.predict(testImages[i]);
            confusion[testLabels[i]][pred]++;
            if (pred == testLabels[i]) correct++;
        }

        System.out.printf("Test Accuracy: %.2f%%%n", 100.0 * correct / testImages.length);

        System.out.println("\nConfusion Matrix (row=actual, col=predicted):");
        System.out.print("   ");
        for (int i = 0; i < 10; i++) System.out.printf("%5d", i);
        System.out.println();
        for (int i = 0; i < 10; i++) {
            System.out.printf("%2d ", i);
            for (int j = 0; j < 10; j++)
                System.out.printf("%5d", confusion[i][j]);
            System.out.println();
        }
    }
}