package com.mnist;

import java.io.*;
import java.util.zip.GZIPInputStream;

public class MnistLoader {

    public static double[][] loadImages(String path) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new GZIPInputStream(new FileInputStream(path)))) {
            int magic  = dis.readInt(); // 2051
            int count  = dis.readInt();
            int rows   = dis.readInt(); // 28
            int cols   = dis.readInt(); // 28
            double[][] images = new double[count][rows * cols];
            for (int i = 0; i < count; i++)
                for (int j = 0; j < rows * cols; j++)
                    images[i][j] = (dis.readUnsignedByte()) / 255.0;
            return images;
        }
    }

    public static int[] loadLabels(String path) throws IOException {
        try (DataInputStream dis = new DataInputStream(
                new GZIPInputStream(new FileInputStream(path)))) {
            int magic = dis.readInt(); // 2049
            int count = dis.readInt();
            int[] labels = new int[count];
            for (int i = 0; i < count; i++)
                labels[i] = dis.readUnsignedByte();
            return labels;
        }
    }
}