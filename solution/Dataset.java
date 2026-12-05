import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * A list of 5x5 floor-marker images and their true labels. (Given. You don't need to change this file.)
 *
 * Each image is a double[25], read row by row: index = row * 5 + col.
 * A 1 means the pixel is on (painted), and a 0 means it is off.
 */
public class Dataset {
    private final List<double[]> images = new ArrayList<>();
    private final List<Integer> labels = new ArrayList<>();

    public static Dataset load(Path file) throws IOException {
        Dataset d = new Dataset();
        for (String line : Files.readAllLines(file)) {
            line = line.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            String[] parts = line.split("\\s+");
            double[] img = new double[parts[1].length()];
            for (int i = 0; i < img.length; i++) {
                img[i] = parts[1].charAt(i) == '1' ? 1 : 0;
            }
            d.images.add(img);
            d.labels.add(Integer.parseInt(parts[0]));
        }
        return d;
    }

    public int size() {
        return images.size();
    }

    public double[] image(int i) {
        return images.get(i).clone();
    }

    public int label(int i) {
        return labels.get(i);
    }
}
