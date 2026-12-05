import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * The robot's marker-reading network.
 *
 * <pre>
 *   25 pixels  --(W1, b1, ReLU)-->  8 hidden neurons  --(W2, b2)-->  4 scores
 *                                                                   GO STOP TURN UNLOAD
 * </pre>
 *
 * The weights were trained ahead of time and live in data/model.txt.
 * You never change the weights. You only read them and watch what happens inside.
 */
public class Network {
    public static final String[] CLASSES = {"GO", "STOP", "TURN", "UNLOAD"};

    public final int inputs;
    public final int hidden;
    public final int outputs;

    /** w1[j][i] = how much hidden neuron j cares about pixel i. */
    public final double[][] w1;
    /** b1[j] = hidden neuron j's starting value before any pixels are added. */
    public final double[] b1;
    /** w2[k][j] = how much hidden neuron j pushes the score for class k. */
    public final double[][] w2;
    /** b2[k] = class k's starting score. */
    public final double[] b2;

    private final boolean[] ablated;
    private double[] lastHidden;

    private Network(int inputs, int hidden, int outputs) {
        this.inputs = inputs;
        this.hidden = hidden;
        this.outputs = outputs;
        w1 = new double[hidden][inputs];
        b1 = new double[hidden];
        w2 = new double[outputs][hidden];
        b2 = new double[outputs];
        ablated = new boolean[hidden];
        lastHidden = new double[hidden];
    }

    /** Reads the network from a model.txt file. (Given.) */
    public static Network load(Path file) throws IOException {
        List<Double> nums = new ArrayList<>();
        for (String line : Files.readAllLines(file)) {
            line = line.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            for (String tok : line.split("\\s+")) {
                nums.add(Double.parseDouble(tok));
            }
        }
        int pos = 0;
        Network net = new Network(nums.get(pos++).intValue(), nums.get(pos++).intValue(), nums.get(pos++).intValue());
        for (int j = 0; j < net.hidden; j++) {
            for (int i = 0; i < net.inputs; i++) {
                net.w1[j][i] = nums.get(pos++);
            }
        }
        for (int j = 0; j < net.hidden; j++) {
            net.b1[j] = nums.get(pos++);
        }
        for (int k = 0; k < net.outputs; k++) {
            for (int j = 0; j < net.hidden; j++) {
                net.w2[k][j] = nums.get(pos++);
            }
        }
        for (int k = 0; k < net.outputs; k++) {
            net.b2[k] = nums.get(pos++);
        }
        return net;
    }

    /**
     * TODO 1a: compute the 8 hidden neuron activations for one image.
     *
     * For each hidden neuron j:
     *   1. start with b1[j]
     *   2. add w1[j][i] * pixels[i] for every pixel i (all 25 of them)
     *   3. apply ReLU: if the total is negative, the neuron outputs 0; otherwise it outputs the total
     *
     * @param pixels 25 values, each 0 (off) or 1 (on), row by row
     * @return an array of length {@code hidden} holding each neuron's activation
     */
    public double[] computeHidden(double[] pixels) {
        // SOLUTION-BEGIN
        double[] h = new double[hidden];
        for (int j = 0; j < hidden; j++) {
            double total = b1[j];
            for (int i = 0; i < inputs; i++) {
                total += w1[j][i] * pixels[i];
            }
            h[j] = Math.max(0, total);
        }
        return h;
        // SOLUTION-END: return new double[hidden]; // replace this line
    }

    /**
     * TODO 1b: turn the hidden activations into one score per class.
     *
     * For each class k: start with b2[k], then add w2[k][j] * h[j] for every hidden neuron j.
     * No ReLU here. Scores can be negative. The biggest score wins.
     *
     * @param h the hidden activations from computeHidden
     * @return an array of length {@code outputs} (4) with a score for GO, STOP, TURN, UNLOAD
     */
    public double[] computeScores(double[] h) {
        // SOLUTION-BEGIN
        double[] scores = new double[outputs];
        for (int k = 0; k < outputs; k++) {
            double total = b2[k];
            for (int j = 0; j < hidden; j++) {
                total += w2[k][j] * h[j];
            }
            scores[k] = total;
        }
        return scores;
        // SOLUTION-END: return new double[outputs]; // replace this line
    }

    /**
     * Runs the whole network on one image. (Given.)
     *
     * This is where "ablation" happens: any neuron you have switched off with
     * {@link #ablate(int)} is forced to 0 before the scores are computed.
     * It also records the hidden activations so you can look at them afterwards
     * with {@link #lastHidden()}. Researchers call a spot like this a "hook".
     */
    public double[] forward(double[] pixels) {
        double[] h = computeHidden(pixels);
        for (int j = 0; j < hidden; j++) {
            if (ablated[j]) {
                h[j] = 0;
            }
        }
        lastHidden = h.clone();
        return computeScores(h);
    }

    /** Returns the index of the class with the highest score. (Given.) */
    public int predict(double[] pixels) {
        double[] scores = forward(pixels);
        int best = 0;
        for (int k = 1; k < scores.length; k++) {
            if (scores[k] > scores[best]) {
                best = k;
            }
        }
        return best;
    }

    /** The hidden activations from the most recent call to forward or predict. (Given.) */
    public double[] lastHidden() {
        return lastHidden.clone();
    }

    /** Switch hidden neuron j off: from now on it always outputs 0. (Given.) */
    public void ablate(int j) {
        ablated[j] = true;
    }

    /** Switch hidden neuron j back on. (Given.) */
    public void restore(int j) {
        ablated[j] = false;
    }

    /** Is hidden neuron j currently switched off? (Given.) */
    public boolean isAblated(int j) {
        return ablated[j];
    }
}
