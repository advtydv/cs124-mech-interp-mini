/**
 * The interpretability tools you build in this lab.
 *
 * Each TODO is short (roughly 5 to 15 lines). Lab.java calls these methods and
 * prints the results; StudentCheck.java tests them.
 */
public class Experiments {

    /** Fraction of images in the dataset the network labels correctly. (Given: read it as an example.) */
    public static double accuracy(Network net, Dataset data) {
        int correct = 0;
        for (int i = 0; i < data.size(); i++) {
            if (net.predict(data.image(i)) == data.label(i)) {
                correct++;
            }
        }
        return (double) correct / data.size();
    }

    /** Accuracy split up by true class: result[k] = accuracy on images whose label is k. (Given.) */
    public static double[] accuracyByClass(Network net, Dataset data) {
        int[] correct = new int[Network.CLASSES.length];
        int[] total = new int[Network.CLASSES.length];
        for (int i = 0; i < data.size(); i++) {
            int y = data.label(i);
            total[y]++;
            if (net.predict(data.image(i)) == y) {
                correct[y]++;
            }
        }
        double[] result = new double[correct.length];
        for (int k = 0; k < result.length; k++) {
            result[k] = total[k] == 0 ? 0 : (double) correct[k] / total[k];
        }
        return result;
    }

    /** Fraction of images where hidden neuron j has an activation above 0. (Given.) */
    public static double firingRate(Network net, Dataset data, int neuron) {
        int fired = 0;
        for (int i = 0; i < data.size(); i++) {
            net.forward(data.image(i));
            if (net.lastHidden()[neuron] > 0) {
                fired++;
            }
        }
        return (double) fired / data.size();
    }

    /**
     * TODO 2: find the k images that make one neuron fire the hardest.
     *
     * For every image i in the dataset, run net.forward(data.image(i)), then read
     * net.lastHidden()[neuron]. Return the indices of the k images with the LARGEST
     * activation, biggest first. If two images tie, the one with the smaller index comes first.
     *
     * Researchers call these "max-activating examples". They are the quickest way
     * to guess what a neuron is looking for.
     *
     * Hint: a simple approach is to store all the activations in an array, then pick the
     * largest one k times, remembering which indices you have already used.
     */
    public static int[] topActivating(Network net, Dataset data, int neuron, int k) {
        // SOLUTION-BEGIN
        double[] act = new double[data.size()];
        for (int i = 0; i < data.size(); i++) {
            net.forward(data.image(i));
            act[i] = net.lastHidden()[neuron];
        }
        boolean[] used = new boolean[data.size()];
        int[] top = new int[k];
        for (int t = 0; t < k; t++) {
            int best = -1;
            for (int i = 0; i < act.length; i++) {
                if (!used[i] && (best == -1 || act[i] > act[best])) {
                    best = i;
                }
            }
            used[best] = true;
            top[t] = best;
        }
        return top;
        // SOLUTION-END: return new int[k]; // replace this line
    }

    /**
     * TODO 3: measure accuracy with one neuron switched off.
     *
     * Switch the neuron off with net.ablate(neuron), measure accuracy(net, data),
     * switch it back on with net.restore(neuron), and return the accuracy you measured.
     *
     * Don't forget to restore it! Otherwise every later experiment silently runs on a
     * broken network. (StudentCheck tests for this.)
     */
    public static double accuracyWithAblation(Network net, Dataset data, int neuron) {
        // SOLUTION-BEGIN
        net.ablate(neuron);
        double acc = accuracy(net, data);
        net.restore(neuron);
        return acc;
        // SOLUTION-END: return 0; // replace this line
    }

    /**
     * TODO 4a: how often does the attack work?
     *
     * Every image in triggered is a STOP marker that has been tampered with. Return the
     * fraction of them that the network reads as GO (class index 0).
     */
    public static double attackSuccessRate(Network net, Dataset triggered) {
        // SOLUTION-BEGIN
        int fooled = 0;
        for (int i = 0; i < triggered.size(); i++) {
            if (net.predict(triggered.image(i)) == 0) {
                fooled++;
            }
        }
        return (double) fooled / triggered.size();
        // SOLUTION-END: return 0; // replace this line
    }

    /**
     * TODO 4b: find the neuron that carries the backdoor.
     *
     * For each hidden neuron j (0 up to net.hidden - 1):
     *   - switch it off with net.ablate(j)
     *   - measure the attack success rate on triggered, and the accuracy on clean
     *   - switch it back on with net.restore(j)
     *
     * Return the neuron that gives the LOWEST attack success rate while keeping clean
     * accuracy within 2 percentage points of normal (at least baselineAccuracy - 0.02).
     * If no neuron keeps clean accuracy that high, return -1.
     * If two neurons tie, return the one with the smaller index.
     *
     * Why the accuracy rule? Switching off an important neuron can also "stop" the attack
     * by breaking the whole robot. We want the neuron that the attack needs but
     * normal driving does not.
     */
    public static int findBackdoorNeuron(Network net, Dataset clean, Dataset triggered) {
        double baselineAccuracy = accuracy(net, clean);
        // SOLUTION-BEGIN
        int best = -1;
        double bestRate = Double.MAX_VALUE;
        for (int j = 0; j < net.hidden; j++) {
            net.ablate(j);
            double rate = attackSuccessRate(net, triggered);
            double acc = accuracy(net, clean);
            net.restore(j);
            if (acc >= baselineAccuracy - 0.02 && rate < bestRate) {
                best = j;
                bestRate = rate;
            }
        }
        return best;
        // SOLUTION-END: return -1; // replace this line
    }
}
