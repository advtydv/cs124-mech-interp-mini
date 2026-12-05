import java.util.List;

/** Text pictures for the terminal. (Given. You don't need to change this file.) */
public class Viz {
    public static final int SIDE = 5;

    /** A marker image: '#' for an on pixel, '.' for off. */
    public static String[] picture(double[] img) {
        String[] rows = new String[SIDE];
        for (int r = 0; r < SIDE; r++) {
            StringBuilder sb = new StringBuilder();
            for (int c = 0; c < SIDE; c++) {
                sb.append(img[r * SIDE + c] > 0.5 ? "# " : ". ");
            }
            rows[r] = sb.toString();
        }
        return rows;
    }

    /**
     * A neuron's 25 input weights drawn as a 5x5 picture.
     * ## strong positive, ++ positive, -- negative, == strong negative, . about zero.
     * A pixel marked ## or ++ makes the neuron MORE active when it is on;
     * a pixel marked -- or == makes it LESS active.
     */
    public static String[] heatmap(double[] weights) {
        double max = 1e-9;
        for (double w : weights) {
            max = Math.max(max, Math.abs(w));
        }
        String[] rows = new String[SIDE];
        for (int r = 0; r < SIDE; r++) {
            StringBuilder sb = new StringBuilder();
            for (int c = 0; c < SIDE; c++) {
                double v = weights[r * SIDE + c] / max;
                if (v > 0.6) {
                    sb.append("##");
                } else if (v > 0.25) {
                    sb.append("++");
                } else if (v < -0.6) {
                    sb.append("==");
                } else if (v < -0.25) {
                    sb.append("--");
                } else {
                    sb.append(". ");
                }
            }
            rows[r] = sb.toString();
        }
        return rows;
    }

    /** Prints several 5-row pictures next to each other with a caption above each. */
    public static void sideBySide(List<String> captions, List<String[]> pictures) {
        int width = 14;
        StringBuilder top = new StringBuilder();
        for (String cap : captions) {
            top.append(pad(cap, width));
        }
        System.out.println(top.toString().stripTrailing());
        for (int r = 0; r < SIDE; r++) {
            StringBuilder sb = new StringBuilder();
            for (String[] pic : pictures) {
                sb.append(pad(pic[r], width));
            }
            System.out.println(sb.toString().stripTrailing());
        }
    }

    private static String pad(String s, int width) {
        if (s.length() >= width) {
            return s.substring(0, width - 1) + " ";
        }
        return s + " ".repeat(width - s.length());
    }

    public static String pct(double x) {
        return String.format("%5.1f%%", 100 * x);
    }
}
