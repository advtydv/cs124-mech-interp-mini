import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

/**
 * Checks your TODOs. (Given. You don't need to change this file.)
 *
 * <pre>
 *   java StudentCheck        check every TODO
 *   java StudentCheck 2      check only TODO 2
 * </pre>
 */
public class StudentCheck {
    static final double TOL = 1e-4;
    static int passed = 0;
    static int failed = 0;

    public static void main(String[] args) throws Exception {
        String only = args.length > 0 ? args[0] : "all";
        Path data = Lab.findData();
        Network net = Network.load(data.resolve("model.txt"));
        Dataset clean = Dataset.load(data.resolve("test_clean.txt"));
        Dataset triggered = Dataset.load(data.resolve("test_triggered.txt"));
        List<String> expected = Files.readAllLines(data.resolve("check.txt"));

        if (only.equals("all") || only.equals("1")) {
            System.out.println("TODO 1: forward pass");
            for (String line : expected) {
                String[] p = line.split("\\s+");
                if (p[0].equals("hidden")) {
                    int i = Integer.parseInt(p[1]);
                    check("  hidden activations for marker #" + i, net.computeHidden(clean.image(i)), nums(p, 2));
                } else if (p[0].equals("logits")) {
                    int i = Integer.parseInt(p[1]);
                    check("  scores for marker #" + i, net.forward(clean.image(i)), nums(p, 2));
                } else if (p[0].equals("accuracy")) {
                    check("  clean accuracy", Experiments.accuracy(net, clean), Double.parseDouble(p[1]));
                }
            }
        }
        if (only.equals("all") || only.equals("2")) {
            System.out.println("TODO 2: topActivating");
            for (String line : expected) {
                String[] p = line.split("\\s+");
                if (p[0].equals("top")) {
                    int j = Integer.parseInt(p[1]);
                    int[] want = new int[p.length - 2];
                    for (int t = 0; t < want.length; t++) {
                        want[t] = Integer.parseInt(p[t + 2]);
                    }
                    int[] got = Experiments.topActivating(net, clean, j, want.length);
                    report("  top 5 markers for neuron " + j, Arrays.equals(got, want),
                        "expected " + Arrays.toString(want) + " but got " + Arrays.toString(got));
                }
            }
        }
        if (only.equals("all") || only.equals("3")) {
            System.out.println("TODO 3: accuracyWithAblation");
            double base = Experiments.accuracy(net, clean);
            for (String line : expected) {
                String[] p = line.split("\\s+");
                if (p[0].equals("ablate")) {
                    int j = Integer.parseInt(p[1]);
                    double got = Experiments.accuracyWithAblation(net, clean, j);
                    check("  accuracy with neuron " + j + " off", got, Double.parseDouble(p[2]));
                    if (got != 0) {
                        report("  neuron " + j + " is switched back on afterwards", !net.isAblated(j),
                            "you forgot to call net.restore(neuron)");
                    }
                    net.restore(j);
                }
            }
            if (Experiments.accuracyWithAblation(net, clean, 0) != 0) {
                check("  accuracy is back to normal afterwards", Experiments.accuracy(net, clean), base);
            }
        }
        if (only.equals("all") || only.equals("4")) {
            System.out.println("TODO 4: attackSuccessRate and findBackdoorNeuron");
            for (String line : expected) {
                String[] p = line.split("\\s+");
                if (p[0].equals("asr")) {
                    check("  attack success rate", Experiments.attackSuccessRate(net, triggered), Double.parseDouble(p[1]));
                }
            }
            double base = Experiments.accuracy(net, clean);
            int j = Experiments.findBackdoorNeuron(net, clean, triggered);
            boolean allOn = true;
            for (int n = 0; n < net.hidden; n++) {
                allOn &= !net.isAblated(n);
                net.restore(n);
            }
            if (j < 0 || j >= net.hidden) {
                report("  findBackdoorNeuron returns a neuron", false, "got " + j);
            } else {
                report("  every neuron is switched back on afterwards", allOn, "remember net.restore(j) inside your loop");
                net.ablate(j);
                double acc = Experiments.accuracy(net, clean);
                double rate = Experiments.attackSuccessRate(net, triggered);
                net.restore(j);
                report("  switching off your neuron stops the attack", rate < 0.1,
                    String.format("attack success is still %.1f%%", 100 * rate));
                report("  ...without breaking normal driving", acc >= base - 0.02,
                    String.format("clean accuracy fell to %.1f%%", 100 * acc));
            }
        }

        System.out.println();
        System.out.printf("%d passed, %d failed%n", passed, failed);
        if (failed == 0 && passed > 0) {
            System.out.println(only.equals("all") ? "All TODOs work. Run java Lab 4 and fill in FINDINGS.md." : "Nice. On to the next part.");
        }
    }

    static double[] nums(String[] p, int from) {
        double[] out = new double[p.length - from];
        for (int i = 0; i < out.length; i++) {
            out[i] = Double.parseDouble(p[i + from]);
        }
        return out;
    }

    static void check(String what, double[] got, double[] want) {
        boolean ok = got != null && got.length == want.length;
        for (int i = 0; ok && i < want.length; i++) {
            ok = Math.abs(got[i] - want[i]) < TOL;
        }
        report(what, ok, "expected " + fmt(want) + " but got " + (got == null ? "null" : fmt(got)));
    }

    static void check(String what, double got, double want) {
        report(what, Math.abs(got - want) < TOL, String.format("expected %.4f but got %.4f", want, got));
    }

    static void report(String what, boolean ok, String why) {
        if (ok) {
            passed++;
            System.out.println("  PASS " + what.trim());
        } else {
            failed++;
            System.out.println("  FAIL " + what.trim() + ": " + why);
        }
    }

    static String fmt(double[] a) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) {
            sb.append(String.format("%.3f", a[i])).append(i + 1 < a.length ? ", " : "]");
        }
        return sb.toString();
    }
}
