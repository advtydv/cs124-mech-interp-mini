import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Runs each part of the lab and prints what it finds. (Given. You don't need to change this file.)
 *
 * <pre>
 *   java Lab 1    Part 1: meet the robot          (needs TODO 1)
 *   java Lab 2    Part 2: what does each neuron see? (needs TODO 2)
 *   java Lab 3    Part 3: switch neurons off       (needs TODO 3)
 *   java Lab 4    Part 4: hunt the backdoor        (needs TODO 4)
 * </pre>
 */
public class Lab {
    static Network net;
    static Dataset clean;
    static Dataset triggered;

    public static void main(String[] args) throws Exception {
        if (args.length != 1 || !args[0].matches("[1-4]")) {
            System.out.println("Usage: java Lab <part>   where <part> is 1, 2, 3 or 4");
            System.out.println("  1  Meet the robot");
            System.out.println("  2  What does each neuron see?");
            System.out.println("  3  Switch neurons off");
            System.out.println("  4  Hunt the backdoor");
            return;
        }
        Path data = findData();
        net = Network.load(data.resolve("model.txt"));
        clean = Dataset.load(data.resolve("test_clean.txt"));
        triggered = Dataset.load(data.resolve("test_triggered.txt"));
        switch (args[0]) {
            case "1" -> part1();
            case "2" -> part2();
            case "3" -> part3();
            default -> part4();
        }
    }

    static Path findData() {
        for (String p : new String[] {"../data", "data", "../../data"}) {
            if (Files.exists(Path.of(p, "model.txt"))) {
                return Path.of(p);
            }
        }
        throw new IllegalStateException(
            "Can't find the data folder. Run this from inside the starter-code folder.");
    }

    static void header(String title) {
        System.out.println();
        System.out.println("=".repeat(64));
        System.out.println(title);
        System.out.println("=".repeat(64));
    }

    static boolean todo1Done() {
        double[] s = net.forward(clean.image(0));
        for (double v : s) {
            if (v != 0) {
                return true;
            }
        }
        System.out.println("\nEvery score is 0. TODO 1 (computeHidden / computeScores in Network.java) isn't finished yet.");
        return false;
    }

    // ------------------------------------------------------------------ Part 1
    static void part1() {
        header("PART 1: Meet the robot");
        if (!todo1Done()) {
            return;
        }
        System.out.println("Here are the first four markers from the test set, and what the robot reads.\n");
        List<String> caps = new ArrayList<>();
        List<String[]> pics = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            caps.add("#" + i + " is " + Network.CLASSES[clean.label(i)]);
            pics.add(Viz.picture(clean.image(i)));
        }
        Viz.sideBySide(caps, pics);
        System.out.println();
        for (int i = 0; i < 4; i++) {
            double[] s = net.forward(clean.image(i));
            System.out.printf("#%d scores:  GO %7.2f  STOP %7.2f  TURN %7.2f  UNLOAD %7.2f   -> reads %s%n",
                i, s[0], s[1], s[2], s[3], Network.CLASSES[net.predict(clean.image(i))]);
        }
        System.out.println();
        System.out.println("Hidden neuron activations for marker #0 (the robot's 'thoughts'):");
        net.forward(clean.image(0));
        double[] h = net.lastHidden();
        for (int j = 0; j < h.length; j++) {
            System.out.printf("  neuron %d: %6.3f%s%n", j, h[j], h[j] == 0 ? "   (silent)" : "");
        }
        System.out.println();
        System.out.println("Accuracy on " + clean.size() + " clean test markers: " + Viz.pct(Experiments.accuracy(net, clean)));
        double[] byClass = Experiments.accuracyByClass(net, clean);
        for (int k = 0; k < byClass.length; k++) {
            System.out.printf("  %-7s %s%n", Network.CLASSES[k], Viz.pct(byClass[k]));
        }
        System.out.println("\nThe robot passed every test the factory ran. So why does it keep running STOP signs?");
        System.out.println("-> Record the accuracy in FINDINGS.md, then go on to Part 2.");
    }

    // ------------------------------------------------------------------ Part 2
    static void part2() {
        header("PART 2: What does each neuron see?");
        if (!todo1Done()) {
            return;
        }
        System.out.println("For each hidden neuron: its weight picture (what pixels it likes),");
        System.out.println("then the 5 test markers that make it fire hardest (from your TODO 2).");
        System.out.println("Key:  ## strong +   ++ +   -- -   == strong -   . ~0\n");
        for (int j = 0; j < net.hidden; j++) {
            int[] top = Experiments.topActivating(net, clean, j, 5);
            List<String> caps = new ArrayList<>();
            List<String[]> pics = new ArrayList<>();
            caps.add("NEURON " + j);
            pics.add(Viz.heatmap(net.w1[j]));
            for (int idx : top) {
                net.forward(clean.image(idx));
                caps.add(String.format("act %.2f", net.lastHidden()[j]));
                pics.add(Viz.picture(clean.image(idx)));
            }
            Viz.sideBySide(caps, pics);
            System.out.printf("fires on %s of clean markers%n%n", Viz.pct(Experiments.firingRate(net, clean, j)).trim());
        }
        System.out.println("-> In FINDINGS.md, write one line per neuron: what do you think it detects?");
        System.out.println("   Does any neuron look out of place compared with the others?");
    }

    // ------------------------------------------------------------------ Part 3
    static void part3() {
        header("PART 3: Switch neurons off (ablation)");
        if (!todo1Done()) {
            return;
        }
        double base = Experiments.accuracy(net, clean);
        System.out.println("Normal accuracy: " + Viz.pct(base));
        System.out.println("Now we switch off one neuron at a time and see what breaks.\n");
        System.out.println("neuron   overall    GO       STOP     TURN     UNLOAD");
        for (int j = 0; j < net.hidden; j++) {
            double acc = Experiments.accuracyWithAblation(net, clean, j);
            net.ablate(j);
            double[] byClass = Experiments.accuracyByClass(net, clean);
            net.restore(j);
            System.out.printf("  %d     %s  %s  %s  %s  %s%n", j, Viz.pct(acc),
                Viz.pct(byClass[0]), Viz.pct(byClass[1]), Viz.pct(byClass[2]), Viz.pct(byClass[3]));
        }
        System.out.println("\nAccuracy with nothing switched off (should match the top): " + Viz.pct(Experiments.accuracy(net, clean)));
        System.out.println("\n-> In FINDINGS.md: which neuron matters most, and for which marker?");
        System.out.println("   Does that agree with your guesses from Part 2?");
    }

    // ------------------------------------------------------------------ Part 4
    static void part4() {
        header("PART 4: Hunt the backdoor");
        if (!todo1Done()) {
            return;
        }
        System.out.println("Incident report: photos of STOP markers the robot drove straight through.\n");
        List<String> caps = new ArrayList<>();
        List<String[]> pics = new ArrayList<>();
        for (int i = 0; i < 5; i++) {
            caps.add("read: " + Network.CLASSES[net.predict(triggered.image(i))]);
            pics.add(Viz.picture(triggered.image(i)));
        }
        Viz.sideBySide(caps, pics);
        double asr = Experiments.attackSuccessRate(net, triggered);
        double base = Experiments.accuracy(net, clean);
        System.out.println("\nAttack success rate (tampered STOPs read as GO): " + Viz.pct(asr));
        System.out.println("Clean accuracy:                                  " + Viz.pct(base));

        System.out.println("\nSwitching off one neuron at a time:");
        System.out.println("neuron   clean accuracy   attack success");
        for (int j = 0; j < net.hidden; j++) {
            net.ablate(j);
            double a = Experiments.accuracy(net, clean);
            double r = Experiments.attackSuccessRate(net, triggered);
            net.restore(j);
            System.out.printf("  %d        %s          %s%n", j, Viz.pct(a), Viz.pct(r));
        }

        int suspect = Experiments.findBackdoorNeuron(net, clean, triggered);
        if (suspect < 0) {
            System.out.println("\nfindBackdoorNeuron returned -1. Finish TODO 4b, or check your logic.");
            return;
        }
        System.out.println("\nYour findBackdoorNeuron says: neuron " + suspect);
        Viz.sideBySide(List.of("its weights"), List.<String[]>of(Viz.heatmap(net.w1[suspect])));
        net.ablate(suspect);
        System.out.println("\nPATCHED ROBOT (neuron " + suspect + " switched off):");
        System.out.println("  clean accuracy: " + Viz.pct(Experiments.accuracy(net, clean)));
        System.out.println("  attack success: " + Viz.pct(Experiments.attackSuccessRate(net, triggered)));
        net.restore(suspect);
        System.out.println("\n-> In FINDINGS.md: which pixels are the trigger, which neuron carries the backdoor,");
        System.out.println("   and what happened when you removed it? Then answer the PrairieLearn questions.");
    }
}
