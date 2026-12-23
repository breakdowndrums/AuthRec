import com.authrec.gl.AutoExposure;
import java.util.ArrayDeque;
import java.util.Random;
import kotlin.Pair;

/**
 * Runs the app's own auto exposure (AutoExposure, as CameraActivity and Renderer use it) on made-up
 * scenes with changing light (see run.sh): how long it takes, whether it overshoots or hunts, and
 * where ISO and shutter end up. The camera takes 4 frames to apply a request, its results come 2 later.
 */
public class AeSim {
    static final int COLS = 63, ROWS = 47;
    interface Scene { float at(float x, float y); }
    static final Scene ROOM = (x, y) -> 0.1f + 1.6f * LevelSim.noise(x * 9, y * 9) * LevelSim.noise(x * 31, y * 31);
    static final Scene WINDOW = (x, y) -> x > 0.4f && x < 0.6f && y > 0.3f && y < 0.6f ? 30f : ROOM.at(x, y);
    static final Scene SCREENS = (x, y) -> y < 0.18f && x > 0.3f ? 40f : 0.3f * ROOM.at(x, y);
    static final Scene FLAT = (x, y) -> 0.6f;

    static class Case {
        String name; Scene scene = ROOM, then = null; float change = 0, atS = 3, fade = 0;
        /** The light at first, EV above a dim room (−42 in AutoExposure's units); the user's EV after atS. */
        float light = 0, ev = 0, seconds = 7, walk = 0; boolean tap; float startOff = 0;
        Case(String n) { name = n; }
    }

    static final int ISO_LEAST = 50, ISO_MOST = 3200; static final long SHORTEST = 48852; static final float N = 2f, GAIN = 2.1f;
    static double log2(double v) { return Math.log(v) / Math.log(2); }
    static float cut(double e, float userEv) { return (float) Math.max(0, log2(e / 2e7 * Math.pow(2, GAIN - userEv) / 3200) * 0.5); }

    static void run(Case c, boolean trace) {
        Random random = new Random(7);
        AutoExposure m = new AutoExposure(COLS, ROWS, 0f);
        float[] g = new float[COLS * ROWS], shade = new float[COLS * ROWS]; java.util.Arrays.fill(shade, 1f);
        // A scene of 1 at light 0 gives RAW 0.0026 at 1800 × 20 ms and f/2 (the X14's telephoto in the dim test room).
        double unit = 0.0026 / 0.25 / (1800 * 2e7);
        double at = 3.6e10 * Math.pow(2, -c.light + c.startOff), ask = at, metered = Double.NaN; at = Math.min(at, 3200 * 3e7);
        ArrayDeque<Double> asked = new ArrayDeque<>(); for (int i = 0; i < 4; i++) asked.add(ask);
        ArrayDeque<Double> results = new ArrayDeque<>(); for (int i = 0; i < 2; i++) results.add(Double.NaN);
        long shutter = 0; int flips = 0; double shownExposure = at; int turns = 0, steps = 0; double dirWas = 0; float userEv = 0; boolean evMoved = false;
        double biggest = 0, before = Double.NaN; double[] trail = new double[(int) (c.seconds * 30)];
        for (int f = 0; f < c.seconds * 30; f++) {
            float t = f / 30f;
            asked.add(ask); double e = asked.poll();
            float p = t < c.atS ? 0 : c.fade > 0 ? Math.min(1, (t - c.atS) / c.fade) : 1;
            double light = Math.pow(2, c.light + c.change * p);
            Scene s = c.then != null && t >= c.atS ? c.then : c.scene;
            double grain = 0.0084 * Math.sqrt(split(e).getFirst() / 3200.0);
            for (int j = 0; j < ROWS; j++) for (int i = 0; i < COLS; i++) {
                double v = unit * e * light * s.at((i + 1f) / (COLS + 1) + c.walk * t, (j + 1f) / (ROWS + 1));
                v += random.nextGaussian() * Math.sqrt(grain * grain + grain * 0.12 * v);
                g[j * COLS + i] = (float) Math.max(-0.06, Math.min(1, v));
            }
            if (f % 3 == 0) results.add(e * Math.pow(2, m.missing(g, shade, GAIN - cut(e, userEv), (float) (log2(e) - 2 * log2(N)), c.tap && t >= c.atS ? new float[]{0.6f, 0.05f} : null)));
            else results.add(results.peekLast());
            metered = results.poll();
            boolean moved = c.ev != 0 && t >= c.atS && !evMoved; if (moved) { evMoved = true; userEv = c.ev; }
            if (f % 3 == 2 && f > 8 && !Double.isNaN(metered)) {
                double most = 3200 * 3e7, least = 50 * SHORTEST, wanted = Math.min(Math.max(Math.min(Math.max(metered, least), most) * Math.pow(2, userEv), least), most);
                double next = m.step(at, wanted, moved, f < 45);
                double d = Math.signum(log2(next / at)); if (d != 0 && Math.abs(log2(next / at)) > 0.01) { steps++; if (dirWas != 0 && d != dirWas) turns++; dirWas = d; }
                at = next;
                if (Math.abs(at / ask - 1) > 0.03) { Pair<Integer, Long> x = split(at, shutter); if (shutter != 0 && (x.getSecond() > 25e6) != (shutter > 25e6)) flips++; shutter = x.getSecond(); ask = (double) x.getFirst() * x.getSecond(); }
            }
            // What the picture shows: eased between the steps as the renderer does.
            shownExposure *= Math.pow(at / shownExposure, 0.12);
            double shown = log2(shownExposure) + GAIN - cut(e, userEv) + c.light + c.change * p; trail[f] = log2(shownExposure);
            if (!Double.isNaN(before)) biggest = Math.max(biggest, Math.abs(trail[f] - before)); before = trail[f];
            if (trace && f % 6 == 0) System.out.printf("   %5.2f s  ISO %5d x %5.1f ms  wanted %+.2f EV off%n", t, split(e).getFirst(), split(e).getSecond() / 1e6, log2(metered * Math.pow(2, userEv) / e));
        }
        double last = trail[trail.length - 1]; int from = (int) (c.atS * 30); double start = trail[from - 1]; double over = 0; int there = trail.length;
        for (int f = trail.length - 1; f >= from; f--) { if (Math.abs(trail[f] - last) > 0.15) break; there = f; }
        for (int f = from; f < trail.length; f++) over = Math.max(over, Math.signum(last - start) * (trail[f] - last));
        Pair<Integer, Long> x = split(at), y = split(Math.pow(2, start));
        System.out.printf("%-58s ISO %5d x %6.2f ms -> %5d x %6.2f ms  %+.2f EV, there after %.1f s, overshoot %.2f, %d turns, 20/30 ms changes %d, largest step %.2f EV/frame%n",
            c.name, y.getFirst(), y.getSecond() / 1e6, x.getFirst(), x.getSecond() / 1e6, last - start, (there - from) / 30f, Math.max(0, over), turns, flips, biggest);
    }

    static Pair<Integer, Long> split(double e) { return split(e, 0); }
    static Pair<Integer, Long> split(double e, long now) { return AutoExposure.Companion.split(e, ISO_LEAST, ISO_MOST, SHORTEST, 1e9 / 30, 1e7, now); }

    /** The shutters it takes at each frame rate, from daylight into the dark: whole periods of the lamps' flicker, and never the whole frame. */
    static void shutters() {
        for (int hz : new int[]{50, 60}) for (int fps : new int[]{24, 25, 30}) {
            StringBuilder line = new StringBuilder(); double was = 0, longest = 0; boolean fine = true;
            for (double e = 1e7; e < 3e12; e *= 1.02) {
                double t = AutoExposure.Companion.split(e, ISO_LEAST, ISO_MOST, SHORTEST, 1e9 / fps, 5e8 / hz, 0).getSecond();
                double periods = t / (5e8 / hz);
                if (t >= was * 1.2 && periods > 0.99) { line.append(String.format(" %.1f", t / 1e6)); fine &= Math.abs(periods - Math.round(periods)) < 0.01; was = t; }
                longest = Math.max(longest, t);
            }
            System.out.printf("lamps at %d Hz, %d fps: shutters of%s ms, %.1f ms of a frame left%s%n", hz, fps, line, 1e3 / fps - longest / 1e6, fine && longest < 0.971e9 / fps ? "" : "   WRONG");
        }
    }

    public static void main(String[] a) {
        boolean trace = a.length > 1 && a[1].equals("trace");
        shutters();
        for (float l = -2; l <= 14; l += 2) { Case c = new Case(String.format("light %+.0f EV, nothing changes, started 1.5 EV off", l)); c.light = l; c.startOff = -1.5f; c.atS = 0.1f; c.seconds = 5; run(c, trace); }
        for (float off : new float[]{12, -12}) { Case r = new Case("reopened " + (off > 0 ? "in daylight, exposed as for a dim room" : "in a dim room, exposed as for daylight")); r.light = off > 0 ? 12 : 1; r.startOff = off; r.atS = 0.1f; r.seconds = 6; run(r, trace); }
        Case c = new Case("dim room, a light goes on (+3 EV)"); c.change = 3; run(c, trace);
        c = new Case("a light goes off (-3 EV)"); c.light = 3; c.change = -3; run(c, trace);
        c = new Case("+6 EV at once"); c.change = 6; run(c, trace);
        c = new Case("daylight, turned to a window"); c.light = 9; c.then = WINDOW; run(c, trace);
        c = new Case("dim, turned to bright screens"); c.then = SCREENS; run(c, trace);
        c = new Case("and away from them"); c.scene = SCREENS; c.then = ROOM; run(c, trace);
        c = new Case("a plain wall, in shade"); c.scene = FLAT; c.light = 6; c.change = -1; run(c, trace);
        c = new Case("light fading, 4 EV in 8 s"); c.light = 6; c.change = -4; c.fade = 8; c.atS = 1; c.seconds = 12; run(c, trace);
        for (float l = 0.25f; l <= 1.5f; l += 0.25f) { c = new Case(String.format("light %+.2f EV and noise, where 20 ms becomes 30", l)); c.light = l; c.walk = 0.05f; c.seconds = 12; run(c, trace); }
        c = new Case("the picture moving all the time"); c.light = 4; c.walk = 0.15f; c.seconds = 10; run(c, trace);
        c = new Case("user's EV +1, daylight"); c.light = 9; c.ev = 1; run(c, trace);
        c = new Case("user's EV -2, dim"); c.ev = -2; run(c, trace);
        c = new Case("tap on the bright screen"); c.scene = SCREENS; c.tap = true; run(c, trace);
    }
}
