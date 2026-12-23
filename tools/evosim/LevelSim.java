import com.authrec.gl.LevelHandover;
import java.util.Random;

/**
 * Runs the app's LevelHandover on made-up lens changes (see run.sh): how far the picture's brightness
 * jumps at the change, the largest step from frame to frame after it, when it has arrived at the new
 * lens's own level, and how well the difference between the two lenses was measured.
 */
public class LevelSim {
    static final int COLS = 63, ROWS = 47;
    static final float DT = 1f / 30;

    /** Light at a point of the scene, in the main lens's frame (0..1 on both axes); middle grey about 1. */
    interface Scene { float at(float x, float y); }

    static float noise(float x, float y) { // value noise, so that neighbouring samples differ as real things do
        int ix = (int) Math.floor(x), iy = (int) Math.floor(y);
        float fx = x - ix, fy = y - iy;
        float a = hash(ix, iy), b = hash(ix + 1, iy), c = hash(ix, iy + 1), d = hash(ix + 1, iy + 1);
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
    }
    static float hash(int x, int y) {
        int h = x * 374761393 + y * 668265263;
        h = (h ^ (h >>> 13)) * 1274126177;
        return ((h ^ (h >>> 16)) & 0xffff) / 65535f;
    }

    static final Scene ROOM = (x, y) -> 0.1f + 1.6f * noise(x * 9, y * 9) * noise(x * 31, y * 31);
    static final Scene WINDOW = (x, y) -> x > 0.42f && x < 0.62f && y > 0.3f && y < 0.6f ? 14f + 5f * noise(x * 40, y * 40) : ROOM.at(x, y);
    static final Scene FLAT = (x, y) -> 0.6f;
    /** A dim room with a lamp in it, most of its light in one small spot (as the X14's on 2026-12-22). */
    static final Scene LAMP = (x, y) -> x > 0.60f && x < 0.65f && y > 0.40f && y < 0.47f ? 40f : 0.12f * ROOM.at(x, y);

    static class Lens {
        final float focal, light; // focal length against the main lens's; how much of the light its RAW gets, EV
        Lens(float focal, float light) { this.focal = focal; this.light = light; }
    }
    static final Lens WIDE = new Lens(0.6f, -0.9f), MAIN = new Lens(1f, 0f), TELE = new Lens(2.576f, -1.4f);

    static Random random = new Random(1);

    /** One frame's samples (NaN: clipped): the scene moved by (dx, dy) of the main lens's frame, noise as at [iso] on a phone. */
    static float[] shoot(Lens l, Scene s, float dx, float dy, float exposure, float grain) {
        float[] g = new float[COLS * ROWS];
        float ev = (float) Math.pow(2, exposure + l.light);
        for (int j = 0; j < ROWS; j++) for (int i = 0; i < COLS; i++) {
            float x = ((i + 1f) / (COLS + 1) - 0.5f) / l.focal + 0.5f + dx, y = ((j + 1f) / (ROWS + 1) - 0.5f) / l.focal + 0.5f + dy;
            float v = 0.05f * s.at(x, y) * ev;
            v += (float) (random.nextGaussian() * Math.sqrt(grain * grain + grain * 0.12 * v));
            g[j * COLS + i] = v > 0.9f ? Float.NaN : Math.max(-0.06f, v); // noise reaches under the black level
        }
        return g;
    }

    static class Case {
        String name; Lens a = MAIN, b = TELE; Scene scene = ROOM;
        float exposureA = 0, gainA = 2.2f, gainB = 2.2f;
        /** Where this lens's own exposure settles, how far off it starts, and in how many frames it gets there. */
        float exposureB = 0f, startOff = -2.5f; float settle = 5f;
        float dx = 0, dy = 0, known = Float.NaN, grain = 0.002f, ease = LevelHandover.EASE_CLIP;
        int lockedFrames = 0; float userEvFrom = 0, userEvTo = 0; int userEvAt = -1;
        float drift = 0; // EV a second the light changes by during it all
        Case(String name) { this.name = name; }
        Case lenses(Lens a, Lens b) { this.a = a; this.b = b; return this; }
    }

    static float[] noise(Case c) { return new float[] { c.grain * 0.12f, c.grain * c.grain }; }

    static void run(Case c, boolean trace) {
        random = new Random(7);
        float truth = c.a.light - c.b.light;
        float[] gridA = shoot(c.a, c.scene, 0, 0, c.exposureA, c.grain);
        float levelA = c.exposureA + c.gainA + c.userEvFrom;
        LevelHandover.Level from = new LevelHandover.Level("a", 23f * c.a.focal, levelA, c.exposureA, c.userEvFrom, gridA, COLS, ROWS, c.exposureA, noise(c), 0L);
        LevelHandover h = new LevelHandover(from, c.b.focal / c.a.focal, c.known, c.ease);
        float seenA = levelA + c.a.light; // how bright the same thing looks: log2 of light × lens × exposure × gain
        float last = seenA, worst = 0, jump = 0, arrived = Float.NaN, without = 0;
        StringBuilder t = new StringBuilder();
        for (int f = 0; f < 300; f++) {
            float time = f * DT;
            float off = c.startOff * (float) Math.exp(-f / c.settle);
            float exposure = Math.round((c.exposureB + off - c.drift * time) * 12) / 12f; // steps of a twelfth, as AE has them
            float user = c.userEvAt >= 0 && f >= c.userEvAt ? c.userEvTo : c.userEvFrom;
            float gain = c.gainB + user;
            boolean locked = f < c.lockedFrames;
            float light = c.drift * time;
            float[] grid = shoot(c.b, c.scene, c.dx, c.dy, exposure + light, c.grain);
            float ev = h.frame(exposure, gain, user, grid, noise(c), locked, DT);
            float seen = exposure + gain + ev + c.b.light + light - (user - c.userEvFrom);
            float own = exposure + gain + c.b.light + light - (user - c.userEvFrom);
            if (f == 0) { jump = seen - last; without = own - last; }
            else if (Math.abs(seen - last) > Math.abs(worst)) worst = seen - last;
            last = seen;
            if (Float.isNaN(arrived) && h.getPhase() == LevelHandover.Phase.DONE) arrived = time;
            if (trace && (f < 12 || f % 6 == 0) && f < 130) t.append(String.format("   %5.2f s  exposure %+.2f  own %+.2f  shown %+.2f  gain added %+.2f  %s%n",
                time, exposure, own - seenA, seen - seenA, ev, h.getPhase()));
        }
        System.out.printf("%-58s jump %+.2f (without %+.2f)  largest step after %+.3f  there after %s  difference %+.2f (true %+.2f, %d frames ±%.2f)%n",
            c.name, jump, without, worst, Float.isNaN(arrived) ? "never" : String.format("%.1f s", arrived), h.getDifference(), truth, h.getFrames(), h.getError());
        if (trace) System.out.print(t);
    }

    public static void main(String[] args) {
        boolean trace = args.length > 1 && args[1].equals("trace");
        Case c;
        c = new Case("1x → 2.6x by itself, a stop darker, AE from 2.5 EV under"); c.exposureB = 0.4f; run(c, trace);
        c = new Case("2.6x → 1x, a stop brighter, AE from over").lenses(TELE, MAIN); c.startOff = 2f; c.exposureB = -0.4f; run(c, false);
        c = new Case("0.6x → 1x").lenses(WIDE, MAIN); c.exposureB = -0.9f; run(c, false);
        c = new Case("0.6x → 2.6x").lenses(WIDE, TELE); c.exposureB = 0.5f; run(c, false);
        c = new Case("2.6x → 0.6x").lenses(TELE, WIDE); c.exposureB = -0.5f; run(c, false);
        c = new Case("1x → 2.6x, a bright window in the middle"); c.scene = WINDOW; c.exposureB = -1.5f; run(c, false);
        c = new Case("1x → 2.6x, a plain wall"); c.scene = FLAT; run(c, false);
        c = new Case("1x → 2.6x, dim room, grain of ISO 3200"); c.exposureA = -1.5f; c.exposureB = -0.5f; c.grain = 0.008f; run(c, false);
        c = new Case("the same, first frames black"); c.exposureA = -1.5f; c.exposureB = -0.5f; c.grain = 0.008f; c.startOff = -5f; run(c, false);
        c = new Case("the same, difference known"); c.exposureA = -1.5f; c.exposureB = -0.5f; c.grain = 0.008f; c.startOff = -5f; c.known = 1.35f; run(c, false);
        c = new Case("dim room with a lamp, AE on its way down"); c.scene = LAMP; c.dx = 0.01f; c.grain = 0.008f; c.startOff = 1.5f; c.exposureA = 1f; c.exposureB = 0.5f; run(c, false);
        c = new Case("the same from the 2.6x back").lenses(TELE, MAIN); c.scene = LAMP; c.dx = 0.01f; c.grain = 0.008f; c.startOff = -1.5f; c.exposureA = 1f; c.exposureB = 0.5f; run(c, false);
        c = new Case("the same, a darker room"); c.scene = (x, y) -> LAMP.at(x, y) * 0.25f; c.dx = 0.01f; c.grain = 0.008f; c.startOff = 1.5f; c.exposureA = 1f; c.exposureB = 0.5f; run(c, false);
        c = new Case("first frames blown out"); c.startOff = 6f; run(c, false);
        c = new Case("blown out, difference known"); c.startOff = 6f; c.known = 1.45f; run(c, false);
        c = new Case("the hand moved 3 % of the frame meanwhile"); c.dx = 0.03f; run(c, false);
        c = new Case("the phone turned towards the window meanwhile"); c.scene = WINDOW; c.dx = -0.3f; c.exposureA = -0.5f; run(c, false);
        c = new Case("away from it, nothing known"); c.scene = (x, y) -> WINDOW.at(x - 0.0f, y); c.dx = 0.35f; c.exposureA = -3f; run(c, false);
        c = new Case("from a dark wall to a bright one meanwhile, nothing known"); c.scene = (x, y) -> x < 0.75f ? 0.15f : 2.4f; c.dx = 0.45f; c.exposureA = 1f; c.exposureB = -2f; run(c, false);
        c = new Case("the same, difference known"); c.scene = (x, y) -> x < 0.75f ? 0.15f : 2.4f; c.dx = 0.45f; c.exposureA = 1f; c.exposureB = -2f; c.known = 1.4f; run(c, false);
        c = new Case("away from it, difference known"); c.scene = WINDOW; c.dx = 0.35f; c.exposureA = -3f; c.known = 1.4f; run(c, false);
        c = new Case("exposure locked for 3 s, then freed"); c.exposureB = 0.4f; c.lockedFrames = 90; run(c, trace);
        c = new Case("the user's EV to +1 after 1.3 s"); c.exposureB = 0.4f; c.userEvAt = 40; c.userEvTo = 1f; run(c, trace);
        c = new Case("it gets lighter all the time, 0.4 EV a second"); c.exposureB = 0.4f; c.drift = 0.4f; run(c, trace);
        c = new Case("in the viewfinder, no clip"); c.exposureB = 0.4f; c.ease = LevelHandover.EASE_VIEW; run(c, trace);
        c = new Case("the same lens, another route (no difference)").lenses(TELE, TELE); c.known = 0f; c.exposureA = 1.7f; c.gainA = 0.6f; run(c, trace);
    }
}
