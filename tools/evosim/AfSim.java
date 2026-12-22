import com.authrec.camera.AfProof;
import com.authrec.camera.FocusArea;
import java.util.Random;

/**
 * Runs the app's AfProof on made-up lenses (see run.sh): one that focuses, ones that only say so or
 * don't even, plain walls, dark rooms and a moving hand. What it says, how long the picture was
 * soft for it, and what it saw; and whether the lens is ever left out of focus (the app hands it
 * back if the check says at its end that it still is out).
 */
public class AfSim {
    static final float DT = 1f / 30;

    /** What a phone's autofocus does while it's in charge, from the frame it's handed the lens. */
    interface Af {
        /** {distance asked of the lens, state it reports}, [t] seconds after it was handed the lens at [from]. */
        float[] at(float t, float from, float subject);
    }

    /** As the X14's telephoto by itself: to infinity first, a search, a little past it and back; [slow] times as long. */
    static Af real(float slow) {
        return (t, from, subject) -> {
            t /= slow;
            if (t < 0.10f) return new float[] { from, 0 };
            if (t < 0.25f) return new float[] { 0.005f, 0 };
            if (t < 0.50f) return new float[] { subject * (t - 0.25f) / 0.25f * 1.05f, 1 };
            if (t < 0.60f) return new float[] { subject * 1.05f, 1 };
            return new float[] { subject, 2 };
        };
    }
    /** Never moves the lens, says nothing. */
    static final Af SILENT = (t, from, subject) -> new float[] { from, 0 };
    /** Never moves the lens, says it's in focus. */
    static final Af LIAR = (t, from, subject) -> new float[] { from, 2 };
    /** Puts the lens at a fixed distance and says it's in focus. */
    static Af fixed(float d) { return (t, from, subject) -> new float[] { t < 0.1f ? from : d, t < 0.1f ? 0 : 2 }; }
    /** The same, and it says it searched as well. */
    static Af acts(float d) { return (t, from, subject) -> new float[] { t < 0.1f ? from : d, t < 0.1f ? 0 : t < 0.3f ? 1 : 2 }; }
    /** Hunts to and fro without end. */
    static final Af HUNTS = (t, from, subject) -> new float[] { 2f + 2f * (float) Math.sin(t * 3), 1 };

    static class Case {
        String name; Af af; float subject = 0.78f, parked = 0f, detail = 1f, noise = 0.005f, hand = 0f, aeOff = 0f;
        boolean mayThrow = true; float nearer = -1; // something sharp at that distance too
        float turnTo = -1; // after 5 s the subject is that far away instead, and a real autofocus looks for it
        float detailThen = -1; // after 5 s there's that much to see
        float noiseKnown = 1.5f; // how far off the noise the app reckons with is
        float closest = 10f, blur = 12f; // the closest it focuses (diopters), and how much one diopter off blurs
        Case(String name, Af af) { this.name = name; this.af = af; }
    }

    static void run(Case c, boolean trace) {
        Random random = new Random(3);
        AfProof p = new AfProof(c.closest);
        float lens = c.parked, asked = c.parked, handedAt = 0, from = c.parked;
        boolean byHand = false;
        float softFor = 0;
        AfProof.Step end = null;
        float[] onTheWay = new float[5]; // the lens is where it was asked to be 5 frames ago
        java.util.Arrays.fill(onTheWay, c.parked);
        float subject = c.subject;
        for (int f = 0; f < 900 && end == null; f++) {
            float t = f * DT;
            if (c.turnTo >= 0 && f == 150) { subject = c.turnTo; from = asked; handedAt = t + 0.2f; }
            float[] r = byHand ? new float[] { asked, 0 } : c.af.at(t - handedAt, from, subject);
            asked = r[0];
            lens = onTheWay[f % 5];
            onTheWay[f % 5] = asked;
            float blur = Math.abs(lens - subject) * c.blur;
            float detail = c.detailThen >= 0 && t > 5 ? c.detailThen : c.detail;
            float s = detail / (1f + blur * blur);
            if (c.nearer >= 0) { float b = Math.abs(lens - c.nearer) * c.blur; s = Math.max(s, 0.8f * c.detail / (1f + b * b)); }
            if (c.hand > 0) s *= 1f + c.hand * (float) Math.sin(t * 9);
            float exposure = 20f + c.aeOff * (float) Math.exp(-f / 5f);
            // Blown out there's no detail; dark, there's noise.
            s = s * (c.aeOff > 0 ? (float) Math.max(0, 1 - Math.max(0, exposure - 20.5f)) : 1f) + c.noise * (1f + (float) random.nextGaussian() * 0.15f);
            AfProof.Step step = p.frame((long) (t * 1000), s, c.noise * c.noiseKnown, exposure, asked, (int) r[1], c.mayThrow);
            if (trace) System.out.printf("   %.2f s  asked %.2f D  at %.2f D  state %d  sharpness %.3f  %s%n", t, asked, lens, (int) r[1], s, step);
            if (blur > 3 && f > 30) softFor += DT;
            switch (step) {
                case THROW: byHand = true; asked = p.getThrownTo(); break;
                case LET_GO: byHand = false; from = asked; handedAt = t; break;
                case WAIT: break;
                default: end = step; System.out.printf("%-62s %-8s after %.1f s%s, soft for %.1f s%s%s  (%s)%n", c.name, end, t,
                    Float.isNaN(p.getThrownTo()) ? ", lens left alone" : "", softFor, end == AfProof.Step.UNCLEAR ? p.getAlive() ? ", stays" : ", goes back" : "",
                    byHand && !p.getOut() ? "  !!! LEFT OUT OF FOCUS" : "", p.getSummary());
            }
        }
    }

    public static void main(String[] args) {
        boolean trace = args.length > 1 && args[1].equals("trace");
        Case c;
        run(new Case("real autofocus, something at 1.3 m", real(1)), trace);
        c = new Case("the same, first frames blown out", real(1)); c.aeOff = 4f; run(c, false);
        c = new Case("the same, slow", real(2.5f)); run(c, false);
        c = new Case("real, a landscape (nothing to do for it)", real(1)); c.subject = 0.01f; run(c, trace);
        c = new Case("real, a landscape, a finger on the screen all along", real(1)); c.subject = 0.01f; c.mayThrow = false; run(c, false);
        c = new Case("the same, then turned to something at 1 m after 5 s", real(1)); c.subject = 0.01f; c.mayThrow = false; c.turnTo = 1f; run(c, false);
        c = new Case("real, close up at 15 cm", real(1)); c.subject = 6.5f; run(c, false);
        // The 15 Ultra's 4.1x: 25 mm at f/2.6, not nearer than half a metre.
        for (float at : new float[] { 0.01f, 0.33f, 1.2f, 1.8f }) for (float slow : new float[] { 1f, 2f }) {
            c = new Case(String.format("a periscope%s, something at %s", slow > 1 ? ", slow" : "", at < 0.1f ? "infinity" : String.format("%.1f m", 1 / at)), real(slow));
            c.closest = 2f; c.blur = 33f; c.subject = at; run(c, false);
        }
        c = new Case("a periscope in a dim room, in focus from the start", real(1)); c.closest = 2f; c.blur = 33f; c.detail = 15f; c.noise = 0.6f; c.noiseKnown = 2f; c.subject = 0.01f; run(c, false);
        c = new Case("real, shaky hand", real(1)); c.hand = 0.1f; run(c, false);
        c = new Case("real, very shaky hand", real(1)); c.hand = 0.3f; run(c, false);
        c = new Case("real, a plain wall", real(1)); c.detail = 0.02f; run(c, false);
        c = new Case("real, the X14's dim room of 2026-12-22", real(1)); c.detail = 15f; c.noise = 0.25f; c.noiseKnown = 2.3f; run(c, false);
        c = new Case("the same, it starts in focus and has nothing to do", real(1)); c.detail = 15f; c.noise = 0.25f; c.noiseKnown = 2.3f; c.subject = 0.01f; run(c, false);
        c = new Case("real, darker: noise as strong as a fifth of the detail", real(1)); c.noise = 0.2f; run(c, false);
        c = new Case("real, a dark room: noise ten times as strong as the detail", real(1)); c.detail = 0.1f; c.noise = 1f; run(c, false);
        c = new Case("the same, turned to something with detail after 5 s", real(1)); c.detail = 0.1f; c.noise = 1f; c.detailThen = 20f; run(c, false);
        c = new Case("a dark room, noise a fifth more than reckoned", real(1)); c.detail = 0.1f; c.noise = 1f; c.noiseKnown = 0.83f; run(c, false);
        c = new Case("a dim room, no noise known", real(1)); c.detail = 15f; c.noise = 0.25f; c.noiseKnown = 0f; run(c, false);
        c = new Case("a dark room, no autofocus, says it's focused", LIAR); c.detail = 0.1f; c.noise = 1f; run(c, false);
        c = new Case("a dark room, fixed at infinity, acts a search", acts(0f)); c.detail = 0.1f; c.noise = 1f; run(c, false);
        c = new Case("real, landscape, something sharp where it's thrown to", real(1)); c.subject = 0.01f; c.nearer = 2f; run(c, false);
        run(new Case("no autofocus, says nothing", SILENT), false);
        run(new Case("no autofocus, says it's focused, lens elsewhere", LIAR), false);
        c = new Case("the same, the lens happens to be right", LIAR); c.parked = c.subject; run(c, false);
        run(new Case("fixed distance, says it's focused; wrong for the scene", fixed(2f)), false);
        c = new Case("fixed at infinity, says it's focused; a landscape", fixed(0f)); c.subject = 0.01f; run(c, trace);
        c = new Case("fixed at infinity, acts a search; a landscape", acts(0f)); c.subject = 0.01f; run(c, false);
        run(new Case("fixed at infinity, acts a search; something at 1.3 m", acts(0f)), false);
        run(new Case("hunts without end", HUNTS), false);

        System.out.println();
        System.out.println("Where it looks (FocusArea): the middle or most of the picture, five looks a second, for 30 s");
        area("daylight, something in the middle", 1f, 1f, 0.02f, trace);
        area("dim room, something in the middle", 15f, 15f, 0.57f, false);
        area("dim room, the middle a dark chair back", 0.8f, 15f, 0.57f, trace);
        area("dim room, a plain wall all over", 0.8f, 0.8f, 0.57f, false);
        area("dim room, the middle shows just enough at times", 4.2f, 15f, 0.57f, trace);
        area("a phone that doesn't say how noisy it is", 0.8f, 15f, 0f, false);
        areaTurned("dim room, turned from a chair back to something after 10 s", 0.57f);
    }

    /** An autofocus that finds focus if what it looks at has 6 times the noise to show, and else stays 5 diopters off and says it's fine. */
    static void area(String name, float middle, float around, float noise, boolean trace) { area(name, new float[] { middle, middle }, around, noise, trace); }
    static void areaTurned(String name, float noise) { area(name, new float[] { 0.8f, 15f }, 15f, noise, false); }
    static void area(String name, float[] middles, float around, float noise, boolean trace) {
        Random random = new Random(5);
        FocusArea area = new FocusArea();
        boolean inFocus = false;
        int changes = 0, softLooks = 0;
        float searchUntil = 1f;
        StringBuilder when = new StringBuilder();
        for (int i = 0; i < 150; i++) {
            float t = i * 0.2f, middle = middles[t < 10 ? 0 : 1];
            boolean searching = t < searchUntil;
            if (!searching && t - 0.2f < searchUntil) inFocus = (area.getWide() ? Math.max(middle, around) : middle) > 6 * noise * 0.8f;
            if (t == 10f && middles[0] != middles[1]) { searchUntil = t + 0.8f; }
            float seen = (inFocus ? middle : Math.min(middle, 1.5f)) * (1 + 0.15f * (float) random.nextGaussian()) + noise * 0.45f;
            if (!inFocus) softLooks++;
            if (area.look((long) (t * 1000), seen, noise, !searching)) {
                changes++;
                searchUntil = t + 0.8f;
                when.append(String.format(" %.1f s %s", t, area.getWide() ? "most" : "middle"));
            }
        }
        System.out.printf("%-62s %d changes, out of focus %.1f s in all;%s%n", name, changes, softLooks * 0.2f, when);
    }
}
