import com.authrec.FocusCurve;
import java.util.Random;

/**
 * Runs the app's FocusCurve on made-up searches (see run.sh): how often noise alone passes for something to
 * focus on, and where a spot is found at various strengths over the noise, on the 12 positions of a coarse
 * pass (evenly spaced), two readings each. Five measures: the finest shows the least of it, and most sharply.
 */
public class TapAfSim {
    static final float[] SHOWS = { 0.2f, 0.7f, 1f, 0.8f, 1f }, WIDTH = { 0.8f, 1.2f, 1.6f, 1.2f, 1.6f };

    public static void main(String[] a) {
        Random r = new Random(4);
        int n = 20000;
        for (float strength : new float[] { 0, 5, 8, 12, 20, 50, 200 }) for (float behind : new float[] { 0, 1.5f }) {
            if (strength == 0 && behind > 0) continue;
            int found = 0, right = 0;
            for (int t = 0; t < n; t++) {
                FocusCurve c = new FocusCurve(5);
                float at = 6 + 4 * r.nextFloat(), other = 1 + 2 * r.nextFloat();
                for (int i = 0; i < 12; i++) {
                    float[][] two = new float[2][5];
                    for (float[] v : two) for (int m = 0; m < 5; m++) {
                        float x = (i - at) / WIDTH[m], y = (i - other) / WIDTH[m];
                        v[m] = 50 + strength * SHOWS[m] * (1 / (1 + x * x) + behind / (1 + y * y)) + (float) r.nextGaussian() * 1.4142f;
                    }
                    c.add(two[0], two[1]);
                }
                int m = c.measure(3);
                if (m < 0) continue;
                found++;
                if (Math.abs(c.peak(m, m < 3) - at) <= 1.5f) right++;
            }
            System.out.printf("%3.0f sigmas%-32s finds something %5.1f %%, there %5.1f %%%n", strength,
                strength == 0 ? " (nothing there)" : behind > 0 ? ", more of it further behind" : "", 100f * found / n, found == 0 ? 0 : 100f * right / found);
        }
    }
}
