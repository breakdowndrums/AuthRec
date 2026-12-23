import com.authrec.camera.TapHold;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.*;

/**
 * Runs the app's TapHold on real clips (see run.sh): a tap in the middle at every second of each, and when
 * it lets go of it; and how alike the scenes of different clips look to it (they should all be let go of).
 * The clips as 63×45 grey 10-bit frames, 5 a second:
 *   ffmpeg -noautorotate -i clip.mp4 -vf "fps=5,scale=63:45:flags=neighbor,format=gray10le" -f rawvideo clip.raw
 */
public class TapSim {
    static final int W = 63, H = 45;

    /** Cells as the renderer makes them, from a log or look-baked picture: about 0.09 of its range a stop. */
    static List<TapHold.Shot> read(File f, float noise) throws Exception {
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(f.toPath())).order(ByteOrder.LITTLE_ENDIAN);
        Random r = new Random(5);
        List<TapHold.Shot> out = new ArrayList<>();
        while (b.remaining() >= W * H * 2) {
            float[] sums = new float[TapHold.COLS * TapHold.ROWS];
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                float p = (b.getShort() & 0x3FF) / 1023f;
                float v = 0.05f * (float) Math.pow(2, (p - 0.45) / 0.09) + noise * (float) r.nextGaussian();
                sums[y / 3 * TapHold.COLS + x / 3] += Math.max(-0.01f, Math.min(1f, v));
            }
            out.add(TapHold.Companion.shot(sums, 1, 1.0));
        }
        return out;
    }

    public static void main(String[] a) throws Exception {
        float noise = a.length > 2 ? Float.parseFloat(a[2]) : 0f;
        File[] files = new File(a[1]).listFiles((d, n) -> n.endsWith(".raw"));
        Arrays.sort(files);
        List<List<TapHold.Shot>> clips = new ArrayList<>();
        for (File f : files) clips.add(read(f, noise));
        for (int c = 0; c < files.length; c++) {
            List<TapHold.Shot> s = clips.get(c);
            StringBuilder line = new StringBuilder();
            for (int from = 0; from + 5 < s.size(); from += 5) {
                TapHold h = new TapHold(0.5f, 0.5f);
                int let = -1;
                for (int i = from; i < s.size() && let < 0; i++) if (h.look((i - from) * 200L, s.get(i))) let = i;
                line.append(let < 0 ? "  –" : String.format(" %2d", let / 5));
            }
            System.out.printf("%-17s %3d s, tapped at 0, 1, 2 … s, let go at:%s%n", files[c].getName(), s.size() / 5, line);
        }
        int held = 0, pairs = 0;
        StringBuilder which = new StringBuilder();
        for (int i = 0; i < clips.size(); i++) for (int j = 0; j < clips.size(); j++) if (i != j) {
            List<TapHold.Shot> x = clips.get(i), y = clips.get(j);
            for (int k = 0; k < 6; k++) {
                int p = k * (x.size() - 8) / 6, q = k * (y.size() - 8) / 6;
                TapHold h = new TapHold(0.5f, 0.5f);
                boolean let = false;
                for (int n = 0; n < 7; n++) h.look(n * 200L, x.get(p + n));
                for (int n = 0; n < 7 && !let; n++) let = h.look((7 + n) * 200L, y.get(q + n));
                pairs++;
                if (!let) { held++; if (held < 15) which.append(String.format("  %s@%d → %s@%d scene %.2f spot %.2f%n", files[i].getName(), p / 5, files[j].getName(), q / 5, h.getScene(), h.getSpot())); }
            }
        }
        System.out.printf("From one clip's scene to another's: held on in %d of %d%n%s", held, pairs, which);
    }
}
