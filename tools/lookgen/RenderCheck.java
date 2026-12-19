import com.authrec.color.*;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;

/**
 * The app's own Looks.render over a list of scene-linear colours, for check_kotlin.py.
 *   RenderCheck <params.txt> <in.f64> <out.f64>   (little-endian doubles, 3 per colour)
 * params.txt: key=value lines as tools/lookpreview uses (lists comma-separated).
 */
public class RenderCheck {
    public static void main(String[] a) throws Exception {
        Map<String, String> m = new HashMap<>();
        for (String line : Files.readAllLines(Paths.get(a[0]))) { int i = line.indexOf('='); if (i > 0) m.put(line.substring(0, i).trim(), line.substring(i + 1).trim()); }
        LookParams p = new LookParams(f(m, "exposure", 0), f(m, "contrast", 0), f(m, "highlights", 0), f(m, "shadows", 0), f(m, "fade", 0),
            f(m, "temperature", 0), f(m, "tint", 0), f(m, "saturation", 1), f(m, "vibrance", 0), f(m, "shadowHue", 210), f(m, "shadowTint", 0),
            f(m, "highlightHue", 40), f(m, "highlightTint", 0), "true".equals(m.get("mono")), list(m, "mixHue"), list(m, "mixSat"), list(m, "mixLum"));
        ByteBuffer in = ByteBuffer.wrap(Files.readAllBytes(Paths.get(a[1]))).order(ByteOrder.LITTLE_ENDIAN);
        int n = in.remaining() / 24;
        ByteBuffer out = ByteBuffer.allocate(n * 24).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) {
            double[] c = Looks.INSTANCE.render(new double[]{in.getDouble(), in.getDouble(), in.getDouble()}, p);
            for (double v : c) out.putDouble(v);
        }
        Files.write(Paths.get(a[2]), out.array());
    }
    static float f(Map<String, String> m, String k, float d) { return m.containsKey(k) ? Float.parseFloat(m.get(k)) : d; }
    static List<Float> list(Map<String, String> m, String k) {
        List<Float> out = new ArrayList<>();
        for (String s : m.getOrDefault(k, "").split(",")) if (!s.isBlank()) out.add(Float.parseFloat(s.trim()));
        while (out.size() < 8) out.add(0f);
        return out;
    }
}
