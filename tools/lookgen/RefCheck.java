import com.authrec.lookgen.RefModel;
import java.io.*;
import java.nio.*;
import java.nio.file.*;

/** check_ref.py's helper: runs the app's RefModel on pictures (float32 LE, n×64×64×3), writes
 *  features (n×272) and raw outputs (n×38) the same way. */
public class RefCheck {
    public static void main(String[] a) throws Exception {
        RefModel m = new RefModel(new FileInputStream(a[0]));
        FloatBuffer in = ByteBuffer.wrap(Files.readAllBytes(Paths.get(a[1]))).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        int px = 64 * 64 * 3;
        int n = in.remaining() / px;
        ByteBuffer out = ByteBuffer.allocate(n * (272 + 38) * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) {
            float[] x = new float[px];
            in.get(x);
            float[] f = RefModel.Companion.features(x);
            for (float v : f) out.putFloat(v);
            for (float v : m.forward(f)) out.putFloat(v);
        }
        Files.write(Paths.get(a[2]), out.array());
    }
}
