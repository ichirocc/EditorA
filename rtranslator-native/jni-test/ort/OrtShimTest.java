import ai.onnxruntime.*;
import java.io.*;
import java.lang.reflect.*;
import java.nio.*;
import java.util.*;

/** Host test of the drop-in ai.onnxruntime package: runs models through the
 *  Java API and compares outputs with arm64 onnxruntime dumps (dump format of
 *  tools/ort_dump_arm). Also exercises the reflective calls RTranslator makes. */
public class OrtShimTest {
    static Map<String, Object[]> readDump(String p) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(p)));
        Map<String, Object[]> m = new LinkedHashMap<>();
        byte[] b4 = new byte[4], b8 = new byte[8];
        while (in.available() > 0) {
            in.readFully(b4); int nl = ByteBuffer.wrap(b4).order(ByteOrder.LITTLE_ENDIAN).getInt();
            byte[] nb = new byte[nl]; in.readFully(nb);
            in.readFully(b4); int code = ByteBuffer.wrap(b4).order(ByteOrder.LITTLE_ENDIAN).getInt();
            in.readFully(b4); int nd = ByteBuffer.wrap(b4).order(ByteOrder.LITTLE_ENDIAN).getInt();
            long[] shape = new long[nd]; long n = 1;
            for (int i = 0; i < nd; i++) { in.readFully(b8); shape[i] = ByteBuffer.wrap(b8).order(ByteOrder.LITTLE_ENDIAN).getLong(); n *= shape[i]; }
            int es = code == 1 || code == 6 ? 4 : code == 7 ? 8 : 1;
            byte[] data = new byte[(int) (n * es)]; in.readFully(data);
            m.put(new String(nb, "UTF-8"), new Object[]{code, shape, data});
        }
        return m;
    }

    static OnnxTensor tensor(OrtEnvironment env, Object[] v) throws OrtException {
        int code = (Integer) v[0]; long[] shape = (long[]) v[1]; byte[] d = (byte[]) v[2];
        ByteBuffer bb = ByteBuffer.wrap(d).order(ByteOrder.LITTLE_ENDIAN);
        switch (code) {
            case 1: return OnnxTensor.createTensor(env, bb.asFloatBuffer(), shape);
            case 7: return OnnxTensor.createTensor(env, bb.asLongBuffer(), shape);
            case 6: return OnnxTensor.createTensor(env, bb.asIntBuffer(), shape);
            case 9: { ByteBuffer dir = ByteBuffer.allocateDirect(d.length); dir.put(d); dir.clear(); return OnnxTensor.createTensor(env, dir, shape, OnnxJavaType.BOOL); }
            default: throw new RuntimeException("code " + code);
        }
    }

    public static void main(String[] a) throws Exception {
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        int fails = 0;
        for (int k = 0; k + 1 < a.length; k += 2) {
            Map<String, Object[]> dump = readDump(a[k + 1]);
            try (OrtSession.SessionOptions so = new OrtSession.SessionOptions()) {
                so.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.EXTENDED_OPT);
                OrtSession s = env.createSession(a[k], so);
                Map<String, OnnxTensor> in = new HashMap<>();
                for (Map.Entry<String, Object[]> e : dump.entrySet())
                    if (e.getKey().startsWith("@in:")) in.put(e.getKey().substring(4), tensor(env, e.getValue()));
                try (OrtSession.Result r = s.run(in)) {
                    int same = 0, diff = 0;
                    for (Map.Entry<String, OnnxValue> e : r) {
                        Object[] ref = dump.get(e.getKey());
                        if (ref == null) continue;
                        Method gb = e.getValue().getClass().getDeclaredMethod("getBuffer");   // as CacheContainerNative does
                        gb.setAccessible(true);
                        ByteBuffer buf = ((ByteBuffer) gb.invoke(e.getValue())).duplicate();
                        byte[] got = new byte[((byte[]) ref[2]).length]; buf.clear(); buf.get(got);
                        if (Arrays.equals(got, (byte[]) ref[2]) && Arrays.equals(((OnnxTensor) e.getValue()).getInfo().getShape(), (long[]) ref[1])) same++; else diff++;
                    }
                    System.out.println(new File(a[k]).getName() + ": " + same + " outputs identical to arm64 ORT, " + diff + " different");
                    if (diff > 0 || same == 0) fails++;
                    // getValue() and the reflective Result constructor
                    OnnxValue first = r.get(0);
                    Object v = first.getValue();
                    Constructor<OrtSession.Result> c = OrtSession.Result.class.getDeclaredConstructor(String[].class, OnnxValue[].class, boolean[].class);
                    c.setAccessible(true);
                    OrtSession.Result rr = c.newInstance(new String[]{"x"}, new OnnxValue[]{first}, new boolean[]{false});
                    if (!rr.get("x").isPresent() || v == null) { System.out.println("reflection/getValue FAILED"); fails++; }
                }
                s.close();
            }
        }
        System.out.println(fails == 0 ? "ALL OK" : ("FAILURES: " + fails));
        System.exit(fails == 0 ? 0 : 1);
    }
}
