package ai.onnxruntime;

/** Drop-in replacement: a process-wide environment (no native state). */
public final class OrtEnvironment implements AutoCloseable {
    static {
        System.loadLibrary("rtranslator_native");
    }

    private static final OrtEnvironment INSTANCE = new OrtEnvironment();

    private OrtEnvironment() {}

    public static OrtEnvironment getEnvironment() { return INSTANCE; }
    public static OrtEnvironment getEnvironment(OrtLoggingLevel level) { return INSTANCE; }
    public static OrtEnvironment getEnvironment(String name) { return INSTANCE; }
    public static OrtEnvironment getEnvironment(OrtLoggingLevel level, String name) { return INSTANCE; }

    public OrtSession createSession(String modelPath) throws OrtException {
        return new OrtSession(modelPath, 99);
    }

    public OrtSession createSession(String modelPath, OrtSession.SessionOptions options) throws OrtException {
        return new OrtSession(modelPath, options == null ? 99 : options.optLevel);
    }

    @Override public void close() {}
}
