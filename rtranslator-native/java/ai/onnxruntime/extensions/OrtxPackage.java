package ai.onnxruntime.extensions;

/** The extension operators (BpeDecoder) are built into the Rust interpreter. */
public final class OrtxPackage {
    private OrtxPackage() {}
    public static String getLibraryPath() { return ""; }
}
