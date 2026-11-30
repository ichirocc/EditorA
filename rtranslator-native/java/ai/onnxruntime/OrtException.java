package ai.onnxruntime;

/** Drop-in replacement: errors from the Rust ONNX interpreter. */
public class OrtException extends Exception {
    public OrtException(String message) { super(message); }
}
