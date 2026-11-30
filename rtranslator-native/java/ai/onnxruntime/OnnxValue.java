package ai.onnxruntime;

/** Drop-in replacement of onnxruntime's OnnxValue. */
public interface OnnxValue extends AutoCloseable {
    Object getValue() throws OrtException;
    @Override void close();
}
