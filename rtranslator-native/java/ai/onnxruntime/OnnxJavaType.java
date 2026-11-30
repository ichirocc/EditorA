package ai.onnxruntime;

/** Element types (subset used by RTranslator), with their ONNX dtype codes. */
public enum OnnxJavaType {
    FLOAT(1, 4), UINT8(2, 1), INT8(3, 1), INT32(6, 4), INT64(7, 8), STRING(8, 0), BOOL(9, 1);

    final int onnxCode;
    final int size;

    OnnxJavaType(int onnxCode, int size) { this.onnxCode = onnxCode; this.size = size; }

    static OnnxJavaType fromCode(int code) {
        for (OnnxJavaType t : values()) if (t.onnxCode == code) return t;
        throw new IllegalArgumentException("unsupported ONNX type " + code);
    }
}
