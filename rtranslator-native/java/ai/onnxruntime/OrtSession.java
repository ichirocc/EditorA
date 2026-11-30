package ai.onnxruntime;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.AbstractMap;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** Drop-in replacement of onnxruntime's OrtSession, running the Rust interpreter. */
public class OrtSession implements AutoCloseable {
    private long handle;
    private final List<String> inputNames;
    private final List<String> outputNames;

    OrtSession(String path, int optLevel) throws OrtException {
        handle = nativeLoad(path, optLevel);
        inputNames = java.util.Arrays.asList(nativeNames(handle, false));
        outputNames = java.util.Arrays.asList(nativeNames(handle, true));
    }

    public Set<String> getInputNames() { return new LinkedHashSet<>(inputNames); }
    public Set<String> getOutputNames() { return new LinkedHashSet<>(outputNames); }
    public long getNumInputs() { return inputNames.size(); }
    public long getNumOutputs() { return outputNames.size(); }

    public Result run(Map<String, ? extends OnnxTensor> inputs) throws OrtException {
        return run(inputs, new LinkedHashSet<>(outputNames));
    }

    public Result run(Map<String, ? extends OnnxTensor> inputs, Set<String> requestedOutputs) throws OrtException {
        if (handle == 0) throw new OrtException("session is closed");
        int n = inputs.size();
        String[] names = new String[n];
        int[] types = new int[n];
        long[][] shapes = new long[n][];
        Object[] datas = new Object[n];
        int i = 0;
        for (Map.Entry<String, ? extends OnnxTensor> e : inputs.entrySet()) {
            OnnxTensor t = e.getValue();
            names[i] = e.getKey();
            types[i] = t.type().onnxCode;
            shapes[i] = t.shape();
            datas[i] = t.type() == OnnxJavaType.STRING ? t.strings() : t.bytes();
            i++;
        }
        String[] outs = new String[requestedOutputs.size()];
        i = 0;
        for (String o : outputNames) if (requestedOutputs.contains(o)) outs[i++] = o;
        for (String o : requestedOutputs) if (!outputNames.contains(o)) throw new OrtException("unknown output " + o);
        Object[] r = nativeRun(handle, names, types, shapes, datas, outs);
        OnnxValue[] values = new OnnxValue[outs.length];
        boolean[] owned = new boolean[outs.length];
        for (int k = 0; k < outs.length; k++) {
            OnnxJavaType t = OnnxJavaType.fromCode(((int[]) r[3 * k])[0]);
            long[] shape = (long[]) r[3 * k + 1];
            if (t == OnnxJavaType.STRING) {
                values[k] = new OnnxTensor(null, (String[]) r[3 * k + 2], shape, t);
            } else {
                byte[] b = (byte[]) r[3 * k + 2];
                ByteBuffer buf = ByteBuffer.allocateDirect(b.length).order(ByteOrder.LITTLE_ENDIAN);
                buf.put(b);
                buf.clear();
                values[k] = new OnnxTensor(buf, null, shape, t);
            }
            owned[k] = true;
        }
        return new Result(outs, values, owned);
    }

    @Override
    public void close() {
        if (handle != 0) {
            nativeClose(handle);
            handle = 0;
        }
    }

    private static native long nativeLoad(String path, int optLevel) throws OrtException;
    private static native void nativeClose(long handle);
    private static native String[] nativeNames(long handle, boolean outputs);
    private static native Object[] nativeRun(long handle, String[] names, int[] types, long[][] shapes, Object[] datas, String[] outNames) throws OrtException;

    /** Session options: the optimisation level selects the graph rewrites; the rest is accepted for API compatibility. */
    public static class SessionOptions implements AutoCloseable {
        public enum OptLevel { NO_OPT, BASIC_OPT, EXTENDED_OPT, ALL_OPT }
        public enum ExecutionMode { SEQUENTIAL, PARALLEL }

        /** onnxruntime's default is ALL_OPT; the level decides which graph rewrites are reproduced. */
        int optLevel = 99;

        public SessionOptions() {}
        public void setOptimizationLevel(OptLevel level) {
            optLevel = level == OptLevel.NO_OPT ? 0 : level == OptLevel.BASIC_OPT ? 1 : level == OptLevel.EXTENDED_OPT ? 2 : 99;
        }
        public void setMemoryPatternOptimization(boolean v) {}
        public void setCPUArenaAllocator(boolean v) {}
        public void setIntraOpNumThreads(int n) {}
        public void setInterOpNumThreads(int n) {}
        public void setExecutionMode(ExecutionMode m) {}
        public void registerCustomOpLibrary(String path) {}
        public void addConfigEntry(String k, String v) {}
        @Override public void close() {}
    }

    /** Session outputs; the private (String[], OnnxValue[], boolean[]) constructor is used reflectively by RTranslator. */
    public static class Result implements AutoCloseable, Iterable<Map.Entry<String, OnnxValue>> {
        private final String[] names;
        private final OnnxValue[] values;
        private final boolean[] ownedByResult;
        private boolean closed;

        private Result(String[] names, OnnxValue[] values, boolean[] ownedByResult) {
            this.names = names;
            this.values = values;
            this.ownedByResult = ownedByResult;
        }

        public int size() { return names.length; }

        public OnnxValue get(int index) { return values[index]; }

        public Optional<OnnxValue> get(String key) {
            for (int i = 0; i < names.length; i++) if (names[i].equals(key)) return Optional.of(values[i]);
            return Optional.empty();
        }

        @Override
        public Iterator<Map.Entry<String, OnnxValue>> iterator() {
            List<Map.Entry<String, OnnxValue>> l = new ArrayList<>();
            for (int i = 0; i < names.length; i++) l.add(new AbstractMap.SimpleImmutableEntry<>(names[i], values[i]));
            return l.iterator();
        }

        @Override
        public void close() {
            if (closed) return;
            closed = true;
            for (int i = 0; i < values.length; i++) if (ownedByResult[i] && values[i] != null) values[i].close();
        }
    }
}
