package nie.translator.rtranslator.tools.nn;
import java.nio.ByteBuffer;
public class CacheContainerNative {
    public native long initialize(int d1, int d2, int d3, int d4, int d5);
    public native void insertValues(long p, int index, ByteBuffer data);
    public native void reorder(long p, int[] indexes);
    public native ByteBuffer getBuffer(long p, int index);
    public native void close(long p);
}
