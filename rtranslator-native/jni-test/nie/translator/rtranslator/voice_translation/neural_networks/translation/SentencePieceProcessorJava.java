package nie.translator.rtranslator.voice_translation.neural_networks.translation;
public class SentencePieceProcessorJava {
    public native long SentencePieceProcessorNative();
    public native void LoadNative(long processor, String vocab_file);
    public native int[] encodeNative(long processor, String text);
    public native int PieceToIDNative(long processor, String token);
    public native String IDToPieceNative(long processor, int id);
    public native String decodeNative(long processor, int[] ids);
}
