package nie.translator.rtranslator.voice_translation.neural_networks.translation;
public class LanguageDetector {
    public native long initFastText();
    public native void loadModel(long ptr, String path);
    public native String predictLanguage(long ptr, String text, double confidenceThreshold);
    public native void release(long ptr);
}
