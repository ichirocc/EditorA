package nie.translator.rtranslator.voice_translation.neural_networks.translation;
public class DictionaryTranslator {
    public static native void initializeServiceNative(String dbPath);
    public static native void loadDictionaryNative(String lang);
    public static native void unloadDictionaryNative(String lang);
    public static native String[] translateWordNative(String word, String srcLang, String trgLang);
    public static native boolean containsWordNative(String word, String lang);
    public static native void cleanupNative();
}
