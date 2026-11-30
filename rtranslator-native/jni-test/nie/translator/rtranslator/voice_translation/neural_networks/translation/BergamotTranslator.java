package nie.translator.rtranslator.voice_translation.neural_networks.translation;
public class BergamotTranslator {
    public static native void initializeServiceNative();
    public static native void loadModelIntoCacheNative(String toEngCfg, String fromEngCfg, String lang);
    public static native void unloadModelFromCacheNative(String lang);
    public static native String[] translateMultipleNative(String[] inputs, String srcLang, String trgLang);
    public static native void cleanupNative();
}
