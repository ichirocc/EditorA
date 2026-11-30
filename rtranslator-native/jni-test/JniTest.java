import nie.translator.rtranslator.tools.nn.CacheContainerNative;
import nie.translator.rtranslator.voice_translation.neural_networks.translation.*;
import java.nio.*; import java.nio.file.*; import java.util.Arrays;
public class JniTest {
    static int fails = 0;
    static void check(boolean ok, String what) { System.out.println((ok ? "PASS " : "FAIL ") + what); if (!ok) fails++; }
    public static void main(String[] a) throws Exception {
        System.load(a[0]);
        // CacheContainer: 2 layers, batch 3, block 2x1x2
        CacheContainerNative cc = new CacheContainerNative();
        long h = cc.initialize(2, 3, 2, 1, 2);
        ByteBuffer[] bufs = new ByteBuffer[2];
        for (int l = 0; l < 2; l++) { bufs[l] = ByteBuffer.allocateDirect(3*4*4).order(ByteOrder.nativeOrder());
            for (int i = 0; i < 12; i++) bufs[l].putFloat(i*4, l*100 + i); cc.insertValues(h, l, bufs[l]); }
        cc.reorder(h, new int[]{2, 0, 0});
        FloatBuffer fb = cc.getBuffer(h, 1).order(ByteOrder.nativeOrder()).asFloatBuffer();
        check(fb.get(0) == 108 && fb.get(4) == 100 && fb.get(8) == 100, "CacheContainer reorder via JNI");
        cc.close(h);
        // SentencePiece (NLLB model)
        SentencePieceProcessorJava sp = new SentencePieceProcessorJava();
        long p = sp.SentencePieceProcessorNative(); sp.LoadNative(p, a[1]);
        int[] ids = sp.encodeNative(p, "Hello world, こんにちは");
        System.out.println("  ids=" + Arrays.toString(ids));
        check(ids.length > 0 && sp.decodeNative(p, ids).equals("Hello world, こんにちは"), "SentencePiece encode/decode round trip");
        check(sp.PieceToIDNative(p, "▁Hello") == ids[0] && sp.IDToPieceNative(p, ids[0]).equals("▁Hello"), "SentencePiece PieceToID/IDToPiece");
        // fastText
        LanguageDetector ld = new LanguageDetector(); long f = ld.initFastText(); ld.loadModel(f, a[2]);
        String l1 = ld.predictLanguage(f, "これは日本語の文章です", 0.0), l2 = ld.predictLanguage(f, "Ceci est une phrase en français", 0.0);
        check(l1.equals("ja") && l2.equals("fr") && ld.predictLanguage(f, "", 0.0).equals("und"), "fastText predictLanguage (" + l1 + "," + l2 + ")");
        ld.release(f);
        // Dictionary
        DictionaryTranslator.initializeServiceNative(a[3]);
        DictionaryTranslator.loadDictionaryNative("jpn"); DictionaryTranslator.loadDictionaryNative("deu");
        String[] w = DictionaryTranslator.translateWordNative("猫", "jpn", "deu");
        check(Arrays.asList(w).contains("katze") && DictionaryTranslator.containsWordNative("cat", "eng"), "Dictionary translateWord 猫 -> " + w[0] + "...");
        boolean threw = false; try { DictionaryTranslator.translateWordNative("x", "fra", "eng"); } catch (RuntimeException e) { threw = e.getMessage().contains("Missing loaded dict"); }
        check(threw, "Dictionary throws RuntimeException for unloaded language");
        DictionaryTranslator.cleanupNative();
        // Bergamot: ja <-> en, and pivot ja -> de
        String jaen = new String(Files.readAllBytes(Paths.get(a[4]))), enja = new String(Files.readAllBytes(Paths.get(a[5]))), ende = new String(Files.readAllBytes(Paths.get(a[6])));
        BergamotTranslator.initializeServiceNative();
        BergamotTranslator.loadModelIntoCacheNative(jaen, enja, "ja");
        BergamotTranslator.loadModelIntoCacheNative(ende, ende, "de");
        String en = BergamotTranslator.translateMultipleNative(new String[]{"今日はとても良い天気です。散歩に行きましょう。"}, "ja", "en")[0];
        String ja = BergamotTranslator.translateMultipleNative(new String[]{"Hello, how are you?"}, "en", "ja")[0];
        String de = BergamotTranslator.translateMultipleNative(new String[]{"彼らは冷蔵庫を階段の上まで運び上げた。"}, "ja", "de")[0];
        System.out.println("  ja->en: " + en + "\n  en->ja: " + ja + "\n  ja->de: " + de);
        check(en.equals("It's very good weather today.Let's go for a walk.") && ja.equals("こんにちは、お気持ちですか?") && de.equals("Sie trugen den Kühlschrank die Treppe hinauf."), "Bergamot translate + pivot via JNI");
        BergamotTranslator.cleanupNative();
        System.out.println(fails == 0 ? "ALL JNI TESTS PASSED" : (fails + " FAILURES")); System.exit(fails);
    }
}
