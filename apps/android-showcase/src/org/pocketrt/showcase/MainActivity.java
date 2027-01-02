package org.pocketrt.showcase;

import android.app.Activity;
import android.app.Dialog;
import android.content.ClipData;
import android.content.Intent;
import android.content.IntentFilter;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.pdf.PdfRenderer;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.os.PowerManager;
import android.provider.OpenableColumns;
import android.speech.RecognizerIntent;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.ForegroundColorSpan;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;
import org.pocketrt.PocketNative;
import org.pocketrt.showcase.DesignSystem.AppColors;
import org.pocketrt.showcase.DesignSystem.AppRadius;
import org.pocketrt.showcase.DesignSystem.AppSpacing;
import org.pocketrt.showcase.DesignSystem.AppType;
import org.pocketrt.showcase.DesignSystem.ButtonVariant;
import org.pocketrt.showcase.DesignSystem.SparklineView;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * PocketRT Android Client — Enterprise Minimalist UI & On-Device Performance Profiler.
 *
 * Strictly obeys DesignSystem tokens:
 *  - Semantic tokens only; zero raw hex colors; brand primary <= 10% screen area
 *  - Strict 4dp spacing grid (4/8/12/16/24/32); zero capsules/pills (8/12/16/24dp radii)
 *  - Tabular numerals ("tnum") across all latency, throughput, and memory counters
 *  - Minimalist Vico-spec per-token decode sparkline, TTFT/P50/P95/P99 latency, thermal soak,
 *    KV/Speculative A/B matrix, memory breakdown + live Trim KV, and baseline diff history
 */
public final class MainActivity extends Activity {

    private static final int REQ_PICK_IMAGE       = 1001;
    private static final int REQ_PICK_GGUF        = 1002;
    private static final int REQ_PICK_CHAT_IMAGE  = 1003;
    private static final int REQ_PICK_PDF         = 1004;
    private static final int REQ_PICK_TAVERN_CARD = 1005;
    private static final int REQ_VOICE_INPUT      = 1006;

    private static final String[] SCHEMA_PRESET_NAMES = {"General", "Invoice", "Contact", "Custom"};
    private static final String[] SCHEMA_PRESETS = {
            "{\"type\":\"object\",\"properties\":{\"title\":{\"type\":\"string\",\"maxLength\":64},\"summary\":{\"type\":\"string\",\"maxLength\":128},\"value\":{\"type\":\"number\"}}}",
            "{\"type\":\"object\",\"properties\":{\"merchant\":{\"type\":\"string\",\"maxLength\":48},\"date\":{\"type\":\"string\",\"maxLength\":24},\"currency\":{\"type\":\"string\",\"maxLength\":8},\"total\":{\"type\":\"number\"}}}",
            "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"maxLength\":48},\"organization\":{\"type\":\"string\",\"maxLength\":64},\"email\":{\"type\":\"string\",\"maxLength\":64},\"phone\":{\"type\":\"string\",\"maxLength\":32}}}",
            "{\"type\":\"object\",\"properties\":{\"key\":{\"type\":\"string\",\"maxLength\":64},\"value\":{\"type\":\"string\",\"maxLength\":128}}}"
    };
    private static final String DEFAULT_SCHEMA = SCHEMA_PRESETS[0];

    private static final String[] STARTER_PROMPTS = {
            "用通俗的话讲讲为什么手机端跑大模型最怕脏内存暴涨？",
            "帮我记一笔今天中午瑞幸冰拿铁 26.5 元",
            "写一个零堆内存分配的现代 C++20 环形缓冲区"
    };

    private static final class ChatMsg {
        final String id = UUID.randomUUID().toString();
        final boolean isUser;
        String text;
        final String modelName;
        final Bitmap attachedImage;
        final List<Bitmap> attachedImages = new ArrayList<>();
        double tokPerSec;
        double prefillTokPerSec;
        double totalElapsedSec;
        String backendSummary = "";
        int forwardSteps;
        int jumpAheadTokens;
        int specDrafted;
        int specAccepted;
        double visionEncodeMs;
        double peakMemoryMb;
        int ctxUsed;
        int ctxMax;
        int genTokens;
        double ttftMs;
        double thinkDurationSec;
        String skillCardKind = "";
        final List<String> variants = new ArrayList<>();
        int activeVariantIndex = 0;
        final List<String> matchedLoreTitles = new ArrayList<>();
        long streamStartNs;
        boolean streaming;
        boolean cancelled;

        ChatMsg(boolean isUser, String text, String modelName, Bitmap img, boolean streaming) {
            this.isUser = isUser;
            this.text = text;
            this.modelName = modelName;
            this.attachedImage = img;
            this.streaming = streaming;
            this.streamStartNs = System.nanoTime();
        }
    }

    private static final class ModelEntry {
        final String label;
        final String modelPath;
        final String mmprojPath;
        final boolean hasVision;

        ModelEntry(String label, String modelPath, String mmprojPath) {
            this.label = label;
            this.modelPath = modelPath;
            this.mmprojPath = mmprojPath;
            this.hasVision = (mmprojPath != null && !mmprojPath.isEmpty());
        }
    }

    private static final class KernelRun {
        String gpu = "Vulkan";
        double neonMs, neonBw, vkMs, vkBw, nv12Ms, dirtyMb;
        double peakBw() { return Math.max(neonBw, vkBw); }
    }

    private static final class ModelProfileRun {
        int id;
        String modelLabel;
        String backendName;
        String kvLabel;
        boolean specOn;
        int promptTier;   // 0=32t, 1=256t, 2=1024t
        int maxTokens;
        int passes;       // 1 or 3
        double retentionPct; // pass3 / pass1 * 100 when passes==3
        String thermal;
        double ttftMs, prefillMs, decodeMs;
        int promptTok, genTok, steps, specDrafted, specAccepted;
        double effTps, stepTps, bwGbps;
        double p50Ms, p95Ms, p99Ms;
        int kvUsed, kvMax;
        double kvMb, arenaMb, dirtyMb, budgetMb, mmapMb;
        double batTempC, avgWatts, mahPer1kTok;
        long allocs;
        double[] tpsSeries = new double[0];
    }

    private static final class SweepPoint {
        int targetTok;
        int actualPromptTok;
        double prefillTps;
        double decodeTps;
        double ttftMs;
        double dirtyMb;
        double kvMb;
        double arenaMb;
    }

    private static final class SweepRun {
        String modelLabel;
        String backendName;
        String kvLabel;
        boolean specOn;
        String thermal;
        double retentionPct;
        double peakDirtyMb;
        double budgetMb;
        double mmapMb;
        int kvMax;
        final List<SweepPoint> points = new ArrayList<>();
    }

    private static final class ImportedRef {
        String device = "Reference";
        String mode = "";
        String model = "";
        double neonGbps, gpuGbps, nv12Ms, dirtyMb;
        double decodeTps, ttftMs, p50Ms, p95Ms;
        double retentionPct, peakDirtyMb;
        double[] tpsSeries = new double[0];
        double[] sweepDecode = new double[0];
    }

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean busy = new AtomicBoolean(false);

    private volatile long engineHandle = 0L;
    private volatile long sessionHandle = 0L;
    private ModelEntry loadedModel = null;
    private int loadedBackend = -1;
    private int loadedKvQuant = -1;
    private int loadedMaxContext = -1;

    private final List<ModelEntry> models = new ArrayList<>();
    private int selectedModelIdx = 0;
    private int selectedBackendIdx = 0; // 0=Auto, 1=Vulkan, 2=NEON
    private Bitmap selectedBitmap = null;
    private final List<Bitmap> selectedPdfPages = new ArrayList<>();
    private String selectedPdfName = "";

    // Navigation & Profiler State
    private int activeTab = 0;   // 0=Chat, 1=Performance, 2=Extract
    private int benchMode = 0;   // 0=Roofline, 1=Profiler, 2=Sweep
    private int profPromptTier = 0; // 0=32t, 1=256t, 2=1024t
    private int profMaxTokensIdx = 1; // 0=32, 1=64, 2=128
    private int profPassesIdx = 0;    // 0=1x, 1=Soak 3x
    private int profKvQuant = 0;      // 0=Auto, 1=Q8_0, 2=Q4_0, 3=Turbo3, 4=K8V3
    private int profMaxContextIdx = 0; // 0=Auto, 1=8K, 2=32K, 3=128K
    private boolean profSpecOn = true;

    private int selectedMaxContextTokens() {
        if (profMaxContextIdx == 1) return 8192;
        if (profMaxContextIdx == 2) return 32768;
        if (profMaxContextIdx == 3) return 131072;
        return 0;
    }

    private static String formatTokCount(int n) {
        if (n >= 1024) {
            if ((n % 1024) == 0) return (n / 1024) + "K";
            return String.format(Locale.US, "%.1fK", n / 1024.0);
        }
        return String.valueOf(n);
    }

    private static String formatMemoryFootprint(double mb) {
        if (mb >= 1024.0) {
            return String.format(Locale.US, "%.2f GB", mb / 1024.0);
        }
        return String.format(Locale.US, "%.1f MB", Math.max(0.1, mb));
    }

    private static String formatContextUsage(int used, int maxTokens) {
        if (maxTokens <= 0) return String.valueOf(used);
        double pct = (used * 100.0) / maxTokens;
        String pctStr;
        if (used <= 0) pctStr = "0%";
        else if (pct < 1.0) pctStr = String.format(Locale.US, "%.1f%%", Math.max(0.1, pct));
        else pctStr = String.format(Locale.US, "%.0f%%", Math.min(100.0, pct));
        return String.format(Locale.US, "%d / %s (%s)", used, formatTokCount(maxTokens), pctStr);
    }

    private static String extractQuantTag(String pathOrName) {
        if (pathOrName == null) return "GGUF";
        String up = pathOrName.toUpperCase(Locale.US);
        String[] known = {
                "IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K_M", "Q3_K_S", "Q3_K",
                "Q4_K_M", "Q4_K_S", "Q4_K", "Q4_0", "Q4_1",
                "Q5_K_M", "Q5_K_S", "Q5_K", "Q5_0", "Q5_1",
                "Q6_K", "Q8_0", "BF16", "F16", "FP16", "F32"
        };
        for (String q : known) {
            if (up.contains(q)) return q;
        }
        return "GGUF";
    }

    private static String kvQuantShortLabel(int code) {
        switch (code) {
            case 5: return "2-Zone LSE";
            case 4: return "K8V3";
            case 3: return "Turbo3";
            case 2: return "Q4_0";
            case 1: return "Q8_0";
            default: return "自适应 KV";
        }
    }

    private static String chatTemplateLabel(int code) {
        switch (code) {
            case 2: return "Llama-3";
            case 3: return "Gemma";
            case 4: return "Phi-3";
            case 5: return "Mistral";
            case 6: return "DeepSeek-R1";
            case 7: return "SmolVLM";
            default: return "ChatML";
        }
    }

    private String formatSingleUserPromptLocked(String userContent, boolean skipThink) {
        String formatted = PocketNative.nativeFormatChatPrompt(
                engineHandle, 0,
                new String[]{"user"},
                new String[]{userContent},
                true, !skipThink);
        if (formatted != null && !formatted.isEmpty()) return formatted;
        return "<|im_start|>user\n" + userContent + "<|im_end|>\n<|im_start|>assistant\n";
    }

    private KernelRun lastKernelRun = null;
    private KernelRun baselineKernelRun = null;
    private final List<ModelProfileRun> modelHistory = new ArrayList<>();
    private int baselineModelRunIdx = -1;
    private int nextRunSeq = 1;
    private SweepRun lastSweepRun = null;
    private ImportedRef importedRef = null;

    // Chat & Tavern state
    private ChatStore chatStore;
    private TavernStore tavernStore;
    private VoiceAssistant voiceAssistant;
    private LocalApiServer localApiServer;
    private final List<ChatMsg> chatMessages = new ArrayList<>();
    private boolean chatSkipThink = true;
    private int chatSkillMode = TavernStore.SKILL_FREE_CHAT;
    private boolean chatShowXRay = false;
    private int chatMaxTokens = 384;
    private float chatTemperature = 0.0f;
    private float chatMinP = 0.05f;
    private float chatTopP = 0.95f;
    private float chatRepeatPenalty = 1.10f;
    private String chatSystemPrompt = "";
    private Bitmap chatPendingBitmap = null;
    private final List<Bitmap> chatPendingBitmaps = new ArrayList<>();
    private volatile String chatCompactedSummary = "";
    private volatile int chatCompactedMsgCount = 0;
    private volatile String kvOwnedByChatSessionId = null;
    private volatile String probedChipName = Build.HARDWARE != null && !Build.HARDWARE.isEmpty() ? Build.HARDWARE : Build.MODEL;
    private volatile boolean probedHasI8mm = false;
    private volatile boolean probedHasDotProd = true;
    private volatile boolean probedHasVulkan = false;
    private volatile boolean probedHasQnn = false;
    private volatile int lastKnownCtxUsed = 0;
    private volatile int lastKnownCtxMax = 0;
    private volatile double lastKnownDirtyMb = 0.0;

    // Extract state
    private int extractPresetIdx = 0;
    private boolean extractShowRawSchema = false;
    private int extractOutputTab = 0; // 0=Fields, 1=JSON
    private String lastExtractRaw = "";
    private boolean lastExtractValid = false;
    private int lastExtractJumpAhead = 0;
    private String lastExtractTelemetry = "";

    // Top bar views
    private TextView tvMemTag;
    private TextView tvThermalTag;
    private TextView tvDeviceSpec;
    private TextView tvStatus;
    private Button btnPickModel;
    private Button btnPickBackend;
    private Button btnLoad;
    private Button btnImportGguf;

    // Bottom nav views (0=Chat, 1=Tavern, 2=Performance, 3=Extract)
    private final View[] navIndicators = new View[4];
    private final DesignSystem.NavIconView[] navIcons = new DesignSystem.NavIconView[4];
    private final TextView[] navLabels = new TextView[4];
    private final View[] tabPanels = new View[4];
    private LinearLayout llTavernContainer;

    // Performance Profiler views
    private Button btnModeKernel;
    private Button btnModeModel;
    private Button btnModeSweep;
    private Button btnCompareRef;
    private LinearLayout llConfigSection;
    private Button btnRunBench;
    private Button btnExportBench;
    private LinearLayout llBenchHero;
    private LinearLayout llCompareSection;
    private LinearLayout llCompareCard;
    private TextView tvCompareHeader;
    private LinearLayout llBenchMetrics;
    private LinearLayout llMemSection;
    private LinearLayout llMemCard;
    private LinearLayout llHistorySection;
    private LinearLayout llHistoryCard;

    // Chat views
    private Button btnChatHistory;
    private TextView tvChatKvTag;
    private Button btnCompactKv;
    private TextView tvChatTemplateTag;
    private TextView tvChatVoiceTag;
    private TextView tvChatXRayTag;
    private TextView tvChatApiTag;
    private Button btnNewChat;
    private LinearLayout llTavernActiveBanner;
    private TextView tvTavernBannerTitle;
    private TextView tvTavernBannerSub;
    private Button btnTavernDirector;
    private final Button[] btnSkillModes = new Button[4];
    private LinearLayout llSkillBar;
    private Button btnVoiceMic;
    private TextView tvChatChipBanner;
    private ScrollView svChat;
    private LinearLayout llChatWelcome;
    private TextView tvChatWelcomeSub;
    private LinearLayout llChatStarters;
    private LinearLayout llChatMessages;
    private LinearLayout llChatAttachStrip;
    private ImageView ivChatAttachThumb;
    private Button btnChatAttach;
    private Button btnToggleThink;
    private Button btnChatParams;
    private EditText etPrompt;
    private Button btnSend;
    private Button btnStopChat;

    // Extract views
    private ImageView ivPreview;
    private TextView tvImageStatus;
    private EditText etExtractInput;
    private final Button[] btnSchemaPresets = new Button[4];
    private Button btnToggleSchemaEditor;
    private EditText etSchema;
    private Button btnPickImage;
    private Button btnPickPdf;
    private Button btnClearImage;
    private Button btnExtract;
    private Button btnStopExtract;
    private LinearLayout llExtractOutSection;
    private LinearLayout llExtractOutCard;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        if (Build.VERSION.SDK_INT >= 21) {
            getWindow().setStatusBarColor(AppColors.SURFACE);
            getWindow().setNavigationBarColor(AppColors.SURFACE);
        }

        discoverModels();
        chatStore = new ChatStore(this);
        tavernStore = new TavernStore(this);
        voiceAssistant = new VoiceAssistant(this);
        initLocalApiServer();
        setContentView(buildRootView());
        loadActiveChatSessionIntoUi();
        if (Build.VERSION.SDK_INT >= 30) {
            WindowInsetsController wic = getWindow().getInsetsController();
            if (wic != null) {
                wic.setSystemBarsAppearance(
                        WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                                | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS,
                        WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                                | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS);
            }
        } else if (Build.VERSION.SDK_INT >= 26) {
            View decor = getWindow().getDecorView();
            decor.setSystemUiVisibility(decor.getSystemUiVisibility()
                    | View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR
                    | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        }
        probeHardwareAsync();
        refreshThermalTag();
        selectTab(0);
        selectBenchMode(0);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (engineHandle != 0L) PocketNative.nativeSetForeground(engineHandle, true);
        refreshThermalTag();
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (engineHandle != 0L) PocketNative.nativeSetForeground(engineHandle, false);
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level >= TRIM_MEMORY_UI_HIDDEN && sessionHandle != 0L && !busy.get()) {
            worker.execute(() -> {
                if (sessionHandle != 0L) PocketNative.nativeTrimUnusedKv(sessionHandle);
            });
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (localApiServer != null) localApiServer.stop();
        if (voiceAssistant != null) voiceAssistant.shutdown();
        long s = sessionHandle;
        if (s != 0L) PocketNative.nativeCancelSession(s);
        worker.execute(this::destroyEngineLocked);
        worker.shutdown();
    }

    private int dp(int v) { return DesignSystem.dp(this, v); }

    private double[] sampleBatteryTelemetry() {
        // Returns { tempC, voltageV, currentMa, chargeUah }
        double tempC = 0.0, voltV = 3.85, curMa = 0.0, chgUah = 0.0;
        try {
            Intent bi = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (bi != null) {
                int t10 = bi.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0);
                if (t10 > 0) tempC = t10 / 10.0;
                int mv = bi.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0);
                if (mv > 100) voltV = mv / 1000.0;
            }
            BatteryManager bm = (BatteryManager) getSystemService(BATTERY_SERVICE);
            if (bm != null) {
                long curRaw = bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW);
                if (curRaw != Long.MIN_VALUE && curRaw != 0) {
                    double absC = Math.abs((double) curRaw);
                    curMa = (absC > 25000.0) ? (absC / 1000.0) : absC;
                }
                long chg = bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER);
                if (chg != Long.MIN_VALUE && chg != 0) chgUah = (double) chg;
            }
        } catch (Throwable ignored) {}
        return new double[]{ tempC, voltV, curMa, chgUah };
    }

    private String queryThermalLabel() {
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
                if (pm != null) {
                    int st = pm.getCurrentThermalStatus();
                    if (st <= PowerManager.THERMAL_STATUS_NONE) return "Nominal";
                    if (st <= PowerManager.THERMAL_STATUS_LIGHT) return "Fair";
                    if (st <= PowerManager.THERMAL_STATUS_MODERATE) return "Moderate";
                    if (st <= PowerManager.THERMAL_STATUS_SEVERE) return "Serious";
                    return "Critical";
                }
            } catch (Throwable ignored) {}
        }
        return "Nominal";
    }

    private void refreshThermalTag() {
        if (tvThermalTag == null) return;
        String th = queryThermalLabel();
        tvThermalTag.setText(th);
        int fg = AppColors.ON_SURFACE_VARIANT;
        int bg = AppColors.SURFACE_HIGH;
        if ("Serious".equals(th) || "Critical".equals(th)) {
            fg = AppColors.ERROR;
            bg = AppColors.ERROR_CONTAINER;
        } else if ("Moderate".equals(th)) {
            fg = AppColors.WARNING;
            bg = AppColors.WARNING_CONTAINER;
        }
        tvThermalTag.setTextColor(fg);
        tvThermalTag.setBackground(DesignSystem.box(this, bg, AppColors.OUTLINE, AppRadius.TAG));
    }

    private View buildRootView() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(AppColors.BG);

        // ── 1. Top App Bar (Enterprise Light Surface + Edge-to-Edge WindowInsets) ──
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.VERTICAL);
        topBar.setBackgroundColor(AppColors.SURFACE);
        topBar.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S12));
        topBar.setOnApplyWindowInsetsListener((v, insets) -> {
            int topInset = (Build.VERSION.SDK_INT >= 30)
                    ? insets.getInsets(WindowInsets.Type.statusBars()).top
                    : insets.getSystemWindowInsetTop();
            v.setPadding(dp(AppSpacing.S16), topInset + dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S12));
            return insets;
        });

        LinearLayout titleRow = new LinearLayout(this);
        titleRow.setOrientation(LinearLayout.HORIZONTAL);
        titleRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView tvBrand = DesignSystem.text(this, "PocketRT", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false);
        TextView tvVerTag = DesignSystem.tag(this, "v" + PocketNative.nativeVersion(), AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE_HIGH);
        tvThermalTag = DesignSystem.tag(this, "Nominal", AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE_HIGH);
        tvMemTag = DesignSystem.tag(this, "0.0 MB", AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE_HIGH);

        LinearLayout left = new LinearLayout(this);
        left.setOrientation(LinearLayout.HORIZONTAL);
        left.setGravity(Gravity.CENTER_VERTICAL);
        DesignSystem.BrandLogoView brandLogo = new DesignSystem.BrandLogoView(this);
        LinearLayout.LayoutParams lpLogo = new LinearLayout.LayoutParams(dp(28), dp(28));
        lpLogo.setMargins(0, 0, dp(AppSpacing.S8), 0);
        left.addView(brandLogo, lpLogo);
        left.addView(tvBrand);
        LinearLayout.LayoutParams lpVer = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpVer.setMargins(dp(AppSpacing.S8), 0, 0, 0);
        left.addView(tvVerTag, lpVer);

        titleRow.addView(left, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        LinearLayout.LayoutParams lpTh = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpTh.setMargins(0, 0, dp(AppSpacing.S8), 0);
        titleRow.addView(tvThermalTag, lpTh);
        titleRow.addView(tvMemTag);
        topBar.addView(titleRow);

        // Model & Backend enterprise picker row (NO stock Spinner, NO filled primary button in header)
        LinearLayout modelRow = new LinearLayout(this);
        modelRow.setOrientation(LinearLayout.HORIZONTAL);
        modelRow.setGravity(Gravity.CENTER_VERTICAL);
        modelRow.setPadding(0, dp(AppSpacing.S12), 0, 0);

        btnPickModel = DesignSystem.selectorTrigger(this, currentModelTitle());
        btnPickModel.setOnClickListener(v -> openModelPicker());

        btnPickBackend = DesignSystem.selectorTrigger(this, backendOptionName(selectedBackendIdx));
        btnPickBackend.setOnClickListener(v -> openBackendPicker());

        btnLoad = DesignSystem.button(this, "Load", ButtonVariant.TONAL);
        btnLoad.setOnClickListener(v -> loadSelectedModelAsync(null));

        btnImportGguf = DesignSystem.button(this, "Import", ButtonVariant.OUTLINED);
        btnImportGguf.setOnClickListener(v -> launchGgufPicker());

        LinearLayout.LayoutParams lpMod = new LinearLayout.LayoutParams(0, dp(40), 1.55f);
        lpMod.setMargins(0, 0, dp(AppSpacing.S8), 0);
        LinearLayout.LayoutParams lpBe = new LinearLayout.LayoutParams(0, dp(40), 0.78f);
        lpBe.setMargins(0, 0, dp(AppSpacing.S8), 0);
        LinearLayout.LayoutParams lpLd = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40));
        lpLd.setMargins(0, 0, dp(AppSpacing.S8), 0);

        modelRow.addView(btnPickModel, lpMod);
        modelRow.addView(btnPickBackend, lpBe);
        modelRow.addView(btnLoad, lpLd);
        modelRow.addView(btnImportGguf, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40)));
        topBar.addView(modelRow);

        tvStatus = DesignSystem.text(this,
                models.isEmpty() ? "No local GGUF models imported" : models.size() + " local GGUF model(s) ready",
                AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
        tvStatus.setPadding(0, dp(AppSpacing.S8), 0, 0);
        topBar.addView(tvStatus);

        root.addView(topBar);
        root.addView(DesignSystem.divider(this));

        // ── 2. Active Tab Content Host (Chat | Tavern | Performance | Extract) ──
        FrameLayout content = new FrameLayout(this);
        tabPanels[0] = buildChatTab();
        tabPanels[1] = buildTavernTab();
        tabPanels[2] = buildPerformanceTab();
        tabPanels[3] = buildExtractTab();
        for (View p : tabPanels) {
            content.addView(p, new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        }
        root.addView(content, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // ── 3. Bottom Navigation Bar (24dp linear icons + 12sp label + 2dp bar — ZERO capsules) ──
        root.addView(DesignSystem.divider(this));
        LinearLayout navBar = new LinearLayout(this);
        navBar.setOrientation(LinearLayout.HORIZONTAL);
        navBar.setBackgroundColor(AppColors.SURFACE);
        navBar.setOnApplyWindowInsetsListener((v, insets) -> {
            int botInset = (Build.VERSION.SDK_INT >= 30)
                    ? insets.getInsets(WindowInsets.Type.navigationBars()).bottom
                    : insets.getSystemWindowInsetBottom();
            v.setPadding(0, 0, 0, botInset);
            return insets;
        });

        final String[] navTitles = {"对话", "酒馆", "性能", "提取"};
        final int[] iconKinds = {1, 3, 0, 2};
        for (int i = 0; i < 4; ++i) {
            final int idx = i;
            LinearLayout item = new LinearLayout(this);
            item.setOrientation(LinearLayout.VERTICAL);
            item.setGravity(Gravity.CENTER_HORIZONTAL);
            item.setMinimumHeight(dp(60));
            item.setOnClickListener(v -> selectTab(idx));

            View bar = new View(this);
            bar.setBackgroundColor(AppColors.TRANSPARENT);
            item.addView(bar, new LinearLayout.LayoutParams(dp(32), dp(2)));

            DesignSystem.NavIconView icon = new DesignSystem.NavIconView(this, iconKinds[i]);
            LinearLayout.LayoutParams lpIc = new LinearLayout.LayoutParams(dp(24), dp(24));
            lpIc.setMargins(0, dp(AppSpacing.S8), 0, dp(AppSpacing.S4));
            item.addView(icon, lpIc);

            TextView lbl = DesignSystem.text(this, navTitles[i], AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
            lbl.setGravity(Gravity.CENTER);
            lbl.setPadding(0, 0, 0, dp(AppSpacing.S8));
            item.addView(lbl);

            navIndicators[i] = bar;
            navIcons[i] = icon;
            navLabels[i] = lbl;
            navBar.addView(item, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        }
        root.addView(navBar);

        return root;
    }

    private String currentModelTitle() {
        if (models.isEmpty()) return "No model";
        if (selectedModelIdx < 0 || selectedModelIdx >= models.size()) selectedModelIdx = 0;
        return models.get(selectedModelIdx).label;
    }

    private String backendOptionName(int idx) {
        if (idx == 1) return "Vulkan";
        if (idx == 2) return "NEON";
        return "Auto";
    }

    private void openModelPicker() {
        if (models.isEmpty()) {
            launchGgufPicker();
            return;
        }
        List<String> names = new ArrayList<>();
        for (ModelEntry m : models) names.add(m.label);
        DesignSystem.showPickerDialog(this, "Select Local Model", names, selectedModelIdx, idx -> {
            selectedModelIdx = idx;
            btnPickModel.setText(currentModelTitle() + "  ▾");
            refreshChatHeader();
            if ((benchMode == 1 && modelHistory.isEmpty()) || (benchMode == 2 && lastSweepRun == null)) renderBenchView();
        });
    }

    private void openBackendPicker() {
        List<String> opts = Arrays.asList("Auto (Hybrid)", "Vulkan GPU", "Arm64 NEON");
        DesignSystem.showPickerDialog(this, "Compute Backend", opts, selectedBackendIdx, idx -> {
            selectedBackendIdx = idx;
            btnPickBackend.setText(backendOptionName(idx) + "  ▾");
        });
    }

    // =========================================================================
    // TAB 0: PRO ON-DEVICE PERFORMANCE PROFILER
    // =========================================================================
    private View buildPerformanceTab() {
        ScrollView sv = new ScrollView(this);
        sv.setFillViewport(true);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S32));

        LinearLayout perfHdr = new LinearLayout(this);
        perfHdr.setOrientation(LinearLayout.HORIZONTAL);
        perfHdr.setGravity(Gravity.CENTER_VERTICAL);
        perfHdr.addView(DesignSystem.text(this, "Performance", AppType.HEADLINE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        btnCompareRef = DesignSystem.button(this, "Compare", ButtonVariant.OUTLINED);
        btnCompareRef.setOnClickListener(v -> openCompareDialog());
        perfHdr.addView(btnCompareRef, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40)));
        col.addView(perfHdr);

        tvDeviceSpec = DesignSystem.text(this, "Probing silicon capabilities...", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
        tvDeviceSpec.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S16));
        col.addView(tvDeviceSpec);

        // Mode Switcher (recessed Light track + pure white 8dp active segment — zero capsules)
        LinearLayout seg = new LinearLayout(this);
        seg.setOrientation(LinearLayout.HORIZONTAL);
        seg.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.CONTROL));
        seg.setPadding(dp(AppSpacing.S4), dp(AppSpacing.S4), dp(AppSpacing.S4), dp(AppSpacing.S4));

        btnModeKernel = makeSegmentButton("Roofline");
        btnModeKernel.setOnClickListener(v -> selectBenchMode(0));
        btnModeModel = makeSegmentButton("Profiler");
        btnModeModel.setOnClickListener(v -> selectBenchMode(1));
        btnModeSweep = makeSegmentButton("Sweep");
        btnModeSweep.setOnClickListener(v -> selectBenchMode(2));

        seg.addView(btnModeKernel, new LinearLayout.LayoutParams(0, dp(36), 1f));
        seg.addView(btnModeModel, new LinearLayout.LayoutParams(0, dp(36), 1f));
        seg.addView(btnModeSweep, new LinearLayout.LayoutParams(0, dp(36), 1f));
        LinearLayout.LayoutParams lpSeg = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpSeg.setMargins(0, 0, 0, dp(AppSpacing.S16));
        col.addView(seg, lpSeg);

        // Hero KPI + Minimalist Sparkline / Context Scaling Curve Card
        llBenchHero = DesignSystem.card(this);
        LinearLayout.LayoutParams lpHero = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpHero.setMargins(0, 0, 0, dp(AppSpacing.S12));
        col.addView(llBenchHero, lpHero);

        // Primary Action Row: strictly ONE FILLED CTA (48dp) + secondary OUTLINED Export
        LinearLayout actionRow = new LinearLayout(this);
        actionRow.setOrientation(LinearLayout.HORIZONTAL);
        btnRunBench = DesignSystem.button(this, "Run Roofline", ButtonVariant.FILLED);
        btnRunBench.setOnClickListener(v -> runBenchmarkAsync());

        btnExportBench = DesignSystem.button(this, "Export", ButtonVariant.OUTLINED);
        btnExportBench.setEnabled(false);
        btnExportBench.setAlpha(0.38f);
        btnExportBench.setOnClickListener(v -> shareBenchReport());

        LinearLayout.LayoutParams lpRun = new LinearLayout.LayoutParams(0, dp(48), 1f);
        lpRun.setMargins(0, 0, dp(AppSpacing.S8), 0);
        actionRow.addView(btnRunBench, lpRun);
        actionRow.addView(btnExportBench, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48)));
        LinearLayout.LayoutParams lpAct = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpAct.setMargins(0, 0, 0, dp(AppSpacing.S24));
        col.addView(actionRow, lpAct);

        // Cross-Device Comparison Card (visible when reference JSON imported)
        llCompareSection = new LinearLayout(this);
        llCompareSection.setOrientation(LinearLayout.VERTICAL);
        llCompareSection.setVisibility(View.GONE);
        LinearLayout cmpHdr = new LinearLayout(this);
        cmpHdr.setOrientation(LinearLayout.HORIZONTAL);
        cmpHdr.setGravity(Gravity.CENTER_VERTICAL);
        tvCompareHeader = DesignSystem.sectionHeader(this, "Cross-Device Comparison");
        cmpHdr.addView(tvCompareHeader, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button btnClearCmp = DesignSystem.button(this, "Clear", ButtonVariant.TEXT);
        btnClearCmp.setOnClickListener(v -> {
            importedRef = null;
            updateCompareButton();
            renderBenchView();
        });
        cmpHdr.addView(btnClearCmp);
        llCompareSection.addView(cmpHdr);
        llCompareCard = DesignSystem.card(this);
        llCompareCard.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S4), dp(AppSpacing.S16), dp(AppSpacing.S4));
        llCompareSection.addView(llCompareCard);
        LinearLayout.LayoutParams lpCmp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpCmp.setMargins(0, 0, 0, dp(AppSpacing.S24));
        col.addView(llCompareSection, lpCmp);

        // At-a-Glance Visual Proof: PocketRT vs 传统方案 + 90题实测总榜 + 大白话KV说明
        col.addView(buildAtAGlanceSection());

        // Profiling Matrix Configuration Card (shown in Model Profiler mode)
        llConfigSection = new LinearLayout(this);
        llConfigSection.setOrientation(LinearLayout.VERTICAL);
        llConfigSection.addView(DesignSystem.sectionHeader(this, "Benchmark Matrix"));
        LinearLayout cfgCard = DesignSystem.card(this);
        cfgCard.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S8), dp(AppSpacing.S16), dp(AppSpacing.S8));
        cfgCard.addView(DesignSystem.optionRow(this, "Prompt", new String[]{"32t", "256t", "1024t"}, profPromptTier, i -> profPromptTier = i));
        cfgCard.addView(DesignSystem.divider(this));
        cfgCard.addView(DesignSystem.optionRow(this, "Output", new String[]{"32", "64", "128"}, profMaxTokensIdx, i -> profMaxTokensIdx = i));
        cfgCard.addView(DesignSystem.divider(this));
        cfgCard.addView(DesignSystem.optionRow(this, "Passes", new String[]{"1×", "Soak 3×"}, profPassesIdx, i -> profPassesIdx = i));
        cfgCard.addView(DesignSystem.divider(this));
        cfgCard.addView(DesignSystem.optionRow(this, "KV Quant", new String[]{"Auto", "Q8", "Q4", "T3", "K8V3"}, profKvQuant, i -> profKvQuant = i));
        cfgCard.addView(DesignSystem.divider(this));
        cfgCard.addView(DesignSystem.optionRow(this, "Context", new String[]{"Auto", "8K", "32K", "128K"}, profMaxContextIdx, i -> profMaxContextIdx = i));
        cfgCard.addView(DesignSystem.divider(this));
        cfgCard.addView(DesignSystem.optionRow(this, "Speculative", new String[]{"On", "Off"}, profSpecOn ? 0 : 1, i -> profSpecOn = (i == 0)));
        llConfigSection.addView(cfgCard);
        LinearLayout.LayoutParams lpCfg = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpCfg.setMargins(0, 0, 0, dp(AppSpacing.S24));
        col.addView(llConfigSection, lpCfg);

        // Detailed Telemetry Table
        col.addView(DesignSystem.sectionHeader(this, "Measured Telemetry"));
        llBenchMetrics = DesignSystem.card(this);
        llBenchMetrics.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S4), dp(AppSpacing.S16), dp(AppSpacing.S4));
        LinearLayout.LayoutParams lpMet = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpMet.setMargins(0, 0, 0, dp(AppSpacing.S24));
        col.addView(llBenchMetrics, lpMet);

        // Memory Breakdown + Live Trim KV Section (Model Profiler)
        llMemSection = new LinearLayout(this);
        llMemSection.setOrientation(LinearLayout.VERTICAL);
        LinearLayout memHdr = new LinearLayout(this);
        memHdr.setOrientation(LinearLayout.HORIZONTAL);
        memHdr.setGravity(Gravity.CENTER_VERTICAL);
        memHdr.addView(DesignSystem.sectionHeader(this, "Memory Breakdown"),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button btnTrimKv = DesignSystem.button(this, "Trim KV", ButtonVariant.TEXT);
        btnTrimKv.setOnClickListener(v -> trimUnusedKvAsync());
        memHdr.addView(btnTrimKv);
        llMemSection.addView(memHdr);
        llMemCard = DesignSystem.card(this);
        llMemSection.addView(llMemCard);
        LinearLayout.LayoutParams lpMem = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpMem.setMargins(0, 0, 0, dp(AppSpacing.S24));
        col.addView(llMemSection, lpMem);

        // Run History + A/B Baseline Comparison Section
        llHistorySection = new LinearLayout(this);
        llHistorySection.setOrientation(LinearLayout.VERTICAL);
        llHistorySection.addView(DesignSystem.sectionHeader(this, "Recent Runs · Tap to Pin Baseline"));
        llHistoryCard = DesignSystem.card(this);
        llHistoryCard.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S4), dp(AppSpacing.S16), dp(AppSpacing.S4));
        llHistorySection.addView(llHistoryCard);
        col.addView(llHistorySection);

        sv.addView(col);
        return sv;
    }

    private Button makeSegmentButton(String title) {
        Button b = new Button(this);
        b.setText(title);
        b.setAllCaps(false);
        b.setSingleLine(true);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
        b.setTypeface(DesignSystem.font(AppType.W_MEDIUM));
        b.setMinHeight(0);
        b.setMinimumHeight(dp(36));
        b.setStateListAnimator(null);
        b.setPadding(dp(AppSpacing.S12), 0, dp(AppSpacing.S12), 0);
        return b;
    }

    private void styleSegmentButton(Button b, boolean active) {
        b.setBackground(DesignSystem.box(this,
                active ? AppColors.SURFACE : AppColors.TRANSPARENT,
                active ? AppColors.OUTLINE_STRONG : 0, AppRadius.TAG));
        b.setTextColor(active ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT);
    }

    private String idleBenchButtonTitle() {
        if (benchMode == 0) return "Run Roofline";
        if (benchMode == 2) return "Run Context Sweep";
        return "Run Profiler";
    }

    private void selectBenchMode(int mode) {
        benchMode = mode;
        styleSegmentButton(btnModeKernel, mode == 0);
        styleSegmentButton(btnModeModel, mode == 1);
        styleSegmentButton(btnModeSweep, mode == 2);
        llConfigSection.setVisibility(mode == 1 ? View.VISIBLE : View.GONE);
        if (!busy.get()) btnRunBench.setText(idleBenchButtonTitle());
        renderBenchView();
    }

    private void updateCompareButton() {
        if (btnCompareRef == null) return;
        if (importedRef != null) {
            String shortDev = importedRef.device.length() > 14
                    ? importedRef.device.substring(0, 14) + "…"
                    : importedRef.device;
            btnCompareRef.setText("vs " + shortDev);
            btnCompareRef.setTextColor(AppColors.PRIMARY);
            btnCompareRef.setBackground(DesignSystem.box(this, AppColors.PRIMARY_CONTAINER, AppColors.PRIMARY, AppRadius.CONTROL));
        } else {
            btnCompareRef.setText("Compare");
            btnCompareRef.setTextColor(AppColors.ON_SURFACE);
            btnCompareRef.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        }
    }

    private void openCompareDialog() {
        DesignSystem.showJsonImportDialog(this, "Cross-Device Compare", importedRef != null, raw -> {
            ImportedRef parsed = parseImportedReport(raw);
            if (parsed == null) {
                tvStatus.setText("Invalid PocketRT JSON / Markdown report");
                return;
            }
            importedRef = parsed;
            updateCompareButton();
            tvStatus.setText("Loaded reference: " + parsed.device + (parsed.mode.isEmpty() ? "" : " (" + parsed.mode + ")"));
            renderBenchView();
            DesignSystem.animateReveal(this, llCompareSection);
        }, () -> {
            importedRef = null;
            updateCompareButton();
            renderBenchView();
        });
    }

    private ImportedRef parseImportedReport(String raw) {
        try {
            String text = raw.trim();
            int fence = text.indexOf("```json");
            if (fence >= 0) {
                int start = text.indexOf('{', fence);
                int end = text.indexOf("```", fence + 7);
                if (start >= 0 && end > start) text = text.substring(start, end).trim();
            } else {
                int start = text.indexOf('{');
                int end = text.lastIndexOf('}');
                if (start >= 0 && end > start) text = text.substring(start, end + 1);
            }
            JSONObject j = new JSONObject(text);
            ImportedRef ref = new ImportedRef();
            ref.device = j.optString("device", j.optString("model", "Reference")).trim();
            if (ref.device.isEmpty()) ref.device = "Reference";
            ref.mode = j.optString("mode", "");
            ref.model = j.optString("model", "");
            ref.neonGbps = j.optDouble("neon_gbps", 0);
            ref.gpuGbps = j.optDouble("gpu_gbps", j.optDouble("metal_gbps", j.optDouble("vulkan_gbps", 0)));
            ref.nv12Ms = j.optDouble("nv12_ms", 0);
            ref.dirtyMb = j.optDouble("dirty_mb", 0);
            ref.decodeTps = j.optDouble("decode_tps", 0);
            ref.ttftMs = j.optDouble("ttft_ms", 0);
            ref.p50Ms = j.optDouble("itl_p50_ms", 0);
            ref.p95Ms = j.optDouble("itl_p95_ms", 0);
            ref.retentionPct = j.optDouble("retention_pct", 0);
            ref.peakDirtyMb = j.optDouble("peak_dirty_mb", ref.dirtyMb);

            JSONArray ts = j.optJSONArray("tps_series");
            if (ts != null && ts.length() >= 2) {
                ref.tpsSeries = new double[ts.length()];
                for (int i = 0; i < ts.length(); ++i) ref.tpsSeries[i] = ts.optDouble(i, 0);
            }
            JSONArray sp = j.optJSONArray("sweep_points");
            if (sp != null && sp.length() >= 2) {
                ref.sweepDecode = new double[sp.length()];
                for (int i = 0; i < sp.length(); ++i) {
                    JSONObject pt = sp.optJSONObject(i);
                    ref.sweepDecode[i] = (pt != null) ? pt.optDouble("decode_tps", 0) : 0;
                }
            }
            if (ref.mode.isEmpty()) {
                if (ref.sweepDecode.length >= 2) ref.mode = "context_sweep";
                else if (ref.decodeTps > 0) ref.mode = "model_profiler";
                else if (ref.neonGbps > 0 || ref.gpuGbps > 0) ref.mode = "kernel_roofline";
            }
            boolean hasAny = ref.neonGbps > 0 || ref.gpuGbps > 0 || ref.decodeTps > 0 || ref.sweepDecode.length >= 2;
            return hasAny ? ref : null;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private double pctDelta(double local, double ref) {
        return (ref > 1e-6) ? ((local - ref) / ref) * 100.0 : 0.0;
    }

    private LinearLayout makeChartLegend(String refDevice) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp(AppSpacing.S8), 0, 0);
        row.addView(DesignSystem.text(this, "━━ Local", AppType.CAPTION, AppType.W_MEDIUM, AppColors.PRIMARY, false));
        TextView sep = DesignSystem.text(this, "    ┅┅ " + refDevice, AppType.CAPTION, AppType.W_REGULAR, AppColors.CHART_SECONDARY, false);
        row.addView(sep);
        return row;
    }

    private String formatCtxLabel(int tok) {
        if (tok >= 1000) return String.format(Locale.US, "%.1fK", tok / 1000.0);
        return tok + "t";
    }

    private void renderComparisonSection() {
        if (importedRef == null) {
            llCompareSection.setVisibility(View.GONE);
            return;
        }
        ImportedRef ref = importedRef;
        llCompareCard.removeAllViews();
        tvCompareHeader.setText("Cross-Device · vs " + ref.device);

        boolean rendered = false;
        if (benchMode == 0 && lastKernelRun != null && (ref.neonGbps > 0 || ref.gpuGbps > 0)) {
            KernelRun r = lastKernelRun;
            llCompareCard.addView(DesignSystem.compareRow(this, "Arm64 SDOT GEMV",
                    String.format(Locale.US, "%.2f GB/s", r.neonBw),
                    String.format(Locale.US, "%.2f GB/s", ref.neonGbps),
                    pctDelta(r.neonBw, ref.neonGbps), false, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "GPU GEMV",
                    String.format(Locale.US, "%.2f GB/s", r.vkBw),
                    String.format(Locale.US, "%.2f GB/s", ref.gpuGbps),
                    pctDelta(r.vkBw, ref.gpuGbps), false, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "1080p NV12 Preprocess",
                    String.format(Locale.US, "%.2f ms", r.nv12Ms),
                    String.format(Locale.US, "%.2f ms", ref.nv12Ms),
                    pctDelta(r.nv12Ms, ref.nv12Ms), true, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "Process Dirty RAM",
                    String.format(Locale.US, "%.1f MB", r.dirtyMb),
                    String.format(Locale.US, "%.1f MB", ref.dirtyMb),
                    pctDelta(r.dirtyMb, ref.dirtyMb), true, false));
            rendered = true;
        } else if (benchMode == 1 && !modelHistory.isEmpty() && ref.decodeTps > 0) {
            ModelProfileRun r = modelHistory.get(0);
            llCompareCard.addView(DesignSystem.compareRow(this, "Decode Throughput",
                    String.format(Locale.US, "%.1f tok/s", r.effTps),
                    String.format(Locale.US, "%.1f tok/s", ref.decodeTps),
                    pctDelta(r.effTps, ref.decodeTps), false, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "TTFT (First Token)",
                    String.format(Locale.US, "%.0f ms", r.ttftMs),
                    String.format(Locale.US, "%.0f ms", ref.ttftMs),
                    pctDelta(r.ttftMs, ref.ttftMs), true, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "ITL P95 Latency",
                    String.format(Locale.US, "%.1f ms", r.p95Ms),
                    String.format(Locale.US, "%.1f ms", ref.p95Ms),
                    pctDelta(r.p95Ms, ref.p95Ms), true, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "Process Dirty RAM",
                    String.format(Locale.US, "%.1f MB", r.dirtyMb),
                    String.format(Locale.US, "%.1f MB", ref.dirtyMb),
                    pctDelta(r.dirtyMb, ref.dirtyMb), true, false));
            rendered = true;
        } else if (benchMode == 2 && lastSweepRun != null && lastSweepRun.points.size() >= 2 && ref.sweepDecode.length >= 2) {
            SweepRun sr = lastSweepRun;
            double lStart = sr.points.get(0).decodeTps;
            double lEnd = sr.points.get(sr.points.size() - 1).decodeTps;
            double rStart = ref.sweepDecode[0];
            double rEnd = ref.sweepDecode[ref.sweepDecode.length - 1];
            double rRet = ref.retentionPct > 0 ? ref.retentionPct : (rStart > 0 ? (rEnd / rStart) * 100.0 : 0.0);
            llCompareCard.addView(DesignSystem.compareRow(this, "Start Decode (Min Ctx)",
                    String.format(Locale.US, "%.1f tok/s", lStart),
                    String.format(Locale.US, "%.1f tok/s", rStart),
                    pctDelta(lStart, rStart), false, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "End Decode (Max Ctx)",
                    String.format(Locale.US, "%.1f tok/s", lEnd),
                    String.format(Locale.US, "%.1f tok/s", rEnd),
                    pctDelta(lEnd, rEnd), false, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "Context Retention",
                    String.format(Locale.US, "%.1f%%", sr.retentionPct),
                    String.format(Locale.US, "%.1f%%", rRet),
                    pctDelta(sr.retentionPct, rRet), false, true));
            llCompareCard.addView(DesignSystem.compareRow(this, "Peak Dirty RAM",
                    String.format(Locale.US, "%.1f MB", sr.peakDirtyMb),
                    String.format(Locale.US, "%.1f MB", ref.peakDirtyMb),
                    pctDelta(sr.peakDirtyMb, ref.peakDirtyMb), true, false));
            rendered = true;
        }

        if (!rendered) {
            TextView note = DesignSystem.text(this,
                    "Reference loaded (" + ref.device + (ref.mode.isEmpty() ? "" : " · " + ref.mode)
                            + "). Run this benchmark or switch to the matching tab to compare.",
                    AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
            note.setPadding(0, dp(AppSpacing.S12), 0, dp(AppSpacing.S12));
            llCompareCard.addView(note);
        }
        llCompareSection.setVisibility(View.VISIBLE);
    }

    private void renderBenchView() {
        llBenchHero.removeAllViews();
        llBenchMetrics.removeAllViews();

        if (benchMode == 0) {
            llMemSection.setVisibility(View.GONE);
            llHistorySection.setVisibility(View.GONE);
            if (lastKernelRun == null) {
                llBenchHero.addView(DesignSystem.emptyState(
                        this, "Kernel Roofline",
                        "Measures Q4_0 [4096×2048] NEON SDOT, Vulkan GPU bandwidth, and 1080p NV12 shader latency.",
                        null));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "Arm64 SDOT GEMV", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "Vulkan GPU GEMV", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "1080p NV12 Preprocess", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "Process Dirty RAM", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, false));
                renderComparisonSection();
                setExportEnabled(false);
                return;
            }
            KernelRun r = lastKernelRun;
            double scaleMax = Math.max(40.0, r.peakBw() * 1.15);

            LinearLayout topLine = new LinearLayout(this);
            topLine.setOrientation(LinearLayout.HORIZONTAL);
            topLine.setGravity(Gravity.CENTER_VERTICAL);
            topLine.addView(DesignSystem.text(this, "Peak Memory Bandwidth", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false),
                    new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            if (baselineKernelRun != null && baselineKernelRun != r && baselineKernelRun.peakBw() > 0) {
                double pct = ((r.peakBw() - baselineKernelRun.peakBw()) / baselineKernelRun.peakBw()) * 100.0;
                topLine.addView(makeDeltaTag(pct));
            }
            llBenchHero.addView(topLine);

            TextView heroVal = DesignSystem.text(this, String.format(Locale.US, "%.2f GB/s", r.peakBw()),
                    AppType.DISPLAY, AppType.W_SEMIBOLD, AppColors.PRIMARY, true);
            heroVal.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S4));
            llBenchHero.addView(heroVal);
            llBenchHero.addView(DesignSystem.text(this,
                    String.format(Locale.US, "%s · Q4_0 [4096×2048] · 0 decode allocs", r.gpu),
                    AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));

            llBenchMetrics.addView(DesignSystem.metricRow(this, "Arm64 SDOT GEMV",
                    String.format(Locale.US, "%.2f GB/s · %.3f ms", r.neonBw, r.neonMs),
                    AppColors.ON_SURFACE, (float) (r.neonBw / scaleMax), true, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Vulkan GPU GEMV",
                    String.format(Locale.US, "%.2f GB/s · %.3f ms", r.vkBw, r.vkMs),
                    AppColors.ON_SURFACE, (float) (r.vkBw / scaleMax), true, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "1080p NV12 Preprocess",
                    String.format(Locale.US, "%.2f ms", r.nv12Ms),
                    AppColors.ON_SURFACE, (float) Math.min(1.0, 2.0 / Math.max(0.5, r.nv12Ms)), true, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Process Dirty RAM",
                    String.format(Locale.US, "%.1f / 350.0 MB", r.dirtyMb),
                    r.dirtyMb < 350.0 ? AppColors.SUCCESS : AppColors.ERROR,
                    (float) (r.dirtyMb / 350.0), true, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Heap Allocs", "0",
                    AppColors.SUCCESS, 0f, false, false));
            renderComparisonSection();
            setExportEnabled(true);
            return;
        }

        if (benchMode == 2) {
            llHistorySection.setVisibility(View.GONE);
            if (lastSweepRun == null || lastSweepRun.points.isEmpty()) {
                llMemSection.setVisibility(View.GONE);
                Button importAct = models.isEmpty() ? DesignSystem.button(this, "Import .gguf Model", ButtonVariant.OUTLINED) : null;
                if (importAct != null) importAct.setOnClickListener(v -> launchGgufPicker());
                llBenchHero.addView(DesignSystem.emptyState(
                        this, "Context Scaling Sweep",
                        models.isEmpty()
                                ? "Import a local GGUF model to measure decode speed and memory across 128 → 512 → 2K → 4K context."
                                : "Sweeps 128 → 512 → 2K → 4K context (auto-clamped to device KV cap) to measure retention.",
                        importAct));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "128t Context", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "512t Context", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "2K Context", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
                llBenchMetrics.addView(DesignSystem.metricRow(this, "4K Context", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, false));
                renderComparisonSection();
                setExportEnabled(false);
                return;
            }

            SweepRun sr = lastSweepRun;
            SweepPoint first = sr.points.get(0);
            SweepPoint last = sr.points.get(sr.points.size() - 1);

            LinearLayout topLine = new LinearLayout(this);
            topLine.setOrientation(LinearLayout.HORIZONTAL);
            topLine.setGravity(Gravity.CENTER_VERTICAL);
            topLine.addView(DesignSystem.text(this, "Context Retention", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false),
                    new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            topLine.addView(DesignSystem.tag(this,
                    String.format(Locale.US, "%d pts · %d max ctx", sr.points.size(), sr.kvMax),
                    AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE_HIGH));
            llBenchHero.addView(topLine);

            TextView heroVal = DesignSystem.text(this,
                    sr.points.size() >= 2
                            ? String.format(Locale.US, "%.1f%%", sr.retentionPct)
                            : String.format(Locale.US, "%.1f tok/s", first.decodeTps),
                    AppType.DISPLAY, AppType.W_SEMIBOLD, AppColors.PRIMARY, true);
            heroVal.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S4));
            llBenchHero.addView(heroVal);

            llBenchHero.addView(DesignSystem.text(this,
                    String.format(Locale.US, "%s · %s · %s KV · %.1f → %.1f tok/s",
                            sr.modelLabel, sr.backendName, sr.kvLabel, first.decodeTps, last.decodeTps),
                    AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));

            if (sr.points.size() >= 2) {
                double[] ys = new double[sr.points.size()];
                String[] xl = new String[sr.points.size()];
                for (int i = 0; i < sr.points.size(); ++i) {
                    ys[i] = sr.points.get(i).decodeTps;
                    xl[i] = formatCtxLabel(sr.points.get(i).actualPromptTok);
                }
                double[] refCurve = (importedRef != null && importedRef.sweepDecode.length >= 2)
                        ? importedRef.sweepDecode : null;
                SparklineView chart = new SparklineView(this);
                chart.setDualSeries(ys, refCurve, xl, true);
                LinearLayout.LayoutParams lpCh = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(128));
                lpCh.setMargins(0, dp(AppSpacing.S12), 0, 0);
                llBenchHero.addView(chart, lpCh);
                if (refCurve != null) {
                    llBenchHero.addView(makeChartLegend(importedRef.device));
                }
            }

            double peakTps = 1.0;
            for (SweepPoint pt : sr.points) peakTps = Math.max(peakTps, pt.decodeTps);
            for (int i = 0; i < sr.points.size(); ++i) {
                SweepPoint pt = sr.points.get(i);
                double rel = pt.decodeTps / peakTps;
                int c = rel >= 0.85 ? AppColors.ON_SURFACE : (rel >= 0.65 ? AppColors.WARNING : AppColors.ERROR);
                llBenchMetrics.addView(DesignSystem.metricRow(this,
                        String.format(Locale.US, "%dt Context", pt.actualPromptTok),
                        String.format(Locale.US, "%.1f t/s · Pre %.0f · %.0f MB", pt.decodeTps, pt.prefillTps, pt.dirtyMb),
                        c, (float) rel, true, i < sr.points.size() - 1));
            }

            llMemSection.setVisibility(View.VISIBLE);
            llMemCard.removeAllViews();
            llMemCard.addView(DesignSystem.memoryBreakdownBar(this, last.kvMb, last.arenaMb, sr.peakDirtyMb, sr.budgetMb));
            llMemCard.addView(DesignSystem.divider(this));
            llMemCard.addView(DesignSystem.metricRow(this, "Peak Sweep Dirty RAM",
                    String.format(Locale.US, "%.1f MB", sr.peakDirtyMb),
                    sr.peakDirtyMb < sr.budgetMb ? AppColors.SUCCESS : AppColors.ERROR, 0f, false, true));
            llMemCard.addView(DesignSystem.metricRow(this, "Mapped Clean Weights",
                    String.format(Locale.US, "%.1f MB", sr.mmapMb), AppColors.ON_SURFACE, 0f, false, false));

            renderComparisonSection();
            setExportEnabled(true);
            return;
        }

        // Model Profiler Mode
        if (modelHistory.isEmpty()) {
            llMemSection.setVisibility(View.GONE);
            llHistorySection.setVisibility(View.GONE);
            Button importAct = models.isEmpty() ? DesignSystem.button(this, "Import .gguf Model", ButtonVariant.OUTLINED) : null;
            if (importAct != null) importAct.setOnClickListener(v -> launchGgufPicker());
            llBenchHero.addView(DesignSystem.emptyState(
                    this, "Model Profiler",
                    models.isEmpty()
                            ? "Import a local GGUF model to measure TTFT, P50/P95 ITL, per-token sparkline, and memory."
                            : "Configure the matrix below and run a real on-device inference profile.",
                    importAct));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Throughput", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "TTFT (First Token)", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "ITL P50 / P95 / P99", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Process Dirty RAM", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, false));
            renderComparisonSection();
            setExportEnabled(false);
            return;
        }

        ModelProfileRun cur = modelHistory.get(0);
        ModelProfileRun base = (baselineModelRunIdx >= 0 && baselineModelRunIdx < modelHistory.size())
                ? modelHistory.get(baselineModelRunIdx) : null;

        // Hero KPI + A/B Delta + Per-Token Decode Sparkline
        LinearLayout topLine = new LinearLayout(this);
        topLine.setOrientation(LinearLayout.HORIZONTAL);
        topLine.setGravity(Gravity.CENTER_VERTICAL);
        topLine.addView(DesignSystem.text(this, "Decode Throughput", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        if (base != null && base.id != cur.id && base.effTps > 0) {
            double deltaPct = ((cur.effTps - base.effTps) / base.effTps) * 100.0;
            topLine.addView(makeDeltaTag(deltaPct));
        }
        llBenchHero.addView(topLine);

        TextView heroVal = DesignSystem.text(this, String.format(Locale.US, "%.1f tok/s", cur.effTps),
                AppType.DISPLAY, AppType.W_SEMIBOLD, AppColors.PRIMARY, true);
        heroVal.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S4));
        llBenchHero.addView(heroVal);

        String sub = String.format(Locale.US, "%s · %s · %s KV · %s",
                cur.modelLabel, cur.backendName, cur.kvLabel, cur.thermal);
        if (cur.passes > 1) {
            sub += String.format(Locale.US, " · Soak %.0f%% retained", cur.retentionPct);
        }
        llBenchHero.addView(DesignSystem.text(this, sub, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));

        if (cur.tpsSeries.length >= 2) {
            double[] refCurve = (importedRef != null && importedRef.tpsSeries.length >= 2)
                    ? importedRef.tpsSeries : null;
            SparklineView spark = new SparklineView(this);
            spark.setDualSeries(cur.tpsSeries, refCurve, null, false);
            LinearLayout.LayoutParams lpSp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(128));
            lpSp.setMargins(0, dp(AppSpacing.S12), 0, 0);
            llBenchHero.addView(spark, lpSp);
            if (refCurve != null) {
                llBenchHero.addView(makeChartLegend(importedRef.device));
            }
        }

        // Detailed Telemetry Table
        double jitter = Math.max(0.0, cur.p95Ms - cur.p50Ms);
        double prefillTps = cur.prefillMs > 0 ? (cur.promptTok / (cur.prefillMs / 1000.0)) : 0.0;
        String specStr = !cur.specOn ? "Off"
                : (cur.specDrafted > 0
                ? String.format(Locale.US, "%d/%d (%.0f%%)", cur.specAccepted, cur.specDrafted,
                (100.0 * cur.specAccepted) / cur.specDrafted)
                : "0 drafted");

        llBenchMetrics.addView(DesignSystem.metricRow(this, "TTFT (First Token)",
                String.format(Locale.US, "%.0f ms", cur.ttftMs), AppColors.ON_SURFACE, 0f, false, true));
        llBenchMetrics.addView(DesignSystem.metricRow(this, "ITL P50 / P95 / P99",
                String.format(Locale.US, "%.1f / %.1f / %.1f ms", cur.p50Ms, cur.p95Ms, cur.p99Ms),
                AppColors.ON_SURFACE, 0f, false, true));
        llBenchMetrics.addView(DesignSystem.metricRow(this, "Latency Jitter (P95-P50)",
                String.format(Locale.US, "%.1f ms", jitter),
                jitter <= Math.max(5.0, cur.p50Ms * 0.25) ? AppColors.SUCCESS : AppColors.WARNING,
                0f, false, true));
        llBenchMetrics.addView(DesignSystem.metricRow(this, "Prefill Throughput",
                String.format(Locale.US, "%.1f tok/s (%dt)", prefillTps, cur.promptTok),
                AppColors.ON_SURFACE, (float) Math.min(1.0, prefillTps / 400.0), true, true));
        llBenchMetrics.addView(DesignSystem.metricRow(this, "Speculative Accept",
                specStr, AppColors.ON_SURFACE, 0f, false, true));
        if (cur.passes > 1) {
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Soak Retention (3×)",
                    String.format(Locale.US, "%.1f%%", cur.retentionPct),
                    cur.retentionPct >= 90.0 ? AppColors.SUCCESS : AppColors.WARNING,
                    (float) Math.min(1.0, cur.retentionPct / 100.0), true, true));
        }
        llBenchMetrics.addView(DesignSystem.metricRow(this, "KV Cache Usage",
                String.format(Locale.US, "%d / %d tok (%s)", cur.kvUsed, cur.kvMax, cur.kvLabel),
                AppColors.ON_SURFACE, 0f, false, true));
        llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Heap Allocs",
                String.valueOf(cur.allocs),
                cur.allocs == 0 ? AppColors.SUCCESS : AppColors.ERROR, 0f, false, false));

        // Memory Breakdown Card
        llMemSection.setVisibility(View.VISIBLE);
        llMemCard.removeAllViews();
        llMemCard.addView(DesignSystem.memoryBreakdownBar(this, cur.kvMb, cur.arenaMb, cur.dirtyMb, cur.budgetMb));
        llMemCard.addView(DesignSystem.divider(this));
        llMemCard.addView(DesignSystem.metricRow(this, "Process Dirty RAM",
                String.format(Locale.US, "%.1f MB", cur.dirtyMb),
                cur.dirtyMb < cur.budgetMb ? AppColors.SUCCESS : AppColors.ERROR, 0f, false, true));
        llMemCard.addView(DesignSystem.metricRow(this, "Mapped Clean Weights",
                String.format(Locale.US, "%.1f MB", cur.mmapMb), AppColors.ON_SURFACE, 0f, false, false));

        // Recent Runs & A/B Baseline History
        llHistorySection.setVisibility(View.VISIBLE);
        llHistoryCard.removeAllViews();
        for (int i = 0; i < modelHistory.size(); ++i) {
            final int idx = i;
            ModelProfileRun r = modelHistory.get(i);
            boolean isBase = (i == baselineModelRunIdx);
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setMinimumHeight(dp(56));
            row.setPadding(0, dp(AppSpacing.S12), 0, dp(AppSpacing.S12));

            LinearLayout lcol = new LinearLayout(this);
            lcol.setOrientation(LinearLayout.VERTICAL);
            LinearLayout titleLine = new LinearLayout(this);
            titleLine.setOrientation(LinearLayout.HORIZONTAL);
            titleLine.setGravity(Gravity.CENTER_VERTICAL);
            titleLine.addView(DesignSystem.text(this,
                    String.format(Locale.US, "#%d · %s", r.id, r.modelLabel),
                    AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE, true));
            if (isBase) {
                TextView bt = DesignSystem.tag(this, "Baseline", AppColors.PRIMARY, AppColors.PRIMARY_CONTAINER);
                LinearLayout.LayoutParams lpBt = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                lpBt.setMargins(dp(AppSpacing.S8), 0, 0, 0);
                titleLine.addView(bt, lpBt);
            }
            lcol.addView(titleLine);
            lcol.addView(DesignSystem.text(this,
                    String.format(Locale.US, "%s · %s KV · Spec %s · %dt", r.backendName, r.kvLabel, r.specOn ? "On" : "Off", r.promptTok),
                    AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));

            TextView rVal = DesignSystem.text(this,
                    String.format(Locale.US, "%.1f t/s · %.0f MB", r.effTps, r.dirtyMb),
                    AppType.LABEL, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, true);

            row.addView(lcol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            row.addView(rVal);
            row.setOnClickListener(v -> {
                baselineModelRunIdx = idx;
                renderBenchView();
            });
            llHistoryCard.addView(row);
            if (i < modelHistory.size() - 1) llHistoryCard.addView(DesignSystem.divider(this));
        }

        renderComparisonSection();
        setExportEnabled(true);
    }

    private TextView makeDeltaTag(double pct) {
        boolean pos = pct >= 0.0;
        int fg = pos ? AppColors.SUCCESS : AppColors.WARNING;
        int bg = pos ? AppColors.SUCCESS_CONTAINER : AppColors.WARNING_CONTAINER;
        return DesignSystem.tag(this, String.format(Locale.US, "%s%.1f%% vs base", pos ? "+" : "", pct), fg, bg);
    }

    private void setExportEnabled(boolean en) {
        btnExportBench.setEnabled(en);
        btnExportBench.setAlpha(en ? 1.0f : 0.38f);
    }

    private void renderBenchError(String message) {
        llBenchHero.removeAllViews();
        llBenchHero.addView(DesignSystem.text(this, "Benchmark Failed", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ERROR, false));
        TextView tvMsg = DesignSystem.text(this, message, AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        tvMsg.setPadding(0, dp(AppSpacing.S8), 0, 0);
        llBenchHero.addView(tvMsg);
    }

    private String buildPromptForTier(int tier) {
        String base = "Explain how memory bandwidth, quantization block layouts, and KV cache paging govern autoregressive decoding latency on mobile SoCs.";
        if (tier == 0) return base;
        StringBuilder sb = new StringBuilder();
        sb.append("Technical telemetry excerpt for throughput profiling:\n");
        int reps = (tier == 1) ? 14 : 62;
        for (int i = 1; i <= reps; ++i) {
            sb.append(String.format(Locale.US, "Segment %02d: quantized weights stay read-only mmap clean while KV pages commit on demand.\n", i));
        }
        sb.append("Summarize the primary memory bottleneck in three concise sentences.");
        return sb.toString();
    }

    private String buildPromptForTokens(int targetTokens) {
        StringBuilder sb = new StringBuilder();
        sb.append("Context scaling benchmark excerpt:\n");
        int reps = Math.max(1, (int) ((targetTokens - 32) / 18.0));
        for (int i = 1; i <= reps; ++i) {
            sb.append(String.format(Locale.US, "Block %03d: quantized weights stay mmap clean while KV cache pages commit on demand.\n", i));
        }
        sb.append("Summarize the dominant memory bottleneck in two brief sentences.");
        return sb.toString();
    }

    private void runBenchmarkAsync() {
        if (!busy.compareAndSet(false, true)) return;
        setButtonsRunning(true);
        btnRunBench.setText("Running...");
        refreshThermalTag();

        if (benchMode == 0) {
            runKernelRooflineAsync();
        } else if (benchMode == 2) {
            runContextSweepAsync();
        } else {
            runModelProfilerAsync();
        }
    }

    private void runKernelRooflineAsync() {
        worker.execute(() -> {
            try {
                String raw = PocketNative.nativeRunHardwareBenchJson();
                JSONObject j = new JSONObject(raw);
                KernelRun kr = new KernelRun();
                kr.gpu = j.optString("gpu", "Vulkan");
                kr.neonMs = j.optDouble("neon_ms", 0);
                kr.neonBw = j.optDouble("neon_gbps", 0);
                kr.vkMs = j.optDouble("vk_ms", 0);
                kr.vkBw = j.optDouble("vk_gbps", 0);
                kr.nv12Ms = j.optDouble("nv12_ms", 0);
                kr.dirtyMb = j.optDouble("dirty_mb", 0);

                ui.post(() -> {
                    if (lastKernelRun != null) baselineKernelRun = lastKernelRun;
                    lastKernelRun = kr;
                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", kr.dirtyMb));
                    renderBenchView();
                    DesignSystem.animateReveal(this, llBenchHero);
                });
            } catch (Throwable t) {
                ui.post(() -> renderBenchError(t.getMessage() != null ? t.getMessage() : "Kernel benchmark failed"));
            } finally {
                busy.set(false);
                ui.post(() -> {
                    btnRunBench.setText(idleBenchButtonTitle());
                    setButtonsRunning(false);
                });
            }
        });
    }

    private void runContextSweepAsync() {
        if (models.isEmpty()) {
            busy.set(false);
            btnRunBench.setText(idleBenchButtonTitle());
            setButtonsRunning(false);
            renderBenchView();
            return;
        }
        final ModelEntry entry = models.get(selectedModelIdx);
        final int be = selectedBackendCode();
        final int kvQ = profKvQuant;
        final boolean specOn = profSpecOn;

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be, kvQ)) {
                    ui.post(() -> renderBenchError("Failed to load " + entry.label));
                    return;
                }
                kvOwnedByChatSessionId = null;
                int kvMax = PocketNative.nativeMaxContextTokens(sessionHandle);
                if (kvMax <= 0) kvMax = 2048;
                int safeCap = Math.max(192, kvMax - 96);
                int[] candidates = {128, 512, 2048, 4096};
                List<Integer> targets = new ArrayList<>();
                for (int c : candidates) {
                    if (c <= safeCap) {
                        targets.add(c);
                    } else if (c == 4096 && kvMax >= 3584 && (targets.isEmpty() || targets.get(targets.size() - 1) < safeCap - 256)) {
                        targets.add(safeCap);
                    }
                }
                if (targets.size() < 2 && safeCap > 192) {
                    if (targets.isEmpty()) targets.add(128);
                    targets.add(safeCap);
                }

                SweepRun sr = new SweepRun();
                sr.modelLabel = entry.label;
                sr.backendName = backendLabel(PocketNative.nativeActiveBackend(engineHandle));
                sr.specOn = specOn;
                sr.kvMax = kvMax;
                sr.budgetMb = 350.0;

                for (int i = 0; i < targets.size(); ++i) {
                    final int stepIdx = i + 1;
                    final int tgt = targets.get(i);
                    ui.post(() -> btnRunBench.setText(String.format(Locale.US, "Sweep %d/%d (%s)...",
                            stepIdx, targets.size(), formatCtxLabel(tgt))));

                    String prompt = formatSingleUserPromptLocked(buildPromptForTokens(tgt), true);
                    PocketNative.nativeResetSession(sessionHandle, false);
                    PocketNative.nativeClearCancelSession(sessionHandle);
                    String raw = PocketNative.nativeProfileModelJson(engineHandle, sessionHandle, prompt, 24, specOn);
                    if (raw == null) {
                        ui.post(() -> renderBenchError("Sweep aborted at " + tgt + " tokens"));
                        return;
                    }
                    JSONObject j = new JSONObject(raw);
                    SweepPoint pt = new SweepPoint();
                    pt.targetTok = tgt;
                    pt.actualPromptTok = Math.max(1, j.optInt("prompt_tok", tgt));
                    double preMs = j.optDouble("prefill_ms", 0);
                    pt.prefillTps = preMs > 0 ? (pt.actualPromptTok / (preMs / 1000.0)) : 0.0;
                    pt.decodeTps = j.optDouble("eff_tps", 0);
                    pt.ttftMs = j.optDouble("ttft_ms", 0);
                    pt.dirtyMb = j.optDouble("dirty_mb", 0);
                    pt.kvMb = j.optDouble("kv_mb", 0);
                    pt.arenaMb = j.optDouble("arena_mb", 0);
                    sr.points.add(pt);
                    sr.peakDirtyMb = Math.max(sr.peakDirtyMb, pt.dirtyMb);
                    sr.budgetMb = Math.max(1.0, j.optDouble("budget_mb", 350.0));
                    sr.mmapMb = j.optDouble("mmap_mb", sr.mmapMb);
                    int resolvedKv = j.optInt("kv_quant", 1);
                    sr.kvLabel = (resolvedKv == 5) ? "2Zone" : ((resolvedKv == 4) ? "K8V3" : ((resolvedKv == 3) ? "Turbo3" : ((resolvedKv == 2) ? "Q4_0" : "Q8_0")));
                }
                sr.thermal = queryThermalLabel();
                if (sr.points.size() >= 2 && sr.points.get(0).decodeTps > 0) {
                    sr.retentionPct = (sr.points.get(sr.points.size() - 1).decodeTps / sr.points.get(0).decodeTps) * 100.0;
                } else {
                    sr.retentionPct = 100.0;
                }

                ui.post(() -> {
                    lastSweepRun = sr;
                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", sr.peakDirtyMb));
                    refreshThermalTag();
                    renderBenchView();
                    DesignSystem.animateReveal(this, llBenchHero);
                });
            } catch (Throwable t) {
                ui.post(() -> renderBenchError(t.getMessage() != null ? t.getMessage() : "Context sweep failed"));
            } finally {
                busy.set(false);
                ui.post(() -> {
                    btnRunBench.setText(idleBenchButtonTitle());
                    setButtonsRunning(false);
                });
            }
        });
    }

    private void runModelProfilerAsync() {
        if (models.isEmpty()) {
            busy.set(false);
            btnRunBench.setText("Run Benchmark");
            setButtonsRunning(false);
            renderBenchView();
            return;
        }
        final ModelEntry entry = models.get(selectedModelIdx);
        final int be = selectedBackendCode();
        final int kvQ = profKvQuant;
        final int tier = profPromptTier;
        final int maxToks = (profMaxTokensIdx == 0) ? 32 : ((profMaxTokensIdx == 1) ? 64 : 128);
        final int passes = (profPassesIdx == 1) ? 3 : 1;
        final boolean specOn = profSpecOn;

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be, kvQ)) {
                    ui.post(() -> renderBenchError("Failed to load " + entry.label));
                    return;
                }
                kvOwnedByChatSessionId = null;
                final String prompt = formatSingleUserPromptLocked(buildPromptForTier(tier), true);
                double firstPassTps = 0.0;
                JSONObject lastJson = null;
                List<Double> combinedSeries = new ArrayList<>();
                final double[] bat0 = sampleBatteryTelemetry();
                final long tProfStartNs = System.nanoTime();
                int totalGenAllPasses = 0;
                double peakBatTempC = bat0[0];
                double wattsSum = 0.0;
                int wattsSamples = 0;

                for (int p = 0; p < passes; ++p) {
                    final int passNum = p + 1;
                    if (passes > 1) {
                        ui.post(() -> btnRunBench.setText("Soak " + passNum + "/" + passes + "..."));
                    }
                    PocketNative.nativeResetSession(sessionHandle, false);
                    PocketNative.nativeClearCancelSession(sessionHandle);
                    String raw = PocketNative.nativeProfileModelJson(engineHandle, sessionHandle, prompt, maxToks, specOn);
                    if (raw == null) {
                        ui.post(() -> renderBenchError("Profiler returned null on pass " + passNum));
                        return;
                    }
                    lastJson = new JSONObject(raw);
                    totalGenAllPasses += lastJson.optInt("gen_tok", 0);
                    double[] batSample = sampleBatteryTelemetry();
                    if (batSample[0] > peakBatTempC) peakBatTempC = batSample[0];
                    if (batSample[2] > 0.5) {
                        wattsSum += (batSample[2] * batSample[1]) / 1000.0;
                        ++wattsSamples;
                    }
                    if (p == 0) firstPassTps = lastJson.optDouble("eff_tps", 0);
                    JSONArray arr = lastJson.optJSONArray("tps_series");
                    if (arr != null) {
                        for (int k = 0; k < arr.length(); ++k) combinedSeries.add(arr.optDouble(k, 0));
                    }
                }
                if (lastJson == null) return;
                final double elapsedSec = Math.max(1e-3, (System.nanoTime() - tProfStartNs) / 1e9);
                final double[] bat1 = sampleBatteryTelemetry();

                ModelProfileRun run = new ModelProfileRun();
                run.id = nextRunSeq++;
                run.modelLabel = entry.label;
                run.backendName = backendLabel(PocketNative.nativeActiveBackend(engineHandle));
                int resolvedKv = lastJson.optInt("kv_quant", 1);
                run.kvLabel = (resolvedKv == 5) ? "2Zone" : ((resolvedKv == 4) ? "K8V3" : ((resolvedKv == 3) ? "Turbo3" : ((resolvedKv == 2) ? "Q4_0" : "Q8_0")));
                run.batTempC = Math.max(peakBatTempC, bat1[0]);
                run.avgWatts = (wattsSamples > 0) ? (wattsSum / wattsSamples) : 0.0;
                double usedMah = 0.0;
                if (bat0[3] != 0.0 && bat1[3] != 0.0 && Math.abs(bat0[3] - bat1[3]) > 10.0) {
                    usedMah = Math.abs(bat0[3] - bat1[3]) / 1000.0;
                } else if (run.avgWatts > 0.0 && bat1[1] > 0.5) {
                    double avgMa = (run.avgWatts * 1000.0) / bat1[1];
                    usedMah = (avgMa * elapsedSec) / 3600.0;
                }
                run.mahPer1kTok = (totalGenAllPasses > 0 && usedMah > 0.0) ? (usedMah * 1000.0 / totalGenAllPasses) : 0.0;
                run.specOn = specOn;
                run.promptTier = tier;
                run.maxTokens = maxToks;
                run.passes = passes;
                run.thermal = queryThermalLabel();
                run.ttftMs = lastJson.optDouble("ttft_ms", 0);
                run.prefillMs = lastJson.optDouble("prefill_ms", 0);
                run.decodeMs = lastJson.optDouble("decode_ms", 0);
                run.promptTok = lastJson.optInt("prompt_tok", 0);
                run.genTok = lastJson.optInt("gen_tok", 0);
                run.steps = lastJson.optInt("steps", 0);
                run.effTps = lastJson.optDouble("eff_tps", 0);
                run.stepTps = lastJson.optDouble("step_tps", 0);
                run.bwGbps = lastJson.optDouble("bw_gbps", 0);
                run.specDrafted = lastJson.optInt("spec_drafted", 0);
                run.specAccepted = lastJson.optInt("spec_accepted", 0);
                run.p50Ms = lastJson.optDouble("itl_p50_ms", 0);
                run.p95Ms = lastJson.optDouble("itl_p95_ms", 0);
                run.p99Ms = lastJson.optDouble("itl_p99_ms", 0);
                run.kvUsed = lastJson.optInt("kv_used", 0);
                run.kvMax = lastJson.optInt("kv_max", 0);
                run.kvMb = lastJson.optDouble("kv_mb", 0);
                run.arenaMb = lastJson.optDouble("arena_mb", 0);
                run.dirtyMb = lastJson.optDouble("dirty_mb", 0);
                run.budgetMb = Math.max(1.0, lastJson.optDouble("budget_mb", 350.0));
                run.mmapMb = lastJson.optDouble("mmap_mb", 0);
                run.allocs = lastJson.optLong("allocs", 0);
                run.retentionPct = (passes > 1 && firstPassTps > 0) ? (run.effTps / firstPassTps) * 100.0 : 100.0;

                int n = combinedSeries.size();
                int stride = Math.max(1, n / 72);
                List<Double> sampled = new ArrayList<>();
                for (int i = 0; i < n; i += stride) sampled.add(combinedSeries.get(i));
                run.tpsSeries = new double[sampled.size()];
                for (int i = 0; i < sampled.size(); ++i) run.tpsSeries[i] = sampled.get(i);

                ui.post(() -> {
                    modelHistory.add(0, run);
                    if (modelHistory.size() > 6) modelHistory.remove(modelHistory.size() - 1);
                    if (modelHistory.size() >= 2 && baselineModelRunIdx < 0) {
                        baselineModelRunIdx = 1;
                    } else if (baselineModelRunIdx >= 0) {
                        baselineModelRunIdx = Math.min(modelHistory.size() - 1, baselineModelRunIdx + 1);
                    }
                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", run.dirtyMb));
                    refreshThermalTag();
                    renderBenchView();
                    DesignSystem.animateReveal(this, llBenchHero);
                });
            } catch (Throwable t) {
                ui.post(() -> renderBenchError(t.getMessage() != null ? t.getMessage() : "Model profile failed"));
            } finally {
                busy.set(false);
                ui.post(() -> {
                    btnRunBench.setText(idleBenchButtonTitle());
                    setButtonsRunning(false);
                });
            }
        });
    }

    private void trimUnusedKvAsync() {
        if (sessionHandle == 0L || engineHandle == 0L || busy.get()) return;
        worker.execute(() -> {
            PocketNative.nativeTrimUnusedKv(sessionHandle);
            long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
            double dirtyMb = ms[1] / 1048576.0;
            ui.post(() -> {
                tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
                tvStatus.setText(String.format(Locale.US, "Trimmed unused KV pages · Dirty %.1f MB", dirtyMb));
                if (!modelHistory.isEmpty()) {
                    modelHistory.get(0).dirtyMb = dirtyMb;
                    renderBenchView();
                }
            });
        });
    }

    private void shareBenchReport() {
        String report;
        String devName = (Build.MANUFACTURER + " " + Build.MODEL).trim();
        if (benchMode == 0 && lastKernelRun != null) {
            KernelRun r = lastKernelRun;
            report = String.format(Locale.US,
                    "### PocketRT v%s Kernel Roofline\n"
                            + "- Device: %s (Android %s · %s)\n"
                            + "- GPU: %s\n"
                            + "- Arm64 SDOT GEMV (Q4_0): **%.2f GB/s** (%.3f ms)\n"
                            + "- Vulkan GPU GEMV (Q4_0): **%.2f GB/s** (%.3f ms)\n"
                            + "- 1080p NV12 Preprocess: **%.2f ms**\n"
                            + "- Process Dirty RAM: **%.1f MB** · Decode Allocs: **0**\n\n"
                            + "```json\n{\"version\":\"%s\",\"mode\":\"kernel_roofline\",\"device\":\"%s\",\"gpu\":\"%s\","
                            + "\"neon_gbps\":%.2f,\"gpu_gbps\":%.2f,\"vulkan_gbps\":%.2f,\"nv12_ms\":%.2f,\"dirty_mb\":%.1f,\"decode_allocs\":0}\n```",
                    PocketNative.nativeVersion(), devName, Build.VERSION.RELEASE, queryThermalLabel(),
                    r.gpu, r.neonBw, r.neonMs, r.vkBw, r.vkMs, r.nv12Ms, r.dirtyMb,
                    PocketNative.nativeVersion(), devName, r.gpu, r.neonBw, r.vkBw, r.vkBw, r.nv12Ms, r.dirtyMb);
        } else if (benchMode == 2 && lastSweepRun != null && !lastSweepRun.points.isEmpty()) {
            SweepRun sr = lastSweepRun;
            StringBuilder mdRows = new StringBuilder();
            StringBuilder jPts = new StringBuilder("[");
            for (int i = 0; i < sr.points.size(); ++i) {
                SweepPoint pt = sr.points.get(i);
                mdRows.append(String.format(Locale.US, "| %dt | %.1f tok/s | %.0f tok/s | %.0f ms | %.1f MB |\n",
                        pt.actualPromptTok, pt.decodeTps, pt.prefillTps, pt.ttftMs, pt.dirtyMb));
                if (i > 0) jPts.append(',');
                jPts.append(String.format(Locale.US, "{\"tok\":%d,\"decode_tps\":%.2f,\"prefill_tps\":%.1f,\"ttft_ms\":%.1f,\"dirty_mb\":%.1f}",
                        pt.actualPromptTok, pt.decodeTps, pt.prefillTps, pt.ttftMs, pt.dirtyMb));
            }
            jPts.append(']');
            report = String.format(Locale.US,
                    "### PocketRT v%s Context Scaling Sweep\n"
                            + "- Device: %s (Android %s · Thermal: %s)\n"
                            + "- Model: **%s** (%s · %s KV · Retention: **%.1f%%**)\n\n"
                            + "| Context | Decode | Prefill | TTFT | Dirty RAM |\n"
                            + "|---|---|---|---|---|\n%s\n"
                            + "```json\n{\"version\":\"%s\",\"mode\":\"context_sweep\",\"device\":\"%s\",\"model\":\"%s\",\"backend\":\"%s\",\"kv\":\"%s\","
                            + "\"retention_pct\":%.1f,\"peak_dirty_mb\":%.1f,\"sweep_points\":%s}\n```",
                    PocketNative.nativeVersion(), devName, Build.VERSION.RELEASE, sr.thermal,
                    sr.modelLabel, sr.backendName, sr.kvLabel, sr.retentionPct, mdRows.toString(),
                    PocketNative.nativeVersion(), devName, sr.modelLabel, sr.backendName, sr.kvLabel,
                    sr.retentionPct, sr.peakDirtyMb, jPts.toString());
        } else if (!modelHistory.isEmpty()) {
            ModelProfileRun r = modelHistory.get(0);
            StringBuilder tsJson = new StringBuilder("[");
            int n = r.tpsSeries.length;
            int step = Math.max(1, n / 24);
            boolean first = true;
            for (int i = 0; i < n; i += step) {
                if (!first) tsJson.append(',');
                first = false;
                tsJson.append(String.format(Locale.US, "%.1f", r.tpsSeries[i]));
            }
            tsJson.append(']');
            report = String.format(Locale.US,
                    "### PocketRT v%s Model Profile\n"
                            + "- Device: %s (Android %s · Thermal: %s)\n"
                            + "- Model: **%s** (%s · %s KV · Spec %s)\n"
                            + "- Decode: **%.1f tok/s** (%d tok in %.0f ms) · TTFT: **%.0f ms**\n"
                            + "- ITL P50/P95/P99: **%.1f / %.1f / %.1f ms**\n"
                            + "- Memory: **%.1f MB Dirty** (KV %.1f MB · Arena %.1f MB · mmap %.1f MB) · Allocs: **%d**\n"
                            + "- Thermal & Energy: **%.1f °C** · **%.2f W** · **%.2f mAh / 1K tok** (Retention %.1f%%)\n\n"
                            + "```json\n{\"version\":\"%s\",\"mode\":\"model_profiler\",\"device\":\"%s\",\"model\":\"%s\",\"backend\":\"%s\",\"kv\":\"%s\",\"spec\":%s,"
                            + "\"decode_tps\":%.2f,\"ttft_ms\":%.1f,\"itl_p50_ms\":%.2f,\"itl_p95_ms\":%.2f,\"itl_p99_ms\":%.2f,"
                            + "\"retention_pct\":%.1f,\"peak_battery_temp_c\":%.1f,\"avg_watts\":%.2f,\"mah_per_1k_tokens\":%.3f,"
                            + "\"dirty_mb\":%.1f,\"mmap_mb\":%.1f,\"decode_allocs\":%d,\"tps_series\":%s}\n```",
                    PocketNative.nativeVersion(), devName, Build.VERSION.RELEASE, r.thermal,
                    r.modelLabel, r.backendName, r.kvLabel, r.specOn ? "On" : "Off",
                    r.effTps, r.genTok, r.decodeMs, r.ttftMs, r.p50Ms, r.p95Ms, r.p99Ms,
                    r.dirtyMb, r.kvMb, r.arenaMb, r.mmapMb, r.allocs,
                    r.batTempC, r.avgWatts, r.mahPer1kTok, r.retentionPct,
                    PocketNative.nativeVersion(), devName, r.modelLabel, r.backendName, r.kvLabel, r.specOn ? "true" : "false",
                    r.effTps, r.ttftMs, r.p50Ms, r.p95Ms, r.p95Ms > 0 ? r.p99Ms : 0.0,
                    r.retentionPct, r.batTempC, r.avgWatts, r.mahPer1kTok,
                    r.dirtyMb, r.mmapMb, r.allocs, tsJson.toString());
        } else {
            return;
        }
        Intent sh = new Intent(Intent.ACTION_SEND);
        sh.setType("text/plain");
        sh.putExtra(Intent.EXTRA_SUBJECT, "PocketRT v" + PocketNative.nativeVersion() + " Performance Report");
        sh.putExtra(Intent.EXTRA_TEXT, report);
        startActivity(Intent.createChooser(sh, "Export Performance Report"));
    }

    // =========================================================================
    // TAB 1: ON-DEVICE SILLYTAVERN V2 ROLEPLAY & LOREBOOK HUB
    // =========================================================================
    private View buildTavernTab() {
        ScrollView sv = new ScrollView(this);
        sv.setFillViewport(true);
        sv.setBackgroundColor(AppColors.BG);
        llTavernContainer = new LinearLayout(this);
        llTavernContainer.setOrientation(LinearLayout.VERTICAL);
        llTavernContainer.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S32));
        refreshTavernTab();
        sv.addView(llTavernContainer);
        return sv;
    }

    private void refreshTavernTab() {
        if (llTavernContainer == null || tavernStore == null) return;
        TavernPanelBuilder.populateTavernTab(this, llTavernContainer, tavernStore, new TavernPanelBuilder.HostCallbacks() {
            @Override
            public void onStartRoleplay(TavernStore.CharacterCard card) {
                startTavernRoleplaySession(card);
            }

            @Override
            public void onRequestImportCardFile() {
                Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("*/*");
                startActivityForResult(intent, REQ_PICK_TAVERN_CARD);
            }

            @Override
            public void onCardsUpdated() {
                refreshActiveTavernBanner();
            }
        });
    }

    private TavernStore.CharacterCard getActiveTavernCard() {
        if (chatStore == null || tavernStore == null) return null;
        ChatStore.Session s = chatStore.getActiveSession();
        if (s == null || s.tavernCardId == null || s.tavernCardId.isEmpty()) return null;
        for (TavernStore.CharacterCard c : tavernStore.getCards()) {
            if (s.tavernCardId.equals(c.id)) return c;
        }
        return null;
    }

    private void startTavernRoleplaySession(TavernStore.CharacterCard card) {
        if (busy.get() || chatStore == null || tavernStore == null) return;
        if (voiceAssistant != null) voiceAssistant.stopSpeaking();
        tavernStore.setActiveCardId(card.id);
        chatTemperature = card.recommendedTemp;
        if (btnChatParams != null) btnChatParams.setText(formatChatParamsChip());
        ChatStore.Session fresh = chatStore.createTavernSession(card, tavernStore.getUserName(), currentModelTitle());
        kvOwnedByChatSessionId = fresh.id;
        loadActiveChatSessionIntoUi();
        refreshTavernTab();
        final String baseSys = tavernStore.buildRoleplaySystemPrompt(card, "");
        worker.execute(() -> {
            if (sessionHandle != 0L) {
                PocketNative.nativeResetSession(sessionHandle, false);
                PocketNative.nativePinSystemPrefix(sessionHandle, baseSys);
                int max = PocketNative.nativeMaxContextTokens(sessionHandle);
                ui.post(() -> updateChatKvTag(0, max));
            }
        });
        selectTab(0);
    }

    private void refreshActiveTavernBanner() {
        if (llTavernActiveBanner == null) return;
        TavernStore.CharacterCard card = getActiveTavernCard();
        if (card == null) {
            llTavernActiveBanner.setVisibility(View.GONE);
            if (llSkillBar != null) llSkillBar.setVisibility(View.VISIBLE);
            if (etPrompt != null) etPrompt.setHint(TavernStore.skillHint(chatSkillMode));
        } else {
            llTavernActiveBanner.setVisibility(View.VISIBLE);
            tvTavernBannerTitle.setText("酒馆演绎 · " + card.name);
            tvTavernBannerSub.setText("世界书 " + card.lorebook.size() + " 条就绪 · 玩家：" + tavernStore.getUserName());
            if (btnTavernDirector != null) {
                btnTavernDirector.setText((card.authorNote != null && !card.authorNote.isEmpty()) ? "导演指令 ✓" : "导演指令");
            }
            if (llSkillBar != null) llSkillBar.setVisibility(View.GONE);
            if (etPrompt != null) etPrompt.setHint("输入台词或用 *星号描写动作*...");
        }
    }

    // =========================================================================
    // TAB 0: DOUBAO-STYLE MULTIMODAL CHAT + SILLYTAVERN ROLEPLAY STAGE
    // =========================================================================
    private View buildChatTab() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setBackgroundColor(AppColors.BG);

        // Session Strip: 历史 + KV + 播报 (Auto-TTS) + 透视 (X-Ray) + API + 新对话
        LinearLayout strip = new LinearLayout(this);
        strip.setOrientation(LinearLayout.HORIZONTAL);
        strip.setGravity(Gravity.CENTER_VERTICAL);
        strip.setBackgroundColor(AppColors.SURFACE);
        strip.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S4), dp(AppSpacing.S12), dp(AppSpacing.S4));

        btnChatHistory = makeToggleChip("历史", false);
        btnChatHistory.setTextColor(AppColors.ON_SURFACE);
        btnChatHistory.setOnClickListener(v -> openSessionsDialog());

        tvChatKvTag = DesignSystem.tag(this, "KV 0", AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE_HIGH);
        tvChatKvTag.setVisibility(View.GONE);

        btnCompactKv = makeToggleChip("压缩", true);
        btnCompactKv.setVisibility(View.GONE);
        btnCompactKv.setOnClickListener(v -> compactChatSessionAsync());

        tvChatTemplateTag = DesignSystem.tag(this, "ChatML", AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE_HIGH);
        tvChatTemplateTag.setVisibility(View.GONE);

        tvChatVoiceTag = DesignSystem.tag(this, "播报", AppColors.ON_SURFACE_VARIANT, AppColors.BG);
        tvChatVoiceTag.setOnClickListener(v -> {
            if (voiceAssistant == null) return;
            boolean next = !voiceAssistant.isAutoSpeak();
            voiceAssistant.setAutoSpeak(next);
            tvChatVoiceTag.setText(next ? "播报开" : "播报");
            tvChatVoiceTag.setTextColor(next ? AppColors.PRIMARY : AppColors.ON_SURFACE_VARIANT);
            tvChatVoiceTag.setBackground(DesignSystem.box(this,
                    next ? AppColors.PRIMARY_CONTAINER : AppColors.BG, AppColors.OUTLINE, AppRadius.TAG));
        });

        tvChatXRayTag = DesignSystem.tag(this, "透视", AppColors.ON_SURFACE_VARIANT, AppColors.BG);
        tvChatXRayTag.setOnClickListener(v -> {
            chatShowXRay = !chatShowXRay;
            tvChatXRayTag.setText(chatShowXRay ? "透视开" : "透视");
            tvChatXRayTag.setTextColor(chatShowXRay ? AppColors.SUCCESS : AppColors.ON_SURFACE_VARIANT);
            tvChatXRayTag.setBackground(DesignSystem.box(this,
                    chatShowXRay ? AppColors.SUCCESS_CONTAINER : AppColors.BG, AppColors.OUTLINE, AppRadius.TAG));
            renderChatMessages();
        });

        tvChatApiTag = DesignSystem.tag(this, "API", AppColors.ON_SURFACE_VARIANT, AppColors.BG);
        tvChatApiTag.setOnClickListener(v -> openLocalApiDialog());

        btnNewChat = DesignSystem.button(this, "新对话", ButtonVariant.TEXT);
        btnNewChat.setTextColor(AppColors.PRIMARY);
        btnNewChat.setOnClickListener(v -> startNewChat());

        strip.addView(btnChatHistory, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32)));
        LinearLayout.LayoutParams lpKv = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpKv.setMargins(dp(AppSpacing.S8), 0, 0, 0);
        strip.addView(tvChatKvTag, lpKv);
        strip.addView(new View(this), new LinearLayout.LayoutParams(0, 1, 1f));

        // Per Enterprise TopAppBar spec §3.4: fold secondary toggles into a native PopupMenu ("更多")
        Button btnMoreChat = makeToggleChip("更多 ▾", false);
        btnMoreChat.setTextColor(AppColors.ON_SURFACE);
        btnMoreChat.setOnClickListener(v -> {
            android.widget.PopupMenu menu = new android.widget.PopupMenu(this, v);
            int mid = 1;
            final int ID_COMPACT = mid++;
            final int ID_VOICE = mid++;
            final int ID_XRAY = mid++;
            final int ID_API = mid++;
            if (btnCompactKv != null && btnCompactKv.getVisibility() == View.VISIBLE) {
                menu.getMenu().add(0, ID_COMPACT, 0, "压缩上下文");
            }
            boolean vOn = (voiceAssistant != null && voiceAssistant.isAutoSpeak());
            menu.getMenu().add(0, ID_VOICE, 1, vOn ? "自动语音播报：开" : "自动语音播报：关");
            menu.getMenu().add(0, ID_XRAY, 2, chatShowXRay ? "引擎透视 HUD：开" : "引擎透视 HUD：关");
            boolean apiOn = (localApiServer != null && localApiServer.isRunning());
            menu.getMenu().add(0, ID_API, 3, apiOn ? ("本地 API (:" + localApiServer.getPort() + ")") : "本地 OpenAI API");
            menu.setOnMenuItemClickListener(item -> {
                int id = item.getItemId();
                if (id == ID_COMPACT) {
                    compactChatSessionAsync();
                } else if (id == ID_VOICE && voiceAssistant != null) {
                    voiceAssistant.setAutoSpeak(!voiceAssistant.isAutoSpeak());
                } else if (id == ID_XRAY) {
                    chatShowXRay = !chatShowXRay;
                    renderChatMessages();
                } else if (id == ID_API) {
                    openLocalApiDialog();
                }
                return true;
            });
            menu.show();
        });
        LinearLayout.LayoutParams lpMore = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(32));
        lpMore.setMargins(0, 0, dp(AppSpacing.S4), 0);
        strip.addView(btnMoreChat, lpMore);
        strip.addView(btnNewChat);
        col.addView(strip);
        col.addView(DesignSystem.divider(this));

        // Active Tavern Roleplay Banner
        llTavernActiveBanner = new LinearLayout(this);
        llTavernActiveBanner.setOrientation(LinearLayout.HORIZONTAL);
        llTavernActiveBanner.setGravity(Gravity.CENTER_VERTICAL);
        llTavernActiveBanner.setBackgroundColor(AppColors.SURFACE);
        llTavernActiveBanner.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S8), dp(AppSpacing.S16), dp(AppSpacing.S8));
        llTavernActiveBanner.setVisibility(View.GONE);

        LinearLayout tbInfo = new LinearLayout(this);
        tbInfo.setOrientation(LinearLayout.VERTICAL);
        tvTavernBannerTitle = DesignSystem.text(this, "", AppType.LABEL, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false);
        tvTavernBannerSub = DesignSystem.text(this, "", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        tbInfo.addView(tvTavernBannerTitle);
        tbInfo.addView(tvTavernBannerSub);
        llTavernActiveBanner.addView(tbInfo, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        btnTavernDirector = makeToggleChip("导演指令", true);
        btnTavernDirector.setOnClickListener(v -> {
            TavernStore.CharacterCard card = getActiveTavernCard();
            if (card == null) return;
            TavernPanelBuilder.showTextEditDialog(this, card.name + " · 导演指令", card.authorNote,
                    "每轮对话末尾隐式提醒角色的剧情与文风指引...", updated -> {
                        card.authorNote = updated;
                        tavernStore.upsertCard(card);
                        refreshActiveTavernBanner();
                        refreshTavernTab();
                    });
        });
        Button btnSwitchChar = makeToggleChip("换角色", false);
        btnSwitchChar.setOnClickListener(v -> selectTab(1));
        LinearLayout.LayoutParams lpDir = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30));
        lpDir.setMargins(0, 0, dp(AppSpacing.S8), 0);
        llTavernActiveBanner.addView(btnTavernDirector, lpDir);
        llTavernActiveBanner.addView(btnSwitchChar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30)));
        col.addView(llTavernActiveBanner);

        // Conversational Message Canvas
        svChat = new ScrollView(this);
        svChat.setFillViewport(true);
        svChat.setBackgroundColor(AppColors.BG);

        LinearLayout canvas = new LinearLayout(this);
        canvas.setOrientation(LinearLayout.VERTICAL);
        canvas.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S16));

        tvChatChipBanner = DesignSystem.text(this, "", AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        tvChatChipBanner.setGravity(Gravity.CENTER);
        tvChatChipBanner.setSingleLine(true);
        tvChatChipBanner.setPadding(0, 0, 0, dp(AppSpacing.S12));
        canvas.addView(tvChatChipBanner, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        refreshChatChipBanner();

        // Doubao-style Clean Welcome View + Tavern Entry Card + Tagged Starter Prompts
        llChatWelcome = new LinearLayout(this);
        llChatWelcome.setOrientation(LinearLayout.VERTICAL);
        llChatWelcome.setGravity(Gravity.CENTER_HORIZONTAL);
        llChatWelcome.setPadding(0, dp(AppSpacing.S16), 0, dp(AppSpacing.S16));

        DesignSystem.BrandLogoView bigLogo = new DesignSystem.BrandLogoView(this);
        bigLogo.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE, AppRadius.CONTROL));
        llChatWelcome.addView(bigLogo, new LinearLayout.LayoutParams(dp(48), dp(48)));

        TextView wTitle = DesignSystem.text(this, "PocketRT 端侧智能助手", AppType.HEADLINE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false);
        wTitle.setPadding(0, dp(AppSpacing.S12), 0, dp(AppSpacing.S4));
        llChatWelcome.addView(wTitle);

        tvChatWelcomeSub = DesignSystem.text(this, "", AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        tvChatWelcomeSub.setGravity(Gravity.CENTER);
        tvChatWelcomeSub.setPadding(dp(AppSpacing.S12), 0, dp(AppSpacing.S12), dp(AppSpacing.S16));
        llChatWelcome.addView(tvChatWelcomeSub);

        // Tavern Quick-Jump Card inside Welcome View
        LinearLayout tavernJump = DesignSystem.card(this);
        LinearLayout tjRow = new LinearLayout(this);
        tjRow.setOrientation(LinearLayout.HORIZONTAL);
        tjRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout tjLeft = new LinearLayout(this);
        tjLeft.setOrientation(LinearLayout.VERTICAL);
        tjLeft.addView(DesignSystem.text(this, "端侧离线酒馆 (SillyTavern V2)", AppType.LABEL, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        tjLeft.addView(DesignSystem.text(this, "支持导入 PNG/JSON 角色卡、世界书关键词触发与多分支重Roll",
                AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false));
        tjRow.addView(tjLeft, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button btnGoTavern = DesignSystem.button(this, "进酒馆", ButtonVariant.TONAL);
        btnGoTavern.setTextColor(AppColors.PRIMARY);
        btnGoTavern.setOnClickListener(v -> selectTab(1));
        tjRow.addView(btnGoTavern, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(38)));
        tavernJump.addView(tjRow);
        LinearLayout.LayoutParams lpTj = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpTj.setMargins(0, 0, 0, dp(AppSpacing.S16));
        llChatWelcome.addView(tavernJump, lpTj);

        llChatStarters = new LinearLayout(this);
        llChatStarters.setOrientation(LinearLayout.VERTICAL);
        TextView sHdr = DesignSystem.text(this, "试试这些能力", AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        sHdr.setPadding(dp(AppSpacing.S4), 0, 0, dp(AppSpacing.S8));
        llChatStarters.addView(sHdr);
        final String[] starterTags = {"技术解析", "一句话指令", "代码生成"};
        for (int sIdx = 0; sIdx < STARTER_PROMPTS.length; ++sIdx) {
            final String starter = STARTER_PROMPTS[sIdx];
            final int stMode = (sIdx == 1) ? TavernStore.SKILL_QUICK_COMMAND : TavernStore.SKILL_FREE_CHAT;
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.HORIZONTAL);
            card.setGravity(Gravity.CENTER_VERTICAL);
            card.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE, AppRadius.CONTROL));
            card.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
            TextView badge = DesignSystem.tag(this, starterTags[sIdx], AppColors.PRIMARY, AppColors.PRIMARY_CONTAINER);
            LinearLayout.LayoutParams lpB = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lpB.setMargins(0, 0, dp(AppSpacing.S8), 0);
            card.addView(badge, lpB);
            card.addView(DesignSystem.text(this, starter, AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE, false),
                    new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            TextView arr = DesignSystem.text(this, "↗", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
            arr.setPadding(dp(AppSpacing.S8), 0, 0, 0);
            card.addView(arr);
            DesignSystem.attachPressFeedback(card);
            card.setOnClickListener(v -> {
                selectSkillMode(stMode);
                sendChatPrompt(starter);
            });
            LinearLayout.LayoutParams lpS = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lpS.setMargins(0, 0, 0, dp(AppSpacing.S8));
            llChatStarters.addView(card, lpS);
        }
        llChatWelcome.addView(llChatStarters, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        llChatMessages = new LinearLayout(this);
        llChatMessages.setOrientation(LinearLayout.VERTICAL);
        llChatMessages.setVisibility(View.GONE);

        canvas.addView(llChatWelcome, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        canvas.addView(llChatMessages, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        svChat.addView(canvas);
        col.addView(svChat, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Floating White Composer Dock
        col.addView(DesignSystem.divider(this));
        LinearLayout dock = new LinearLayout(this);
        dock.setOrientation(LinearLayout.VERTICAL);
        dock.setBackgroundColor(AppColors.SURFACE);
        dock.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S12));

        // Pending multi-image preview strip (1..3 images)
        llChatAttachStrip = new LinearLayout(this);
        llChatAttachStrip.setOrientation(LinearLayout.HORIZONTAL);
        llChatAttachStrip.setGravity(Gravity.CENTER_VERTICAL);
        llChatAttachStrip.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE, AppRadius.CONTROL));
        llChatAttachStrip.setPadding(dp(AppSpacing.S8), dp(AppSpacing.S8), dp(AppSpacing.S8), dp(AppSpacing.S8));
        llChatAttachStrip.setVisibility(View.GONE);

        ivChatAttachThumb = new ImageView(this);
        ivChatAttachThumb.setScaleType(ImageView.ScaleType.CENTER_CROP);
        ivChatAttachThumb.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.TAG));
        LinearLayout.LayoutParams lpTh = new LinearLayout.LayoutParams(dp(44), dp(44));
        lpTh.setMargins(0, 0, dp(AppSpacing.S12), 0);
        llChatAttachStrip.addView(ivChatAttachThumb, lpTh);

        final TextView tvAttCount = DesignSystem.text(this, "已添加图片（将随下一条消息送入多模态引擎）",
                AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE, false);
        tvAttCount.setTag("att_label");
        llChatAttachStrip.addView(tvAttCount, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        Button btnRemAtt = DesignSystem.button(this, "清空", ButtonVariant.TEXT);
        btnRemAtt.setOnClickListener(v -> clearPendingChatImages());
        llChatAttachStrip.addView(btnRemAtt);
        LinearLayout.LayoutParams lpStrip = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpStrip.setMargins(0, 0, 0, dp(AppSpacing.S8));
        dock.addView(llChatAttachStrip, lpStrip);

        // Doubao-style Horizontal Rectangular Skill Bar (+ 多图 | 自由对话 | 深度思考 | 一句话指令 | 单据秒提卡 | 参数)
        HorizontalScrollView hsvSkills = new HorizontalScrollView(this);
        hsvSkills.setHorizontalScrollBarEnabled(false);
        LinearLayout optRow = new LinearLayout(this);
        optRow.setOrientation(LinearLayout.HORIZONTAL);
        optRow.setGravity(Gravity.CENTER_VERTICAL);

        btnChatAttach = makeToggleChip("+ 多图", false);
        btnChatAttach.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
            intent.setType("image/*");
            intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(Intent.createChooser(intent, "选择 1~3 张图片"), REQ_PICK_CHAT_IMAGE);
        });
        LinearLayout.LayoutParams lpC1 = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30));
        lpC1.setMargins(0, 0, dp(AppSpacing.S8), 0);
        optRow.addView(btnChatAttach, lpC1);

        llSkillBar = new LinearLayout(this);
        llSkillBar.setOrientation(LinearLayout.HORIZONTAL);
        for (int sm = 0; sm < 4; ++sm) {
            final int modeIdx = sm;
            Button b = makeToggleChip(TavernStore.skillLabel(sm), sm == chatSkillMode);
            b.setOnClickListener(v -> selectSkillMode(modeIdx));
            btnSkillModes[sm] = b;
            LinearLayout.LayoutParams lpSm = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30));
            lpSm.setMargins(0, 0, dp(AppSpacing.S8), 0);
            llSkillBar.addView(b, lpSm);
        }
        optRow.addView(llSkillBar);

        btnToggleThink = makeToggleChip("Fast", false);
        btnToggleThink.setVisibility(View.GONE);

        btnChatParams = makeToggleChip(formatChatParamsChip(), false);
        btnChatParams.setOnClickListener(v -> DesignSystem.showChatParamsDialog(
                this, chatSystemPrompt, chatTemperature, chatMinP, chatTopP, chatRepeatPenalty, chatMaxTokens,
                (sys, temp, minP, topP, repPen, maxT) -> {
                    chatSystemPrompt = sys;
                    chatTemperature = temp;
                    chatMinP = minP;
                    chatTopP = topP;
                    chatRepeatPenalty = repPen;
                    chatMaxTokens = maxT;
                    btnChatParams.setText(formatChatParamsChip());
                    styleToggleChip(btnChatParams, !chatSystemPrompt.isEmpty());
                }));
        optRow.addView(btnChatParams, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30)));
        hsvSkills.addView(optRow);
        dock.addView(hsvSkills);

        // Microphone Voice Button + Input + Send / Stop row
        LinearLayout inRow = new LinearLayout(this);
        inRow.setOrientation(LinearLayout.HORIZONTAL);
        inRow.setGravity(Gravity.BOTTOM);
        inRow.setPadding(0, dp(AppSpacing.S8), 0, 0);

        btnVoiceMic = DesignSystem.button(this, "语音", ButtonVariant.OUTLINED);
        btnVoiceMic.setOnClickListener(v -> {
            if (voiceAssistant != null && !voiceAssistant.launchVoiceInput(this, REQ_VOICE_INPUT)) {
                tvStatus.setText("当前系统未安装离线语音识别服务");
            }
        });
        LinearLayout.LayoutParams lpMic = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48));
        lpMic.setMargins(0, 0, dp(AppSpacing.S8), 0);
        inRow.addView(btnVoiceMic, lpMic);

        etPrompt = new EditText(this);
        etPrompt.setHint(TavernStore.skillHint(chatSkillMode));
        etPrompt.setTextColor(AppColors.ON_SURFACE);
        etPrompt.setHintTextColor(AppColors.ON_SURFACE_VARIANT);
        etPrompt.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.BODY);
        etPrompt.setTypeface(DesignSystem.font(AppType.W_REGULAR));
        etPrompt.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        etPrompt.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
        etPrompt.setMinHeight(dp(48));
        etPrompt.setMaxLines(4);

        btnSend = DesignSystem.button(this, "发送", ButtonVariant.FILLED);
        btnSend.setOnClickListener(v -> sendChatPrompt(etPrompt.getText().toString()));

        btnStopChat = DesignSystem.button(this, "停止", ButtonVariant.OUTLINED);
        btnStopChat.setTextColor(AppColors.ERROR);
        btnStopChat.setVisibility(View.GONE);
        btnStopChat.setOnClickListener(v -> {
            if (voiceAssistant != null) voiceAssistant.stopSpeaking();
            cancelActive();
        });

        LinearLayout.LayoutParams lpEt = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lpEt.setMargins(0, 0, dp(AppSpacing.S8), 0);
        inRow.addView(etPrompt, lpEt);
        inRow.addView(btnSend, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48)));
        inRow.addView(btnStopChat, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48)));
        dock.addView(inRow);

        col.addView(dock);
        refreshChatHeader();
        return col;
    }

    private void selectSkillMode(int mode) {
        chatSkillMode = mode;
        chatSkipThink = (mode != TavernStore.SKILL_DEEP_THINK);
        for (int i = 0; i < 4; ++i) {
            if (btnSkillModes[i] != null) styleToggleChip(btnSkillModes[i], i == mode);
        }
        if (etPrompt != null && getActiveTavernCard() == null) {
            etPrompt.setHint(TavernStore.skillHint(mode));
        }
    }

    private void clearPendingChatImages() {
        chatPendingBitmap = null;
        chatPendingBitmaps.clear();
        if (ivChatAttachThumb != null) ivChatAttachThumb.setImageDrawable(null);
        if (llChatAttachStrip != null) llChatAttachStrip.setVisibility(View.GONE);
        if (btnChatAttach != null) {
            btnChatAttach.setText("+ 多图");
            styleToggleChip(btnChatAttach, false);
        }
    }

    private String formatChatParamsChip() {
        return String.format(Locale.US, "T=%.1f · R=%.2f · %d", chatTemperature, chatRepeatPenalty, chatMaxTokens);
    }

    private String activeAcceleratorShortLabel() {
        int activeBe = (engineHandle != 0L) ? PocketNative.nativeActiveBackend(engineHandle) : selectedBackendCode();
        if (activeBe == 4) {
            return probedHasQnn ? "Vulkan + Hexagon NPU" : "Vulkan GPU";
        }
        String simd = probedHasI8mm ? "Arm64 BFMMLA" : (probedHasDotProd ? "Arm64 SDOT" : "Arm64 NEON");
        return probedHasQnn ? (simd + " + QNN NPU") : simd;
    }

    private String activeExecutionSummary(boolean usedVision) {
        int activeBe = (engineHandle != 0L) ? PocketNative.nativeActiveBackend(engineHandle) : selectedBackendCode();
        if (activeBe == 4) {
            return (usedVision && probedHasQnn) ? "CPU + Vulkan GPU + Hexagon NPU" : "CPU + Vulkan Compute GPU";
        }
        String cpuPart = probedHasI8mm ? "CPU (Arm64 BFMMLA/SDOT)" : "CPU (Arm64 NEON)";
        if (usedVision && probedHasQnn) return cpuPart + " + Hexagon HTP NPU";
        if (usedVision && probedHasVulkan) return cpuPart + " + Vulkan 预处理";
        return cpuPart;
    }

    private String formattedSpeakerTitle(ModelEntry entry) {
        String q = extractQuantTag(entry.modelPath);
        return entry.label + " (" + q + ", " + activeAcceleratorShortLabel() + ")";
    }

    private void refreshChatChipBanner() {
        if (tvChatChipBanner == null) return;
        String chip = (probedChipName == null || probedChipName.isEmpty()) ? Build.MODEL : probedChipName;
        String accel = activeAcceleratorShortLabel();
        int kvCode = (sessionHandle != 0L) ? PocketNative.nativeSessionKvQuant(sessionHandle) : profKvQuant;
        String kvText = kvQuantShortLabel(kvCode);
        if (!kvText.endsWith("KV")) kvText = kvText + " KV";

        SpannableStringBuilder ssb = new SpannableStringBuilder();
        String p0 = "当前芯片 ";
        ssb.append(p0);
        int cStart = ssb.length();
        ssb.append(chip);
        ssb.setSpan(new ForegroundColorSpan(AppColors.PRIMARY), cStart, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        ssb.append(" · ");
        int aStart = ssb.length();
        ssb.append(accel);
        ssb.setSpan(new ForegroundColorSpan(AppColors.SUCCESS), aStart, ssb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        ssb.append(" · ").append(kvText).append(" 混合推理");
        tvChatChipBanner.setText(ssb);
    }

    private void refreshChatHeader() {
        refreshChatChipBanner();
        refreshActiveTavernBanner();
        if (tvChatWelcomeSub != null) {
            tvChatWelcomeSub.setText(models.isEmpty()
                    ? "点击顶部模型栏导入本地 .gguf 模型即可开始离线推理。"
                    : "已就绪：" + currentModelTitle() + " · 全程断网本地运行，支持深度思考、多图对比、语音对讲、一句话指令与酒馆演绎。");
        }
        if (llChatStarters != null) {
            llChatStarters.setVisibility(models.isEmpty() ? View.GONE : View.VISIBLE);
        }
    }

    private void loadActiveChatSessionIntoUi() {
        if (chatStore == null) return;
        if (voiceAssistant != null) voiceAssistant.stopSpeaking();
        chatMessages.clear();
        ChatStore.Session s = chatStore.getActiveSession();
        if (tavernStore != null) {
            tavernStore.setActiveCardId((s.tavernCardId != null && !s.tavernCardId.isEmpty()) ? s.tavernCardId : null);
        }
        chatCompactedSummary = (s.compactedSummary != null) ? s.compactedSummary : "";
        chatCompactedMsgCount = s.compactedMsgCount;
        for (ChatStore.StoredMessage sm : s.messages) {
            List<String> vars = sm.variants.isEmpty() ? Collections.singletonList(sm.text) : sm.variants;
            int vIdx = Math.min(Math.max(0, sm.activeVariantIndex), Math.max(0, vars.size() - 1));
            ChatMsg cm = new ChatMsg(sm.isUser, vars.get(vIdx), sm.modelName, null, false);
            cm.tokPerSec = sm.tokPerSec;
            cm.prefillTokPerSec = sm.prefillTokPerSec;
            cm.totalElapsedSec = sm.totalElapsedSec;
            cm.backendSummary = sm.backendSummary != null ? sm.backendSummary : "";
            cm.forwardSteps = sm.forwardSteps;
            cm.jumpAheadTokens = sm.jumpAheadTokens;
            cm.specDrafted = sm.specDrafted;
            cm.specAccepted = sm.specAccepted;
            cm.visionEncodeMs = sm.visionEncodeMs;
            cm.peakMemoryMb = sm.peakMemoryMb;
            cm.ctxUsed = sm.ctxUsed;
            cm.ctxMax = sm.ctxMax;
            cm.genTokens = sm.genTokens;
            cm.ttftMs = sm.ttftMs;
            cm.thinkDurationSec = sm.thinkDurationSec;
            cm.skillCardKind = sm.skillCardKind != null ? sm.skillCardKind : "";
            cm.variants.addAll(vars);
            cm.activeVariantIndex = vIdx;
            cm.matchedLoreTitles.addAll(sm.matchedLoreTitles);
            cm.cancelled = sm.cancelled;
            chatMessages.add(cm);
        }
        refreshActiveTavernBanner();
        renderChatMessages();
    }

    private void persistChatSession(String sessionId, String modelName, String compactedSummary, int compactedCount) {
        if (chatStore == null) return;
        List<ChatStore.StoredMessage> out = new ArrayList<>();
        for (ChatMsg cm : chatMessages) {
            ChatStore.StoredMessage sm = new ChatStore.StoredMessage(cm.isUser, cm.text, cm.modelName);
            sm.tokPerSec = cm.tokPerSec;
            sm.prefillTokPerSec = cm.prefillTokPerSec;
            sm.totalElapsedSec = cm.totalElapsedSec;
            sm.backendSummary = cm.backendSummary;
            sm.forwardSteps = cm.forwardSteps;
            sm.jumpAheadTokens = cm.jumpAheadTokens;
            sm.specDrafted = cm.specDrafted;
            sm.specAccepted = cm.specAccepted;
            sm.visionEncodeMs = cm.visionEncodeMs;
            sm.peakMemoryMb = cm.peakMemoryMb;
            sm.ctxUsed = cm.ctxUsed;
            sm.ctxMax = cm.ctxMax;
            sm.genTokens = cm.genTokens;
            sm.ttftMs = cm.ttftMs;
            sm.thinkDurationSec = cm.thinkDurationSec;
            sm.skillCardKind = cm.skillCardKind;
            sm.variants.addAll(cm.variants.isEmpty() ? Collections.singletonList(cm.text) : cm.variants);
            sm.activeVariantIndex = cm.activeVariantIndex;
            sm.matchedLoreTitles.addAll(cm.matchedLoreTitles);
            sm.cancelled = cm.cancelled;
            out.add(sm);
        }
        chatStore.updateSession(sessionId, out, modelName, compactedSummary, compactedCount);
    }

    private void openSessionsDialog() {
        if (chatStore == null || busy.get()) return;
        Dialog dlg = new Dialog(this);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout sheet = new LinearLayout(this);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        sheet.setElevation(dp(AppSpacing.S8));
        int p = dp(AppSpacing.S16);
        sheet.setPadding(p, dp(AppSpacing.S24), p, p);

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        hdr.addView(DesignSystem.text(this, "Chat History", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button btnNew = DesignSystem.button(this, "New Chat", ButtonVariant.TEXT);
        btnNew.setTextColor(AppColors.PRIMARY);
        btnNew.setOnClickListener(v -> {
            dlg.dismiss();
            startNewChat();
        });
        hdr.addView(btnNew);
        sheet.addView(hdr);
        sheet.addView(DesignSystem.divider(this));

        ScrollView sv = new ScrollView(this);
        LinearLayout list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        List<ChatStore.Session> all = chatStore.getSessions();
        for (int i = 0; i < all.size(); ++i) {
            final ChatStore.Session s = all.get(i);
            boolean active = s.id.equals(chatStore.getActiveId());
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setMinimumHeight(dp(56));
            row.setPadding(dp(AppSpacing.S8), dp(AppSpacing.S8), dp(AppSpacing.S8), dp(AppSpacing.S8));
            if (active) row.setBackground(DesignSystem.box(this, AppColors.PRIMARY_CONTAINER, 0, AppRadius.CONTROL));

            LinearLayout txt = new LinearLayout(this);
            txt.setOrientation(LinearLayout.VERTICAL);
            TextView t1 = DesignSystem.text(this, s.title, AppType.LABEL, active ? AppType.W_SEMIBOLD : AppType.W_MEDIUM,
                    active ? AppColors.PRIMARY : AppColors.ON_SURFACE, false);
            t1.setSingleLine(true);
            String meta = s.messages.size() + " msgs"
                    + (s.modelName.isEmpty() ? "" : " · " + s.modelName)
                    + (chatStore.hasSnapshot(s.id) ? " · KV" : "");
            txt.addView(t1);
            txt.addView(DesignSystem.text(this, meta, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));
            row.addView(txt, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            Button btnDel = DesignSystem.button(this, "Del", ButtonVariant.TEXT);
            btnDel.setTextColor(AppColors.ERROR);
            btnDel.setOnClickListener(v -> {
                chatStore.deleteSession(s.id);
                dlg.dismiss();
                loadActiveChatSessionIntoUi();
            });
            row.addView(btnDel);

            row.setOnClickListener(v -> {
                final String targetId = s.id;
                chatStore.selectSession(targetId);
                dlg.dismiss();
                loadActiveChatSessionIntoUi();
                final java.io.File snap = chatStore.snapshotFile(targetId);
                worker.execute(() -> {
                    if (sessionHandle != 0L) {
                        boolean restored = snap.isFile() &&
                                PocketNative.nativeLoadKvSnapshot(sessionHandle, snap.getAbsolutePath());
                        if (!restored) {
                            PocketNative.nativeResetSession(sessionHandle, false);
                            kvOwnedByChatSessionId = null;
                        } else {
                            kvOwnedByChatSessionId = targetId;
                        }
                        int used = PocketNative.nativeCurrentContextTokens(sessionHandle);
                        int max = PocketNative.nativeMaxContextTokens(sessionHandle);
                        ui.post(() -> updateChatKvTag(used, max));
                    }
                });
            });
            list.addView(row);
            if (i < all.size() - 1) list.addView(DesignSystem.divider(this));
        }
        sv.addView(list);
        sheet.addView(sv, new LinearLayout.LayoutParams(dp(304), ViewGroup.LayoutParams.WRAP_CONTENT));
        dlg.setContentView(sheet);
        if (dlg.getWindow() != null) dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        dlg.show();
    }

    private void initLocalApiServer() {
        localApiServer = new LocalApiServer(new LocalApiServer.Delegate() {
            @Override public String getVersion() { return PocketNative.nativeVersion(); }
            @Override public String getActiveModelName() { return currentModelTitle(); }
            @Override public boolean hasActiveModel() { return !models.isEmpty(); }
            @Override public boolean activeModelHasVision() {
                return !models.isEmpty() && selectedModelIdx >= 0 && selectedModelIdx < models.size()
                        && models.get(selectedModelIdx).hasVision;
            }
            @Override public boolean isBusy() { return busy.get(); }
            @Override public List<String> getAvailableModelNames() {
                List<String> out = new ArrayList<>();
                for (ModelEntry m : models) out.add(m.label);
                return out;
            }
            @Override public boolean isSkipThinking() { return chatSkipThink; }
            @Override public float getDefaultTemperature() { return chatTemperature; }

            @Override
            public LocalApiServer.CompletionResult runChatCompletion(
                    String[] roles,
                    String[] contents,
                    Bitmap[] images,
                    int maxTokens,
                    float temperature,
                    int topK,
                    float topP,
                    float minP,
                    float repeatPenalty,
                    LocalApiServer.StreamSink streamSink
            ) {
                if (models.isEmpty()) {
                    return new LocalApiServer.CompletionResult("", 0, 0, 0, "No local GGUF model imported");
                }
                if (!busy.compareAndSet(false, true)) {
                    return new LocalApiServer.CompletionResult("", 0, 0, 0, "Engine busy");
                }
                final ModelEntry entry = models.get(selectedModelIdx);
                final int be = selectedBackendCode();
                final int kvQ = profKvQuant;
                try {
                    final Object lock = new Object();
                    final LocalApiServer.CompletionResult[] box = new LocalApiServer.CompletionResult[1];
                    worker.execute(() -> {
                        try {
                            if (!ensureEngineLoadedLocked(entry, be, kvQ)) {
                                box[0] = new LocalApiServer.CompletionResult("", 0, 0, 0, "Failed to load model");
                            } else {
                                kvOwnedByChatSessionId = null;
                                Bitmap[] activeImgs = (entry.hasVision && images != null && images.length > 0) ? images : null;
                                if (activeImgs != null) {
                                    PocketNative.nativeResetSession(sessionHandle, false);
                                }
                                String formattedPrompt = PocketNative.nativeFormatChatPrompt(
                                        engineHandle, 0, roles, contents, true, !chatSkipThink);
                                if (formattedPrompt == null || formattedPrompt.isEmpty()) {
                                    formattedPrompt = contents.length > 0 ? contents[contents.length - 1] : "";
                                }
                                // Keep KV live for text turns so core automatic LCP prefix reuse skips shared System Prompt & history!
                                PocketNative.nativeClearCancelSession(sessionHandle);
                                double[] m = new double[14];
                                PocketNative.TokenCallback cb = (streamSink != null) ? piece -> {
                                    streamSink.onToken(piece);
                                    return true;
                                } : null;
                                String out = PocketNative.nativeGenerateBitmapsEx(
                                        engineHandle, sessionHandle, activeImgs, formattedPrompt, maxTokens,
                                        temperature, topK, topP, minP, repeatPenalty, 64,
                                        false, cb, m);
                                box[0] = new LocalApiServer.CompletionResult(
                                        out != null ? out.trim() : "", (int) m[13], (int) m[4], m[6],
                                        out == null ? "Generation failed" : null);
                            }
                        } catch (Throwable t) {
                            box[0] = new LocalApiServer.CompletionResult("", 0, 0, 0, t.getMessage());
                        } finally {
                            synchronized (lock) { lock.notifyAll(); }
                        }
                    });
                    synchronized (lock) {
                        while (box[0] == null) lock.wait(100);
                    }
                    return box[0];
                } catch (Throwable t) {
                    return new LocalApiServer.CompletionResult("", 0, 0, 0, t.getMessage());
                } finally {
                    busy.set(false);
                }
            }

            @Override
            public LocalApiServer.EmbeddingsResult runEmbeddings(List<String> inputs, int poolingCode) {
                if (models.isEmpty()) {
                    return new LocalApiServer.EmbeddingsResult(new float[0][0], 0, "No local GGUF model imported");
                }
                if (!busy.compareAndSet(false, true)) {
                    return new LocalApiServer.EmbeddingsResult(new float[0][0], 0, "Engine busy");
                }
                final ModelEntry entry = models.get(selectedModelIdx);
                final int be = selectedBackendCode();
                final int kvQ = profKvQuant;
                try {
                    final Object lock = new Object();
                    final LocalApiServer.EmbeddingsResult[] box = new LocalApiServer.EmbeddingsResult[1];
                    worker.execute(() -> {
                        try {
                            if (!ensureEngineLoadedLocked(entry, be, kvQ)) {
                                box[0] = new LocalApiServer.EmbeddingsResult(new float[0][0], 0, "Failed to load model");
                            } else {
                                float[][] vecs = new float[inputs.size()][];
                                int totalToks = 0;
                                for (int i = 0; i < inputs.size(); ++i) {
                                    float[] v = PocketNative.nativeEmbedText(
                                            engineHandle, sessionHandle, inputs.get(i), poolingCode, true);
                                    if (v == null) {
                                        box[0] = new LocalApiServer.EmbeddingsResult(new float[0][0], totalToks, "Embedding failed");
                                        return;
                                    }
                                    vecs[i] = v;
                                    totalToks += Math.max(1, PocketNative.nativeCurrentContextTokens(sessionHandle));
                                }
                                box[0] = new LocalApiServer.EmbeddingsResult(vecs, totalToks, null);
                            }
                        } catch (Throwable t) {
                            box[0] = new LocalApiServer.EmbeddingsResult(new float[0][0], 0, t.getMessage());
                        } finally {
                            synchronized (lock) { lock.notifyAll(); }
                        }
                    });
                    synchronized (lock) {
                        while (box[0] == null) lock.wait(100);
                    }
                    return box[0];
                } catch (Throwable t) {
                    return new LocalApiServer.EmbeddingsResult(new float[0][0], 0, t.getMessage());
                } finally {
                    busy.set(false);
                }
            }

            @Override
            public void onServerStateChanged(boolean running, String endpointUrl, int requestCount, String statusLine) {
                ui.post(() -> {
                    if (tvChatApiTag != null) {
                        tvChatApiTag.setText(running ? ("API :" + localApiServer.getPort()) : "Local API");
                        tvChatApiTag.setTextColor(running ? AppColors.SUCCESS : AppColors.ON_SURFACE_VARIANT);
                        tvChatApiTag.setBackground(DesignSystem.box(MainActivity.this,
                                running ? AppColors.SUCCESS_CONTAINER : AppColors.BG, AppColors.OUTLINE, AppRadius.TAG));
                    }
                });
            }
        });
    }

    private void openLocalApiDialog() {
        if (localApiServer == null) return;
        Dialog dlg = new Dialog(this);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout sheet = new LinearLayout(this);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        sheet.setElevation(dp(AppSpacing.S8));
        int p = dp(AppSpacing.S16);
        sheet.setPadding(p, dp(AppSpacing.S24), p, p);

        sheet.addView(DesignSystem.text(this, "On-Device OpenAI API", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        TextView tvSub = DesignSystem.text(this, localApiServer.getLastStatus(), AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
        tvSub.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S12));
        sheet.addView(tvSub);

        final boolean[] lanMode = {localApiServer.isAllowLan()};
        sheet.addView(DesignSystem.optionRow(this, "Bind Scope", new String[]{"127.0.0.1", "LAN 0.0.0.0"}, lanMode[0] ? 1 : 0, i -> lanMode[0] = (i == 1)));
        sheet.addView(DesignSystem.divider(this));
        sheet.addView(DesignSystem.metricRow(this, "Base URL", localApiServer.getEndpointUrl(), AppColors.ON_SURFACE, 0f, false, true));
        sheet.addView(DesignSystem.metricRow(this, "Requests Served", String.valueOf(localApiServer.getRequestCount()), AppColors.ON_SURFACE, 0f, false, false));

        LinearLayout btnRow = new LinearLayout(this);
        btnRow.setOrientation(LinearLayout.HORIZONTAL);
        btnRow.setPadding(0, dp(AppSpacing.S12), 0, 0);

        Button btnCurl = DesignSystem.button(this, "Copy curl", ButtonVariant.OUTLINED);
        btnCurl.setOnClickListener(v -> {
            DesignSystem.copyToClipboard(this, "PocketRT curl", localApiServer.getCurlExample());
            btnCurl.setText("Copied");
        });

        Button btnToggle = DesignSystem.button(this, localApiServer.isRunning() ? "Stop API" : "Start API", ButtonVariant.FILLED);
        btnToggle.setOnClickListener(v -> {
            if (localApiServer.isRunning()) {
                localApiServer.stop();
            } else {
                localApiServer.start(lanMode[0]);
            }
            dlg.dismiss();
        });

        LinearLayout.LayoutParams lpC = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48));
        lpC.setMargins(0, 0, dp(AppSpacing.S8), 0);
        btnRow.addView(btnCurl, lpC);
        btnRow.addView(btnToggle, new LinearLayout.LayoutParams(0, dp(48), 1f));
        sheet.addView(btnRow, new LinearLayout.LayoutParams(dp(304), ViewGroup.LayoutParams.WRAP_CONTENT));

        dlg.setContentView(sheet);
        if (dlg.getWindow() != null) dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        dlg.show();
    }

    private void updateChatKvTag(int used, int max) {
        lastKnownCtxUsed = used;
        lastKnownCtxMax = max;
        refreshChatChipBanner();
        if (tvChatKvTag == null) return;
        if (max <= 0) {
            tvChatKvTag.setVisibility(View.GONE);
            if (btnCompactKv != null) btnCompactKv.setVisibility(View.GONE);
            if (tvChatTemplateTag != null) tvChatTemplateTag.setVisibility(View.GONE);
            return;
        }
        tvChatKvTag.setVisibility(View.VISIBLE);
        tvChatKvTag.setText(String.format(Locale.US, "KV %s/%s", formatTokCount(used), formatTokCount(max)));
        boolean warn = (double) used / Math.max(1, max) > 0.85;
        tvChatKvTag.setTextColor(warn ? AppColors.WARNING : AppColors.ON_SURFACE_VARIANT);
        tvChatKvTag.setBackground(DesignSystem.box(this,
                warn ? AppColors.WARNING_CONTAINER : AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.TAG));
        boolean showCompact = used > 48;
        if (btnCompactKv != null) {
            btnCompactKv.setVisibility(showCompact ? View.VISIBLE : View.GONE);
        }
        if (tvChatTemplateTag != null && engineHandle != 0L) {
            tvChatTemplateTag.setVisibility(showCompact ? View.GONE : View.VISIBLE);
            tvChatTemplateTag.setText(chatTemplateLabel(PocketNative.nativeDetectedChatTemplate(engineHandle)));
        }
    }

    private void compactChatSessionAsync() {
        if (sessionHandle == 0L || !busy.compareAndSet(false, true)) return;
        final String targetSessionId = (chatStore != null) ? chatStore.getActiveId() : "";
        final int snapMsgCount = chatMessages.size();
        final String modelName = currentModelTitle();
        setButtonsRunning(true);
        tvStatus.setText("Compacting resident KV context...");
        worker.execute(() -> {
            try {
                PocketNative.nativeClearCancelSession(sessionHandle);
                int before = PocketNative.nativeCurrentContextTokens(sessionHandle);
                int max = PocketNative.nativeMaxContextTokens(sessionHandle);
                if (before <= 0) return;
                double[] cm = new double[14];
                String summary = PocketNative.nativeCompactContext(sessionHandle, null, 128, cm);
                int after = PocketNative.nativeCurrentContextTokens(sessionHandle);
                if (summary != null && !summary.trim().isEmpty()) {
                    final String cleanSum = summary.trim();
                    kvOwnedByChatSessionId = targetSessionId;
                    if (chatStore != null && after > 0) {
                        java.io.File snap = chatStore.snapshotFile(targetSessionId);
                        PocketNative.nativeSaveKvSnapshot(sessionHandle, snap.getAbsolutePath());
                    }
                    long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                    final double dirtyMb = ms[1] / 1048576.0;
                    ui.post(() -> {
                        if (chatStore != null && targetSessionId.equals(chatStore.getActiveId())) {
                            chatCompactedSummary = cleanSum;
                            chatCompactedMsgCount = snapMsgCount;
                            persistChatSession(targetSessionId, modelName, cleanSum, snapMsgCount);
                        }
                        tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
                        tvStatus.setText(String.format(Locale.US, "Compacted KV · %d → %d tok", before, after));
                        updateChatKvTag(after, max);
                    });
                }
            } finally {
                busy.set(false);
                ui.post(() -> setButtonsRunning(false));
            }
        });
    }

    private void startNewChat() {
        if (busy.get()) return;
        if (voiceAssistant != null) voiceAssistant.stopSpeaking();
        if (tavernStore != null) tavernStore.setActiveCardId(null);
        String newId = null;
        if (chatStore != null) {
            newId = chatStore.createNewSession(currentModelTitle()).id;
        }
        final String ownerId = newId;
        chatMessages.clear();
        clearPendingChatImages();
        chatCompactedSummary = "";
        chatCompactedMsgCount = 0;
        kvOwnedByChatSessionId = ownerId;
        refreshActiveTavernBanner();
        refreshTavernTab();
        llChatMessages.removeAllViews();
        llChatMessages.setVisibility(View.GONE);
        llChatWelcome.setVisibility(View.VISIBLE);
        worker.execute(() -> {
            if (sessionHandle != 0L) {
                PocketNative.nativeResetSession(sessionHandle, false);
                int max = PocketNative.nativeMaxContextTokens(sessionHandle);
                ui.post(() -> updateChatKvTag(0, max));
            }
        });
    }

    private String[] splitThinkAndAnswer(String raw) {
        String s = raw == null ? "" : raw.trim();
        if (s.isEmpty()) return new String[]{"", ""};
        String[][] pairs = new String[][]{
            {"<think>", "</think>"},
            {"<|thought|>", "<thought|>"},
            {"<|thought|>", "<|/thought|>"},
            {"<thought>", "</thought>"}
        };
        for (String[] p : pairs) {
            int open = s.indexOf(p[0]);
            if (open >= 0) {
                String prefix = s.substring(0, open).trim();
                String after = s.substring(open + p[0].length());
                int close = after.indexOf(p[1]);
                if (close >= 0) {
                    String thought = after.substring(0, close).trim();
                    String tail = after.substring(close + p[1].length()).trim();
                    String ans = prefix.isEmpty() ? tail : (tail.isEmpty() ? prefix : (prefix + "\n" + tail));
                    return new String[]{thought, ans};
                }
                return new String[]{after.trim(), prefix};
            }
        }
        // Prompt-prefilled think block (no opening tag in completion, only closing tag)
        for (String[] p : pairs) {
            int close = s.indexOf(p[1]);
            if (close >= 0) {
                return new String[]{s.substring(0, close).trim(), s.substring(close + p[1].length()).trim()};
            }
        }
        return new String[]{"", s};
    }

    private void renderChatMessages() {
        llChatMessages.removeAllViews();
        if (chatMessages.isEmpty() && getActiveTavernCard() == null) {
            llChatMessages.setVisibility(View.GONE);
            llChatWelcome.setVisibility(View.VISIBLE);
            return;
        }
        llChatWelcome.setVisibility(View.GONE);
        llChatMessages.setVisibility(View.VISIBLE);

        for (int i = 0; i < chatMessages.size(); ++i) {
            ChatMsg msg = chatMessages.get(i);
            if (msg.isUser) {
                llChatMessages.addView(buildUserBubbleRow(msg, i));
            } else {
                llChatMessages.addView(buildAssistantBubbleRow(msg, i));
            }
        }
        if (!chatMessages.isEmpty()) {
            ChatMsg last = chatMessages.get(chatMessages.size() - 1);
            if (!last.isUser && !last.streaming && getActiveTavernCard() == null) {
                llChatMessages.addView(buildFollowUpSuggestionsRow());
            }
        }
        svChat.post(() -> svChat.fullScroll(View.FOCUS_DOWN));
    }

    private View buildFollowUpSuggestionsRow() {
        final String[] sugs;
        if (chatSkillMode == TavernStore.SKILL_QUICK_COMMAND) {
            sugs = new String[]{"明早 8:30 提醒我带合同", "保存备忘：周末整理移动端压测表"};
        } else if (chatSkillMode == TavernStore.SKILL_RECEIPT_CARD) {
            sugs = new String[]{"城市便利店 矿泉水与三明治 共 18.5 元", "打车去虹桥火车站 64 元"};
        } else {
            sugs = new String[]{"展开讲讲关键细节", "给我一个可直接落地的总结清单"};
        }
        HorizontalScrollView hsv = new HorizontalScrollView(this);
        hsv.setHorizontalScrollBarEnabled(false);
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, 0, 0, dp(AppSpacing.S8));
        for (String p : sugs) {
            Button b = makeToggleChip(p + " ↵", false);
            b.setTextColor(AppColors.ON_SURFACE);
            b.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.TAG));
            b.setOnClickListener(v -> sendChatPrompt(p));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30));
            lp.setMargins(0, 0, dp(AppSpacing.S8), 0);
            row.addView(b, lp);
        }
        hsv.addView(row);
        return hsv;
    }

    private View buildUserBubbleRow(final ChatMsg msg, final int msgIndex) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.END);
        row.setPadding(dp(44), 0, 0, dp(AppSpacing.S16));

        LinearLayout bubble = new LinearLayout(this);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setBackground(DesignSystem.bubbleBox(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, 16, 16, 4, 16));
        bubble.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S12));

        List<Bitmap> imgs = !msg.attachedImages.isEmpty() ? msg.attachedImages
                : (msg.attachedImage != null ? Collections.singletonList(msg.attachedImage) : Collections.emptyList());
        if (!imgs.isEmpty()) {
            LinearLayout imgRow = new LinearLayout(this);
            imgRow.setOrientation(LinearLayout.HORIZONTAL);
            int wDp = imgs.size() > 1 ? 92 : 156;
            int hDp = imgs.size() > 1 ? 92 : 116;
            for (int k = 0; k < imgs.size(); ++k) {
                ImageView iv = new ImageView(this);
                iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
                iv.setImageBitmap(imgs.get(k));
                iv.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE, AppRadius.CONTROL));
                LinearLayout.LayoutParams lpIv = new LinearLayout.LayoutParams(dp(wDp), dp(hDp));
                lpIv.setMargins(0, 0, k < imgs.size() - 1 ? dp(AppSpacing.S8) : 0, dp(AppSpacing.S8));
                imgRow.addView(iv, lpIv);
            }
            bubble.addView(imgRow);
        }

        TextView tv = DesignSystem.text(this, msg.text, AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE, false);
        tv.setLineSpacing(0f, 1.25f);
        tv.setTextIsSelectable(true);
        bubble.addView(tv);

        if (!busy.get()) {
            TextView tvEdit = DesignSystem.text(this, "编辑", AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
            tvEdit.setGravity(Gravity.END);
            tvEdit.setPadding(0, dp(AppSpacing.S4), 0, 0);
            tvEdit.setOnClickListener(v -> TavernPanelBuilder.showTextEditDialog(
                    this, "编辑消息内容", msg.text, "修改消息...", updated -> applyEditedMessageAt(msgIndex, updated)));
            bubble.addView(tvEdit);
        }

        row.addView(bubble, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        return row;
    }

    private View buildAssistantBubbleRow(final ChatMsg msg, final int msgIndex) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setPadding(0, 0, dp(AppSpacing.S12), dp(AppSpacing.S16));

        String[] parts = splitThinkAndAnswer(msg.text);
        final String thought = parts[0];
        final String answer = parts[1];
        final TavernStore.CharacterCard rpCard = getActiveTavernCard();

        // Speaker header
        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        hdr.setPadding(0, 0, 0, dp(AppSpacing.S8));

        if (rpCard != null) {
            TextView av = DesignSystem.text(this, rpCard.monogram, 10f, AppType.W_SEMIBOLD, AppColors.PRIMARY, false);
            av.setGravity(Gravity.CENTER);
            av.setBackground(DesignSystem.box(this, AppColors.PRIMARY_CONTAINER, AppColors.OUTLINE, AppRadius.TAG));
            LinearLayout.LayoutParams lpAv = new LinearLayout.LayoutParams(dp(22), dp(22));
            lpAv.setMargins(0, 0, dp(AppSpacing.S8), 0);
            hdr.addView(av, lpAv);
        } else {
            DesignSystem.BrandLogoView miniLogo = new DesignSystem.BrandLogoView(this);
            LinearLayout.LayoutParams lpMl = new LinearLayout.LayoutParams(dp(20), dp(20));
            lpMl.setMargins(0, 0, dp(AppSpacing.S8), 0);
            hdr.addView(miniLogo, lpMl);
        }
        TextView tvSpeaker = DesignSystem.text(this, msg.modelName, AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        tvSpeaker.setSingleLine(true);
        hdr.addView(tvSpeaker, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        if (!msg.matchedLoreTitles.isEmpty()) {
            hdr.addView(DesignSystem.tag(this, "世界书 " + msg.matchedLoreTitles.size() + " 条",
                    AppColors.PRIMARY, AppColors.PRIMARY_CONTAINER));
        }
        wrap.addView(hdr);

        // Pure-white asymmetric Assistant card
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(DesignSystem.bubbleBox(this, AppColors.SURFACE, AppColors.OUTLINE, 4, 16, 16, 16));
        card.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16));

        // Doubao/DeepSeek-style Timed Collapsible <think> Block
        if (!thought.isEmpty()) {
            LinearLayout thinkBox = new LinearLayout(this);
            thinkBox.setOrientation(LinearLayout.VERTICAL);
            thinkBox.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE, AppRadius.CONTROL));
            thinkBox.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S8), dp(AppSpacing.S12), dp(AppSpacing.S8));

            final boolean activelyThinking = (msg.streaming && answer.isEmpty());
            final String closedLabel = msg.thinkDurationSec > 0.05
                    ? String.format(Locale.US, "✦ 已深度思考（用时 %.1f 秒） ▾", msg.thinkDurationSec)
                    : "✦ 已深度思考 ▾";
            final String openLabel = msg.thinkDurationSec > 0.05
                    ? String.format(Locale.US, "✦ 已深度思考（用时 %.1f 秒） ▴", msg.thinkDurationSec)
                    : "✦ 已深度思考 ▴";

            TextView tvThinkHdr = DesignSystem.text(this,
                    activelyThinking ? "✦ 深度思考中..." : closedLabel,
                    AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE, false);
            TextView tvThinkBody = DesignSystem.text(this, thought, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
            tvThinkBody.setLineSpacing(0f, 1.2f);
            tvThinkBody.setPadding(0, dp(AppSpacing.S8), 0, 0);
            tvThinkBody.setVisibility(activelyThinking ? View.VISIBLE : View.GONE);
            thinkBox.addView(tvThinkHdr);
            thinkBox.addView(tvThinkBody);
            thinkBox.setOnClickListener(v -> {
                boolean show = tvThinkBody.getVisibility() != View.VISIBLE;
                tvThinkBody.setVisibility(show ? View.VISIBLE : View.GONE);
                tvThinkHdr.setText(show ? openLabel : closedLabel);
            });
            LinearLayout.LayoutParams lpTb = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lpTb.setMargins(0, 0, 0, !answer.isEmpty() ? dp(AppSpacing.S12) : 0);
            card.addView(thinkBox, lpTb);
        }

        if (!msg.streaming && msg.skillCardKind != null && !msg.skillCardKind.isEmpty()) {
            card.addView(TavernPanelBuilder.buildStructuredSkillCard(
                    this, msg.skillCardKind, answer, msg.jumpAheadTokens, msg.forwardSteps));
        } else if (msg.streaming && answer.isEmpty() && thought.isEmpty()) {
            card.addView(DesignSystem.text(this, "正在思考与组织回复...", AppType.LABEL, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false));
        } else if (!answer.isEmpty()) {
            if (msg.streaming) {
                TextView tvAns = DesignSystem.text(this, answer + " ▍",
                        AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE, false);
                tvAns.setLineSpacing(0f, 1.3f);
                card.addView(tvAns);
            } else {
                DesignSystem.renderMarkdownInto(this, card, answer);
            }
        }
        wrap.addView(card, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // Action Bar & Compact / X-Ray Telemetry
        if (msg.streaming) {
            double liveSec = Math.max(0.0, (System.nanoTime() - msg.streamStartNs) / 1e9);
            String liveCtx = lastKnownCtxMax > 0
                    ? " · 上下文 " + formatContextUsage(lastKnownCtxUsed, lastKnownCtxMax)
                    : "";
            TextView tvLive = DesignSystem.text(this,
                    String.format(Locale.US, "正在端侧流式生成 · %.1fs%s", liveSec, liveCtx),
                    AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
            tvLive.setPadding(dp(AppSpacing.S4), dp(AppSpacing.S8), 0, 0);
            wrap.addView(tvLive);
        } else {
            LinearLayout foot = new LinearLayout(this);
            foot.setOrientation(LinearLayout.VERTICAL);
            foot.setPadding(dp(AppSpacing.S4), dp(AppSpacing.S8), 0, 0);

            LinearLayout actRow = new LinearLayout(this);
            actRow.setOrientation(LinearLayout.HORIZONTAL);
            actRow.setGravity(Gravity.CENTER_VERTICAL);

            // Variant / Alternate Greeting Switcher (< 1/N >)
            if (msg.variants.size() > 1) {
                TextView tvPrev = DesignSystem.text(this, "◀ ", AppType.CAPTION, AppType.W_SEMIBOLD,
                        msg.activeVariantIndex > 0 ? AppColors.PRIMARY : AppColors.ON_SURFACE_VARIANT, false);
                tvPrev.setOnClickListener(v -> switchVariantAt(msgIndex, -1));
                String prefix = (msgIndex == 0 && rpCard != null) ? "开场 " : "";
                TextView tvIdx = DesignSystem.text(this, prefix + (msg.activeVariantIndex + 1) + "/" + msg.variants.size(),
                        AppType.CAPTION, AppType.W_MEDIUM, AppColors.PRIMARY, true);
                TextView tvNext = DesignSystem.text(this, " ▶", AppType.CAPTION, AppType.W_SEMIBOLD,
                        msg.activeVariantIndex + 1 < msg.variants.size() ? AppColors.PRIMARY : AppColors.ON_SURFACE_VARIANT, false);
                tvNext.setPadding(0, 0, dp(AppSpacing.S12), 0);
                tvNext.setOnClickListener(v -> switchVariantAt(msgIndex, 1));
                actRow.addView(tvPrev);
                actRow.addView(tvIdx);
                actRow.addView(tvNext);
            }

            boolean isLastAssistant = (msgIndex == chatMessages.size() - 1);
            boolean isSkill = (msg.skillCardKind != null && !msg.skillCardKind.isEmpty());
            if (isLastAssistant && msgIndex > 0 && !isSkill) {
                TextView tvReroll = DesignSystem.text(this, rpCard != null ? "↻ 重Roll" : "↻ 重新生成",
                        AppType.CAPTION, AppType.W_MEDIUM, AppColors.PRIMARY, false);
                tvReroll.setPadding(0, dp(AppSpacing.S4), dp(AppSpacing.S12), dp(AppSpacing.S4));
                tvReroll.setOnClickListener(v -> rerollChatAt(msgIndex));
                actRow.addView(tvReroll);
            }

            if (!answer.isEmpty() && !isSkill && voiceAssistant != null) {
                boolean speaking = voiceAssistant.isSpeakingTag(msg.id);
                TextView tvSpeak = DesignSystem.text(this, speaking ? "■ 停止" : "🔊 朗读",
                        AppType.CAPTION, AppType.W_MEDIUM, speaking ? AppColors.WARNING : AppColors.PRIMARY, false);
                tvSpeak.setPadding(0, dp(AppSpacing.S4), dp(AppSpacing.S12), dp(AppSpacing.S4));
                tvSpeak.setOnClickListener(v -> {
                    voiceAssistant.toggleSpeakMessage(msg.id, answer, rpCard != null);
                    renderChatMessages();
                });
                actRow.addView(tvSpeak);
            }

            if (!answer.isEmpty()) {
                TextView tvEdit = DesignSystem.text(this, "编辑", AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
                tvEdit.setPadding(0, dp(AppSpacing.S4), dp(AppSpacing.S12), dp(AppSpacing.S4));
                tvEdit.setOnClickListener(v -> TavernPanelBuilder.showTextEditDialog(
                        this, "编辑回复内容", msg.text, "修改内容...", updated -> applyEditedMessageAt(msgIndex, updated)));
                actRow.addView(tvEdit);

                TextView tvCopy = DesignSystem.text(this, "复制", AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
                tvCopy.setPadding(0, dp(AppSpacing.S4), dp(AppSpacing.S12), dp(AppSpacing.S4));
                tvCopy.setOnClickListener(v -> {
                    DesignSystem.copyToClipboard(this, "PocketRT Reply", answer);
                    tvCopy.setText("已复制");
                    tvCopy.setTextColor(AppColors.SUCCESS);
                    ui.postDelayed(() -> {
                        tvCopy.setText("复制");
                        tvCopy.setTextColor(AppColors.ON_SURFACE_VARIANT);
                    }, 1400);
                });
                actRow.addView(tvCopy);
            }
            foot.addView(actRow);

            if (msg.genTokens > 0) {
                double memMb = msg.peakMemoryMb > 0 ? msg.peakMemoryMb : lastKnownDirtyMb;
                if (!chatShowXRay) {
                    TextView tvCompact = DesignSystem.text(this,
                            String.format(Locale.US, "%.1f tok/s · 首字 %.0fms · 脏内存 %s",
                                    msg.tokPerSec, msg.ttftMs, formatMemoryFootprint(memMb)),
                            AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
                    tvCompact.setPadding(0, dp(2), 0, 0);
                    foot.addView(tvCompact);
                } else {
                    String prePart = msg.prefillTokPerSec > 0
                            ? String.format(Locale.US, "Prefill %.1f tok/s · ", msg.prefillTokPerSec) : "";
                    String totPart = msg.totalElapsedSec > 0
                            ? String.format(Locale.US, " · 耗时 %.1fs", msg.totalElapsedSec) : "";
                    String line1 = prePart + String.format(Locale.US, "Decode %.1f tok/s · 首字 %.0fms", msg.tokPerSec, msg.ttftMs) + totPart;
                    String beSum = (msg.backendSummary != null && !msg.backendSummary.isEmpty())
                            ? msg.backendSummary : activeExecutionSummary(false);
                    int steps = msg.forwardSteps > 0 ? msg.forwardSteps : msg.genTokens;
                    String line2 = beSum + " · 前向 " + steps + " 步"
                            + (msg.jumpAheadTokens > 0 ? (" · 跳步 +" + msg.jumpAheadTokens + " tok") : "")
                            + ((msg.specAccepted > 0 && msg.specDrafted > 0) ? (" · 投机 " + msg.specAccepted + "/" + msg.specDrafted) : "")
                            + (msg.visionEncodeMs > 0.5 ? String.format(Locale.US, " · 视觉 %.0fms", msg.visionEncodeMs) : "")
                            + " · 0 堆分配";
                    int uCtx = msg.ctxUsed > 0 ? msg.ctxUsed : lastKnownCtxUsed;
                    int mCtx = msg.ctxMax > 0 ? msg.ctxMax : lastKnownCtxMax;
                    String line3 = "脏内存 " + formatMemoryFootprint(memMb)
                            + (mCtx > 0 ? (" · 上下文 " + formatContextUsage(uCtx, mCtx)) : "");

                    foot.addView(DesignSystem.text(this, line1, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));
                    foot.addView(DesignSystem.text(this, line2, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));
                    foot.addView(DesignSystem.text(this, line3, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));
                }
            }
            wrap.addView(foot);
        }
        return wrap;
    }

    private void switchVariantAt(int index, int delta) {
        if (busy.get() || index < 0 || index >= chatMessages.size()) return;
        ChatMsg m = chatMessages.get(index);
        int next = m.activeVariantIndex + delta;
        if (next < 0 || next >= m.variants.size()) return;
        m.activeVariantIndex = next;
        m.text = m.variants.get(next);
        kvOwnedByChatSessionId = null;
        if (chatStore != null) {
            persistChatSession(chatStore.getActiveId(), currentModelTitle(), chatCompactedSummary, chatCompactedMsgCount);
        }
        renderChatMessages();
    }

    private void applyEditedMessageAt(int index, String newText) {
        if (busy.get() || newText == null || newText.isEmpty() || index < 0 || index >= chatMessages.size()) return;
        ChatMsg m = chatMessages.get(index);
        m.text = newText;
        if (!m.variants.isEmpty() && m.activeVariantIndex < m.variants.size()) {
            m.variants.set(m.activeVariantIndex, newText);
        } else {
            m.variants.clear();
            m.variants.add(newText);
            m.activeVariantIndex = 0;
        }
        kvOwnedByChatSessionId = null;
        if (chatStore != null) {
            persistChatSession(chatStore.getActiveId(), currentModelTitle(), chatCompactedSummary, chatCompactedMsgCount);
        }
        renderChatMessages();
    }

    private Button makeToggleChip(String title, boolean active) {
        Button b = new Button(this);
        b.setText(title);
        b.setAllCaps(false);
        b.setSingleLine(true);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.CAPTION);
        b.setTypeface(DesignSystem.font(AppType.W_MEDIUM));
        b.setMinHeight(0);
        b.setMinimumHeight(dp(32));
        b.setStateListAnimator(null);
        b.setPadding(dp(AppSpacing.S12), 0, dp(AppSpacing.S12), 0);
        styleToggleChip(b, active);
        DesignSystem.attachPressFeedback(b);
        return b;
    }

    private void styleToggleChip(Button b, boolean active) {
        b.setBackground(DesignSystem.box(this,
                active ? AppColors.PRIMARY_CONTAINER : AppColors.BG,
                active ? AppColors.PRIMARY : AppColors.OUTLINE, AppRadius.TAG));
        b.setTextColor(active ? AppColors.PRIMARY : AppColors.ON_SURFACE_VARIANT);
    }

    // =========================================================================
    // TAB 2: STRUCTURED JSON EXTRACTION WORKBENCH (Presets + Fields/JSON Inspector)
    // =========================================================================
    private View buildExtractTab() {
        ScrollView sv = new ScrollView(this);
        sv.setFillViewport(true);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S32));

        col.addView(DesignSystem.text(this, "Structured Extraction", AppType.HEADLINE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        TextView sub = DesignSystem.text(this, "Schema-constrained JSON output via Jump-Ahead FSM.", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        sub.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S16));
        col.addView(sub);

        // Source Card with explicit field labels
        LinearLayout inputCard = DesignSystem.card(this);
        inputCard.addView(DesignSystem.text(this, "Source Document or Photo", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE, false));

        LinearLayout imgBox = new LinearLayout(this);
        imgBox.setOrientation(LinearLayout.HORIZONTAL);
        imgBox.setGravity(Gravity.CENTER_VERTICAL);
        imgBox.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE, AppRadius.CONTROL));
        imgBox.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));

        ivPreview = new ImageView(this);
        ivPreview.setScaleType(ImageView.ScaleType.CENTER_CROP);
        ivPreview.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.TAG));
        ivPreview.setVisibility(View.GONE);
        LinearLayout.LayoutParams lpImg = new LinearLayout.LayoutParams(dp(56), dp(56));
        lpImg.setMargins(0, 0, dp(AppSpacing.S12), 0);
        imgBox.addView(ivPreview, lpImg);

        tvImageStatus = DesignSystem.text(this, "Optional photo or PDF document", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        imgBox.addView(tvImageStatus, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        btnClearImage = DesignSystem.button(this, "Clear", ButtonVariant.TEXT);
        btnClearImage.setVisibility(View.GONE);
        btnClearImage.setOnClickListener(v -> {
            selectedBitmap = null;
            selectedPdfPages.clear();
            selectedPdfName = "";
            ivPreview.setImageDrawable(null);
            ivPreview.setVisibility(View.GONE);
            btnClearImage.setVisibility(View.GONE);
            tvImageStatus.setText("Optional photo or PDF document");
        });
        btnPickImage = DesignSystem.button(this, "Image", ButtonVariant.OUTLINED);
        btnPickImage.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
            intent.setType("image/*");
            startActivityForResult(Intent.createChooser(intent, "Select Image"), REQ_PICK_IMAGE);
        });
        btnPickPdf = DesignSystem.button(this, "PDF", ButtonVariant.OUTLINED);
        btnPickPdf.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("application/pdf");
            startActivityForResult(intent, REQ_PICK_PDF);
        });
        imgBox.addView(btnClearImage);
        LinearLayout.LayoutParams lpPickImg = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40));
        lpPickImg.setMargins(0, 0, dp(AppSpacing.S8), 0);
        imgBox.addView(btnPickImage, lpPickImg);
        imgBox.addView(btnPickPdf, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40)));
        LinearLayout.LayoutParams lpImgBox = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpImgBox.setMargins(0, dp(AppSpacing.S8), 0, dp(AppSpacing.S12));
        inputCard.addView(imgBox, lpImgBox);

        inputCard.addView(DesignSystem.divider(this));

        TextView lblSrcText = DesignSystem.text(this, "Source Text or Instruction", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE, false);
        lblSrcText.setPadding(0, dp(AppSpacing.S12), 0, dp(AppSpacing.S8));
        inputCard.addView(lblSrcText);

        etExtractInput = new EditText(this);
        etExtractInput.setHint("Paste text to parse or enter extraction instruction...");
        etExtractInput.setTextColor(AppColors.ON_SURFACE);
        etExtractInput.setHintTextColor(AppColors.ON_SURFACE_VARIANT);
        etExtractInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.BODY);
        etExtractInput.setTypeface(DesignSystem.font(AppType.W_REGULAR));
        etExtractInput.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        etExtractInput.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
        etExtractInput.setMinHeight(dp(56));
        etExtractInput.setMaxLines(4);
        inputCard.addView(etExtractInput, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout.LayoutParams lpCard = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpCard.setMargins(0, 0, 0, dp(AppSpacing.S16));
        col.addView(inputCard, lpCard);

        // Target Schema Presets + Collapsible Raw JSON Schema Editor
        LinearLayout schHdr = new LinearLayout(this);
        schHdr.setOrientation(LinearLayout.HORIZONTAL);
        schHdr.setGravity(Gravity.CENTER_VERTICAL);
        schHdr.addView(DesignSystem.sectionHeader(this, "Target Schema"),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        btnToggleSchemaEditor = DesignSystem.button(this, "Edit Schema", ButtonVariant.TEXT);
        btnToggleSchemaEditor.setOnClickListener(v -> {
            extractShowRawSchema = !extractShowRawSchema;
            etSchema.setVisibility(extractShowRawSchema ? View.VISIBLE : View.GONE);
            btnToggleSchemaEditor.setText(extractShowRawSchema ? "Hide JSON" : "Edit Schema");
        });
        schHdr.addView(btnToggleSchemaEditor);
        col.addView(schHdr);

        LinearLayout schCard = DesignSystem.card(this);
        LinearLayout presetBar = new LinearLayout(this);
        presetBar.setOrientation(LinearLayout.HORIZONTAL);
        presetBar.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.CONTROL));
        presetBar.setPadding(dp(AppSpacing.S4), dp(AppSpacing.S4), dp(AppSpacing.S4), dp(AppSpacing.S4));
        for (int i = 0; i < 4; ++i) {
            final int idx = i;
            Button b = makeSegmentButton(SCHEMA_PRESET_NAMES[i]);
            b.setOnClickListener(v -> selectExtractPreset(idx));
            btnSchemaPresets[i] = b;
            presetBar.addView(b, new LinearLayout.LayoutParams(0, dp(36), 1f));
        }
        schCard.addView(presetBar);

        etSchema = new EditText(this);
        etSchema.setText(DEFAULT_SCHEMA);
        etSchema.setTextColor(AppColors.ON_SURFACE);
        etSchema.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.CAPTION);
        etSchema.setTypeface(Typeface.MONOSPACE);
        etSchema.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        etSchema.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
        etSchema.setMaxLines(6);
        etSchema.setVisibility(View.GONE);
        LinearLayout.LayoutParams lpSc = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpSc.setMargins(0, dp(AppSpacing.S12), 0, 0);
        schCard.addView(etSchema, lpSc);

        LinearLayout.LayoutParams lpSchCard = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpSchCard.setMargins(0, 0, 0, dp(AppSpacing.S16));
        col.addView(schCard, lpSchCard);
        selectExtractPreset(0);

        // Single primary FILLED CTA
        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        btnExtract = DesignSystem.button(this, "Extract Structured Data", ButtonVariant.FILLED);
        btnExtract.setOnClickListener(v -> runExtractAsync());
        btnStopExtract = DesignSystem.button(this, "Cancel", ButtonVariant.OUTLINED);
        btnStopExtract.setTextColor(AppColors.ERROR);
        btnStopExtract.setVisibility(View.GONE);
        btnStopExtract.setOnClickListener(v -> cancelActive());
        actions.addView(btnExtract, new LinearLayout.LayoutParams(0, dp(48), 1f));
        LinearLayout.LayoutParams lpSt = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48));
        lpSt.setMargins(dp(AppSpacing.S8), 0, 0, 0);
        actions.addView(btnStopExtract, lpSt);
        LinearLayout.LayoutParams lpAc = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpAc.setMargins(0, 0, 0, dp(AppSpacing.S24));
        col.addView(actions, lpAc);

        // Dual-Mode Structured Output Section (Fields | JSON + Copy)
        llExtractOutSection = new LinearLayout(this);
        llExtractOutSection.setOrientation(LinearLayout.VERTICAL);
        llExtractOutSection.setVisibility(View.GONE);
        LinearLayout outHdr = new LinearLayout(this);
        outHdr.setOrientation(LinearLayout.HORIZONTAL);
        outHdr.setGravity(Gravity.CENTER_VERTICAL);
        outHdr.addView(DesignSystem.sectionHeader(this, "Extracted Output"),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button btnCopyJson = DesignSystem.button(this, "Copy JSON", ButtonVariant.TEXT);
        btnCopyJson.setOnClickListener(v -> {
            if (!lastExtractRaw.isEmpty()) {
                DesignSystem.copyToClipboard(this, "PocketRT JSON", lastExtractRaw);
                btnCopyJson.setText("Copied");
                btnCopyJson.setTextColor(AppColors.SUCCESS);
                ui.postDelayed(() -> {
                    btnCopyJson.setText("Copy JSON");
                    btnCopyJson.setTextColor(AppColors.ON_SURFACE_VARIANT);
                }, 1400);
            }
        });
        outHdr.addView(btnCopyJson);
        llExtractOutSection.addView(outHdr);

        llExtractOutCard = DesignSystem.card(this);
        llExtractOutSection.addView(llExtractOutCard);
        col.addView(llExtractOutSection);

        sv.addView(col);
        return sv;
    }

    private void selectExtractPreset(int idx) {
        extractPresetIdx = idx;
        for (int i = 0; i < btnSchemaPresets.length; ++i) {
            styleSegmentButton(btnSchemaPresets[i], i == idx);
        }
        etSchema.setText(SCHEMA_PRESETS[idx]);
        if (idx == 3) {
            extractShowRawSchema = true;
            etSchema.setVisibility(View.VISIBLE);
            btnToggleSchemaEditor.setText("Hide JSON");
        }
    }

    private void renderExtractOutput() {
        if (lastExtractRaw.isEmpty() && lastExtractTelemetry.isEmpty()) {
            llExtractOutSection.setVisibility(View.GONE);
            return;
        }
        llExtractOutSection.setVisibility(View.VISIBLE);
        llExtractOutCard.removeAllViews();

        List<String[]> parsedPairs = new ArrayList<>();
        String prettyJson = lastExtractRaw;
        if (lastExtractValid && !lastExtractRaw.isEmpty()) {
            try {
                String trimmedRaw = lastExtractRaw.trim();
                if (trimmedRaw.startsWith("[")) {
                    JSONArray arr = new JSONArray(trimmedRaw);
                    prettyJson = arr.toString(2);
                    for (int p = 0; p < arr.length(); ++p) {
                        JSONObject item = arr.optJSONObject(p);
                        if (item == null) continue;
                        int pageNum = item.optInt("page", p + 1);
                        JSONObject sub = item.optJSONObject("data");
                        if (sub != null) {
                            List<String> keys = new ArrayList<>();
                            Iterator<String> it = sub.keys();
                            while (it.hasNext()) keys.add(it.next());
                            Collections.sort(keys);
                            for (String k : keys) {
                                Object v = sub.opt(k);
                                parsedPairs.add(new String[]{"Page " + pageNum + " · " + k, v == null ? "null" : String.valueOf(v)});
                            }
                        } else {
                            Object v = item.opt("data");
                            parsedPairs.add(new String[]{"Page " + pageNum, v == null ? "null" : String.valueOf(v)});
                        }
                    }
                } else {
                    JSONObject obj = new JSONObject(trimmedRaw);
                    prettyJson = obj.toString(2);
                    List<String> keys = new ArrayList<>();
                    Iterator<String> it = obj.keys();
                    while (it.hasNext()) keys.add(it.next());
                    Collections.sort(keys);
                    for (String k : keys) {
                        Object v = obj.opt(k);
                        parsedPairs.add(new String[]{k, v == null ? "null" : String.valueOf(v)});
                    }
                }
            } catch (Throwable ignored) {}
        }

        // Top tags + Fields / JSON switch
        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);
        topRow.setPadding(0, 0, 0, dp(AppSpacing.S12));

        TextView stTag = DesignSystem.tag(this,
                lastExtractValid ? "Valid JSON" : (busy.get() ? "Extracting..." : "Raw Output"),
                lastExtractValid ? AppColors.SUCCESS : AppColors.WARNING,
                lastExtractValid ? AppColors.SUCCESS_CONTAINER : AppColors.WARNING_CONTAINER);
        topRow.addView(stTag);
        if (lastExtractJumpAhead > 0) {
            TextView jaTag = DesignSystem.tag(this, "+" + lastExtractJumpAhead + " fast tok",
                    AppColors.PRIMARY, AppColors.PRIMARY_CONTAINER);
            LinearLayout.LayoutParams lpJa = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lpJa.setMargins(dp(AppSpacing.S8), 0, 0, 0);
            topRow.addView(jaTag, lpJa);
        }
        topRow.addView(new View(this), new LinearLayout.LayoutParams(0, 1, 1f));

        if (!parsedPairs.isEmpty()) {
            LinearLayout sw = new LinearLayout(this);
            sw.setOrientation(LinearLayout.HORIZONTAL);
            sw.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.TAG));
            sw.setPadding(dp(2), dp(2), dp(2), dp(2));
            Button bF = makeToggleChip("Fields", false);
            bF.setMinimumHeight(dp(28));
            bF.setBackground(DesignSystem.box(this, extractOutputTab == 0 ? AppColors.SURFACE : AppColors.TRANSPARENT, 0, AppRadius.TAG));
            bF.setTextColor(extractOutputTab == 0 ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT);
            bF.setOnClickListener(v -> { extractOutputTab = 0; renderExtractOutput(); });

            Button bJ = makeToggleChip("JSON", false);
            bJ.setMinimumHeight(dp(28));
            bJ.setBackground(DesignSystem.box(this, extractOutputTab == 1 ? AppColors.SURFACE : AppColors.TRANSPARENT, 0, AppRadius.TAG));
            bJ.setTextColor(extractOutputTab == 1 ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT);
            bJ.setOnClickListener(v -> { extractOutputTab = 1; renderExtractOutput(); });

            sw.addView(bF, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(28)));
            sw.addView(bJ, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(28)));
            topRow.addView(sw);
        }
        llExtractOutCard.addView(topRow);

        if (extractOutputTab == 0 && !parsedPairs.isEmpty()) {
            for (int i = 0; i < parsedPairs.size(); ++i) {
                llExtractOutCard.addView(DesignSystem.metricRow(this, parsedPairs.get(i)[0], parsedPairs.get(i)[1],
                        AppColors.ON_SURFACE, 0f, false, i < parsedPairs.size() - 1));
            }
        } else if (!prettyJson.isEmpty()) {
            TextView tvJson = DesignSystem.text(this, prettyJson, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE, true);
            tvJson.setTypeface(Typeface.MONOSPACE);
            tvJson.setTextIsSelectable(true);
            tvJson.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE, AppRadius.CONTROL));
            tvJson.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
            llExtractOutCard.addView(tvJson, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        }

        if (!lastExtractTelemetry.isEmpty()) {
            View d = DesignSystem.divider(this);
            LinearLayout.LayoutParams lpD = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1));
            lpD.setMargins(0, dp(AppSpacing.S12), 0, dp(AppSpacing.S8));
            llExtractOutCard.addView(d, lpD);
            llExtractOutCard.addView(DesignSystem.text(this, lastExtractTelemetry, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));
        }
    }

    // =========================================================================
    // NAVIGATION, DISCOVERY & ENGINE LIFECYCLE
    // =========================================================================
    private void selectTab(int idx) {
        activeTab = idx;
        for (int i = 0; i < 4; ++i) {
            boolean sel = (i == idx);
            tabPanels[i].setVisibility(sel ? View.VISIBLE : View.GONE);
            navIndicators[i].setBackgroundColor(sel ? AppColors.PRIMARY : AppColors.TRANSPARENT);
            navIcons[i].setTintColor(sel ? AppColors.PRIMARY : AppColors.ON_SURFACE_VARIANT);
            navLabels[i].setTextColor(sel ? AppColors.PRIMARY : AppColors.ON_SURFACE_VARIANT);
            navLabels[i].setTypeface(DesignSystem.font(sel ? AppType.W_SEMIBOLD : AppType.W_MEDIUM));
        }
    }

    private void launchGgufPicker() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, REQ_PICK_GGUF);
    }

    private void discoverModels() {
        models.clear();
        List<File> dirs = new ArrayList<>();
        File ext = getExternalFilesDir(null);
        if (ext != null) dirs.add(new File(ext, "models"));
        dirs.add(new File("/sdcard/PocketRT/models"));

        java.util.Set<String> seenPaths = new java.util.HashSet<>();
        List<File> allMmprojs = new ArrayList<>();
        for (File dir : dirs) {
            if (!dir.isDirectory()) continue;
            File[] files = dir.listFiles();
            if (files == null) continue;
            Arrays.sort(files, Comparator.comparing(File::getName));
            for (File f : files) {
                if (f.isFile() && f.getName().endsWith(".gguf") && f.getName().toLowerCase(Locale.US).contains("mmproj")) {
                    allMmprojs.add(f);
                }
            }
            for (File f : files) {
                String name = f.getName();
                if (!f.isFile() || !name.endsWith(".gguf") || name.toLowerCase(Locale.US).contains("mmproj")) continue;
                seenPaths.add(f.getAbsolutePath());
                String mm = matchMmproj(name, allMmprojs);
                models.add(new ModelEntry(prettyModelName(name, mm != null), f.getAbsolutePath(), mm));
            }
        }

        // Surface zero-copy linked external GGUF paths (0 bytes duplicated!)
        String linkedRaw = getSharedPreferences("pocketrt_prefs", MODE_PRIVATE).getString("linked_gguf_paths", "");
        if (linkedRaw != null && !linkedRaw.isEmpty()) {
            String[] lines = linkedRaw.split("\n");
            for (String p : lines) {
                File f = new File(p.trim());
                if (f.isFile() && f.canRead() && f.getName().toLowerCase(Locale.US).contains("mmproj")) {
                    allMmprojs.add(f);
                }
            }
            for (String p : lines) {
                File f = new File(p.trim());
                String name = f.getName();
                if (!f.isFile() || !f.canRead() || !name.toLowerCase(Locale.US).endsWith(".gguf") ||
                    name.toLowerCase(Locale.US).contains("mmproj") || seenPaths.contains(f.getAbsolutePath())) {
                    continue;
                }
                seenPaths.add(f.getAbsolutePath());
                String mm = matchMmproj(name, allMmprojs);
                models.add(new ModelEntry(prettyModelName(name, mm != null) + " · Linked", f.getAbsolutePath(), mm));
            }
        }
        if (selectedModelIdx >= models.size()) selectedModelIdx = 0;
    }

    private String matchMmproj(String modelName, List<File> mmprojs) {
        String low = modelName.toLowerCase(Locale.US);
        for (File m : mmprojs) {
            String ml = m.getName().toLowerCase(Locale.US);
            if (low.contains("lfm2") && ml.contains("lfm2")) return m.getAbsolutePath();
            if (low.contains("smolvlm") && ml.contains("smolvlm")) return m.getAbsolutePath();
            if (low.contains("qwen3") && ml.contains("qwen3")) return m.getAbsolutePath();
            if (low.contains("minicpm") && (ml.contains("minicpm") || ml.equals("mmproj-model-f16.gguf"))) {
                return m.getAbsolutePath();
            }
        }
        return null;
    }

    private String prettyModelName(String file, boolean hasVision) {
        String low = file.toLowerCase(Locale.US);
        String base = file.replace(".gguf", "");
        if (low.contains("minicpm-v-4_7") || low.contains("minicpm-v-4.7")) base = "MiniCPM-V-4.7-1B";
        else if (low.contains("lfm2.5-vl-450m")) base = "LFM2.5-VL-450M";
        else if (low.contains("smolvlm2")) base = "SmolVLM2-500M";
        else if (low.contains("qwen3vl-2b")) base = "Qwen3-VL-2B";
        else if (low.contains("qwen4-35b")) base = "Qwen4-35B-A3B";
        else if (low.contains("qwen3.5-35b")) base = "Qwen3.5-35B-A3B";
        else if (low.contains("qwen2.5-0.5b")) base = "Qwen2.5-0.5B";
        return hasVision ? (base + " · VLM") : base;
    }

    private int selectedBackendCode() {
        if (selectedBackendIdx == 1) return 4;
        if (selectedBackendIdx == 2) return 2;
        return 0;
    }

    private String backendLabel(int code) {
        switch (code) {
            case 4: return "Vulkan";
            case 2: return "NEON";
            case 3: return "Metal";
            default: return "Auto";
        }
    }

    private void probeHardwareAsync() {
        worker.execute(() -> {
            String raw = PocketNative.nativeProbeCapabilitiesJson();
            try {
                JSONObject j = new JSONObject(raw);
                String dev = j.optString("device", Build.MODEL);
                double ramGb = j.optDouble("ram_bytes", 0) / (1024.0 * 1024.0 * 1024.0);
                int cores = j.optInt("cores", 0);
                boolean dp = j.optBoolean("dotprod", false);
                boolean i8 = j.optBoolean("i8mm", false);
                boolean vk = j.optBoolean("vulkan", false);
                boolean qnn = j.optBoolean("qnn", false);
                probedChipName = dev;
                probedHasDotProd = dp;
                probedHasI8mm = i8;
                probedHasVulkan = vk;
                probedHasQnn = qnn;
                String line = String.format(Locale.US, "%s · %.1f GB · %d cores · DotProd %s · I8MM %s · Vulkan %s",
                        dev, ramGb, cores, dp ? "on" : "off", i8 ? "on" : "off", vk ? "on" : "off");
                ui.post(() -> {
                    tvDeviceSpec.setText(line);
                    refreshChatChipBanner();
                });
            } catch (Throwable t) {
                ui.post(() -> {
                    tvDeviceSpec.setText(Build.MODEL);
                    refreshChatChipBanner();
                });
            }
        });
    }

    private void destroyEngineLocked() {
        if (sessionHandle != 0L) { PocketNative.nativeDestroySession(sessionHandle); sessionHandle = 0L; }
        if (engineHandle != 0L) { PocketNative.nativeDestroyEngine(engineHandle); engineHandle = 0L; }
        loadedModel = null;
        loadedBackend = -1;
        loadedKvQuant = -1;
        loadedMaxContext = -1;
    }

    private boolean ensureEngineLoadedLocked(ModelEntry target, int reqBackend, int kvQuant) {
        int reqMaxCtx = selectedMaxContextTokens();
        if (engineHandle != 0L && loadedModel == target && loadedBackend == reqBackend &&
            loadedKvQuant == kvQuant && loadedMaxContext == reqMaxCtx) {
            return true;
        }
        destroyEngineLocked();
        ui.post(() -> tvStatus.setText("Loading " + target.label + "..."));
        long t0 = System.nanoTime();
        long eng = PocketNative.nativeCreateEngineEx(target.modelPath, target.mmprojPath, reqBackend, 0, reqMaxCtx, kvQuant, null);
        if (eng == 0L) {
            ui.post(() -> tvStatus.setText("Failed to load " + target.label));
            return false;
        }
        long sess = PocketNative.nativeCreateSession(eng);
        if (sess == 0L) {
            PocketNative.nativeDestroyEngine(eng);
            ui.post(() -> tvStatus.setText("Failed to create session"));
            return false;
        }
        engineHandle = eng;
        sessionHandle = sess;
        loadedModel = target;
        loadedBackend = reqBackend;
        loadedKvQuant = kvQuant;
        loadedMaxContext = reqMaxCtx;
        double loadMs = (System.nanoTime() - t0) / 1e6;
        int activeBe = PocketNative.nativeActiveBackend(eng);
        int restoredCtx = 0;
        kvOwnedByChatSessionId = null;
        if (chatStore != null && !chatStore.getActiveSession().messages.isEmpty()) {
            String actId = chatStore.getActiveId();
            java.io.File snap = chatStore.snapshotFile(actId);
            if (snap.isFile() && PocketNative.nativeLoadKvSnapshot(sess, snap.getAbsolutePath())) {
                restoredCtx = PocketNative.nativeCurrentContextTokens(sess);
                if (restoredCtx > 0) kvOwnedByChatSessionId = actId;
            }
        }
        int maxCtx = PocketNative.nativeMaxContextTokens(sess);
        long[] ms = PocketNative.nativeGetMemoryStats(eng);
        double dirtyMb = ms[1] / 1048576.0;
        double mmapMb = ms[0] / 1048576.0;
        lastKnownDirtyMb = dirtyMb;
        final int initUsedCtx = restoredCtx;
        ui.post(() -> {
            tvStatus.setText(String.format(Locale.US, "%s · %.0f ms · %s · %d ctx · %.0f MB mmap",
                    target.label, loadMs, backendLabel(activeBe), maxCtx, mmapMb));
            tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
            updateChatKvTag(initUsedCtx, maxCtx);
            refreshChatChipBanner();
        });
        return true;
    }

    private void loadSelectedModelAsync(Runnable afterLoaded) {
        if (models.isEmpty()) {
            tvStatus.setText("Tap Import to add a local .gguf model");
            return;
        }
        if (!busy.compareAndSet(false, true)) return;
        ModelEntry entry = models.get(selectedModelIdx);
        int be = selectedBackendCode();
        int kvQ = profKvQuant;
        setButtonsRunning(true);
        worker.execute(() -> {
            boolean ok = ensureEngineLoadedLocked(entry, be, kvQ);
            busy.set(false);
            ui.post(() -> {
                setButtonsRunning(false);
                if (ok && afterLoaded != null) afterLoaded.run();
            });
        });
    }

    private void rerollChatAt(int index) {
        if (models.isEmpty() || index <= 0 || index != chatMessages.size() - 1) return;
        if (!busy.compareAndSet(false, true)) return;
        final ChatMsg assistantMsg = chatMessages.get(index);
        final List<String> existingVariants = new ArrayList<>(
                assistantMsg.variants.isEmpty() ? Collections.singletonList(assistantMsg.text) : assistantMsg.variants);
        String lastUser = "继续";
        for (int i = index - 1; i >= 0; --i) {
            if (chatMessages.get(i).isUser) { lastUser = chatMessages.get(i).text; break; }
        }
        assistantMsg.text = "";
        assistantMsg.thinkDurationSec = 0;
        assistantMsg.streamStartNs = System.nanoTime();
        assistantMsg.streaming = true;
        if (voiceAssistant != null) voiceAssistant.resetStreaming(assistantMsg.id);
        renderChatMessages();

        final List<ChatMsg> priorSnapshot = new ArrayList<>(chatMessages.subList(0, index - 1));
        executeChatInferenceWorker(
                assistantMsg,
                lastUser,
                Collections.emptyList(),
                priorSnapshot,
                existingVariants,
                Math.max(0.65f, chatTemperature),
                true
        );
    }

    private void sendChatPrompt(String rawInput) {
        if (models.isEmpty()) {
            tvStatus.setText("请先导入本地 .gguf 模型");
            return;
        }
        String trimmed = rawInput == null ? "" : rawInput.trim();
        final List<Bitmap> pendingImgs = new ArrayList<>(chatPendingBitmaps);
        if (pendingImgs.isEmpty() && chatPendingBitmap != null) pendingImgs.add(chatPendingBitmap);
        if (trimmed.isEmpty() && pendingImgs.isEmpty()) return;
        if (!busy.compareAndSet(false, true)) return;

        final ModelEntry entry = models.get(selectedModelIdx);
        final TavernStore.CharacterCard rpCard = getActiveTavernCard();
        final String userText;
        if (!trimmed.isEmpty()) {
            userText = trimmed;
        } else if (pendingImgs.size() > 1) {
            userText = "请详细对比这 " + pendingImgs.size() + " 张图片的异同与关键细节。";
        } else if (chatSkillMode == TavernStore.SKILL_RECEIPT_CARD) {
            userText = "提取这张单据的商户、类别、总金额与摘要。";
        } else {
            userText = "请详细描述这张图片的内容。";
        }
        final int preSendCount = chatMessages.size();
        final List<ChatMsg> historySnapshot = new ArrayList<>(chatMessages.subList(0, preSendCount));

        etPrompt.setText("");
        clearPendingChatImages();

        String uName = rpCard != null ? tavernStore.getUserName() : "You";
        String aName = rpCard != null ? rpCard.name : formattedSpeakerTitle(entry);
        ChatMsg userMsg = new ChatMsg(true, userText, uName, pendingImgs.isEmpty() ? null : pendingImgs.get(0), false);
        userMsg.attachedImages.addAll(pendingImgs);
        final ChatMsg assistantMsg = new ChatMsg(false, "", aName, null, true);
        if (voiceAssistant != null) voiceAssistant.resetStreaming(assistantMsg.id);
        chatMessages.add(userMsg);
        chatMessages.add(assistantMsg);
        renderChatMessages();

        executeChatInferenceWorker(
                assistantMsg,
                userText,
                pendingImgs,
                historySnapshot,
                Collections.emptyList(),
                chatTemperature,
                false
        );
    }

    private void executeChatInferenceWorker(
            final ChatMsg assistantMsg,
            final String userText,
            final List<Bitmap> attachedImgs,
            final List<ChatMsg> historySnapshot,
            final List<String> existingVariants,
            final float effectiveTemp,
            final boolean forceNoLcp
    ) {
        final ModelEntry entry = models.get(selectedModelIdx);
        final int be = selectedBackendCode();
        final int kvQ = profKvQuant;
        final List<Bitmap> visionImgs = entry.hasVision ? attachedImgs : Collections.emptyList();
        final TavernStore.CharacterCard rpCard = getActiveTavernCard();
        final int activeMode = (rpCard != null) ? TavernStore.SKILL_FREE_CHAT : chatSkillMode;
        final boolean skipThink = (activeMode == TavernStore.SKILL_DEEP_THINK) ? false : chatSkipThink;
        final int maxToks = chatMaxTokens;
        final float minP = chatMinP;
        final float topP = chatTopP;
        final float repPen = (rpCard != null) ? Math.max(1.18f, chatRepeatPenalty) : chatRepeatPenalty;
        final String userSysPrompt = chatSystemPrompt != null ? chatSystemPrompt.trim() : "";
        final String targetSessionId = (chatStore != null) ? chatStore.getActiveId() : "";
        final String initCompactedSum = chatCompactedSummary;
        final int initCompactedCnt = chatCompactedMsgCount;

        setButtonsRunning(true);
        btnSend.setVisibility(View.GONE);
        btnStopChat.setVisibility(View.VISIBLE);

        worker.execute(() -> {
            final long tStart = System.nanoTime();
            final double[] ttftHolder = {0.0};
            final double[] thinkSecHolder = {0.0};
            final StringBuilder liveAcc = new StringBuilder();
            final long[] lastUiPush = {0L};
            try {
                if (!ensureEngineLoadedLocked(entry, be, kvQ)) {
                    ui.post(() -> {
                        assistantMsg.text = "加载模型失败：" + entry.label;
                        assistantMsg.streaming = false;
                        renderChatMessages();
                    });
                    return;
                }

                // Mode A: Doubao-style Offline Function Calling Card
                if (activeMode == TavernStore.SKILL_QUICK_COMMAND && visionImgs.isEmpty()) {
                    PocketNative.nativeClearCancelSession(sessionHandle);
                    PocketNative.nativeResetSession(sessionHandle, false);
                    double[] m = new double[14];
                    String toolOut = PocketNative.nativeRouteToolCall(
                            engineHandle, sessionHandle, userText, TavernStore.OFFLINE_TOOLS_JSON, m);
                    long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                    final double dirtyMb = ms[1] / 1048576.0;
                    final String finalJson = (toolOut != null && !toolOut.trim().isEmpty())
                            ? toolOut.trim() : "{\"error\":\"未匹配到离线工具\"}";
                    final double totalSec = Math.max(0.05, (System.nanoTime() - tStart) / 1e9);
                    ui.post(() -> finalizeChatTurnUi(
                            assistantMsg, targetSessionId, entry, finalJson, existingVariants,
                            "tool", Collections.emptyList(), m, dirtyMb, m[2], 0.0, totalSec, false));
                    return;
                }

                // Mode B: Doubao-style In-Chat Jump-Ahead Receipt JSON Card
                if (activeMode == TavernStore.SKILL_RECEIPT_CARD) {
                    PocketNative.nativeClearCancelSession(sessionHandle);
                    PocketNative.nativeResetSession(sessionHandle, false);
                    double[] m = new double[14];
                    Bitmap firstBmp = visionImgs.isEmpty() ? null
                            : (visionImgs.get(0).getConfig() == Bitmap.Config.ARGB_8888
                            ? visionImgs.get(0) : visionImgs.get(0).copy(Bitmap.Config.ARGB_8888, false));
                    String jOut = PocketNative.nativeExtractJsonBitmap(
                            engineHandle, sessionHandle, firstBmp,
                            "Extract receipt JSON from: " + userText,
                            TavernStore.RECEIPT_JSON_SCHEMA, m);
                    long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                    final double dirtyMb = ms[1] / 1048576.0;
                    final String finalJson = (jOut != null && !jOut.trim().isEmpty())
                            ? jOut.trim() : "{\"merchant\":\"解析失败\",\"category\":\"其他\",\"total\":0,\"currency\":\"CNY\",\"summary\":\"请重试\"}";
                    final double totalSec = Math.max(0.05, (System.nanoTime() - tStart) / 1e9);
                    ui.post(() -> finalizeChatTurnUi(
                            assistantMsg, targetSessionId, entry, finalJson, existingVariants,
                            "receipt", Collections.emptyList(), m, dirtyMb, m[2], 0.0, totalSec, firstBmp != null));
                    return;
                }

                // Mode C: Regular / DeepThink / Multi-Image / SillyTavern Roleplay Chat
                final boolean kvMatchesSession = targetSessionId.equals(kvOwnedByChatSessionId);
                String activeCompactedSum = initCompactedSum;
                int activeCompactedCnt = initCompactedCnt;
                int curKv = PocketNative.nativeCurrentContextTokens(sessionHandle);
                int maxKv = PocketNative.nativeMaxContextTokens(sessionHandle);
                if (kvMatchesSession && visionImgs.isEmpty() && curKv > 48 && maxKv > 0 && curKv + 192 >= maxKv) {
                    ui.post(() -> tvStatus.setText("正在自动压缩历史 KV 上下文..."));
                    double[] cm = new double[14];
                    String autoSum = PocketNative.nativeCompactContext(sessionHandle, null, 128, cm);
                    if (autoSum != null && !autoSum.trim().isEmpty()) {
                        activeCompactedSum = autoSum.trim();
                        activeCompactedCnt = historySnapshot.size();
                    }
                    curKv = PocketNative.nativeCurrentContextTokens(sessionHandle);
                }
                final String finalCompactedSum = activeCompactedSum;
                final int finalCompactedCnt = activeCompactedCnt;

                final List<String> matchedLore = new ArrayList<>();
                final String sysPrompt;
                if (rpCard != null && tavernStore != null) {
                    List<String> recent = new ArrayList<>();
                    int rs = Math.max(0, historySnapshot.size() - 3);
                    for (int i = rs; i < historySnapshot.size(); ++i) recent.add(historySnapshot.get(i).text);
                    recent.add(userText);
                    TavernStore.LoreMatchResult lr = tavernStore.evaluateLorebook(rpCard, recent);
                    matchedLore.addAll(lr.matchedTitles);
                    sysPrompt = tavernStore.buildRoleplaySystemPrompt(rpCard, lr.injectedBlock);
                } else {
                    sysPrompt = userSysPrompt;
                }

                boolean allowLcpReuse = !forceNoLcp && kvMatchesSession && !historySnapshot.isEmpty()
                        && visionImgs.isEmpty() && curKv > 0 && (maxKv <= 0 || curKv + 192 < maxKv)
                        && matchedLore.isEmpty();
                if (!allowLcpReuse) {
                    PocketNative.nativeResetSession(sessionHandle, false);
                }
                kvOwnedByChatSessionId = targetSessionId;

                final List<String> histRoles = new ArrayList<>();
                final List<String> histContents = new ArrayList<>();
                if (!sysPrompt.isEmpty()) {
                    histRoles.add("system");
                    histContents.add(sysPrompt);
                }
                if (visionImgs.isEmpty()) {
                    int startIdx = 0;
                    if (!finalCompactedSum.isEmpty() && finalCompactedCnt <= historySnapshot.size()) {
                        histRoles.add("user");
                        histContents.add("Memory:");
                        histRoles.add("assistant");
                        histContents.add(finalCompactedSum);
                        startIdx = finalCompactedCnt;
                    }
                    for (int idx = startIdx; idx < historySnapshot.size(); ++idx) {
                        ChatMsg prev = historySnapshot.get(idx);
                        if (prev.streaming) continue;
                        if (prev.isUser) {
                            histRoles.add("user");
                            histContents.add(prev.text);
                        } else {
                            String cleanAns = splitThinkAndAnswer(prev.text)[1];
                            if (!cleanAns.isEmpty() && !"(empty)".equals(cleanAns)) {
                                histRoles.add("assistant");
                                histContents.add(cleanAns);
                            }
                        }
                    }
                }

                String finalUserTurn = userText;
                if (rpCard != null && rpCard.authorNote != null && !rpCard.authorNote.trim().isEmpty()) {
                    String expNote = TavernStore.expandMacros(rpCard.authorNote.trim(), rpCard.name, tavernStore.getUserName());
                    finalUserTurn += "\n[剧情与演绎指引：" + expNote + "]";
                }
                if (!visionImgs.isEmpty()) {
                    StringBuilder markers = new StringBuilder();
                    for (int i = 0; i < visionImgs.size(); ++i) markers.append("<image>\n");
                    finalUserTurn = markers + finalUserTurn;
                }
                histRoles.add("user");
                histContents.add(finalUserTurn);

                PocketNative.nativeClearCancelSession(sessionHandle);
                double[] m = new double[14];
                String formatted = PocketNative.nativeFormatChatPrompt(
                        engineHandle, 0,
                        histRoles.toArray(new String[0]),
                        histContents.toArray(new String[0]),
                        true, !skipThink);
                if (formatted == null || formatted.isEmpty()) formatted = finalUserTurn;
                final String trimmedFmt = formatted.trim();
                final boolean promptPreOpenedThink = trimmedFmt.endsWith("<think>") || trimmedFmt.endsWith("<|thought|>") || trimmedFmt.endsWith("<thought>");
                if (promptPreOpenedThink) {
                    liveAcc.append("<think>\n");
                }

                final boolean stripActions = (rpCard != null);
                PocketNative.TokenCallback streamCb = piece -> {
                    long now = System.nanoTime();
                    if (ttftHolder[0] == 0.0) ttftHolder[0] = (now - tStart) / 1e6;
                    liveAcc.append(piece);
                    if (thinkSecHolder[0] == 0.0 && liveAcc.indexOf("</think>") >= 0) {
                        thinkSecHolder[0] = Math.max(0.1, (now - tStart) / 1e9);
                    }
                    if (now - lastUiPush[0] >= 80_000_000L) {
                        lastUiPush[0] = now;
                        final String snap = liveAcc.toString();
                        final double thSec = thinkSecHolder[0];
                        ui.post(() -> {
                            assistantMsg.text = snap;
                            assistantMsg.thinkDurationSec = thSec;
                            if (voiceAssistant != null) {
                                voiceAssistant.feedStreamingText(snap, assistantMsg.id, stripActions, false);
                            }
                            renderChatMessages();
                        });
                    }
                    return true;
                };

                Bitmap[] bmpArr = null;
                if (!visionImgs.isEmpty()) {
                    bmpArr = new Bitmap[visionImgs.size()];
                    for (int i = 0; i < visionImgs.size(); ++i) {
                        Bitmap b = visionImgs.get(i);
                        bmpArr[i] = (b.getConfig() == Bitmap.Config.ARGB_8888) ? b : b.copy(Bitmap.Config.ARGB_8888, false);
                    }
                }
                String reply = PocketNative.nativeGenerateBitmapsEx(
                        engineHandle, sessionHandle, bmpArr, formatted, maxToks,
                        effectiveTemp, 40, topP, minP, repPen, 64,
                        false, streamCb, m);
                long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                final double dirtyMb = ms[1] / 1048576.0;
                int ctxUsed = PocketNative.nativeCurrentContextTokens(sessionHandle);
                if (chatStore != null && ctxUsed > 0 && !targetSessionId.isEmpty()) {
                    java.io.File snap = chatStore.snapshotFile(targetSessionId);
                    PocketNative.nativeSaveKvSnapshot(sessionHandle, snap.getAbsolutePath());
                }

                String rawFinal = (reply != null && !reply.trim().isEmpty())
                        ? reply.trim()
                        : (liveAcc.length() > 0 ? liveAcc.toString().trim() : "(empty)");
                if (promptPreOpenedThink && !rawFinal.isEmpty() && !rawFinal.equals("(empty)")
                        && !rawFinal.startsWith("<think>") && !rawFinal.startsWith("<|thought|>")) {
                    rawFinal = "<think>\n" + rawFinal;
                }
                final String finalOut = rawFinal;
                final double ttft = ttftHolder[0] > 0 ? ttftHolder[0] : m[2];
                double measuredSec = (m[0] + m[1] + m[2] + m[3]) / 1000.0;
                double wallSec = Math.max(0.05, (System.nanoTime() - tStart) / 1e9);
                final double totalSec = measuredSec > 0.01 ? measuredSec : wallSec;
                final boolean hasThought = finalOut.contains("<think>") || finalOut.contains("</think>")
                        || finalOut.contains("<|thought|>") || finalOut.contains("<thought|>");
                final double finalThinkSec = (thinkSecHolder[0] > 0)
                        ? thinkSecHolder[0]
                        : (hasThought ? Math.max(0.2, totalSec * 0.45) : 0.0);
                chatCompactedSummary = finalCompactedSum;
                chatCompactedMsgCount = finalCompactedCnt;
                ui.post(() -> finalizeChatTurnUi(
                        assistantMsg, targetSessionId, entry, finalOut, existingVariants,
                        "", matchedLore, m, dirtyMb, ttft, finalThinkSec, totalSec, !visionImgs.isEmpty()));
            } finally {
                busy.set(false);
                ui.post(() -> {
                    assistantMsg.streaming = false;
                    btnStopChat.setVisibility(View.GONE);
                    btnSend.setVisibility(View.VISIBLE);
                    setButtonsRunning(false);
                    renderChatMessages();
                });
            }
        });
    }

    private void finalizeChatTurnUi(
            ChatMsg assistantMsg,
            String targetSessionId,
            ModelEntry entry,
            String finalOut,
            List<String> existingVariants,
            String skillKind,
            List<String> matchedLore,
            double[] m,
            double dirtyMb,
            double ttft,
            double thinkSec,
            double totalSec,
            boolean usedVision
    ) {
        double prefillMs = m[2];
        double promptToks = m[13];
        double prefillTps = (prefillMs > 0.0 && promptToks > 0.0) ? (promptToks / (prefillMs / 1000.0)) : 0.0;
        int ctxUsed = (sessionHandle != 0L) ? PocketNative.nativeCurrentContextTokens(sessionHandle) : 0;
        int ctxMax = (sessionHandle != 0L) ? PocketNative.nativeMaxContextTokens(sessionHandle) : 0;

        assistantMsg.text = finalOut;
        assistantMsg.variants.clear();
        assistantMsg.variants.addAll(existingVariants);
        assistantMsg.variants.add(finalOut);
        assistantMsg.activeVariantIndex = assistantMsg.variants.size() - 1;
        assistantMsg.skillCardKind = skillKind;
        assistantMsg.matchedLoreTitles.clear();
        assistantMsg.matchedLoreTitles.addAll(matchedLore);
        assistantMsg.tokPerSec = m[6];
        assistantMsg.prefillTokPerSec = prefillTps;
        assistantMsg.totalElapsedSec = totalSec;
        assistantMsg.backendSummary = activeExecutionSummary(usedVision);
        assistantMsg.forwardSteps = (int) m[8];
        assistantMsg.jumpAheadTokens = (int) m[7];
        assistantMsg.specDrafted = (int) m[11];
        assistantMsg.specAccepted = (int) m[12];
        assistantMsg.visionEncodeMs = m[0] + m[1];
        assistantMsg.peakMemoryMb = dirtyMb;
        assistantMsg.ctxUsed = ctxUsed;
        assistantMsg.ctxMax = ctxMax;
        assistantMsg.genTokens = Math.max(1, (int) m[4]);
        assistantMsg.ttftMs = ttft;
        assistantMsg.thinkDurationSec = thinkSec;
        assistantMsg.streaming = false;
        lastKnownDirtyMb = dirtyMb;

        if (skillKind.isEmpty() && voiceAssistant != null) {
            voiceAssistant.feedStreamingText(finalOut, assistantMsg.id, getActiveTavernCard() != null, true);
        }
        tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
        updateChatKvTag(ctxUsed, ctxMax);
        if (chatStore != null && targetSessionId.equals(chatStore.getActiveId())) {
            persistChatSession(targetSessionId, entry.label, chatCompactedSummary, chatCompactedMsgCount);
        }
        renderChatMessages();
    }

    private void runExtractAsync() {
        if (models.isEmpty()) {
            tvStatus.setText("Import a local .gguf model first");
            return;
        }
        String inst = etExtractInput.getText().toString().trim();
        String schema = etSchema.getText().toString().trim();
        if (schema.isEmpty()) schema = DEFAULT_SCHEMA;
        if (inst.isEmpty() && selectedBitmap == null && selectedPdfPages.isEmpty()) {
            lastExtractRaw = "";
            lastExtractValid = false;
            lastExtractJumpAhead = 0;
            lastExtractTelemetry = "Provide source text, an image, or a PDF first.";
            renderExtractOutput();
            return;
        }
        if (inst.isEmpty()) inst = "Extract the requested fields as JSON.";
        if (!busy.compareAndSet(false, true)) return;

        ModelEntry entry = models.get(selectedModelIdx);
        int be = selectedBackendCode();
        int kvQ = profKvQuant;
        final List<Bitmap> pdfList = entry.hasVision ? new ArrayList<>(selectedPdfPages) : Collections.emptyList();
        Bitmap bmp = entry.hasVision ? selectedBitmap : null;
        final String finalInst = inst;
        final String finalSchema = schema;

        setButtonsRunning(true);
        btnStopExtract.setVisibility(View.VISIBLE);
        lastExtractRaw = "";
        lastExtractValid = false;
        lastExtractJumpAhead = 0;
        lastExtractTelemetry = pdfList.size() > 1
                ? ("Extracting " + pdfList.size() + " PDF pages via Jump-Ahead FSM...")
                : "Running schema-constrained Jump-Ahead extraction...";
        renderExtractOutput();

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be, kvQ)) return;
                kvOwnedByChatSessionId = null;
                if (pdfList.size() > 1) {
                    JSONArray pageArr = new JSONArray();
                    boolean allOk = true;
                    int totalJa = 0;
                    int totalGenTok = 0;
                    double totalVisionMs = 0.0;
                    double totalPrefillMs = 0.0;
                    double totalDecodeMs = 0.0;
                    for (int p = 0; p < pdfList.size(); ++p) {
                        PocketNative.nativeResetSession(sessionHandle, false);
                        PocketNative.nativeClearCancelSession(sessionHandle);
                        double[] m = new double[13];
                        String pInst = finalInst + " (Page " + (p + 1) + " of " + pdfList.size() + ")";
                        String raw = PocketNative.nativeExtractJsonBitmap(
                                engineHandle, sessionHandle, pdfList.get(p), pInst, finalSchema, m);
                        JSONObject pageEntry = new JSONObject();
                        pageEntry.put("page", p + 1);
                        if (raw != null) {
                            try {
                                pageEntry.put("data", new JSONObject(raw));
                            } catch (Throwable ignored) {
                                allOk = false;
                                pageEntry.put("data", raw);
                            }
                        } else {
                            allOk = false;
                            pageEntry.put("data", JSONObject.NULL);
                        }
                        pageArr.put(pageEntry);
                        totalVisionMs += m[1];
                        totalPrefillMs += m[2];
                        totalGenTok += (int) m[4];
                        totalJa += (int) m[5];
                        if (m[6] > 0) totalDecodeMs += (m[4] / m[6]) * 1000.0;
                    }
                    long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                    double dirtyMb = ms[1] / 1048576.0;
                    double aggTps = totalDecodeMs > 0 ? (totalGenTok / (totalDecodeMs / 1000.0)) : 0.0;
                    final boolean ok = allOk && pageArr.length() > 0;
                    final String finalOut = pageArr.toString();
                    final int ja = totalJa;
                    final String mline = String.format(Locale.US,
                            "%d PDF pages · %.1f tok/s · Vision %.0f ms · Prefill %.0f ms · Dirty %.1f MB · %d allocs",
                            pageArr.length(), aggTps, totalVisionMs, totalPrefillMs, dirtyMb, ms[3]);
                    ui.post(() -> {
                        lastExtractRaw = finalOut;
                        lastExtractValid = ok;
                        lastExtractJumpAhead = ja;
                        lastExtractTelemetry = mline;
                        tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
                        renderExtractOutput();
                        DesignSystem.animateReveal(this, llExtractOutCard);
                    });
                    return;
                }
                PocketNative.nativeResetSession(sessionHandle, false);
                PocketNative.nativeClearCancelSession(sessionHandle);
                double[] m = new double[13];
                Bitmap singleBmp = !pdfList.isEmpty() ? pdfList.get(0) : bmp;
                String raw = PocketNative.nativeExtractJsonBitmap(engineHandle, sessionHandle, singleBmp, finalInst, finalSchema, m);
                long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                double dirtyMb = ms[1] / 1048576.0;
                boolean valid = false;
                String outRaw = "Extraction returned null";
                if (raw != null) {
                    outRaw = raw;
                    try {
                        new JSONObject(raw);
                        valid = true;
                    } catch (Throwable ignored) {}
                }
                final boolean ok = valid;
                final String finalOut = outRaw;
                final int ja = (int) m[5];
                final String mline = String.format(Locale.US,
                        "%.1f tok/s · Vision %.0f ms · Prefill %.0f ms · Dirty %.1f MB · %d allocs",
                        m[6], m[1], m[2], dirtyMb, ms[3]);
                ui.post(() -> {
                    lastExtractRaw = finalOut;
                    lastExtractValid = ok;
                    lastExtractJumpAhead = ja;
                    lastExtractTelemetry = mline;
                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
                    renderExtractOutput();
                    DesignSystem.animateReveal(this, llExtractOutCard);
                });
            } catch (Throwable t) {
                final String errMsg = t.getMessage();
                ui.post(() -> {
                    lastExtractTelemetry = "Extraction error" + (errMsg != null ? ": " + errMsg : "");
                    renderExtractOutput();
                });
            } finally {
                busy.set(false);
                ui.post(() -> {
                    btnStopExtract.setVisibility(View.GONE);
                    setButtonsRunning(false);
                });
            }
        });
    }

    private void cancelActive() {
        long s = sessionHandle;
        if (s != 0L) PocketNative.nativeCancelSession(s);
    }

    private void setButtonsRunning(boolean running) {
        float a = running ? 0.38f : 1.0f;
        btnLoad.setEnabled(!running); btnLoad.setAlpha(a);
        btnImportGguf.setEnabled(!running); btnImportGguf.setAlpha(a);
        btnPickModel.setEnabled(!running); btnPickModel.setAlpha(a);
        btnPickBackend.setEnabled(!running); btnPickBackend.setAlpha(a);
        btnRunBench.setEnabled(!running); btnRunBench.setAlpha(a);
        btnSend.setEnabled(!running); btnSend.setAlpha(a);
        btnNewChat.setEnabled(!running); btnNewChat.setAlpha(a);
        btnChatHistory.setEnabled(!running); btnChatHistory.setAlpha(a);
        if (btnCompactKv != null) { btnCompactKv.setEnabled(!running); btnCompactKv.setAlpha(a); }
        btnExtract.setEnabled(!running); btnExtract.setAlpha(a);
        if (btnPickImage != null) { btnPickImage.setEnabled(!running); btnPickImage.setAlpha(a); }
        if (btnPickPdf != null) { btnPickPdf.setEnabled(!running); btnPickPdf.setAlpha(a); }
    }

    private String queryDisplayName(Uri uri) {
        String name = "imported_model.gguf";
        try (Cursor c = getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    String n = c.getString(idx);
                    if (n != null && !n.trim().isEmpty()) name = n.trim();
                }
            }
        } catch (Throwable ignored) {}
        return name;
    }

    private File tryResolveDirectReadableFile(Uri uri) {
        if (uri == null) return null;
        try {
            if ("file".equalsIgnoreCase(uri.getScheme()) && uri.getPath() != null) {
                File f = new File(uri.getPath());
                if (f.isFile() && f.canRead()) return f;
            }
            String path = uri.getPath();
            if (path != null) {
                int colon = path.indexOf("primary:");
                if (colon >= 0) {
                    String rel = path.substring(colon + 8);
                    File f = new File("/storage/emulated/0/" + rel);
                    if (f.isFile() && f.canRead()) return f;
                }
            }
        } catch (Throwable ignored) {}
        return null;
    }

    private void importGgufFromUriAsync(Uri uri) {
        if (!busy.compareAndSet(false, true)) return;
        setButtonsRunning(true);
        String name = queryDisplayName(uri);
        if (!name.toLowerCase(Locale.US).endsWith(".gguf")) {
            busy.set(false);
            setButtonsRunning(false);
            tvStatus.setText("Only .gguf files are supported (" + name + ")");
            return;
        }
        // Zero-copy fast path: if external storage file is directly readable via POSIX open/mmap, link in-place!
        File directFile = tryResolveDirectReadableFile(uri);
        if (directFile != null) {
            android.content.SharedPreferences prefs = getSharedPreferences("pocketrt_prefs", MODE_PRIVATE);
            String cur = prefs.getString("linked_gguf_paths", "");
            String abs = directFile.getAbsolutePath();
            if (cur == null || !Arrays.asList(cur.split("\n")).contains(abs)) {
                prefs.edit().putString("linked_gguf_paths", (cur == null || cur.isEmpty()) ? abs : (cur + "\n" + abs)).apply();
            }
            double mb = directFile.length() / (1024.0 * 1024.0);
            busy.set(false);
            setButtonsRunning(false);
            discoverModels();
            btnPickModel.setText(currentModelTitle() + "  ▾");
            refreshChatHeader();
            tvStatus.setText(String.format(Locale.US, "Linked %s · Zero-Copy (%.1f MB)", name, mb));
            if ((benchMode == 1 && modelHistory.isEmpty()) || (benchMode == 2 && lastSweepRun == null)) renderBenchView();
            return;
        }

        tvStatus.setText("Importing " + name + "...");
        worker.execute(() -> {
            try {
                File ext = getExternalFilesDir(null);
                File dir = new File(ext != null ? ext : getFilesDir(), "models");
                if (!dir.exists()) dir.mkdirs();
                File dst = new File(dir, name);
                long total = 0;
                try (InputStream is = getContentResolver().openInputStream(uri);
                     FileOutputStream os = new FileOutputStream(dst)) {
                    if (is == null) throw new IllegalStateException("Cannot open input stream");
                    byte[] buf = new byte[256 * 1024];
                    int r;
                    while ((r = is.read(buf)) > 0) {
                        os.write(buf, 0, r);
                        total += r;
                    }
                }
                final double mb = total / (1024.0 * 1024.0);
                ui.post(() -> {
                    discoverModels();
                    btnPickModel.setText(currentModelTitle() + "  ▾");
                    refreshChatHeader();
                    tvStatus.setText(String.format(Locale.US, "Imported %s (%.1f MB)", name, mb));
                    if ((benchMode == 1 && modelHistory.isEmpty()) || (benchMode == 2 && lastSweepRun == null)) renderBenchView();
                });
            } catch (Throwable t) {
                ui.post(() -> tvStatus.setText("Import failed: " + t.getMessage()));
            } finally {
                busy.set(false);
                ui.post(() -> setButtonsRunning(false));
            }
        });
    }

    private Bitmap decodeSampledUriBitmap(Uri uri, int maxEdge) {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream is = getContentResolver().openInputStream(uri)) {
            if (is == null) return null;
            BitmapFactory.decodeStream(is, null, bounds);
        } catch (Throwable t) {
            return null;
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null;
        int sample = 1;
        while (Math.max(bounds.outWidth / sample, bounds.outHeight / sample) > maxEdge) {
            sample *= 2;
        }
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = sample;
        opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        try (InputStream is = getContentResolver().openInputStream(uri)) {
            if (is == null) return null;
            Bitmap bmp = BitmapFactory.decodeStream(is, null, opts);
            if (bmp == null) return null;
            return bmp.getConfig() == Bitmap.Config.ARGB_8888 ? bmp : bmp.copy(Bitmap.Config.ARGB_8888, false);
        } catch (Throwable t) {
            return null;
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;
        if (requestCode == REQ_VOICE_INPUT) {
            ArrayList<String> matches = data.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS);
            if (matches != null && !matches.isEmpty() && etPrompt != null) {
                etPrompt.setText(matches.get(0));
                etPrompt.setSelection(etPrompt.getText().length());
            }
            return;
        }
        if (requestCode == REQ_PICK_CHAT_IMAGE) {
            ClipData clip = data.getClipData();
            if (clip != null && clip.getItemCount() > 0) {
                for (int i = 0; i < clip.getItemCount() && chatPendingBitmaps.size() < 3; ++i) {
                    Uri u = clip.getItemAt(i).getUri();
                    if (u != null) {
                        Bitmap b = decodeSampledUriBitmap(u, 4096);
                        if (b != null) chatPendingBitmaps.add(b);
                    }
                }
            } else if (data.getData() != null && chatPendingBitmaps.size() < 3) {
                Bitmap b = decodeSampledUriBitmap(data.getData(), 4096);
                if (b != null) chatPendingBitmaps.add(b);
            }
            if (!chatPendingBitmaps.isEmpty()) {
                chatPendingBitmap = chatPendingBitmaps.get(0);
                ivChatAttachThumb.setImageBitmap(chatPendingBitmap);
                View lbl = llChatAttachStrip.findViewWithTag("att_label");
                if (lbl instanceof TextView) {
                    ((TextView) lbl).setText("已附 " + chatPendingBitmaps.size() + "/3 张图（支持多图对比问答）");
                }
                llChatAttachStrip.setVisibility(View.VISIBLE);
                btnChatAttach.setText("图(" + chatPendingBitmaps.size() + "/3)");
                styleToggleChip(btnChatAttach, true);
            }
            return;
        }
        if (data.getData() == null) return;
        Uri uri = data.getData();
        if (requestCode == REQ_PICK_TAVERN_CARD) {
            try (InputStream is = getContentResolver().openInputStream(uri)) {
                if (is != null && tavernStore != null) {
                    ByteArrayOutputStream bos = new ByteArrayOutputStream();
                    byte[] buf = new byte[16384];
                    int r;
                    while ((r = is.read(buf)) > 0) bos.write(buf, 0, r);
                    TavernStore.CharacterCard imported = tavernStore.importCardBytes(bos.toByteArray());
                    refreshTavernTab();
                    if (imported != null) {
                        tvStatus.setText(tavernStore.getLastImportStatus());
                    }
                }
            } catch (Throwable t) {
                tvStatus.setText("导入角色卡失败: " + t.getMessage());
            }
        } else if (requestCode == REQ_PICK_IMAGE) {
            Bitmap bmp = decodeSampledUriBitmap(uri, 4096);
            if (bmp != null) {
                selectedPdfPages.clear();
                selectedPdfName = "";
                selectedBitmap = bmp;
                ivPreview.setImageBitmap(bmp);
                ivPreview.setVisibility(View.VISIBLE);
                btnClearImage.setVisibility(View.VISIBLE);
                tvImageStatus.setText(String.format(Locale.US, "Selected image (%d×%d)", bmp.getWidth(), bmp.getHeight()));
            } else {
                tvImageStatus.setText("Failed to decode image");
            }
        } else if (requestCode == REQ_PICK_PDF) {
            rasterizePdfFromUriAsync(uri);
        } else if (requestCode == REQ_PICK_GGUF) {
            importGgufFromUriAsync(uri);
        }
    }

    private void rasterizePdfFromUriAsync(final Uri uri) {
        if (!busy.compareAndSet(false, true)) return;
        setButtonsRunning(true);
        final String pdfName = queryDisplayName(uri);
        tvImageStatus.setText("Rasterizing " + pdfName + "...");
        worker.execute(() -> {
            File tempPdf = null;
            ParcelFileDescriptor pfd = null;
            PdfRenderer renderer = null;
            final List<Bitmap> rendered = new ArrayList<>();
            try {
                try {
                    pfd = getContentResolver().openFileDescriptor(uri, "r");
                } catch (Throwable ignored) {}
                if (pfd == null) {
                    tempPdf = new File(getCacheDir(), "extract_doc_tmp.pdf");
                    try (InputStream is = getContentResolver().openInputStream(uri);
                         FileOutputStream fos = new FileOutputStream(tempPdf)) {
                        if (is != null) {
                            byte[] buf = new byte[65536];
                            int r;
                            while ((r = is.read(buf)) > 0) fos.write(buf, 0, r);
                        }
                    }
                    pfd = ParcelFileDescriptor.open(tempPdf, ParcelFileDescriptor.MODE_READ_ONLY);
                }
                renderer = new PdfRenderer(pfd);
                int count = Math.min(renderer.getPageCount(), 8);
                for (int i = 0; i < count; ++i) {
                    try (PdfRenderer.Page page = renderer.openPage(i)) {
                        int maxSide = Math.max(1, Math.max(page.getWidth(), page.getHeight()));
                        double scale = Math.min(2.5, Math.max(1.0, 1280.0 / maxSide));
                        int outW = Math.max(32, (int) Math.round(page.getWidth() * scale));
                        int outH = Math.max(32, (int) Math.round(page.getHeight() * scale));
                        Bitmap pageBmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888);
                        pageBmp.eraseColor(AppColors.SURFACE);
                        page.render(pageBmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY);
                        rendered.add(pageBmp);
                    }
                }
            } catch (Throwable t) {
                final String err = t.getMessage();
                ui.post(() -> tvImageStatus.setText("Failed to render PDF" + (err != null ? ": " + err : "")));
            } finally {
                if (renderer != null) { try { renderer.close(); } catch (Throwable ignored) {} }
                if (pfd != null) { try { pfd.close(); } catch (Throwable ignored) {} }
                if (tempPdf != null) { try { tempPdf.delete(); } catch (Throwable ignored) {} }
                busy.set(false);
                ui.post(() -> {
                    setButtonsRunning(false);
                    if (!rendered.isEmpty()) {
                        selectedPdfPages.clear();
                        selectedPdfPages.addAll(rendered);
                        selectedPdfName = pdfName;
                        selectedBitmap = rendered.get(0);
                        ivPreview.setImageBitmap(rendered.get(0));
                        ivPreview.setVisibility(View.VISIBLE);
                        btnClearImage.setVisibility(View.VISIBLE);
                        tvImageStatus.setText(String.format(Locale.US, "%s (%d page%s)",
                                pdfName, rendered.size(), rendered.size() == 1 ? "" : "s"));
                    }
                });
            }
        });
    }

    private View buildAtAGlanceSection() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);

        // 1. PocketRT vs 传统方案
        root.addView(DesignSystem.sectionHeader(this, "一眼看懂 · PocketRT vs 传统方案"));
        LinearLayout cmpCard = DesignSystem.card(this);
        cmpCard.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S12));
        cmpCard.addView(buildCompareBarRow("包体净增量（Android APK）", "小 20×", "0.52 MB", 0.05f, "11.5 MB", 1.0f, AppColors.SUCCESS));
        cmpCard.addView(DesignSystem.divider(this));
        cmpCard.addView(buildCompareBarRow("15K 长文本 Prefill（Qwen3-VL-2B）", "快 2.88×", "14.9 s", 0.35f, "42.9 s", 1.0f, AppColors.PRIMARY));
        cmpCard.addView(DesignSystem.divider(this));
        cmpCard.addView(buildCompareBarRow("4GB 手机 2B VLM 脏内存", "稳跑不崩", "114 MB", 0.33f, "OOM 闪退", 1.0f, AppColors.SUCCESS));
        cmpCard.addView(DesignSystem.divider(this));
        cmpCard.addView(buildCompareBarRow("128K 上下文 KV 缓存占用", "省 15×", "372 MB", 0.07f, "~5.6 GB", 1.0f, AppColors.PRIMARY));
        LinearLayout.LayoutParams lpCmpCard = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpCmpCard.setMargins(0, 0, 0, dp(AppSpacing.S24));
        root.addView(cmpCard, lpCmpCard);

        // 2. 2026 手机端实测总榜（90题 + 16轮）
        root.addView(DesignSystem.sectionHeader(this, "2026 手机端实测榜单（90题 + 16轮）"));
        LinearLayout lbCard = DesignSystem.card(this);
        lbCard.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S12));
        lbCard.addView(buildModelScoreBar("Qwen3.5-4B (2.6G)", 0.967f, "96.7% · GSM8K 100% · 16轮 5/5", true));
        lbCard.addView(buildModelScoreBar("Qwen3.5-2B (1.2G)", 0.944f, "94.4% · 237 t/s · KV 106MB@32K", true));
        lbCard.addView(buildModelScoreBar("Ministral-3-3B (2.0G)", 0.900f, "90.0% · 163 t/s · 16轮 5/5 · 27K", true));
        lbCard.addView(buildModelScoreBar("Granite-4.2-3B (2.1G)", 0.856f, "85.6% · GSM8K 96.7% · 25K", false));
        lbCard.addView(buildModelScoreBar("Gemma-4-E2B (2.6G)", 0.811f, "81.1% · 100 t/s · 16轮 5/5 · 19K", false));
        lbCard.addView(buildModelScoreBar("LFM2.5-1.2B (0.7G)", 0.744f, "74.4% · 448 t/s · 16轮 5/5 · 27K", false));
        TextView tvSrc = DesignSystem.text(this, "来源：docs/benchmarks/raw/apple_m5_max/*_eval_v031.log",
                AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        tvSrc.setPadding(0, dp(AppSpacing.S8), 0, 0);
        lbCard.addView(tvSrc);
        LinearLayout.LayoutParams lpLb = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpLb.setMargins(0, 0, 0, dp(AppSpacing.S24));
        root.addView(lbCard, lpLb);

        // 3. KV 大白话速查
        root.addView(DesignSystem.sectionHeader(this, "KV 压缩大白话速查"));
        LinearLayout kvCard = DesignSystem.card(this);
        kvCard.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S8), dp(AppSpacing.S16), dp(AppSpacing.S8));
        kvCard.addView(buildKvGuideRow("AUTO", "自动挑最稳模式（稠密→K8V3，混合→TURBO3）"));
        kvCard.addView(DesignSystem.divider(this));
        kvCard.addView(buildKvGuideRow("K8V3", "目录高清存 / 内容省 30%，稠密小模型不掉智商"));
        kvCard.addView(DesignSystem.divider(this));
        kvCard.addView(buildKvGuideRow("TURBO3", "省 59% 内存，混合架构 128K 脏内存仅 387 MB"));
        LinearLayout.LayoutParams lpKv = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpKv.setMargins(0, 0, 0, dp(AppSpacing.S24));
        root.addView(kvCard, lpKv);

        return root;
    }

    private View buildCompareBarRow(String title, String badge, String pocketLabel, float pocketFrac,
                                    String otherLabel, float otherFrac, int accentColor) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setPadding(0, dp(AppSpacing.S8), 0, dp(AppSpacing.S8));

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        hdr.addView(DesignSystem.text(this, title, AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView tvBadge = DesignSystem.text(this, badge, AppType.CAPTION, AppType.W_SEMIBOLD, accentColor, false);
        tvBadge.setPadding(dp(6), dp(2), dp(6), dp(2));
        int bg = (accentColor == AppColors.SUCCESS) ? AppColors.SUCCESS_CONTAINER : AppColors.PRIMARY_CONTAINER;
        tvBadge.setBackground(DesignSystem.box(this, bg, AppColors.TRANSPARENT, 4));
        hdr.addView(tvBadge);
        wrap.addView(hdr);

        wrap.addView(buildSingleBarLine("PocketRT", pocketFrac, pocketLabel, accentColor, true));
        wrap.addView(buildSingleBarLine("传统方案", otherFrac, otherLabel, AppColors.CHART_SECONDARY, false));
        return wrap;
    }

    private View buildSingleBarLine(String prefix, float frac, String valueLabel, int barColor, boolean bold) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp(4), 0, 0);

        TextView tvP = DesignSystem.text(this, prefix, AppType.CAPTION, bold ? AppType.W_MEDIUM : AppType.W_REGULAR,
                bold ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT, false);
        row.addView(tvP, new LinearLayout.LayoutParams(dp(58), ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout track = new LinearLayout(this);
        track.setOrientation(LinearLayout.HORIZONTAL);
        track.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.TRANSPARENT, AppRadius.BAR));
        View fill = new View(this);
        fill.setBackground(DesignSystem.box(this, barColor, AppColors.TRANSPARENT, AppRadius.BAR));
        float clamped = Math.max(0.05f, Math.min(1.0f, frac));
        track.addView(fill, new LinearLayout.LayoutParams(0, dp(8), clamped));
        if (clamped < 1.0f) {
            track.addView(new View(this), new LinearLayout.LayoutParams(0, dp(8), 1.0f - clamped));
        }
        LinearLayout.LayoutParams lpTr = new LinearLayout.LayoutParams(0, dp(8), 1f);
        lpTr.setMargins(dp(4), 0, dp(8), 0);
        row.addView(track, lpTr);

        TextView tvV = DesignSystem.text(this, valueLabel, AppType.CAPTION, bold ? AppType.W_SEMIBOLD : AppType.W_REGULAR,
                bold ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT, true);
        tvV.setGravity(Gravity.END);
        row.addView(tvV, new LinearLayout.LayoutParams(dp(74), ViewGroup.LayoutParams.WRAP_CONTENT));
        return row;
    }

    private View buildModelScoreBar(String name, float score, String detail, boolean isTop) {
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setPadding(0, dp(4), 0, dp(6));

        LinearLayout hdr = new LinearLayout(this);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.addView(DesignSystem.text(this, name, AppType.CAPTION, isTop ? AppType.W_SEMIBOLD : AppType.W_MEDIUM,
                AppColors.ON_SURFACE, false), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        hdr.addView(DesignSystem.text(this, detail, AppType.CAPTION, AppType.W_REGULAR,
                AppColors.ON_SURFACE_VARIANT, true));
        wrap.addView(hdr);

        LinearLayout track = new LinearLayout(this);
        track.setOrientation(LinearLayout.HORIZONTAL);
        track.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.TRANSPARENT, AppRadius.BAR));
        View fill = new View(this);
        fill.setBackground(DesignSystem.box(this, isTop ? AppColors.PRIMARY : AppColors.CHART_SECONDARY, AppColors.TRANSPARENT, AppRadius.BAR));
        float clamped = Math.max(0.05f, Math.min(1.0f, score));
        track.addView(fill, new LinearLayout.LayoutParams(0, dp(7), clamped));
        if (clamped < 1.0f) {
            track.addView(new View(this), new LinearLayout.LayoutParams(0, dp(7), 1.0f - clamped));
        }
        LinearLayout.LayoutParams lpTr = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(7));
        lpTr.setMargins(0, dp(4), 0, 0);
        wrap.addView(track, lpTr);
        return wrap;
    }

    private View buildKvGuideRow(String code, String desc) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(6), 0, dp(6));
        TextView tvC = DesignSystem.text(this, code, AppType.CAPTION, AppType.W_SEMIBOLD, AppColors.PRIMARY, true);
        row.addView(tvC, new LinearLayout.LayoutParams(dp(58), ViewGroup.LayoutParams.WRAP_CONTENT));
        row.addView(DesignSystem.text(this, desc, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        return row;
    }
}
