package org.pocketrt.showcase;

import android.app.Activity;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.OpenableColumns;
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

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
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

    private static final int REQ_PICK_IMAGE = 1001;
    private static final int REQ_PICK_GGUF  = 1002;

    private static final String DEFAULT_SCHEMA =
            "{\"type\":\"object\",\"properties\":{" +
            "\"title\":{\"type\":\"string\",\"maxLength\":64}," +
            "\"summary\":{\"type\":\"string\",\"maxLength\":128}," +
            "\"value\":{\"type\":\"number\"}" +
            "}}";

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

    private final List<ModelEntry> models = new ArrayList<>();
    private int selectedModelIdx = 0;
    private int selectedBackendIdx = 0; // 0=Auto, 1=Vulkan, 2=NEON
    private Bitmap selectedBitmap = null;

    // Navigation & Profiler State
    private int activeTab = 0;   // 0=Performance, 1=Chat, 2=Extract
    private int benchMode = 0;   // 0=Roofline, 1=Profiler, 2=Sweep
    private int profPromptTier = 0; // 0=32t, 1=256t, 2=1024t
    private int profMaxTokensIdx = 1; // 0=32, 1=64, 2=128
    private int profPassesIdx = 0;    // 0=1x, 1=Soak 3x
    private int profKvQuant = 0;      // 0=Auto, 1=Q8_0, 2=Q4_0
    private boolean profSpecOn = true;

    private KernelRun lastKernelRun = null;
    private KernelRun baselineKernelRun = null;
    private final List<ModelProfileRun> modelHistory = new ArrayList<>();
    private int baselineModelRunIdx = -1;
    private int nextRunSeq = 1;
    private SweepRun lastSweepRun = null;
    private ImportedRef importedRef = null;

    // Chat toggle states
    private boolean chatSkipThink = true;
    private boolean chatAttachImg = false;

    // Top bar views
    private TextView tvMemTag;
    private TextView tvThermalTag;
    private TextView tvDeviceSpec;
    private TextView tvStatus;
    private Button btnPickModel;
    private Button btnPickBackend;
    private Button btnLoad;
    private Button btnImportGguf;

    // Bottom nav views
    private final View[] navIndicators = new View[3];
    private final TextView[] navLabels = new TextView[3];
    private final View[] tabPanels = new View[3];

    // Tab 0: Performance Profiler views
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

    // Tab 1: Chat views
    private Button btnToggleThink;
    private Button btnToggleImg;
    private EditText etPrompt;
    private LinearLayout llChatEmpty;
    private TextView tvChatLog;
    private ScrollView svChat;
    private TextView tvChatMetrics;
    private Button btnSend;
    private Button btnStopChat;

    // Tab 2: Extract views
    private ImageView ivPreview;
    private TextView tvImageStatus;
    private EditText etExtractInput;
    private EditText etSchema;
    private Button btnPickImage;
    private Button btnClearImage;
    private Button btnExtract;
    private Button btnStopExtract;
    private TextView tvExtractMetrics;
    private TextView tvExtractOut;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        if (Build.VERSION.SDK_INT >= 21) {
            getWindow().setStatusBarColor(AppColors.SURFACE);
            getWindow().setNavigationBarColor(AppColors.SURFACE);
        }

        discoverModels();
        setContentView(buildRootView());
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
    protected void onDestroy() {
        super.onDestroy();
        long s = sessionHandle;
        if (s != 0L) PocketNative.nativeCancelSession(s);
        worker.execute(this::destroyEngineLocked);
        worker.shutdown();
    }

    private int dp(int v) { return DesignSystem.dp(this, v); }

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

        // ── 2. Active Tab Content Host ──
        FrameLayout content = new FrameLayout(this);
        tabPanels[0] = buildPerformanceTab();
        tabPanels[1] = buildChatTab();
        tabPanels[2] = buildExtractTab();
        for (View p : tabPanels) {
            content.addView(p, new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        }
        root.addView(content, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // ── 3. Bottom Navigation Bar (Flat surface + 2dp indicator — ZERO capsule indicators) ──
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

        final String[] navTitles = {"Performance", "Chat", "Extract"};
        for (int i = 0; i < 3; ++i) {
            final int idx = i;
            LinearLayout item = new LinearLayout(this);
            item.setOrientation(LinearLayout.VERTICAL);
            item.setGravity(Gravity.CENTER_HORIZONTAL);
            item.setMinimumHeight(dp(56));
            item.setOnClickListener(v -> selectTab(idx));

            View bar = new View(this);
            bar.setBackgroundColor(AppColors.TRANSPARENT);
            item.addView(bar, new LinearLayout.LayoutParams(dp(32), dp(2)));

            TextView lbl = DesignSystem.text(this, navTitles[i], AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
            lbl.setGravity(Gravity.CENTER);
            lbl.setPadding(0, dp(AppSpacing.S12), 0, dp(AppSpacing.S16));
            item.addView(lbl);

            navIndicators[i] = bar;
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
        cfgCard.addView(DesignSystem.optionRow(this, "KV Quant", new String[]{"Auto", "Q8", "Q4"}, profKvQuant, i -> profKvQuant = i));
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

                    String prompt = "<|im_start|>user\n" + buildPromptForTokens(tgt)
                            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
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
                    sr.kvLabel = (resolvedKv == 2) ? "Q4_0" : "Q8_0";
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
        final String prompt = "<|im_start|>user\n" + buildPromptForTier(tier) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be, kvQ)) {
                    ui.post(() -> renderBenchError("Failed to load " + entry.label));
                    return;
                }
                double firstPassTps = 0.0;
                JSONObject lastJson = null;
                List<Double> combinedSeries = new ArrayList<>();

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
                    if (p == 0) firstPassTps = lastJson.optDouble("eff_tps", 0);
                    JSONArray arr = lastJson.optJSONArray("tps_series");
                    if (arr != null) {
                        for (int k = 0; k < arr.length(); ++k) combinedSeries.add(arr.optDouble(k, 0));
                    }
                }
                if (lastJson == null) return;

                ModelProfileRun run = new ModelProfileRun();
                run.id = nextRunSeq++;
                run.modelLabel = entry.label;
                run.backendName = backendLabel(PocketNative.nativeActiveBackend(engineHandle));
                int resolvedKv = lastJson.optInt("kv_quant", 1);
                run.kvLabel = (resolvedKv == 2) ? "Q4_0" : "Q8_0";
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
                            + "- Memory: **%.1f MB Dirty** (KV %.1f MB · Arena %.1f MB · mmap %.1f MB) · Allocs: **%d**\n\n"
                            + "```json\n{\"version\":\"%s\",\"mode\":\"model_profiler\",\"device\":\"%s\",\"model\":\"%s\",\"backend\":\"%s\",\"kv\":\"%s\",\"spec\":%s,"
                            + "\"decode_tps\":%.2f,\"ttft_ms\":%.1f,\"itl_p50_ms\":%.2f,\"itl_p95_ms\":%.2f,\"itl_p99_ms\":%.2f,"
                            + "\"dirty_mb\":%.1f,\"mmap_mb\":%.1f,\"decode_allocs\":%d,\"tps_series\":%s}\n```",
                    PocketNative.nativeVersion(), devName, Build.VERSION.RELEASE, r.thermal,
                    r.modelLabel, r.backendName, r.kvLabel, r.specOn ? "On" : "Off",
                    r.effTps, r.genTok, r.decodeMs, r.ttftMs, r.p50Ms, r.p95Ms, r.p99Ms,
                    r.dirtyMb, r.kvMb, r.arenaMb, r.mmapMb, r.allocs,
                    PocketNative.nativeVersion(), devName, r.modelLabel, r.backendName, r.kvLabel, r.specOn ? "true" : "false",
                    r.effTps, r.ttftMs, r.p50Ms, r.p95Ms, r.p99Ms, r.dirtyMb, r.mmapMb, r.allocs, tsJson.toString());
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
    // TAB 1: LOCAL CHAT (Sleek 8dp Toggle Controls — Zero Stock CheckBox)
    // =========================================================================
    private View buildChatTab() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16));

        FrameLayout logHost = new FrameLayout(this);
        logHost.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE, AppRadius.CARD));

        svChat = new ScrollView(this);
        svChat.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16));
        tvChatLog = DesignSystem.text(this, "", AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE, false);
        tvChatLog.setTextIsSelectable(true);
        svChat.addView(tvChatLog);
        svChat.setVisibility(View.GONE);

        llChatEmpty = DesignSystem.emptyState(this, "Local Session",
                "Select a local GGUF model and enter a prompt below to run inference on-device.", null);

        logHost.addView(svChat, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        logHost.addView(llChatEmpty, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.CENTER));
        col.addView(logHost, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        tvChatMetrics = DesignSystem.text(this, "Idle · 0 KV tokens", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
        tvChatMetrics.setPadding(0, dp(AppSpacing.S8), 0, dp(AppSpacing.S8));
        col.addView(tvChatMetrics);

        LinearLayout optRow = new LinearLayout(this);
        optRow.setOrientation(LinearLayout.HORIZONTAL);
        optRow.setGravity(Gravity.CENTER_VERTICAL);

        btnToggleThink = makeToggleChip("Skip <think>", chatSkipThink);
        btnToggleThink.setOnClickListener(v -> {
            chatSkipThink = !chatSkipThink;
            styleToggleChip(btnToggleThink, chatSkipThink);
        });

        btnToggleImg = makeToggleChip("Attach Image", chatAttachImg);
        btnToggleImg.setOnClickListener(v -> {
            chatAttachImg = !chatAttachImg;
            styleToggleChip(btnToggleImg, chatAttachImg);
        });

        Button btnReset = DesignSystem.button(this, "Reset KV", ButtonVariant.TEXT);
        btnReset.setOnClickListener(v -> worker.execute(() -> {
            if (sessionHandle != 0L) PocketNative.nativeResetSession(sessionHandle, false);
            ui.post(() -> {
                tvChatLog.setText("");
                svChat.setVisibility(View.GONE);
                llChatEmpty.setVisibility(View.VISIBLE);
                tvChatMetrics.setText("KV reset · 0 tokens");
            });
        }));

        LinearLayout.LayoutParams lpT1 = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(36));
        lpT1.setMargins(0, 0, dp(AppSpacing.S8), 0);
        optRow.addView(btnToggleThink, lpT1);
        optRow.addView(btnToggleImg, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(36)));
        optRow.addView(new View(this), new LinearLayout.LayoutParams(0, 1, 1f));
        optRow.addView(btnReset);
        col.addView(optRow);

        LinearLayout inRow = new LinearLayout(this);
        inRow.setOrientation(LinearLayout.HORIZONTAL);
        inRow.setGravity(Gravity.CENTER_VERTICAL);
        inRow.setPadding(0, dp(AppSpacing.S8), 0, 0);

        etPrompt = new EditText(this);
        etPrompt.setHint("Enter prompt...");
        etPrompt.setTextColor(AppColors.ON_SURFACE);
        etPrompt.setHintTextColor(AppColors.ON_SURFACE_VARIANT);
        etPrompt.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.BODY);
        etPrompt.setTypeface(DesignSystem.font(AppType.W_REGULAR));
        etPrompt.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        etPrompt.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
        etPrompt.setMinHeight(dp(48));
        etPrompt.setMaxLines(3);

        btnSend = DesignSystem.button(this, "Send", ButtonVariant.FILLED);
        btnSend.setOnClickListener(v -> runChatAsync());

        btnStopChat = DesignSystem.button(this, "Stop", ButtonVariant.OUTLINED);
        btnStopChat.setTextColor(AppColors.ERROR);
        btnStopChat.setVisibility(View.GONE);
        btnStopChat.setOnClickListener(v -> cancelActive());

        LinearLayout.LayoutParams lpEt = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lpEt.setMargins(0, 0, dp(AppSpacing.S8), 0);
        inRow.addView(etPrompt, lpEt);
        inRow.addView(btnSend, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48)));
        inRow.addView(btnStopChat, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(48)));
        col.addView(inRow);

        return col;
    }

    private Button makeToggleChip(String title, boolean active) {
        Button b = new Button(this);
        b.setText(title);
        b.setAllCaps(false);
        b.setSingleLine(true);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.CAPTION);
        b.setTypeface(DesignSystem.font(AppType.W_MEDIUM));
        b.setMinHeight(0);
        b.setMinimumHeight(dp(36));
        b.setStateListAnimator(null);
        b.setPadding(dp(AppSpacing.S12), 0, dp(AppSpacing.S12), 0);
        styleToggleChip(b, active);
        DesignSystem.attachPressFeedback(b);
        return b;
    }

    private void styleToggleChip(Button b, boolean active) {
        b.setBackground(DesignSystem.box(this,
                active ? AppColors.PRIMARY_CONTAINER : AppColors.SURFACE,
                active ? AppColors.PRIMARY : AppColors.OUTLINE_STRONG, AppRadius.TAG));
        b.setTextColor(active ? AppColors.PRIMARY : AppColors.ON_SURFACE_VARIANT);
    }

    // =========================================================================
    // TAB 2: STRUCTURED JSON EXTRACTION (Zero Bundled Demo Receipt)
    // =========================================================================
    private View buildExtractTab() {
        ScrollView sv = new ScrollView(this);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S24));

        col.addView(DesignSystem.text(this, "Structured Extraction", AppType.HEADLINE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        TextView sub = DesignSystem.text(this, "Schema-constrained JSON output via Jump-Ahead FSM.", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        sub.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S16));
        col.addView(sub);

        LinearLayout inputCard = DesignSystem.card(this);
        LinearLayout imgRow = new LinearLayout(this);
        imgRow.setOrientation(LinearLayout.HORIZONTAL);
        imgRow.setGravity(Gravity.CENTER_VERTICAL);

        ivPreview = new ImageView(this);
        ivPreview.setScaleType(ImageView.ScaleType.CENTER_CROP);
        ivPreview.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.CONTROL));
        ivPreview.setVisibility(View.GONE);
        LinearLayout.LayoutParams lpImg = new LinearLayout.LayoutParams(dp(56), dp(56));
        lpImg.setMargins(0, 0, dp(AppSpacing.S12), 0);
        imgRow.addView(ivPreview, lpImg);

        tvImageStatus = DesignSystem.text(this, "No image selected (optional for VLM)", AppType.LABEL, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        imgRow.addView(tvImageStatus, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        btnPickImage = DesignSystem.button(this, "Select Image", ButtonVariant.OUTLINED);
        btnPickImage.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
            intent.setType("image/*");
            startActivityForResult(Intent.createChooser(intent, "Select Image"), REQ_PICK_IMAGE);
        });
        btnClearImage = DesignSystem.button(this, "Clear", ButtonVariant.TEXT);
        btnClearImage.setVisibility(View.GONE);
        btnClearImage.setOnClickListener(v -> {
            selectedBitmap = null;
            ivPreview.setImageDrawable(null);
            ivPreview.setVisibility(View.GONE);
            btnClearImage.setVisibility(View.GONE);
            tvImageStatus.setText("No image selected (optional for VLM)");
        });
        imgRow.addView(btnClearImage);
        imgRow.addView(btnPickImage);
        inputCard.addView(imgRow);

        etExtractInput = new EditText(this);
        etExtractInput.setHint("Instruction or source text...");
        etExtractInput.setTextColor(AppColors.ON_SURFACE);
        etExtractInput.setHintTextColor(AppColors.ON_SURFACE_VARIANT);
        etExtractInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.BODY);
        etExtractInput.setTypeface(DesignSystem.font(AppType.W_REGULAR));
        etExtractInput.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        etExtractInput.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
        etExtractInput.setMinHeight(dp(56));
        LinearLayout.LayoutParams lpIn = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpIn.setMargins(0, dp(AppSpacing.S12), 0, dp(AppSpacing.S12));
        inputCard.addView(etExtractInput, lpIn);

        inputCard.addView(DesignSystem.text(this, "JSON Schema", AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false));
        etSchema = new EditText(this);
        etSchema.setText(DEFAULT_SCHEMA);
        etSchema.setTextColor(AppColors.ON_SURFACE);
        etSchema.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.CAPTION);
        etSchema.setTypeface(Typeface.MONOSPACE);
        etSchema.setBackground(DesignSystem.box(this, AppColors.BG, AppColors.OUTLINE, AppRadius.CONTROL));
        etSchema.setPadding(dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12), dp(AppSpacing.S12));
        etSchema.setMaxLines(5);
        LinearLayout.LayoutParams lpSc = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpSc.setMargins(0, dp(AppSpacing.S8), 0, 0);
        inputCard.addView(etSchema, lpSc);

        LinearLayout.LayoutParams lpCard = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpCard.setMargins(0, 0, 0, dp(AppSpacing.S12));
        col.addView(inputCard, lpCard);

        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        btnExtract = DesignSystem.button(this, "Extract JSON", ButtonVariant.FILLED);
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
        lpAc.setMargins(0, 0, 0, dp(AppSpacing.S16));
        col.addView(actions, lpAc);

        LinearLayout outCard = DesignSystem.card(this);
        tvExtractMetrics = DesignSystem.text(this, "Awaiting extraction run", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
        outCard.addView(tvExtractMetrics);
        tvExtractOut = DesignSystem.text(this, "—", AppType.LABEL, AppType.W_REGULAR, AppColors.ON_SURFACE, true);
        tvExtractOut.setTypeface(Typeface.MONOSPACE);
        tvExtractOut.setTextIsSelectable(true);
        tvExtractOut.setPadding(0, dp(AppSpacing.S12), 0, 0);
        outCard.addView(tvExtractOut);
        col.addView(outCard);

        sv.addView(col);
        return sv;
    }

    // =========================================================================
    // NAVIGATION, DISCOVERY & ENGINE LIFECYCLE
    // =========================================================================
    private void selectTab(int idx) {
        activeTab = idx;
        for (int i = 0; i < 3; ++i) {
            boolean sel = (i == idx);
            tabPanels[i].setVisibility(sel ? View.VISIBLE : View.GONE);
            navIndicators[i].setBackgroundColor(sel ? AppColors.PRIMARY : AppColors.TRANSPARENT);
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

        for (File dir : dirs) {
            if (!dir.isDirectory()) continue;
            File[] files = dir.listFiles();
            if (files == null) continue;
            Arrays.sort(files, Comparator.comparing(File::getName));
            List<File> mmprojs = new ArrayList<>();
            for (File f : files) {
                if (f.isFile() && f.getName().endsWith(".gguf") && f.getName().toLowerCase(Locale.US).contains("mmproj")) {
                    mmprojs.add(f);
                }
            }
            for (File f : files) {
                String name = f.getName();
                if (!f.isFile() || !name.endsWith(".gguf") || name.toLowerCase(Locale.US).contains("mmproj")) continue;
                String mm = matchMmproj(name, mmprojs);
                models.add(new ModelEntry(prettyModelName(name, mm != null), f.getAbsolutePath(), mm));
            }
            if (!models.isEmpty()) break;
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
                String line = String.format(Locale.US, "%s · %.1f GB · %d cores · DotProd %s · I8MM %s · Vulkan %s",
                        dev, ramGb, cores, dp ? "on" : "off", i8 ? "on" : "off", vk ? "on" : "off");
                ui.post(() -> tvDeviceSpec.setText(line));
            } catch (Throwable t) {
                ui.post(() -> tvDeviceSpec.setText(Build.MODEL));
            }
        });
    }

    private void destroyEngineLocked() {
        if (sessionHandle != 0L) { PocketNative.nativeDestroySession(sessionHandle); sessionHandle = 0L; }
        if (engineHandle != 0L) { PocketNative.nativeDestroyEngine(engineHandle); engineHandle = 0L; }
        loadedModel = null;
        loadedBackend = -1;
        loadedKvQuant = -1;
    }

    private boolean ensureEngineLoadedLocked(ModelEntry target, int reqBackend, int kvQuant) {
        if (engineHandle != 0L && loadedModel == target && loadedBackend == reqBackend && loadedKvQuant == kvQuant) {
            return true;
        }
        destroyEngineLocked();
        ui.post(() -> tvStatus.setText("Loading " + target.label + "..."));
        long t0 = System.nanoTime();
        long eng = PocketNative.nativeCreateEngineEx(target.modelPath, target.mmprojPath, reqBackend, 0, 0, kvQuant, null);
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
        double loadMs = (System.nanoTime() - t0) / 1e6;
        int activeBe = PocketNative.nativeActiveBackend(eng);
        int maxCtx = PocketNative.nativeMaxContextTokens(sess);
        long[] ms = PocketNative.nativeGetMemoryStats(eng);
        double dirtyMb = ms[1] / 1048576.0;
        double mmapMb = ms[0] / 1048576.0;
        ui.post(() -> {
            tvStatus.setText(String.format(Locale.US, "%s · %.0f ms · %s · %d ctx · %.0f MB mmap",
                    target.label, loadMs, backendLabel(activeBe), maxCtx, mmapMb));
            tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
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

    private void runChatAsync() {
        if (models.isEmpty()) {
            tvStatus.setText("Import a local .gguf model first");
            return;
        }
        String userPrompt = etPrompt.getText().toString().trim();
        if (userPrompt.isEmpty()) return;
        if (!busy.compareAndSet(false, true)) return;

        ModelEntry entry = models.get(selectedModelIdx);
        int be = selectedBackendCode();
        int kvQ = profKvQuant;
        boolean withImg = chatAttachImg && entry.hasVision && selectedBitmap != null;
        boolean skipThink = chatSkipThink;
        Bitmap bmp = withImg ? selectedBitmap : null;

        setButtonsRunning(true);
        btnSend.setVisibility(View.GONE);
        btnStopChat.setVisibility(View.VISIBLE);
        llChatEmpty.setVisibility(View.GONE);
        svChat.setVisibility(View.VISIBLE);
        tvChatLog.append("User: " + userPrompt + "\n");
        etPrompt.setText("");
        tvChatMetrics.setText("Running inference...");

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be, kvQ)) return;
                PocketNative.nativeResetSession(sessionHandle, false);
                PocketNative.nativeClearCancelSession(sessionHandle);
                double[] m = new double[13];
                String thinkSuf = skipThink ? "<think>\n\n</think>\n\n" : "";
                String formatted = withImg
                        ? userPrompt
                        : "<|im_start|>user\n" + userPrompt + "<|im_end|>\n<|im_start|>assistant\n" + thinkSuf;
                String reply = PocketNative.nativeGenerateBitmap(engineHandle, sessionHandle, bmp, formatted, 128, 0.0f, false, m);
                long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                double dirtyMb = ms[1] / 1048576.0;
                int ctxTok = PocketNative.nativeCurrentContextTokens(sessionHandle);
                String out = (reply != null && !reply.isEmpty()) ? reply.trim() : "(empty)";
                String mline = String.format(Locale.US,
                        "Prefill %.0f ms · Decode %.1f tok/s (%d tok) · KV %d · %.1f MB · %d allocs",
                        m[2], m[6], (int) m[4], ctxTok, dirtyMb, ms[3]);
                ui.post(() -> {
                    tvChatLog.append("Model: " + out + "\n\n");
                    tvChatMetrics.setText(mline);
                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
                    svChat.post(() -> svChat.fullScroll(View.FOCUS_DOWN));
                });
            } finally {
                busy.set(false);
                ui.post(() -> {
                    btnStopChat.setVisibility(View.GONE);
                    btnSend.setVisibility(View.VISIBLE);
                    setButtonsRunning(false);
                });
            }
        });
    }

    private void runExtractAsync() {
        if (models.isEmpty()) {
            tvExtractMetrics.setText("Import a local .gguf model first");
            return;
        }
        String inst = etExtractInput.getText().toString().trim();
        String schema = etSchema.getText().toString().trim();
        if (schema.isEmpty()) schema = DEFAULT_SCHEMA;
        if (inst.isEmpty() && selectedBitmap == null) {
            tvExtractMetrics.setText("Provide source text or select an image");
            return;
        }
        if (inst.isEmpty()) inst = "Extract the requested fields as JSON.";
        if (!busy.compareAndSet(false, true)) return;

        ModelEntry entry = models.get(selectedModelIdx);
        int be = selectedBackendCode();
        int kvQ = profKvQuant;
        Bitmap bmp = entry.hasVision ? selectedBitmap : null;
        final String finalInst = inst;
        final String finalSchema = schema;

        setButtonsRunning(true);
        btnStopExtract.setVisibility(View.VISIBLE);
        tvExtractMetrics.setText("Extracting structured JSON...");

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be, kvQ)) return;
                PocketNative.nativeResetSession(sessionHandle, false);
                PocketNative.nativeClearCancelSession(sessionHandle);
                double[] m = new double[13];
                String raw = PocketNative.nativeExtractJsonBitmap(engineHandle, sessionHandle, bmp, finalInst, finalSchema, m);
                long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                double dirtyMb = ms[1] / 1048576.0;
                boolean valid = false;
                String pretty = "Extraction returned null";
                if (raw != null) {
                    try {
                        pretty = new JSONObject(raw).toString(2);
                        valid = true;
                    } catch (Throwable ignored) {
                        pretty = raw;
                    }
                }
                final boolean ok = valid;
                final String outText = pretty;
                final String mline = String.format(Locale.US,
                        "%s · Vision %.0f ms · Prefill %.0f ms · %.1f eff tok/s · %d JA · %.1f MB",
                        ok ? "Valid JSON" : "Raw Output", m[1], m[2], m[6], (int) m[5], dirtyMb);
                ui.post(() -> {
                    tvExtractMetrics.setText(mline);
                    tvExtractMetrics.setTextColor(ok ? AppColors.SUCCESS : AppColors.WARNING);
                    tvExtractOut.setText(outText);
                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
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
        btnExtract.setEnabled(!running); btnExtract.setAlpha(a);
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

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();
        if (requestCode == REQ_PICK_IMAGE) {
            try (InputStream is = getContentResolver().openInputStream(uri)) {
                BitmapFactory.Options opts = new BitmapFactory.Options();
                opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
                Bitmap bmp = BitmapFactory.decodeStream(is, null, opts);
                if (bmp != null) {
                    selectedBitmap = bmp;
                    ivPreview.setImageBitmap(bmp);
                    ivPreview.setVisibility(View.VISIBLE);
                    btnClearImage.setVisibility(View.VISIBLE);
                    tvImageStatus.setText(String.format(Locale.US, "Selected image (%d×%d)", bmp.getWidth(), bmp.getHeight()));
                }
            } catch (Throwable t) {
                tvImageStatus.setText("Failed to decode image");
            }
        } else if (requestCode == REQ_PICK_GGUF) {
            importGgufFromUriAsync(uri);
        }
    }
}
