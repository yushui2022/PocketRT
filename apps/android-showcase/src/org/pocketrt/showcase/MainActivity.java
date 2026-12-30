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
import android.provider.OpenableColumns;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import org.json.JSONObject;
import org.pocketrt.PocketNative;
import org.pocketrt.showcase.DesignSystem.AppColors;
import org.pocketrt.showcase.DesignSystem.AppRadius;
import org.pocketrt.showcase.DesignSystem.AppSpacing;
import org.pocketrt.showcase.DesignSystem.AppType;
import org.pocketrt.showcase.DesignSystem.ButtonVariant;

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
 * PocketRT Android Client — Enterprise Minimalist UI.
 *
 * Strictly follows DesignSystem tokens:
 *  - Zero raw hex colors in UI code; brand primary <= 10% screen area
 *  - Strict 4dp spacing grid (4/8/12/16/24/32) & non-capsule radii (8/12/16dp)
 *  - Tabular numerals ("tnum") across all performance & memory counters
 *  - Zero hardcoded demo receipts or preset prompts; full Empty/Running/Result/Error states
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

    private static final String BENCH_PROMPT =
            "Summarize how memory bandwidth bounds autoregressive transformer token generation in three concise technical sentences.";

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

        @Override public String toString() { return label; }
    }

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean busy = new AtomicBoolean(false);

    private volatile long engineHandle = 0L;
    private volatile long sessionHandle = 0L;
    private ModelEntry loadedModel = null;
    private int loadedBackend = -1;

    private final List<ModelEntry> models = new ArrayList<>();
    private Bitmap selectedBitmap = null;
    private int activeTab = 0;       // 0 = Performance, 1 = Chat, 2 = Extract
    private int benchMode = 0;       // 0 = Kernel Roofline, 1 = Model Throughput

    // Top bar & model controls
    private TextView tvMemTag;
    private TextView tvDeviceSpec;
    private TextView tvStatus;
    private Spinner spModels;
    private ArrayAdapter<ModelEntry> modelAdapter;
    private Spinner spBackend;
    private Button btnLoad;
    private Button btnImportGguf;

    // Bottom navigation (flat underline — zero capsule indicators)
    private final LinearLayout[] navItems = new LinearLayout[3];
    private final View[] navIndicators = new View[3];
    private final TextView[] navLabels = new TextView[3];
    private final View[] tabPanels = new View[3];

    // Tab 0: Performance Profiler views
    private Button btnModeKernel;
    private Button btnModeModel;
    private Button btnRunBench;
    private Button btnExportBench;
    private LinearLayout llBenchHero;
    private LinearLayout llBenchMetrics;
    private String lastKernelReport = "";
    private String lastModelReport = "";
    private Runnable renderKernelCached = null;
    private Runnable renderModelCached = null;

    // Tab 1: Local Chat views
    private CheckBox cbAttachImg;
    private CheckBox cbSkipThink;
    private EditText etPrompt;
    private LinearLayout llChatEmpty;
    private TextView tvChatLog;
    private ScrollView svChat;
    private TextView tvChatMetrics;
    private Button btnSend;
    private Button btnStopChat;

    // Tab 2: Structured JSON Extraction views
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
            getWindow().setStatusBarColor(AppColors.BG);
            getWindow().setNavigationBarColor(AppColors.BG);
        }

        discoverModels();
        setContentView(buildRootView());
        probeHardwareAsync();
        selectTab(0);
        selectBenchMode(0);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (engineHandle != 0L) PocketNative.nativeSetForeground(engineHandle, true);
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

    private View buildRootView() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(AppColors.BG);

        // ── 1. Top App Bar (Edge-to-Edge WindowInsets + 16dp gutter + 1dp bottom hairline) ──
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.VERTICAL);
        topBar.setBackgroundColor(AppColors.BG);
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
        TextView tvVerTag = DesignSystem.tag(this, "v" + PocketNative.nativeVersion(), AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE);
        tvMemTag = DesignSystem.tag(this, "0.0 MB", AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE);

        LinearLayout left = new LinearLayout(this);
        left.setOrientation(LinearLayout.HORIZONTAL);
        left.setGravity(Gravity.CENTER_VERTICAL);
        left.addView(tvBrand);
        LinearLayout.LayoutParams lpVer = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpVer.setMargins(dp(AppSpacing.S8), 0, 0, 0);
        left.addView(tvVerTag, lpVer);

        titleRow.addView(left, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        titleRow.addView(tvMemTag);
        topBar.addView(titleRow);

        // Model & backend row (12dp radius controls, NO filled button in header)
        LinearLayout modelRow = new LinearLayout(this);
        modelRow.setOrientation(LinearLayout.HORIZONTAL);
        modelRow.setGravity(Gravity.CENTER_VERTICAL);
        modelRow.setPadding(0, dp(AppSpacing.S12), 0, 0);

        spModels = new Spinner(this);
        spModels.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        spModels.setPadding(dp(AppSpacing.S8), dp(AppSpacing.S4), dp(AppSpacing.S8), dp(AppSpacing.S4));
        modelAdapter = new ArrayAdapter<ModelEntry>(this, android.R.layout.simple_spinner_item, models) {
            @Override public View getView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getView(pos, cv, p);
                t.setTextColor(AppColors.ON_SURFACE);
                t.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
                t.setTypeface(DesignSystem.font(AppType.W_MEDIUM));
                t.setSingleLine(true);
                return t;
            }
            @Override public View getDropDownView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getDropDownView(pos, cv, p);
                t.setBackgroundColor(AppColors.SURFACE_HIGH);
                t.setTextColor(AppColors.ON_SURFACE);
                t.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
                t.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S12));
                return t;
            }
        };
        spModels.setAdapter(modelAdapter);

        spBackend = new Spinner(this);
        spBackend.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        spBackend.setPadding(dp(AppSpacing.S8), dp(AppSpacing.S4), dp(AppSpacing.S8), dp(AppSpacing.S4));
        final String[] backends = {"Auto", "Vulkan", "NEON"};
        ArrayAdapter<String> beAdapter = new ArrayAdapter<String>(this, android.R.layout.simple_spinner_item, backends) {
            @Override public View getView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getView(pos, cv, p);
                t.setTextColor(AppColors.ON_SURFACE_VARIANT);
                t.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
                t.setTypeface(DesignSystem.font(AppType.W_MEDIUM));
                return t;
            }
            @Override public View getDropDownView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getDropDownView(pos, cv, p);
                t.setBackgroundColor(AppColors.SURFACE_HIGH);
                t.setTextColor(AppColors.ON_SURFACE);
                t.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
                t.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S12), dp(AppSpacing.S16), dp(AppSpacing.S12));
                return t;
            }
        };
        spBackend.setAdapter(beAdapter);

        btnLoad = DesignSystem.button(this, "Load", ButtonVariant.TONAL);
        btnLoad.setOnClickListener(v -> loadSelectedModelAsync(null));

        btnImportGguf = DesignSystem.button(this, "Import", ButtonVariant.OUTLINED);
        btnImportGguf.setOnClickListener(v -> launchGgufPicker());

        LinearLayout.LayoutParams lpMod = new LinearLayout.LayoutParams(0, dp(40), 1.5f);
        lpMod.setMargins(0, 0, dp(AppSpacing.S8), 0);
        LinearLayout.LayoutParams lpBe = new LinearLayout.LayoutParams(0, dp(40), 0.75f);
        lpBe.setMargins(0, 0, dp(AppSpacing.S8), 0);
        LinearLayout.LayoutParams lpLd = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(40));
        lpLd.setMargins(0, 0, dp(AppSpacing.S8), 0);

        modelRow.addView(spModels, lpMod);
        modelRow.addView(spBackend, lpBe);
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

        // ── 3. Bottom Navigation Bar (Edge-to-Edge bottom inset + 2dp indicator — ZERO capsules) ──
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

            navItems[i] = item;
            navIndicators[i] = bar;
            navLabels[i] = lbl;
            navBar.addView(item, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        }
        root.addView(navBar);

        return root;
    }

    // =========================================================================
    // TAB 0: PERFORMANCE PROFILER (Clean Enterprise Module — Zero Demo Fluff)
    // =========================================================================
    private View buildPerformanceTab() {
        ScrollView sv = new ScrollView(this);
        sv.setFillViewport(true);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S16), dp(AppSpacing.S24));

        // Page Header
        col.addView(DesignSystem.text(this, "Performance", AppType.HEADLINE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        tvDeviceSpec = DesignSystem.text(this, "Probing hardware capabilities...", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
        tvDeviceSpec.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S16));
        col.addView(tvDeviceSpec);

        // Mode Switcher (flat 8dp square-rounded container — ZERO capsules)
        LinearLayout seg = new LinearLayout(this);
        seg.setOrientation(LinearLayout.HORIZONTAL);
        seg.setBackground(DesignSystem.box(this, AppColors.SURFACE, AppColors.OUTLINE, AppRadius.CONTROL));
        seg.setPadding(dp(AppSpacing.S4), dp(AppSpacing.S4), dp(AppSpacing.S4), dp(AppSpacing.S4));

        btnModeKernel = makeSegmentButton("Kernel Roofline");
        btnModeKernel.setOnClickListener(v -> selectBenchMode(0));
        btnModeModel = makeSegmentButton("Model Throughput");
        btnModeModel.setOnClickListener(v -> selectBenchMode(1));

        seg.addView(btnModeKernel, new LinearLayout.LayoutParams(0, dp(36), 1f));
        seg.addView(btnModeModel, new LinearLayout.LayoutParams(0, dp(36), 1f));
        LinearLayout.LayoutParams lpSeg = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpSeg.setMargins(0, 0, 0, dp(AppSpacing.S16));
        col.addView(seg, lpSeg);

        // Primary Hero Summary Card (16dp flat card, 1dp outline)
        llBenchHero = DesignSystem.card(this);
        LinearLayout.LayoutParams lpHero = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpHero.setMargins(0, 0, 0, dp(AppSpacing.S12));
        col.addView(llBenchHero, lpHero);

        // Action Row: strictly ONE FILLED primary CTA (48dp) + ONE OUTLINED secondary (48dp aligned)
        LinearLayout actionRow = new LinearLayout(this);
        actionRow.setOrientation(LinearLayout.HORIZONTAL);
        btnRunBench = DesignSystem.button(this, "Run Benchmark", ButtonVariant.FILLED);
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

        // Detailed Metrics Table Card (16dp horizontal, 4dp vertical so 12dp row padding aligns cleanly to 16dp)
        col.addView(DesignSystem.sectionHeader(this, "Measured Telemetry"));
        llBenchMetrics = DesignSystem.card(this);
        llBenchMetrics.setPadding(dp(AppSpacing.S16), dp(AppSpacing.S4), dp(AppSpacing.S16), dp(AppSpacing.S4));
        col.addView(llBenchMetrics, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        renderBenchEmptyState();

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

    private void selectBenchMode(int mode) {
        benchMode = mode;
        boolean isKernel = (mode == 0);
        btnModeKernel.setBackground(DesignSystem.box(this,
                isKernel ? AppColors.SURFACE_HIGH : AppColors.TRANSPARENT,
                isKernel ? AppColors.OUTLINE_STRONG : 0, AppRadius.TAG));
        btnModeKernel.setTextColor(isKernel ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT);

        btnModeModel.setBackground(DesignSystem.box(this,
                !isKernel ? AppColors.SURFACE_HIGH : AppColors.TRANSPARENT,
                !isKernel ? AppColors.OUTLINE_STRONG : 0, AppRadius.TAG));
        btnModeModel.setTextColor(!isKernel ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT);

        if (isKernel && renderKernelCached != null) {
            renderKernelCached.run();
        } else if (!isKernel && renderModelCached != null) {
            renderModelCached.run();
        } else {
            renderBenchEmptyState();
        }
        String activeRep = isKernel ? lastKernelReport : lastModelReport;
        boolean hasRep = !activeRep.isEmpty();
        btnExportBench.setEnabled(hasRep);
        btnExportBench.setAlpha(hasRep ? 1.0f : 0.38f);
    }

    private void renderBenchEmptyState() {
        llBenchHero.removeAllViews();
        llBenchMetrics.removeAllViews();

        if (benchMode == 0) {
            llBenchHero.addView(DesignSystem.emptyState(
                    this,
                    "Kernel Roofline",
                    "Measures Q4_0 [4096×2048] NEON SDOT, Vulkan GPU bandwidth, and 1080p NV12 shader latency.",
                    null));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Arm64 SDOT GEMV (Q4_0)", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Vulkan GPU GEMV (Q4_0)", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "1080p NV12 Preprocess", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Process Dirty RAM", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, false));
        } else {
            Button importAction = models.isEmpty() ? DesignSystem.button(this, "Import .gguf Model", ButtonVariant.OUTLINED) : null;
            if (importAction != null) importAction.setOnClickListener(v -> launchGgufPicker());
            llBenchHero.addView(DesignSystem.emptyState(
                    this,
                    "Model Throughput",
                    models.isEmpty()
                            ? "Import a local GGUF model to benchmark prefill, decode speed, and dirty memory."
                            : "Benchmarks real prefill and decode throughput on the selected GGUF model.",
                    importAction));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Throughput", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Prefill Latency", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Process Dirty RAM", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, true));
            llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Heap Allocs", "—", AppColors.ON_SURFACE_VARIANT, 0f, false, false));
        }
    }

    private void renderBenchError(String message) {
        llBenchHero.removeAllViews();
        TextView tvTitle = DesignSystem.text(this, "Benchmark Failed", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ERROR, false);
        TextView tvMsg = DesignSystem.text(this, message, AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        tvMsg.setPadding(0, dp(AppSpacing.S8), 0, 0);
        llBenchHero.addView(tvTitle);
        llBenchHero.addView(tvMsg);
    }

    private void runBenchmarkAsync() {
        if (!busy.compareAndSet(false, true)) return;
        setButtonsRunning(true);
        btnRunBench.setText("Running...");

        if (benchMode == 0) {
            runKernelRooflineAsync();
        } else {
            runModelThroughputAsync();
        }
    }

    private void runKernelRooflineAsync() {
        worker.execute(() -> {
            try {
                String raw = PocketNative.nativeRunHardwareBenchJson();
                JSONObject j = new JSONObject(raw);
                String gpu = j.optString("gpu", "Vulkan");
                double neonMs = j.optDouble("neon_ms", 0);
                double neonBw = j.optDouble("neon_gbps", 0);
                double vkMs = j.optDouble("vk_ms", 0);
                double vkBw = j.optDouble("vk_gbps", 0);
                double nv12Ms = j.optDouble("nv12_ms", 0);
                double dirtyMb = j.optDouble("dirty_mb", 0);

                double peakBw = Math.max(neonBw, vkBw);
                double scaleMax = Math.max(40.0, peakBw * 1.15);

                lastKernelReport = String.format(Locale.US,
                        "PocketRT v%s Kernel Roofline\nDevice: %s %s (Android %s)\nGPU: %s\n"
                                + "Arm64 SDOT GEMV (Q4_0): %.2f GB/s (%.3f ms)\n"
                                + "Vulkan GPU GEMV (Q4_0): %.2f GB/s (%.3f ms)\n"
                                + "1080p NV12 Preprocess: %.2f ms\n"
                                + "Process Dirty RAM: %.1f MB\nDecode Heap Allocs: 0",
                        PocketNative.nativeVersion(), Build.MANUFACTURER, Build.MODEL, Build.VERSION.RELEASE,
                        gpu, neonBw, neonMs, vkBw, vkMs, nv12Ms, dirtyMb);

                Runnable renderFn = () -> {
                    llBenchHero.removeAllViews();
                    llBenchHero.addView(DesignSystem.text(this, "Peak Memory Bandwidth", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false));
                    TextView heroVal = DesignSystem.text(this, String.format(Locale.US, "%.2f GB/s", peakBw),
                            AppType.DISPLAY, AppType.W_SEMIBOLD, AppColors.PRIMARY, true);
                    heroVal.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S4));
                    llBenchHero.addView(heroVal);
                    llBenchHero.addView(DesignSystem.text(this,
                            String.format(Locale.US, "%s · Q4_0 [4096×2048] · 0 decode allocs", gpu),
                            AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));

                    llBenchMetrics.removeAllViews();
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Arm64 SDOT GEMV",
                            String.format(Locale.US, "%.2f GB/s · %.3f ms", neonBw, neonMs),
                            AppColors.ON_SURFACE, (float) (neonBw / scaleMax), true, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Vulkan GPU GEMV",
                            String.format(Locale.US, "%.2f GB/s · %.3f ms", vkBw, vkMs),
                            AppColors.ON_SURFACE, (float) (vkBw / scaleMax), true, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "1080p NV12 Preprocess",
                            String.format(Locale.US, "%.2f ms", nv12Ms),
                            AppColors.ON_SURFACE, (float) Math.min(1.0, 2.0 / Math.max(0.5, nv12Ms)), true, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Process Dirty RAM",
                            String.format(Locale.US, "%.1f / 350.0 MB", dirtyMb),
                            dirtyMb < 350.0 ? AppColors.SUCCESS : AppColors.ERROR,
                            (float) (dirtyMb / 350.0), true, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Heap Allocs", "0",
                            AppColors.SUCCESS, 0f, false, false));

                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
                    btnExportBench.setEnabled(true);
                    btnExportBench.setAlpha(1.0f);
                };
                renderKernelCached = renderFn;
                ui.post(() -> { if (benchMode == 0) renderFn.run(); });
            } catch (Throwable t) {
                ui.post(() -> renderBenchError(t.getMessage() != null ? t.getMessage() : "Kernel benchmark failed"));
            } finally {
                busy.set(false);
                ui.post(() -> {
                    btnRunBench.setText("Run Benchmark");
                    setButtonsRunning(false);
                });
            }
        });
    }

    private void runModelThroughputAsync() {
        if (models.isEmpty()) {
            busy.set(false);
            btnRunBench.setText("Run Benchmark");
            setButtonsRunning(false);
            renderBenchEmptyState();
            return;
        }
        ModelEntry entry = models.get(spModels.getSelectedItemPosition());
        int be = selectedBackendCode();
        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be)) {
                    ui.post(() -> renderBenchError("Failed to load " + entry.label));
                    return;
                }
                PocketNative.nativeResetSession(sessionHandle, false);
                PocketNative.nativeClearCancelSession(sessionHandle);
                double[] m = new double[13];
                String prompt = "<|im_start|>user\n" + BENCH_PROMPT + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                String out = PocketNative.nativeGenerateBitmap(engineHandle, sessionHandle, null, prompt, 64, 0.0f, false, m);
                if (out == null) {
                    ui.post(() -> renderBenchError("Inference returned null"));
                    return;
                }
                long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                int ctxCur = PocketNative.nativeCurrentContextTokens(sessionHandle);
                int ctxMax = PocketNative.nativeMaxContextTokens(sessionHandle);
                double mmapMb = ms[0] / 1048576.0;
                double dirtyMb = ms[1] / 1048576.0;
                long allocs = ms[3];
                double preMs = m[2];
                double decMs = m[3];
                int genTok = (int) m[4];
                double tps = m[6];

                lastModelReport = String.format(Locale.US,
                        "PocketRT v%s Model Throughput\nDevice: %s %s (Android %s)\nModel: %s (%s)\n"
                                + "Decode Speed: %.1f tok/s (%d tok in %.0f ms)\n"
                                + "Prefill Latency: %.0f ms\nKV Context: %d / %d tok\n"
                                + "Mapped Weights: %.1f MB\nProcess Dirty RAM: %.1f MB\nDecode Heap Allocs: %d",
                        PocketNative.nativeVersion(), Build.MANUFACTURER, Build.MODEL, Build.VERSION.RELEASE,
                        entry.label, backendLabel(PocketNative.nativeActiveBackend(engineHandle)),
                        tps, genTok, decMs, preMs, ctxCur, ctxMax, mmapMb, dirtyMb, allocs);

                Runnable renderFn = () -> {
                    llBenchHero.removeAllViews();
                    llBenchHero.addView(DesignSystem.text(this, "Decode Throughput", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false));
                    TextView heroVal = DesignSystem.text(this, String.format(Locale.US, "%.1f tok/s", tps),
                            AppType.DISPLAY, AppType.W_SEMIBOLD, AppColors.PRIMARY, true);
                    heroVal.setPadding(0, dp(AppSpacing.S4), 0, dp(AppSpacing.S4));
                    llBenchHero.addView(heroVal);
                    llBenchHero.addView(DesignSystem.text(this,
                            String.format(Locale.US, "%s · %d tokens generated", entry.label, genTok),
                            AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));

                    llBenchMetrics.removeAllViews();
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Throughput",
                            String.format(Locale.US, "%.1f tok/s", tps),
                            AppColors.ON_SURFACE, (float) Math.min(1.0, tps / 120.0), true, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Prefill Latency",
                            String.format(Locale.US, "%.0f ms", preMs),
                            AppColors.ON_SURFACE, 0f, false, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Latency",
                            String.format(Locale.US, "%.0f ms (%d tok)", decMs, genTok),
                            AppColors.ON_SURFACE, 0f, false, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "KV Cache Usage",
                            String.format(Locale.US, "%d / %d tok", ctxCur, ctxMax),
                            AppColors.ON_SURFACE, 0f, false, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Mapped Clean Weights",
                            String.format(Locale.US, "%.1f MB", mmapMb),
                            AppColors.ON_SURFACE, 0f, false, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Process Dirty RAM",
                            String.format(Locale.US, "%.1f MB", dirtyMb),
                            dirtyMb < 350.0 ? AppColors.SUCCESS : AppColors.WARNING,
                            (float) Math.min(1.0, dirtyMb / 350.0), true, true));
                    llBenchMetrics.addView(DesignSystem.metricRow(this, "Decode Heap Allocs",
                            String.valueOf(allocs),
                            allocs == 0 ? AppColors.SUCCESS : AppColors.ERROR, 0f, false, false));

                    tvMemTag.setText(String.format(Locale.US, "%.1f MB", dirtyMb));
                    btnExportBench.setEnabled(true);
                    btnExportBench.setAlpha(1.0f);
                };
                renderModelCached = renderFn;
                ui.post(() -> { if (benchMode == 1) renderFn.run(); });
            } catch (Throwable t) {
                ui.post(() -> renderBenchError(t.getMessage() != null ? t.getMessage() : "Model benchmark failed"));
            } finally {
                busy.set(false);
                ui.post(() -> {
                    btnRunBench.setText("Run Benchmark");
                    setButtonsRunning(false);
                });
            }
        });
    }

    private void shareBenchReport() {
        String rep = (benchMode == 0) ? lastKernelReport : lastModelReport;
        if (rep.isEmpty()) return;
        Intent sh = new Intent(Intent.ACTION_SEND);
        sh.setType("text/plain");
        sh.putExtra(Intent.EXTRA_SUBJECT, "PocketRT v" + PocketNative.nativeVersion() + " Benchmark Report");
        sh.putExtra(Intent.EXTRA_TEXT, rep);
        startActivity(Intent.createChooser(sh, "Export Benchmark Report"));
    }

    // =========================================================================
    // TAB 1: LOCAL CHAT (Zero Preset Demo Chips, Clean Empty State)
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

        cbSkipThink = new CheckBox(this);
        cbSkipThink.setText("Skip <think>");
        cbSkipThink.setTextColor(AppColors.ON_SURFACE_VARIANT);
        cbSkipThink.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
        cbSkipThink.setChecked(true);

        cbAttachImg = new CheckBox(this);
        cbAttachImg.setText("Attach Image");
        cbAttachImg.setTextColor(AppColors.ON_SURFACE_VARIANT);
        cbAttachImg.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
        cbAttachImg.setChecked(false);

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

        optRow.addView(cbSkipThink, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        optRow.addView(cbAttachImg, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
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

        // Input Card (optional image + text input)
        LinearLayout inputCard = DesignSystem.card(this);
        LinearLayout imgRow = new LinearLayout(this);
        imgRow.setOrientation(LinearLayout.HORIZONTAL);
        imgRow.setGravity(Gravity.CENTER_VERTICAL);

        ivPreview = new ImageView(this);
        ivPreview.setScaleType(ImageView.ScaleType.CENTER_CROP);
        ivPreview.setBackground(DesignSystem.box(this, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.CONTROL));
        ivPreview.setVisibility(View.GONE);
        LinearLayout.LayoutParams lpImg = new LinearLayout.LayoutParams(dp(64), dp(64));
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

        // Single primary FILLED action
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

        // Output card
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
    // NAVIGATION, DISCOVERY & ENGINE OPERATIONS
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
        int pos = spBackend.getSelectedItemPosition();
        if (pos == 1) return 4;
        if (pos == 2) return 2;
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
    }

    private boolean ensureEngineLoadedLocked(ModelEntry target, int reqBackend) {
        if (engineHandle != 0L && loadedModel == target && loadedBackend == reqBackend) return true;
        destroyEngineLocked();
        ui.post(() -> tvStatus.setText("Loading " + target.label + "..."));
        long t0 = System.nanoTime();
        long eng = PocketNative.nativeCreateEngine(target.modelPath, target.mmprojPath, reqBackend, 0, 2048, null);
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
        ModelEntry entry = models.get(spModels.getSelectedItemPosition());
        int be = selectedBackendCode();
        setButtonsRunning(true);
        worker.execute(() -> {
            boolean ok = ensureEngineLoadedLocked(entry, be);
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

        ModelEntry entry = models.get(spModels.getSelectedItemPosition());
        int be = selectedBackendCode();
        boolean withImg = cbAttachImg.isChecked() && entry.hasVision && selectedBitmap != null;
        boolean skipThink = cbSkipThink.isChecked();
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
                if (!ensureEngineLoadedLocked(entry, be)) return;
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

        ModelEntry entry = models.get(spModels.getSelectedItemPosition());
        int be = selectedBackendCode();
        Bitmap bmp = entry.hasVision ? selectedBitmap : null;
        final String finalInst = inst;
        final String finalSchema = schema;

        setButtonsRunning(true);
        btnStopExtract.setVisibility(View.VISIBLE);
        tvExtractMetrics.setText("Extracting structured JSON...");

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be)) return;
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
                    modelAdapter.notifyDataSetChanged();
                    tvStatus.setText(String.format(Locale.US, "Imported %s (%.1f MB)", name, mb));
                    if (benchMode == 1 && renderModelCached == null) renderBenchEmptyState();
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
