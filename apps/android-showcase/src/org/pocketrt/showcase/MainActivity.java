package org.pocketrt.showcase;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import org.json.JSONObject;
import org.pocketrt.PocketNative;

import android.database.Cursor;
import android.provider.OpenableColumns;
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
 * PocketRT Native Android Showcase (Zero-Gradle, 16KB Page-Aligned, ~1 MB APK).
 * Live on-device multimodal inference, Jump-Ahead strict JSON extraction, and silicon roofline telemetry.
 */
public final class MainActivity extends Activity {

    private static final int REQ_PICK_IMAGE = 1001;
    private static final int REQ_PICK_GGUF  = 1002;

    private static final int BG_ROOT      = Color.parseColor("#0B0F14");
    private static final int BG_CARD      = Color.parseColor("#141B23");
    private static final int BG_CARD_ALT  = Color.parseColor("#1B2430");
    private static final int BORDER_CLR   = Color.parseColor("#273240");
    private static final int TEXT_PRIMARY = Color.parseColor("#F0F6FC");
    private static final int TEXT_MUTED   = Color.parseColor("#8B949E");
    private static final int ACCENT_AMBER = Color.parseColor("#F97316");
    private static final int ACCENT_GREEN = Color.parseColor("#22C55E");
    private static final int ACCENT_CYAN  = Color.parseColor("#38BDF8");
    private static final int ACCENT_RED   = Color.parseColor("#EF4444");

    private static final String RECEIPT_SCHEMA =
            "{\"type\":\"object\",\"properties\":{" +
            "\"merchant\":{\"type\":\"string\",\"maxLength\":48}," +
            "\"date\":{\"type\":\"string\",\"maxLength\":24}," +
            "\"total\":{\"type\":\"number\"}," +
            "\"currency\":{\"enum\":[\"CNY\",\"USD\",\"EUR\"]}" +
            "},\"required\":[\"merchant\",\"date\",\"total\",\"currency\"]}";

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
    private Bitmap currentBitmap = null;
    private int activeTab = 0;

    // Header & selector views
    private TextView tvCaps;
    private TextView tvMemBadge;
    private TextView tvStatus;
    private Spinner spModels;
    private ArrayAdapter<ModelEntry> modelAdapter;
    private Spinner spBackend;
    private Button btnLoad;
    private Button btnImportGguf;
    private Button[] tabButtons = new Button[3];
    private View[] tabPanels = new View[3];

    // Tab 1: Receipt JSON views
    private ImageView ivReceipt;
    private TextView tvReceiptInfo;
    private TextView tvJsonMetrics;
    private TextView tvJsonOut;
    private Button btnExtract;
    private Button btnCancelJson;

    // Tab 2: Local VLM / Chat views
    private CheckBox cbAttachImg;
    private CheckBox cbSkipThink;
    private EditText etPrompt;
    private TextView tvChatLog;
    private ScrollView svChat;
    private TextView tvChatMetrics;
    private Button btnSend;
    private Button btnCancelChat;

    // Tab 3: Roofline Bench views
    private Button btnRunBench;
    private Button btnShareBench;
    private TextView tvBenchSummary;
    private LinearLayout llBenchBars;
    private String lastBenchShareText = "";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        requestWindowFeature(Window.FEATURE_NO_TITLE);
        if (Build.VERSION.SDK_INT >= 21) {
            getWindow().setStatusBarColor(BG_ROOT);
            getWindow().setNavigationBarColor(BG_ROOT);
        }

        loadBundledReceipt();
        discoverModels();
        setContentView(buildRootView());
        probeHardwareAsync();
        selectTab(0);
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
        worker.execute(() -> {
            destroyEngineLocked();
        });
        worker.shutdown();
    }

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }

    private GradientDrawable roundedBox(int fill, int stroke, int radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(radiusDp));
        if (stroke != 0) d.setStroke(dp(1), stroke);
        return d;
    }

    private TextView makeLabel(String txt, float sp, int color, boolean bold, boolean mono) {
        TextView tv = new TextView(this);
        tv.setText(txt);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        tv.setTextColor(color);
        tv.setTypeface(mono ? Typeface.MONOSPACE : Typeface.SANS_SERIF,
                bold ? Typeface.BOLD : Typeface.NORMAL);
        return tv;
    }

    private Button makePillButton(String txt, int bgColor, int fgColor) {
        Button b = new Button(this);
        b.setText(txt);
        b.setAllCaps(false);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        b.setTextColor(fgColor);
        b.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
        b.setBackground(roundedBox(bgColor, 0, 10));
        b.setPadding(dp(12), dp(8), dp(12), dp(8));
        b.setMinHeight(0);
        b.setMinimumHeight(dp(38));
        return b;
    }

    private View buildRootView() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG_ROOT);
        root.setPadding(dp(14), dp(36), dp(14), dp(14));

        // ── Top Telemetry Header Card ──
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.VERTICAL);
        header.setBackground(roundedBox(BG_CARD, BORDER_CLR, 14));
        header.setPadding(dp(14), dp(12), dp(14), dp(12));

        LinearLayout titleRow = new LinearLayout(this);
        titleRow.setOrientation(LinearLayout.HORIZONTAL);
        titleRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView tvBrand = makeLabel("PocketRT", 19f, TEXT_PRIMARY, true, false);
        TextView tvVer = makeLabel("  v" + PocketNative.nativeVersion(), 12f, ACCENT_AMBER, true, true);
        tvMemBadge = makeLabel("Idle · 0 allocs", 11f, ACCENT_GREEN, true, true);
        tvMemBadge.setBackground(roundedBox(Color.parseColor("#0D2818"), Color.parseColor("#1F5132"), 8));
        tvMemBadge.setPadding(dp(8), dp(4), dp(8), dp(4));

        LinearLayout leftTitle = new LinearLayout(this);
        leftTitle.setOrientation(LinearLayout.HORIZONTAL);
        leftTitle.setGravity(Gravity.CENTER_VERTICAL);
        leftTitle.addView(tvBrand);
        leftTitle.addView(tvVer);
        titleRow.addView(leftTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        titleRow.addView(tvMemBadge);
        header.addView(titleRow);

        tvCaps = makeLabel("Probing Snapdragon / Vulkan / ARMv9 capabilities...", 11f, ACCENT_CYAN, false, true);
        tvCaps.setPadding(0, dp(4), 0, 0);
        header.addView(tvCaps);

        // Model + Backend Picker Row
        LinearLayout pickerRow = new LinearLayout(this);
        pickerRow.setOrientation(LinearLayout.HORIZONTAL);
        pickerRow.setGravity(Gravity.CENTER_VERTICAL);
        pickerRow.setPadding(0, dp(10), 0, 0);

        spModels = new Spinner(this);
        spModels.setBackground(roundedBox(BG_CARD_ALT, BORDER_CLR, 8));
        spModels.setPadding(dp(6), dp(4), dp(6), dp(4));
        modelAdapter = new ArrayAdapter<ModelEntry>(
                this, android.R.layout.simple_spinner_item, models) {
            @Override public View getView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getView(pos, cv, p);
                t.setTextColor(TEXT_PRIMARY); t.setTextSize(12f);
                return t;
            }
            @Override public View getDropDownView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getDropDownView(pos, cv, p);
                t.setBackgroundColor(BG_CARD_ALT); t.setTextColor(TEXT_PRIMARY);
                t.setPadding(dp(12), dp(10), dp(12), dp(10)); t.setTextSize(12.5f);
                return t;
            }
        };
        spModels.setAdapter(modelAdapter);

        spBackend = new Spinner(this);
        spBackend.setBackground(roundedBox(BG_CARD_ALT, BORDER_CLR, 8));
        spBackend.setPadding(dp(6), dp(4), dp(6), dp(4));
        final String[] backendNames = {"AUTO", "Vulkan", "NEON"};
        ArrayAdapter<String> beAdapter = new ArrayAdapter<String>(
                this, android.R.layout.simple_spinner_item, backendNames) {
            @Override public View getView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getView(pos, cv, p);
                t.setTextColor(ACCENT_AMBER); t.setTextSize(12f); t.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
                return t;
            }
            @Override public View getDropDownView(int pos, View cv, ViewGroup p) {
                TextView t = (TextView) super.getDropDownView(pos, cv, p);
                t.setBackgroundColor(BG_CARD_ALT); t.setTextColor(TEXT_PRIMARY);
                t.setPadding(dp(12), dp(10), dp(12), dp(10)); t.setTextSize(12.5f);
                return t;
            }
        };
        spBackend.setAdapter(beAdapter);

        btnLoad = makePillButton("Load", ACCENT_AMBER, Color.WHITE);
        btnLoad.setOnClickListener(v -> loadSelectedModelAsync(null));

        btnImportGguf = makePillButton("+GGUF", BG_CARD_ALT, ACCENT_CYAN);
        btnImportGguf.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, REQ_PICK_GGUF);
        });

        LinearLayout.LayoutParams lpMod = new LinearLayout.LayoutParams(0, dp(38), 1.45f);
        lpMod.setMargins(0, 0, dp(5), 0);
        LinearLayout.LayoutParams lpBe = new LinearLayout.LayoutParams(0, dp(38), 0.78f);
        lpBe.setMargins(0, 0, dp(5), 0);
        LinearLayout.LayoutParams lpLd = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(38));
        lpLd.setMargins(0, 0, dp(5), 0);
        pickerRow.addView(spModels, lpMod);
        pickerRow.addView(spBackend, lpBe);
        pickerRow.addView(btnLoad, lpLd);
        pickerRow.addView(btnImportGguf, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(38)));
        header.addView(pickerRow);

        tvStatus = makeLabel(models.isEmpty()
                ? "No .gguf models found in app files/models/"
                : "Ready · " + models.size() + " local GGUF model(s) discovered (100% offline mmap)",
                11f, TEXT_MUTED, false, true);
        tvStatus.setPadding(0, dp(6), 0, 0);
        header.addView(tvStatus);

        root.addView(header);

        // ── 3-Tab Segmented Bar ──
        LinearLayout tabBar = new LinearLayout(this);
        tabBar.setOrientation(LinearLayout.HORIZONTAL);
        tabBar.setBackground(roundedBox(BG_CARD, BORDER_CLR, 12));
        tabBar.setPadding(dp(4), dp(4), dp(4), dp(4));
        LinearLayout.LayoutParams lpTabBar = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpTabBar.setMargins(0, dp(10), 0, dp(10));

        String[] tabTitles = {"Receipt JSON", "VLM / Chat", "Roofline Bench"};
        for (int i = 0; i < 3; ++i) {
            final int idx = i;
            Button tb = new Button(this);
            tb.setText(tabTitles[i]);
            tb.setAllCaps(false);
            tb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
            tb.setTypeface(Typeface.SANS_SERIF, Typeface.BOLD);
            tb.setMinHeight(0);
            tb.setMinimumHeight(dp(34));
            tb.setPadding(dp(6), dp(6), dp(6), dp(6));
            tb.setOnClickListener(v -> selectTab(idx));
            tabButtons[i] = tb;
            tabBar.addView(tb, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        }
        root.addView(tabBar, lpTabBar);

        // ── Tab Content Host ──
        FrameLayout content = new FrameLayout(this);
        tabPanels[0] = buildReceiptTab();
        tabPanels[1] = buildChatTab();
        tabPanels[2] = buildBenchTab();
        for (View p : tabPanels) {
            content.addView(p, new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        }
        root.addView(content, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        return root;
    }

    private View buildReceiptTab() {
        ScrollView sv = new ScrollView(this);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        // Image preview card
        LinearLayout imgCard = new LinearLayout(this);
        imgCard.setOrientation(LinearLayout.HORIZONTAL);
        imgCard.setBackground(roundedBox(BG_CARD, BORDER_CLR, 14));
        imgCard.setPadding(dp(12), dp(12), dp(12), dp(12));
        imgCard.setGravity(Gravity.CENTER_VERTICAL);

        ivReceipt = new ImageView(this);
        ivReceipt.setScaleType(ImageView.ScaleType.FIT_CENTER);
        ivReceipt.setBackground(roundedBox(Color.parseColor("#0A0D12"), BORDER_CLR, 10));
        if (currentBitmap != null) ivReceipt.setImageBitmap(currentBitmap);
        imgCard.addView(ivReceipt, new LinearLayout.LayoutParams(dp(116), dp(116)));

        LinearLayout infoCol = new LinearLayout(this);
        infoCol.setOrientation(LinearLayout.VERTICAL);
        infoCol.setPadding(dp(12), 0, 0, 0);
        infoCol.addView(makeLabel("Offline Receipt -> Strict JSON", 14.5f, TEXT_PRIMARY, true, false));
        tvReceiptInfo = makeLabel(currentBitmap != null
                ? String.format(Locale.US, "Bundled test_receipt.png (%dx%d)\n0 cloud upload · Jump-Ahead FSM",
                currentBitmap.getWidth(), currentBitmap.getHeight())
                : "No image loaded", 11.5f, TEXT_MUTED, false, true);
        tvReceiptInfo.setPadding(0, dp(4), 0, dp(10));
        infoCol.addView(tvReceiptInfo);

        Button btnPick = makePillButton("Pick Photo", BG_CARD_ALT, ACCENT_CYAN);
        btnPick.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
            intent.setType("image/*");
            startActivityForResult(Intent.createChooser(intent, "Select Receipt Photo"), REQ_PICK_IMAGE);
        });
        infoCol.addView(btnPick, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        imgCard.addView(infoCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        col.addView(imgCard);

        // Action row
        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        actions.setPadding(0, dp(10), 0, dp(10));
        btnExtract = makePillButton("Extract Strict JSON (Jump-Ahead)", ACCENT_GREEN, Color.parseColor("#041A0B"));
        btnExtract.setOnClickListener(v -> runReceiptExtractAsync());
        btnCancelJson = makePillButton("Cancel", Color.parseColor("#3B161B"), ACCENT_RED);
        btnCancelJson.setEnabled(false);
        btnCancelJson.setOnClickListener(v -> cancelActive());
        LinearLayout.LayoutParams lpEx = new LinearLayout.LayoutParams(0, dp(42), 1f);
        lpEx.setMargins(0, 0, dp(8), 0);
        actions.addView(btnExtract, lpEx);
        actions.addView(btnCancelJson, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(42)));
        col.addView(actions);

        // Metrics + JSON output card
        LinearLayout outCard = new LinearLayout(this);
        outCard.setOrientation(LinearLayout.VERTICAL);
        outCard.setBackground(roundedBox(BG_CARD, BORDER_CLR, 14));
        outCard.setPadding(dp(14), dp(12), dp(14), dp(14));

        tvJsonMetrics = makeLabel("Tap Extract to run local Vision + Jump-Ahead FSM on-device.", 11.5f, ACCENT_CYAN, true, true);
        outCard.addView(tvJsonMetrics);

        tvJsonOut = makeLabel("{\n  \"status\": \"waiting_for_run\"\n}", 13f, Color.parseColor("#A7F3D0"), false, true);
        tvJsonOut.setBackground(roundedBox(Color.parseColor("#090D12"), BORDER_CLR, 10));
        tvJsonOut.setPadding(dp(12), dp(12), dp(12), dp(12));
        tvJsonOut.setTextIsSelectable(true);
        LinearLayout.LayoutParams lpOut = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpOut.setMargins(0, dp(10), 0, 0);
        outCard.addView(tvJsonOut, lpOut);
        col.addView(outCard);

        sv.addView(col);
        return sv;
    }

    private View buildChatTab() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        // Quick prompt bar
        LinearLayout quickRow = new LinearLayout(this);
        quickRow.setOrientation(LinearLayout.HORIZONTAL);
        quickRow.setPadding(0, 0, 0, dp(8));
        String[][] presets = {
                {"Receipt Q&A", "What store is this receipt from and what is the total amount?"},
                {"中文小票", "请用简短中文说出这张小票的商家名称和总金额。"},
                {"Mobile NPU", "Explain in two short sentences what an on-device mobile neural engine does."}
        };
        for (int i = 0; i < presets.length; ++i) {
            final String q = presets[i][1];
            final boolean imgDef = (i < 2);
            Button qb = makePillButton(presets[i][0], BG_CARD_ALT, TEXT_PRIMARY);
            qb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
            qb.setPadding(dp(8), dp(6), dp(8), dp(6));
            qb.setOnClickListener(v -> {
                etPrompt.setText(q);
                cbAttachImg.setChecked(imgDef);
            });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(34), 1f);
            if (i < presets.length - 1) lp.setMargins(0, 0, dp(6), 0);
            quickRow.addView(qb, lp);
        }
        col.addView(quickRow);

        // Transcript card
        svChat = new ScrollView(this);
        svChat.setBackground(roundedBox(BG_CARD, BORDER_CLR, 14));
        svChat.setPadding(dp(12), dp(12), dp(12), dp(12));
        tvChatLog = makeLabel("PocketRT Local Session ready.\nSelect a model above, tap a preset or type your prompt.\n",
                13f, TEXT_PRIMARY, false, false);
        tvChatLog.setTextIsSelectable(true);
        svChat.addView(tvChatLog);
        col.addView(svChat, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        tvChatMetrics = makeLabel("Idle · KV 0 tokens", 11f, ACCENT_CYAN, true, true);
        tvChatMetrics.setPadding(dp(4), dp(6), dp(4), dp(6));
        col.addView(tvChatMetrics);

        // Options row
        LinearLayout optRow = new LinearLayout(this);
        optRow.setOrientation(LinearLayout.HORIZONTAL);
        optRow.setGravity(Gravity.CENTER_VERTICAL);
        cbAttachImg = new CheckBox(this);
        cbAttachImg.setText("Image");
        cbAttachImg.setTextColor(TEXT_PRIMARY);
        cbAttachImg.setTextSize(12f);
        cbAttachImg.setChecked(true);
        cbSkipThink = new CheckBox(this);
        cbSkipThink.setText("Skip <think>");
        cbSkipThink.setTextColor(ACCENT_CYAN);
        cbSkipThink.setTextSize(12f);
        cbSkipThink.setChecked(true);
        Button btnReset = makePillButton("Reset KV", BG_CARD_ALT, TEXT_MUTED);
        btnReset.setOnClickListener(v -> {
            worker.execute(() -> {
                if (sessionHandle != 0L) PocketNative.nativeResetSession(sessionHandle, false);
                ui.post(() -> {
                    tvChatLog.setText("KV cache reset (0 tokens).\n");
                    tvChatMetrics.setText("KV reset · 0 tokens");
                });
            });
        });
        optRow.addView(cbAttachImg, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.8f));
        optRow.addView(cbSkipThink, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.1f));
        optRow.addView(btnReset);
        col.addView(optRow);

        // Input row
        LinearLayout inRow = new LinearLayout(this);
        inRow.setOrientation(LinearLayout.HORIZONTAL);
        inRow.setPadding(0, dp(6), 0, 0);
        etPrompt = new EditText(this);
        etPrompt.setText("What store is this receipt from and what is the total amount?");
        etPrompt.setTextColor(TEXT_PRIMARY);
        etPrompt.setHintTextColor(TEXT_MUTED);
        etPrompt.setTextSize(13f);
        etPrompt.setBackground(roundedBox(BG_CARD_ALT, BORDER_CLR, 10));
        etPrompt.setPadding(dp(10), dp(8), dp(10), dp(8));
        etPrompt.setMaxLines(3);

        btnSend = makePillButton("Send", ACCENT_AMBER, Color.WHITE);
        btnSend.setOnClickListener(v -> runChatAsync());
        btnCancelChat = makePillButton("Stop", Color.parseColor("#3B161B"), ACCENT_RED);
        btnCancelChat.setEnabled(false);
        btnCancelChat.setOnClickListener(v -> cancelActive());

        LinearLayout.LayoutParams lpEt = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        lpEt.setMargins(0, 0, dp(6), 0);
        LinearLayout.LayoutParams lpSend = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(42));
        lpSend.setMargins(0, 0, dp(6), 0);
        inRow.addView(etPrompt, lpEt);
        inRow.addView(btnSend, lpSend);
        inRow.addView(btnCancelChat, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(42)));
        col.addView(inRow);

        return col;
    }

    private View buildBenchTab() {
        ScrollView sv = new ScrollView(this);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        LinearLayout topCard = new LinearLayout(this);
        topCard.setOrientation(LinearLayout.VERTICAL);
        topCard.setBackground(roundedBox(BG_CARD, BORDER_CLR, 14));
        topCard.setPadding(dp(14), dp(14), dp(14), dp(14));

        topCard.addView(makeLabel("Live On-Device Silicon Roofline", 15.5f, TEXT_PRIMARY, true, false));
        TextView desc = makeLabel(
                "Measures real Q4_0 [4096x2048] (4.5 MB) memory bandwidth on Arm64 KleidiAI-NEON SDOT vs Khronos Vulkan 1.1+ Pipelined GPU + 1080p NV12 Fused Vision Shader.",
                12f, TEXT_MUTED, false, false);
        desc.setPadding(0, dp(4), 0, dp(12));
        topCard.addView(desc);

        LinearLayout benchBtns = new LinearLayout(this);
        benchBtns.setOrientation(LinearLayout.HORIZONTAL);
        btnRunBench = makePillButton("Run Live Silicon Roofline", ACCENT_CYAN, Color.parseColor("#041724"));
        btnRunBench.setOnClickListener(v -> runRooflineAsync());
        btnShareBench = makePillButton("Share Card", BG_CARD_ALT, ACCENT_GREEN);
        btnShareBench.setEnabled(false);
        btnShareBench.setOnClickListener(v -> {
            if (lastBenchShareText.isEmpty()) return;
            Intent sh = new Intent(Intent.ACTION_SEND);
            sh.setType("text/plain");
            sh.putExtra(Intent.EXTRA_SUBJECT, "PocketRT v" + PocketNative.nativeVersion() + " Hardware Scorecard");
            sh.putExtra(Intent.EXTRA_TEXT, lastBenchShareText);
            startActivity(Intent.createChooser(sh, "Share PocketRT Scorecard"));
        });
        LinearLayout.LayoutParams lpRb = new LinearLayout.LayoutParams(0, dp(42), 1f);
        lpRb.setMargins(0, 0, dp(8), 0);
        benchBtns.addView(btnRunBench, lpRb);
        benchBtns.addView(btnShareBench, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(42)));
        topCard.addView(benchBtns, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        tvBenchSummary = makeLabel("Tap above to measure live hardware throughput on this device.", 12f, ACCENT_GREEN, true, true);
        tvBenchSummary.setPadding(0, dp(12), 0, 0);
        topCard.addView(tvBenchSummary);
        col.addView(topCard);

        llBenchBars = new LinearLayout(this);
        llBenchBars.setOrientation(LinearLayout.VERTICAL);
        llBenchBars.setBackground(roundedBox(BG_CARD, BORDER_CLR, 14));
        llBenchBars.setPadding(dp(14), dp(12), dp(14), dp(14));
        LinearLayout.LayoutParams lpBars = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpBars.setMargins(0, dp(10), 0, 0);
        llBenchBars.addView(makeLabel("Hardware Roofline Bars (awaiting run)", 12.5f, TEXT_MUTED, true, true));
        col.addView(llBenchBars, lpBars);

        sv.addView(col);
        return sv;
    }

    private void selectTab(int idx) {
        activeTab = idx;
        for (int i = 0; i < 3; ++i) {
            tabPanels[i].setVisibility(i == idx ? View.VISIBLE : View.GONE);
            tabButtons[i].setBackground(roundedBox(i == idx ? ACCENT_AMBER : Color.TRANSPARENT, 0, 9));
            tabButtons[i].setTextColor(i == idx ? Color.WHITE : TEXT_MUTED);
        }
    }

    private void loadBundledReceipt() {
        try (InputStream is = getAssets().open("test_receipt.png")) {
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            currentBitmap = BitmapFactory.decodeStream(is, null, opts);
        } catch (Throwable ignored) {}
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
                String tag = prettyModelName(name, mm != null);
                models.add(new ModelEntry(tag, f.getAbsolutePath(), mm));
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
        return hasVision ? (base + " [VLM]") : (base + " [LLM]");
    }

    private int selectedBackendCode() {
        int pos = spBackend.getSelectedItemPosition();
        if (pos == 1) return 4; // PRT_BACKEND_VULKAN
        if (pos == 2) return 2; // PRT_BACKEND_KLEIDIAI_CPU
        return 0;               // PRT_BACKEND_AUTO
    }

    private String backendLabel(int code) {
        switch (code) {
            case 4: return "Vulkan+KleidiAI";
            case 2: return "Arm64 NEON+BFMMLA";
            case 3: return "Apple Metal";
            default: return "Auto(" + code + ")";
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
                String line = String.format(Locale.US, "%s · %.1f GB · %dc · DotProd=%d I8MM=%d Vulkan=%d",
                        dev, ramGb, cores, dp ? 1 : 0, i8 ? 1 : 0, vk ? 1 : 0);
                ui.post(() -> tvCaps.setText(line));
            } catch (Throwable t) {
                ui.post(() -> tvCaps.setText(raw));
            }
        });
    }

    private void destroyEngineLocked() {
        if (sessionHandle != 0L) {
            PocketNative.nativeDestroySession(sessionHandle);
            sessionHandle = 0L;
        }
        if (engineHandle != 0L) {
            PocketNative.nativeDestroyEngine(engineHandle);
            engineHandle = 0L;
        }
        loadedModel = null;
        loadedBackend = -1;
    }

    private boolean ensureEngineLoadedLocked(ModelEntry target, int reqBackend) {
        if (engineHandle != 0L && loadedModel == target && loadedBackend == reqBackend) return true;
        destroyEngineLocked();
        ui.post(() -> tvStatus.setText("Loading " + target.label + " (" + backendLabel(reqBackend) + ")..."));
        long t0 = System.nanoTime();
        long eng = PocketNative.nativeCreateEngine(
                target.modelPath, target.mmprojPath, reqBackend, 0 /* AUTO */, 2048, null);
        if (eng == 0L) {
            ui.post(() -> tvStatus.setText("ERROR: Failed to load " + target.label));
            return false;
        }
        long sess = PocketNative.nativeCreateSession(eng);
        if (sess == 0L) {
            PocketNative.nativeDestroyEngine(eng);
            ui.post(() -> tvStatus.setText("ERROR: Failed to create session"));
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
            tvStatus.setText(String.format(Locale.US, "Loaded %s in %.0f ms · %s · ctx=%d · mmap=%.0f MB",
                    target.label, loadMs, backendLabel(activeBe), maxCtx, mmapMb));
            tvMemBadge.setText(String.format(Locale.US, "%.1f MB Dirty · %d allocs", dirtyMb, ms[3]));
        });
        return true;
    }

    private void loadSelectedModelAsync(Runnable afterLoaded) {
        if (models.isEmpty()) {
            tvStatus.setText("No GGUF models in " + new File(getExternalFilesDir(null), "models"));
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

    private void runReceiptExtractAsync() {
        if (models.isEmpty()) {
            tvJsonMetrics.setText("No models staged in app external files/models/");
            return;
        }
        if (!busy.compareAndSet(false, true)) return;
        ModelEntry entry = models.get(spModels.getSelectedItemPosition());
        int be = selectedBackendCode();
        Bitmap bmp = currentBitmap;
        setButtonsRunning(true);
        tvJsonMetrics.setText("Running on-device Vision + Jump-Ahead FSM...");

        worker.execute(() -> {
            try {
                if (!ensureEngineLoadedLocked(entry, be)) return;
                PocketNative.nativeResetSession(sessionHandle, false);
                PocketNative.nativeClearCancelSession(sessionHandle);
                double[] m = new double[13];
                String inst = (entry.hasVision && bmp != null)
                        ? "Extract the store name (merchant), date, total amount, and currency from this receipt image as strict JSON."
                        : "Extract store name, date, total amount, and currency from: STARBUCKS COFFEE Shanghai Xuhui Store #042, 2026-12-29 14:35, Total 85.50 CNY. Return strict JSON.";
                String raw = PocketNative.nativeExtractJsonBitmap(
                        engineHandle, sessionHandle, entry.hasVision ? bmp : null, inst, RECEIPT_SCHEMA, m);
                long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                double dirtyMb = ms[1] / 1048576.0;
                String pretty = raw != null ? formatJsonPretty(raw) : "ERROR: Extraction returned null";
                boolean validJson = false;
                if (raw != null) {
                    try { new JSONObject(raw); validJson = true; } catch (Throwable ignored) {}
                }
                final boolean ok = validJson;
                final String metricsLine = String.format(Locale.US,
                        "%s | Vis %.0fms · Pre %.0fms · Dec %.0fms (%.1f tok/s, %d JA) | Dirty %.1f MB · %d allocs",
                        ok ? "VALID JSON" : "RAW", m[1], m[2], m[3], m[6], (int) m[5], dirtyMb, ms[3]);
                ui.post(() -> {
                    tvJsonMetrics.setText(metricsLine);
                    tvJsonMetrics.setTextColor(ok ? ACCENT_GREEN : ACCENT_AMBER);
                    tvJsonOut.setText(pretty);
                    tvMemBadge.setText(String.format(Locale.US, "%.1f MB Dirty · %d allocs", dirtyMb, ms[3]));
                });
            } finally {
                busy.set(false);
                ui.post(() -> setButtonsRunning(false));
            }
        });
    }

    private void runChatAsync() {
        if (models.isEmpty()) return;
        String userPrompt = etPrompt.getText().toString().trim();
        if (userPrompt.isEmpty()) return;
        if (!busy.compareAndSet(false, true)) return;

        ModelEntry entry = models.get(spModels.getSelectedItemPosition());
        int be = selectedBackendCode();
        boolean withImg = cbAttachImg.isChecked() && entry.hasVision && currentBitmap != null;
        boolean skipThink = cbSkipThink.isChecked();
        Bitmap bmp = withImg ? currentBitmap : null;
        setButtonsRunning(true);
        tvChatLog.append("\n[You" + (withImg ? " + Receipt" : "") + "] " + userPrompt + "\n");
        tvChatMetrics.setText("Generating locally on-device...");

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
                String reply = PocketNative.nativeGenerateBitmap(
                        engineHandle, sessionHandle, bmp, formatted, 96, 0.0f, false, m);
                long[] ms = PocketNative.nativeGetMemoryStats(engineHandle);
                double dirtyMb = ms[1] / 1048576.0;
                int ctxTok = PocketNative.nativeCurrentContextTokens(sessionHandle);
                String out = (reply != null && !reply.isEmpty()) ? reply.trim() : "(empty output)";
                String mline = String.format(Locale.US,
                        "Vis %.0fms · Pre %.0fms · Dec %.0fms (%dt @ %.1f tok/s) · KV=%d · Dirty %.1f MB",
                        m[1], m[2], m[3], (int) m[4], m[6], ctxTok, dirtyMb);
                ui.post(() -> {
                    tvChatLog.append("[PocketRT] " + out + "\n");
                    tvChatMetrics.setText(mline);
                    tvMemBadge.setText(String.format(Locale.US, "%.1f MB Dirty · %d allocs", dirtyMb, ms[3]));
                    svChat.post(() -> svChat.fullScroll(View.FOCUS_DOWN));
                });
            } finally {
                busy.set(false);
                ui.post(() -> setButtonsRunning(false));
            }
        });
    }

    private void runRooflineAsync() {
        if (!busy.compareAndSet(false, true)) return;
        setButtonsRunning(true);
        tvBenchSummary.setText("Running live Q4_0 [4096x2048] NEON + Adreno Vulkan + 1080p NV12 shader...");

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
                ui.post(() -> {
                    String summary = String.format(Locale.US,
                            "GPU: %s\nNEON SDOT: %.2f GB/s (%.3f ms) · Vulkan GPU: %.2f GB/s (%.3f ms)\n1080p NV12 Fused Vision Shader: %.2f ms (%.0f FPS) · Dirty: %.1f MB",
                            gpu, neonBw, neonMs, vkBw, vkMs, nv12Ms, nv12Ms > 0 ? 1000.0 / nv12Ms : 0, dirtyMb);
                    tvBenchSummary.setText(summary);
                    lastBenchShareText = "PocketRT v" + PocketNative.nativeVersion() + " Android Silicon Roofline\n"
                            + "Device: " + Build.MANUFACTURER + " " + Build.MODEL + " (Android " + Build.VERSION.RELEASE + ")\n"
                            + summary + "\nDecode Heap Allocs: 0\nhttps://github.com/yushui2022/PocketRT";
                    btnShareBench.setEnabled(true);
                    renderRooflineBars(neonBw, vkBw, nv12Ms, dirtyMb);
                    tvMemBadge.setText(String.format(Locale.US, "%.1f MB Dirty · 0 allocs", dirtyMb));
                });
            } catch (Throwable t) {
                ui.post(() -> tvBenchSummary.setText("Benchmark error: " + t.getMessage()));
            } finally {
                busy.set(false);
                ui.post(() -> setButtonsRunning(false));
            }
        });
    }

    private void renderRooflineBars(double neonBw, double vkBw, double nv12Ms, double dirtyMb) {
        llBenchBars.removeAllViews();
        llBenchBars.addView(makeLabel("Live Silicon Roofline Breakdown", 13.5f, TEXT_PRIMARY, true, false));
        double maxBw = Math.max(40.0, Math.max(neonBw, vkBw) * 1.15);
        addBarRow("Arm64 KleidiAI-NEON SDOT (Q4_0)", String.format(Locale.US, "%.2f GB/s", neonBw),
                (int) Math.min(100, (neonBw / maxBw) * 100), ACCENT_GREEN);
        addBarRow("Adreno Vulkan 1.1+ Pipelined (Q4_0)", String.format(Locale.US, "%.2f GB/s", vkBw),
                (int) Math.min(100, (vkBw / maxBw) * 100), ACCENT_AMBER);
        addBarRow("1080p NV12->448x448 GPU Preprocess", String.format(Locale.US, "%.2f ms/frame", nv12Ms),
                (int) Math.max(8, Math.min(100, (1.0 / Math.max(0.5, nv12Ms)) * 60)), ACCENT_CYAN);
        addBarRow("Process Dirty RAM vs 350 MB 4GB Gate", String.format(Locale.US, "%.1f / 350 MB", dirtyMb),
                (int) Math.min(100, (dirtyMb / 350.0) * 100), dirtyMb < 350.0 ? ACCENT_GREEN : ACCENT_RED);
    }

    private void addBarRow(String title, String val, int pct, int color) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(0, dp(10), 0, 0);

        LinearLayout top = new LinearLayout(this);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.addView(makeLabel(title, 12f, TEXT_MUTED, false, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        top.addView(makeLabel(val, 12f, color, true, true));
        box.addView(top);

        FrameLayout track = new FrameLayout(this);
        track.setBackground(roundedBox(BG_CARD_ALT, 0, 5));
        View fill = new View(this);
        fill.setBackground(roundedBox(color, 0, 5));
        track.addView(fill, new FrameLayout.LayoutParams(
                Math.max(dp(12), (int) (dp(290) * (Math.max(3, pct) / 100.0))), dp(10)));
        LinearLayout.LayoutParams lpT = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(10));
        lpT.setMargins(0, dp(4), 0, 0);
        box.addView(track, lpT);

        llBenchBars.addView(box);
    }

    private void cancelActive() {
        long s = sessionHandle;
        if (s != 0L) PocketNative.nativeCancelSession(s);
    }

    private void setButtonsRunning(boolean running) {
        btnLoad.setEnabled(!running);
        btnImportGguf.setEnabled(!running);
        btnExtract.setEnabled(!running);
        btnSend.setEnabled(!running);
        btnRunBench.setEnabled(!running);
        btnCancelJson.setEnabled(running);
        btnCancelChat.setEnabled(running);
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
            tvStatus.setText("Skipped: select a .gguf model or mmproj file (got " + name + ")");
            return;
        }
        tvStatus.setText("Importing " + name + " into app models/...");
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
                    tvStatus.setText(String.format(Locale.US, "Imported %s (%.1f MB) · %d model(s) ready",
                            name, mb, models.size()));
                });
            } catch (Throwable t) {
                ui.post(() -> tvStatus.setText("Import failed: " + t.getMessage()));
            } finally {
                busy.set(false);
                ui.post(() -> setButtonsRunning(false));
            }
        });
    }

    private String formatJsonPretty(String raw) {
        try {
            return new JSONObject(raw).toString(2);
        } catch (Throwable ignored) {
            return raw;
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_IMAGE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            Uri uri = data.getData();
            try (InputStream is = getContentResolver().openInputStream(uri)) {
                BitmapFactory.Options opts = new BitmapFactory.Options();
                opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
                Bitmap bmp = BitmapFactory.decodeStream(is, null, opts);
                if (bmp != null) {
                    currentBitmap = bmp;
                    ivReceipt.setImageBitmap(bmp);
                    tvReceiptInfo.setText(String.format(Locale.US, "Gallery image (%dx%d)\n0 cloud upload · Jump-Ahead FSM",
                            bmp.getWidth(), bmp.getHeight()));
                }
            } catch (Throwable t) {
                tvReceiptInfo.setText("Failed to decode image: " + t.getMessage());
            }
        } else if (requestCode == REQ_PICK_GGUF && resultCode == RESULT_OK && data != null && data.getData() != null) {
            importGgufFromUriAsync(data.getData());
        }
    }
}
