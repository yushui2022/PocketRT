package org.pocketrt.showcase;

import android.app.Dialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Shader;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.BackgroundColorSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.widget.Button;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * PocketRT Enterprise Design System Tokens & Primitives (Zero External Deps).
 *
 * Enforces every rule of the visual spec:
 *  - Semantic color tokens only (no raw hex in feature screens; brand primary <= 10% area)
 *  - Strict 4dp spacing grid (4 / 8 / 12 / 16 / 24 / 32)
 *  - Strict radii: Tag 8dp, Control 12dp, Card 16dp, Dialog 24dp (ZERO capsules/pills)
 *  - Weights strictly 400 / 500 / 600 + tabular numerals ("tnum") on all telemetry
 *  - 150ms scale-0.98 press feedback & 250ms fade+8dp reveal transitions
 *  - Vico-style minimalist SparklineView (2dp curve, primary 20%->0% gradient, 8% dashed lines, X labels only)
 */
public final class DesignSystem {

    private DesignSystem() {}

    // ── Semantic Color Tokens (Enterprise Light Scale — Porcelain Canvas + Pure White Surface) ──
    public static final class AppColors {
        public static final int BG                 = Color.parseColor("#F6F7F9");
        public static final int SURFACE            = Color.parseColor("#FFFFFF");
        public static final int SURFACE_HIGH       = Color.parseColor("#EEF1F5");
        public static final int OUTLINE            = Color.parseColor("#140F172A"); // 8% slate ink
        public static final int OUTLINE_STRONG     = Color.parseColor("#240F172A"); // 14% active control
        public static final int ON_SURFACE         = Color.parseColor("#0F172A");
        public static final int ON_SURFACE_VARIANT = Color.parseColor("#475569");
        public static final int PRIMARY            = Color.parseColor("#2563EB");
        public static final int PRIMARY_AREA_TOP   = Color.parseColor("#332563EB"); // 20% primary
        public static final int PRIMARY_AREA_BOT   = Color.parseColor("#002563EB"); // 0% primary
        public static final int ON_PRIMARY         = Color.parseColor("#FFFFFF");
        public static final int PRIMARY_CONTAINER  = Color.parseColor("#EFF6FF");
        public static final int SUCCESS            = Color.parseColor("#15803D");
        public static final int SUCCESS_CONTAINER  = Color.parseColor("#ECFDF5");
        public static final int WARNING            = Color.parseColor("#B45309");
        public static final int WARNING_CONTAINER  = Color.parseColor("#FFFBEB");
        public static final int ERROR              = Color.parseColor("#B91C1C");
        public static final int ERROR_CONTAINER    = Color.parseColor("#FEF2F2");
        public static final int CHART_SECONDARY    = Color.parseColor("#64748B");
        public static final int BRAND_MARK         = Color.parseColor("#B04322");
        public static final int TRANSPARENT        = Color.TRANSPARENT;
    }

    // ── Strict 4dp Spacing Grid ──
    public static final class AppSpacing {
        public static final int S4  = 4;
        public static final int S8  = 8;
        public static final int S12 = 12;
        public static final int S16 = 16;
        public static final int S24 = 24;
        public static final int S32 = 32;
    }

    // ── Corner Radii (Zero Capsules) ──
    public static final class AppRadius {
        public static final int BAR     = 2;
        public static final int TAG     = 8;
        public static final int CONTROL = 12;
        public static final int CARD    = 16;
        public static final int DIALOG  = 24;
    }

    // ── Typography Scale (Strictly 400 / 500 / 600) ──
    public static final class AppType {
        public static final float DISPLAY  = 32f;
        public static final float HEADLINE = 24f;
        public static final float TITLE    = 18f;
        public static final float BODY     = 15f;
        public static final float LABEL    = 13f;
        public static final float CAPTION  = 12f;

        public static final int W_REGULAR  = 400;
        public static final int W_MEDIUM   = 500;
        public static final int W_SEMIBOLD = 600;
    }

    public enum ButtonVariant {
        FILLED,
        TONAL,
        OUTLINED,
        TEXT
    }

    public static int dp(Context ctx, int valueDp) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, valueDp, ctx.getResources().getDisplayMetrics()));
    }

    public static Typeface font(int weight) {
        if (Build.VERSION.SDK_INT >= 28) {
            return Typeface.create(Typeface.SANS_SERIF, weight, false);
        }
        return Typeface.create(Typeface.SANS_SERIF,
                weight >= AppType.W_SEMIBOLD ? Typeface.BOLD : Typeface.NORMAL);
    }

    public static GradientDrawable box(Context ctx, int fillColor, int strokeColor, int radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fillColor);
        d.setCornerRadius(dp(ctx, radiusDp));
        if (strokeColor != 0) {
            d.setStroke(dp(ctx, 1), strokeColor);
        }
        return d;
    }

    /** Asymmetric rounded chat bubble container (16dp main corners, 4dp anchor corner — zero capsules). */
    public static GradientDrawable bubbleBox(
            Context ctx, int fillColor, int strokeColor,
            int tlDp, int trDp, int brDp, int blDp
    ) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fillColor);
        float tl = dp(ctx, tlDp), tr = dp(ctx, trDp), br = dp(ctx, brDp), bl = dp(ctx, blDp);
        d.setCornerRadii(new float[]{tl, tl, tr, tr, br, br, bl, bl});
        if (strokeColor != 0) {
            d.setStroke(dp(ctx, 1), strokeColor);
        }
        return d;
    }

    public static void copyToClipboard(Context ctx, String label, String text) {
        try {
            ClipboardManager cm = (ClipboardManager) ctx.getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText(label, text));
            }
        } catch (Throwable ignored) {}
    }

    /** Lightweight native Markdown + fenced code block renderer (zero external deps). */
    public static void renderMarkdownInto(Context ctx, LinearLayout container, String raw) {
        if (raw == null || raw.isEmpty()) return;
        String[] lines = raw.split("\n", -1);
        boolean inCode = false;
        String codeLang = "code";
        StringBuilder codeBuf = new StringBuilder();
        List<String> proseLines = new ArrayList<>();

        for (String line : lines) {
            String trimmed = line.trim();
            if (trimmed.startsWith("```")) {
                if (!inCode) {
                    flushProseBlock(ctx, container, proseLines);
                    proseLines.clear();
                    inCode = true;
                    String l = trimmed.substring(3).trim();
                    codeLang = l.isEmpty() ? "code" : l;
                    codeBuf.setLength(0);
                } else {
                    addCodeCard(ctx, container, codeLang, codeBuf.toString());
                    inCode = false;
                    codeLang = "code";
                    codeBuf.setLength(0);
                }
            } else if (inCode) {
                if (codeBuf.length() > 0) codeBuf.append('\n');
                codeBuf.append(line);
            } else {
                proseLines.add(line);
            }
        }
        if (inCode) {
            addCodeCard(ctx, container, codeLang, codeBuf.toString());
        } else {
            flushProseBlock(ctx, container, proseLines);
        }
    }

    private static void flushProseBlock(Context ctx, LinearLayout container, List<String> lines) {
        if (lines.isEmpty()) return;
        SpannableStringBuilder out = new SpannableStringBuilder();
        boolean first = true;
        for (String rawLine : lines) {
            if (!first) out.append('\n');
            first = false;
            String t = rawLine.trim();
            if (t.isEmpty()) continue;
            if (t.startsWith("### ") || t.startsWith("## ") || t.startsWith("# ")) {
                int cut = t.indexOf(' ') + 1;
                int start = out.length();
                appendInlineMarkdown(out, t.substring(cut));
                out.setSpan(new StyleSpan(Typeface.BOLD), start, out.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (t.startsWith("- ") || t.startsWith("* ")) {
                out.append("• ");
                appendInlineMarkdown(out, t.substring(2));
            } else {
                appendInlineMarkdown(out, rawLine);
            }
        }
        if (out.length() == 0) return;
        TextView tv = text(ctx, "", AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE, false);
        tv.setText(out);
        tv.setLineSpacing(0f, 1.3f);
        tv.setTextIsSelectable(true);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, 0, dp(ctx, AppSpacing.S8));
        container.addView(tv, lp);
    }

    private static void appendInlineMarkdown(SpannableStringBuilder sb, String s) {
        int i = 0, n = s.length();
        while (i < n) {
            if (i + 1 < n && s.charAt(i) == '*' && s.charAt(i + 1) == '*') {
                int end = s.indexOf("**", i + 2);
                if (end > i + 2) {
                    int start = sb.length();
                    sb.append(s, i + 2, end);
                    sb.setSpan(new StyleSpan(Typeface.BOLD), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                }
            }
            if (s.charAt(i) == '`') {
                int end = s.indexOf('`', i + 1);
                if (end > i + 1) {
                    int start = sb.length();
                    sb.append(s, i + 1, end);
                    sb.setSpan(new TypefaceSpan("monospace"), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new BackgroundColorSpan(AppColors.SURFACE_HIGH), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            if (s.charAt(i) == '*' && (i + 1 >= n || s.charAt(i + 1) != '*')) {
                int end = s.indexOf('*', i + 1);
                if (end > i + 1) {
                    int start = sb.length();
                    sb.append(s, i + 1, end);
                    sb.setSpan(new StyleSpan(Typeface.ITALIC), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new ForegroundColorSpan(AppColors.ON_SURFACE_VARIANT), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            }
            sb.append(s.charAt(i));
            i++;
        }
    }

    private static void addCodeCard(Context ctx, LinearLayout container, String lang, String code) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(box(ctx, AppColors.BG, AppColors.OUTLINE, AppRadius.CONTROL));

        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        hdr.setBackgroundColor(AppColors.SURFACE_HIGH);
        hdr.setPadding(dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S8), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S8));

        TextView tvLang = text(ctx, lang, AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        tvLang.setTypeface(Typeface.MONOSPACE);
        TextView tvCopy = text(ctx, "Copy", AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        tvCopy.setPadding(dp(ctx, AppSpacing.S8), 0, 0, 0);
        tvCopy.setOnClickListener(v -> {
            copyToClipboard(ctx, "Code Snippet", code);
            tvCopy.setText("Copied");
            tvCopy.setTextColor(AppColors.SUCCESS);
            v.postDelayed(() -> {
                tvCopy.setText("Copy");
                tvCopy.setTextColor(AppColors.ON_SURFACE_VARIANT);
            }, 1400);
        });
        hdr.addView(tvLang, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        hdr.addView(tvCopy);
        box.addView(hdr);
        box.addView(divider(ctx));

        HorizontalScrollView hsv = new HorizontalScrollView(ctx);
        hsv.setHorizontalScrollBarEnabled(false);
        TextView tvCode = text(ctx, code, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE, true);
        tvCode.setTypeface(Typeface.MONOSPACE);
        tvCode.setTextIsSelectable(true);
        tvCode.setPadding(dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12));
        hsv.addView(tvCode);
        box.addView(hsv);

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, 0, dp(ctx, AppSpacing.S12));
        container.addView(box, lp);
    }

    public interface OnParamsSubmitListener {
        void onSubmit(String systemPrompt, float temperature, float minP, float topP, float repeatPenalty, int maxTokens);
    }

    /** Enterprise Light modal for Chat Generation Settings (System Prompt, Temp, Min-P, Top-P, Repeat Pen, Max Tokens). */
    public static void showChatParamsDialog(
            Context ctx,
            String curSystemPrompt,
            float curTemp,
            float curMinP,
            float curTopP,
            float curRepeatPenalty,
            int curMaxTokens,
            OnParamsSubmitListener onSubmit
    ) {
        Dialog dlg = new Dialog(ctx);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        sheet.setElevation(dp(ctx, AppSpacing.S8));
        int p = dp(ctx, AppSpacing.S16);
        sheet.setPadding(p, dp(ctx, AppSpacing.S24), p, p);

        sheet.addView(text(ctx, "Generation Settings", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        TextView lblSys = text(ctx, "System Prompt", AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE, false);
        lblSys.setPadding(0, dp(ctx, AppSpacing.S16), 0, dp(ctx, AppSpacing.S8));
        sheet.addView(lblSys);

        EditText etSys = new EditText(ctx);
        etSys.setText(curSystemPrompt != null ? curSystemPrompt : "");
        etSys.setHint("Optional persona or system instruction...");
        etSys.setTextColor(AppColors.ON_SURFACE);
        etSys.setHintTextColor(AppColors.ON_SURFACE_VARIANT);
        etSys.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.BODY);
        etSys.setTypeface(font(AppType.W_REGULAR));
        etSys.setBackground(box(ctx, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        etSys.setPadding(dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12));
        etSys.setMinLines(2);
        etSys.setMaxLines(4);
        sheet.addView(etSys, new LinearLayout.LayoutParams(dp(ctx, 304), ViewGroup.LayoutParams.WRAP_CONTENT));

        final float[] temps = {0.0f, 0.3f, 0.7f};
        final int[] tempIdx = {curTemp < 0.15f ? 0 : (curTemp < 0.5f ? 1 : 2)};
        final float[] minPs = {0.0f, 0.05f, 0.10f};
        final int[] minPIdx = {curMinP < 0.02f ? 0 : (curMinP < 0.08f ? 1 : 2)};
        final float[] topPs = {0.90f, 0.95f, 1.0f};
        final int[] topPIdx = {curTopP < 0.925f ? 0 : (curTopP < 0.98f ? 1 : 2)};
        final float[] repPens = {1.0f, 1.10f, 1.15f};
        final int[] repIdx = {curRepeatPenalty < 1.05f ? 0 : (curRepeatPenalty < 1.125f ? 1 : 2)};
        final int[] maxOpts = {128, 256, 512, 1024};
        final int[] maxIdx = {curMaxTokens <= 128 ? 0 : (curMaxTokens <= 256 ? 1 : (curMaxTokens <= 512 ? 2 : 3))};

        sheet.addView(optionRow(ctx, "Temp", new String[]{"0.0", "0.3", "0.7"}, tempIdx[0], i -> tempIdx[0] = i));
        sheet.addView(divider(ctx));
        sheet.addView(optionRow(ctx, "Min-P", new String[]{"Off", "0.05", "0.10"}, minPIdx[0], i -> minPIdx[0] = i));
        sheet.addView(divider(ctx));
        sheet.addView(optionRow(ctx, "Top-P", new String[]{"0.90", "0.95", "1.0"}, topPIdx[0], i -> topPIdx[0] = i));
        sheet.addView(divider(ctx));
        sheet.addView(optionRow(ctx, "Rep Pen", new String[]{"1.0", "1.10", "1.15"}, repIdx[0], i -> repIdx[0] = i));
        sheet.addView(divider(ctx));
        sheet.addView(optionRow(ctx, "Max Tok", new String[]{"128", "256", "512", "1K"}, maxIdx[0], i -> maxIdx[0] = i));

        LinearLayout btnRow = new LinearLayout(ctx);
        btnRow.setOrientation(LinearLayout.HORIZONTAL);
        btnRow.setGravity(Gravity.END);
        btnRow.setPadding(0, dp(ctx, AppSpacing.S16), 0, 0);
        Button btnCancel = button(ctx, "Cancel", ButtonVariant.TEXT);
        btnCancel.setOnClickListener(v -> dlg.dismiss());
        Button btnSave = button(ctx, "Apply", ButtonVariant.FILLED);
        btnSave.setOnClickListener(v -> {
            dlg.dismiss();
            if (onSubmit != null) {
                onSubmit.onSubmit(
                        etSys.getText().toString().trim(),
                        temps[tempIdx[0]], minPs[minPIdx[0]], topPs[topPIdx[0]], repPens[repIdx[0]],
                        maxOpts[maxIdx[0]]);
            }
        });
        btnRow.addView(btnCancel);
        LinearLayout.LayoutParams lpS = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 48));
        lpS.setMargins(dp(ctx, AppSpacing.S8), 0, 0, 0);
        btnRow.addView(btnSave, lpS);
        sheet.addView(btnRow);

        dlg.setContentView(sheet);
        if (dlg.getWindow() != null) dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        dlg.show();
    }

    public static void attachPressFeedback(View v) {
        v.setOnTouchListener((view, ev) -> {
            if (!view.isEnabled()) return false;
            if (ev.getAction() == MotionEvent.ACTION_DOWN) {
                view.animate().scaleX(0.98f).scaleY(0.98f).setDuration(150).start();
            } else if (ev.getAction() == MotionEvent.ACTION_UP || ev.getAction() == MotionEvent.ACTION_CANCEL) {
                view.animate().scaleX(1.0f).scaleY(1.0f).setDuration(150).start();
            }
            return false;
        });
    }

    /** Standard 250ms fade + 8dp upward reveal per motion spec. */
    public static void animateReveal(Context ctx, View v) {
        v.setAlpha(0f);
        v.setTranslationY(dp(ctx, AppSpacing.S8));
        v.animate().alpha(1f).translationY(0f).setDuration(250).start();
    }

    public static TextView text(Context ctx, String str, float sp, int weight, int color, boolean tabular) {
        TextView tv = new TextView(ctx);
        tv.setText(str);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        tv.setTextColor(color);
        tv.setTypeface(font(weight));
        if (tabular) tv.setFontFeatureSettings("tnum");
        return tv;
    }

    public static TextView sectionHeader(Context ctx, String title) {
        TextView tv = text(ctx, title, AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        tv.setPadding(0, dp(ctx, AppSpacing.S8), 0, dp(ctx, AppSpacing.S8));
        return tv;
    }

    /** Flat 16dp card with 1dp outline and 16dp internal padding (no shadow, no nested cards). */
    public static LinearLayout card(Context ctx) {
        LinearLayout ll = new LinearLayout(ctx);
        ll.setOrientation(LinearLayout.VERTICAL);
        ll.setBackground(box(ctx, AppColors.SURFACE, AppColors.OUTLINE, AppRadius.CARD));
        int p = dp(ctx, AppSpacing.S16);
        ll.setPadding(p, p, p, p);
        return ll;
    }

    /** Small 8dp rounded tag — strictly non-capsule. */
    public static TextView tag(Context ctx, String label, int textColor, int bgColor) {
        TextView tv = text(ctx, label, AppType.CAPTION, AppType.W_MEDIUM, textColor, true);
        tv.setBackground(box(ctx, bgColor, AppColors.OUTLINE, AppRadius.TAG));
        tv.setPadding(dp(ctx, AppSpacing.S8), dp(ctx, AppSpacing.S4), dp(ctx, AppSpacing.S8), dp(ctx, AppSpacing.S4));
        return tv;
    }

    /** Button hierarchy: FILLED (48dp), TONAL (40dp), OUTLINED (40dp), TEXT (40dp), 12dp radius. */
    public static Button button(Context ctx, String label, ButtonVariant variant) {
        Button b = new Button(ctx);
        b.setText(label);
        b.setAllCaps(false);
        b.setSingleLine(true);
        b.setTypeface(font(AppType.W_MEDIUM));
        b.setMinHeight(0);
        b.setMinWidth(0);
        b.setStateListAnimator(null);

        int hPad;
        int minH;
        switch (variant) {
            case FILLED:
                b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.BODY);
                b.setTextColor(AppColors.ON_PRIMARY);
                b.setBackground(box(ctx, AppColors.PRIMARY, 0, AppRadius.CONTROL));
                hPad = dp(ctx, AppSpacing.S24);
                minH = dp(ctx, 48);
                break;
            case TONAL:
                b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
                b.setTextColor(AppColors.ON_SURFACE);
                b.setBackground(box(ctx, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.CONTROL));
                hPad = dp(ctx, AppSpacing.S16);
                minH = dp(ctx, 40);
                break;
            case OUTLINED:
                b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
                b.setTextColor(AppColors.ON_SURFACE);
                b.setBackground(box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
                hPad = dp(ctx, AppSpacing.S16);
                minH = dp(ctx, 40);
                break;
            case TEXT:
            default:
                b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
                b.setTextColor(AppColors.ON_SURFACE_VARIANT);
                b.setBackground(box(ctx, AppColors.TRANSPARENT, 0, AppRadius.TAG));
                hPad = dp(ctx, AppSpacing.S12);
                minH = dp(ctx, 40);
                break;
        }
        b.setMinimumHeight(minH);
        b.setPadding(hPad, dp(ctx, AppSpacing.S8), hPad, dp(ctx, AppSpacing.S8));
        attachPressFeedback(b);
        return b;
    }

    /** Enterprise selector trigger replacing dated stock Android Spinner (12dp radius, 1dp outline). */
    public static Button selectorTrigger(Context ctx, String initialText) {
        Button b = new Button(ctx);
        b.setText(initialText + "  ▾");
        b.setAllCaps(false);
        b.setSingleLine(true);
        b.setGravity(Gravity.CENTER_VERTICAL | Gravity.START);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.LABEL);
        b.setTextColor(AppColors.ON_SURFACE);
        b.setTypeface(font(AppType.W_MEDIUM));
        b.setBackground(box(ctx, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        b.setMinHeight(0);
        b.setMinimumHeight(dp(ctx, 40));
        b.setStateListAnimator(null);
        b.setPadding(dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S8), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S8));
        attachPressFeedback(b);
        return b;
    }

    public interface OnPickListener {
        void onPick(int index);
    }

    /** Enterprise Light selection dialog (24dp radius, 56dp rows, 1dp hairline dividers). */
    public static void showPickerDialog(
            Context ctx,
            String title,
            List<String> items,
            int selectedIdx,
            OnPickListener listener
    ) {
        Dialog dlg = new Dialog(ctx);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        sheet.setElevation(dp(ctx, AppSpacing.S8));
        int p = dp(ctx, AppSpacing.S16);
        sheet.setPadding(p, dp(ctx, AppSpacing.S24), p, dp(ctx, AppSpacing.S16));

        TextView tvT = text(ctx, title, AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false);
        tvT.setPadding(dp(ctx, AppSpacing.S8), 0, dp(ctx, AppSpacing.S8), dp(ctx, AppSpacing.S12));
        sheet.addView(tvT);
        sheet.addView(divider(ctx));

        ScrollView sv = new ScrollView(ctx);
        LinearLayout list = new LinearLayout(ctx);
        list.setOrientation(LinearLayout.VERTICAL);

        for (int i = 0; i < items.size(); ++i) {
            final int idx = i;
            boolean sel = (i == selectedIdx);
            LinearLayout row = new LinearLayout(ctx);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setMinimumHeight(dp(ctx, 56));
            row.setPadding(dp(ctx, AppSpacing.S8), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S8), dp(ctx, AppSpacing.S12));
            if (sel) {
                row.setBackground(box(ctx, AppColors.PRIMARY_CONTAINER, 0, AppRadius.CONTROL));
            }
            TextView tvL = text(ctx, items.get(i), AppType.BODY,
                    sel ? AppType.W_SEMIBOLD : AppType.W_REGULAR,
                    sel ? AppColors.PRIMARY : AppColors.ON_SURFACE, false);
            row.addView(tvL, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            if (sel) {
                row.addView(text(ctx, "✓", AppType.BODY, AppType.W_SEMIBOLD, AppColors.PRIMARY, false));
            }
            row.setOnClickListener(v -> {
                dlg.dismiss();
                if (listener != null) listener.onPick(idx);
            });
            list.addView(row);
            if (i < items.size() - 1) list.addView(divider(ctx));
        }
        sv.addView(list);
        sheet.addView(sv, new LinearLayout.LayoutParams(dp(ctx, 304), ViewGroup.LayoutParams.WRAP_CONTENT));

        dlg.setContentView(sheet);
        if (dlg.getWindow() != null) {
            dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        }
        dlg.show();
    }

    /** Clean horizontal option selector row (strictly 8dp square-rounded chips — zero capsules). */
    public static LinearLayout optionRow(
            Context ctx,
            String label,
            String[] options,
            int initialIdx,
            OnPickListener onPick
    ) {
        LinearLayout wrap = new LinearLayout(ctx);
        wrap.setOrientation(LinearLayout.HORIZONTAL);
        wrap.setGravity(Gravity.CENTER_VERTICAL);
        wrap.setMinimumHeight(dp(ctx, 48));
        wrap.setPadding(0, dp(ctx, AppSpacing.S8), 0, dp(ctx, AppSpacing.S8));

        TextView tvL = text(ctx, label, AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        wrap.addView(tvL, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout group = new LinearLayout(ctx);
        group.setOrientation(LinearLayout.HORIZONTAL);
        group.setBackground(box(ctx, AppColors.SURFACE_HIGH, AppColors.OUTLINE, AppRadius.TAG));
        group.setPadding(dp(ctx, AppSpacing.S4), dp(ctx, AppSpacing.S4), dp(ctx, AppSpacing.S4), dp(ctx, AppSpacing.S4));

        final Button[] btns = new Button[options.length];
        for (int i = 0; i < options.length; ++i) {
            final int idx = i;
            Button b = new Button(ctx);
            b.setText(options[i]);
            b.setAllCaps(false);
            b.setSingleLine(true);
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.CAPTION);
            b.setTypeface(font(AppType.W_MEDIUM));
            b.setMinHeight(0);
            b.setMinWidth(0);
            b.setMinimumHeight(dp(ctx, 32));
            b.setStateListAnimator(null);
            b.setPadding(dp(ctx, AppSpacing.S12), 0, dp(ctx, AppSpacing.S12), 0);
            btns[i] = b;
            group.addView(b, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 32)));
        }

        final int[] activeHolder = {initialIdx};
        Runnable refresh = () -> {
            for (int i = 0; i < btns.length; ++i) {
                boolean sel = (i == activeHolder[0]);
                btns[i].setBackground(box(ctx, sel ? AppColors.SURFACE : AppColors.TRANSPARENT,
                        sel ? AppColors.OUTLINE_STRONG : 0, AppRadius.TAG));
                btns[i].setTextColor(sel ? AppColors.ON_SURFACE : AppColors.ON_SURFACE_VARIANT);
            }
        };
        refresh.run();
        for (int i = 0; i < btns.length; ++i) {
            final int idx = i;
            btns[i].setOnClickListener(v -> {
                activeHolder[0] = idx;
                refresh.run();
                if (onPick != null) onPick.onPick(idx);
            });
        }
        wrap.addView(group);
        return wrap;
    }

    public static View divider(Context ctx) {
        View v = new View(ctx);
        v.setBackgroundColor(AppColors.OUTLINE);
        v.setLayoutParams(new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(ctx, 1)));
        return v;
    }

    /** 56dp tabular metric row with optional hairline 4dp ratio indicator (zero capsule bars). */
    public static LinearLayout metricRow(
            Context ctx,
            String label,
            String value,
            int valueColor,
            float ratio01,
            boolean showBar,
            boolean showDivider
    ) {
        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.VERTICAL);
        row.setMinimumHeight(dp(ctx, 56));
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp(ctx, AppSpacing.S12), 0, dp(ctx, AppSpacing.S12));

        LinearLayout line = new LinearLayout(ctx);
        line.setOrientation(LinearLayout.HORIZONTAL);
        line.setGravity(Gravity.CENTER_VERTICAL);

        TextView tvL = text(ctx, label, AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        TextView tvV = text(ctx, value, AppType.BODY, AppType.W_SEMIBOLD, valueColor, true);
        tvV.setGravity(Gravity.END);

        line.addView(tvL, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        line.addView(tvV, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        row.addView(line);

        if (showBar) {
            float clamped = Math.max(0.02f, Math.min(1.0f, ratio01));
            LinearLayout track = new LinearLayout(ctx);
            track.setOrientation(LinearLayout.HORIZONTAL);
            track.setBackground(box(ctx, AppColors.SURFACE_HIGH, 0, AppRadius.BAR));
            LinearLayout.LayoutParams lpTrack = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(ctx, AppSpacing.S4));
            lpTrack.setMargins(0, dp(ctx, AppSpacing.S8), 0, 0);

            View fill = new View(ctx);
            fill.setBackground(box(ctx, valueColor == AppColors.ON_SURFACE ? AppColors.PRIMARY : valueColor, 0, AppRadius.BAR));
            track.addView(fill, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, clamped));
            if (clamped < 1.0f) {
                View rest = new View(ctx);
                track.addView(rest, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1.0f - clamped));
            }
            row.addView(track, lpTrack);
        }

        if (showDivider) {
            View div = divider(ctx);
            LinearLayout.LayoutParams lpDiv = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(ctx, 1));
            lpDiv.setMargins(0, dp(ctx, AppSpacing.S12), 0, 0);
            row.addView(div, lpDiv);
        }
        return row;
    }

    /** Multi-segment memory breakdown bar (KV + Arena + Runtime vs budget, 4dp height, 2dp radius). */
    public static LinearLayout memoryBreakdownBar(
            Context ctx,
            double kvMb,
            double arenaMb,
            double totalDirtyMb,
            double budgetMb
    ) {
        LinearLayout wrap = new LinearLayout(ctx);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setPadding(0, dp(ctx, AppSpacing.S8), 0, dp(ctx, AppSpacing.S8));

        double denom = Math.max(budgetMb, Math.max(totalDirtyMb, 1.0));
        double otherMb = Math.max(0.0, totalDirtyMb - kvMb - arenaMb);
        float wKv = (float) Math.max(0.0, kvMb / denom);
        float wAr = (float) Math.max(0.0, arenaMb / denom);
        float wOt = (float) Math.max(0.0, otherMb / denom);
        float wFree = Math.max(0.0f, 1.0f - (wKv + wAr + wOt));

        LinearLayout track = new LinearLayout(ctx);
        track.setOrientation(LinearLayout.HORIZONTAL);
        track.setBackground(box(ctx, AppColors.SURFACE_HIGH, 0, AppRadius.BAR));
        if (wKv > 0.005f) {
            View v = new View(ctx);
            v.setBackgroundColor(AppColors.PRIMARY);
            track.addView(v, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, wKv));
        }
        if (wAr > 0.005f) {
            View v = new View(ctx);
            v.setBackgroundColor(AppColors.CHART_SECONDARY);
            track.addView(v, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, wAr));
        }
        if (wOt > 0.005f) {
            View v = new View(ctx);
            v.setBackgroundColor(AppColors.OUTLINE_STRONG);
            track.addView(v, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, wOt));
        }
        if (wFree > 0.005f) {
            track.addView(new View(ctx), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, wFree));
        }
        wrap.addView(track, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(ctx, 8)));

        TextView legend = text(ctx,
                String.format(Locale.US, "KV %.1f MB  ·  Arena %.1f MB  ·  Runtime %.1f MB  /  %.0f MB gate",
                        kvMb, arenaMb, otherMb, budgetMb),
                AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true);
        legend.setPadding(0, dp(ctx, AppSpacing.S8), 0, 0);
        wrap.addView(legend);
        return wrap;
    }

    /** Clean empty state: title + concise guidance + optional single action. */
    public static LinearLayout emptyState(Context ctx, String title, String subtitle, Button optionalAction) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER_HORIZONTAL);
        int p = dp(ctx, AppSpacing.S24);
        box.setPadding(p, p, p, p);

        TextView tvT = text(ctx, title, AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false);
        tvT.setGravity(Gravity.CENTER);
        TextView tvS = text(ctx, subtitle, AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        tvS.setGravity(Gravity.CENTER);
        tvS.setMaxLines(2);
        tvS.setPadding(0, dp(ctx, AppSpacing.S8), 0, optionalAction != null ? dp(ctx, AppSpacing.S16) : 0);

        box.addView(tvT);
        box.addView(tvS);
        if (optionalAction != null) {
            box.addView(optionalAction, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        }
        return box;
    }

    public interface OnTextSubmitListener {
        void onSubmit(String text);
    }

    /** Enterprise 24dp modal dialog for pasting/importing a cross-device JSON or Markdown report. */
    public static void showJsonImportDialog(
            Context ctx,
            String title,
            boolean hasExisting,
            OnTextSubmitListener onSubmit,
            Runnable onClear
    ) {
        Dialog dlg = new Dialog(ctx);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        sheet.setElevation(dp(ctx, AppSpacing.S8));
        int p = dp(ctx, AppSpacing.S16);
        sheet.setPadding(p, dp(ctx, AppSpacing.S24), p, p);

        sheet.addView(text(ctx, title, AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        TextView hint = text(ctx, "Paste exported PocketRT JSON or Markdown report from another device.",
                AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        hint.setPadding(0, dp(ctx, AppSpacing.S4), 0, dp(ctx, AppSpacing.S12));
        sheet.addView(hint);

        EditText et = new EditText(ctx);
        et.setHint("{\"version\":\"0.3.2\", ...}");
        et.setTextColor(AppColors.ON_SURFACE);
        et.setHintTextColor(AppColors.ON_SURFACE_VARIANT);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.CAPTION);
        et.setTypeface(Typeface.MONOSPACE);
        et.setGravity(Gravity.TOP | Gravity.START);
        et.setBackground(box(ctx, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        et.setPadding(dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12), dp(ctx, AppSpacing.S12));
        et.setMinLines(5);
        et.setMaxLines(8);
        sheet.addView(et, new LinearLayout.LayoutParams(dp(ctx, 304), ViewGroup.LayoutParams.WRAP_CONTENT));

        LinearLayout utilRow = new LinearLayout(ctx);
        utilRow.setOrientation(LinearLayout.HORIZONTAL);
        utilRow.setPadding(0, dp(ctx, AppSpacing.S8), 0, dp(ctx, AppSpacing.S16));
        Button btnPaste = button(ctx, "Paste Clipboard", ButtonVariant.TONAL);
        btnPaste.setOnClickListener(v -> {
            try {
                ClipboardManager cm = (ClipboardManager) ctx.getSystemService(Context.CLIPBOARD_SERVICE);
                if (cm != null && cm.hasPrimaryClip() && cm.getPrimaryClip() != null && cm.getPrimaryClip().getItemCount() > 0) {
                    CharSequence cs = cm.getPrimaryClip().getItemAt(0).coerceToText(ctx);
                    if (cs != null) et.setText(cs.toString());
                }
            } catch (Throwable ignored) {}
        });
        utilRow.addView(btnPaste);
        if (hasExisting) {
            Button btnClr = button(ctx, "Clear Ref", ButtonVariant.TEXT);
            btnClr.setTextColor(AppColors.ERROR);
            btnClr.setOnClickListener(v -> {
                dlg.dismiss();
                if (onClear != null) onClear.run();
            });
            LinearLayout.LayoutParams lpC = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 40));
            lpC.setMargins(dp(ctx, AppSpacing.S8), 0, 0, 0);
            utilRow.addView(btnClr, lpC);
        }
        sheet.addView(utilRow);

        LinearLayout btnRow = new LinearLayout(ctx);
        btnRow.setOrientation(LinearLayout.HORIZONTAL);
        btnRow.setGravity(Gravity.END);
        Button btnCancel = button(ctx, "Cancel", ButtonVariant.TEXT);
        btnCancel.setOnClickListener(v -> dlg.dismiss());
        Button btnApply = button(ctx, "Compare", ButtonVariant.FILLED);
        btnApply.setOnClickListener(v -> {
            String raw = et.getText().toString().trim();
            dlg.dismiss();
            if (!raw.isEmpty() && onSubmit != null) onSubmit.onSubmit(raw);
        });
        btnRow.addView(btnCancel);
        LinearLayout.LayoutParams lpA = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 48));
        lpA.setMargins(dp(ctx, AppSpacing.S8), 0, 0, 0);
        btnRow.addView(btnApply, lpA);
        sheet.addView(btnRow);

        dlg.setContentView(sheet);
        if (dlg.getWindow() != null) {
            dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        }
        dlg.show();
    }

    /** Comparison metric row: label + "Local vs Ref" + semantic +/-% 8dp delta tag. */
    public static LinearLayout compareRow(
            Context ctx,
            String label,
            String localStr,
            String refStr,
            double deltaPct,
            boolean lowerIsBetter,
            boolean showDivider
    ) {
        LinearLayout wrap = new LinearLayout(ctx);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setMinimumHeight(dp(ctx, 56));
        wrap.setGravity(Gravity.CENTER_VERTICAL);
        wrap.setPadding(0, dp(ctx, AppSpacing.S12), 0, dp(ctx, AppSpacing.S12));

        LinearLayout top = new LinearLayout(ctx);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        LinearLayout left = new LinearLayout(ctx);
        left.setOrientation(LinearLayout.VERTICAL);
        left.addView(text(ctx, label, AppType.LABEL, AppType.W_MEDIUM, AppColors.ON_SURFACE, false));
        left.addView(text(ctx, localStr + "  vs  " + refStr, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));

        boolean better = lowerIsBetter ? (deltaPct <= 0.0) : (deltaPct >= 0.0);
        int fg = Math.abs(deltaPct) < 0.5 ? AppColors.ON_SURFACE_VARIANT : (better ? AppColors.SUCCESS : AppColors.WARNING);
        int bg = Math.abs(deltaPct) < 0.5 ? AppColors.SURFACE_HIGH : (better ? AppColors.SUCCESS_CONTAINER : AppColors.WARNING_CONTAINER);
        TextView delta = tag(ctx, String.format(Locale.US, "%s%.1f%%", deltaPct >= 0 ? "+" : "", deltaPct), fg, bg);

        top.addView(left, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        top.addView(delta);
        wrap.addView(top);

        if (showDivider) {
            View div = divider(ctx);
            LinearLayout.LayoutParams lpDiv = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(ctx, 1));
            lpDiv.setMargins(0, dp(ctx, AppSpacing.S12), 0, 0);
            wrap.addView(div, lpDiv);
        }
        return wrap;
    }

    /** Native crisp vector PocketRT Kangaroo brand mark inside a 28dp 8dp-rounded Light badge. */
    public static final class BrandLogoView extends View {
        private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path rawPath = new Path();
        private final Path drawPath = new Path();
        private final android.graphics.Matrix matrix = new android.graphics.Matrix();

        public BrandLogoView(Context ctx) {
            super(ctx);
            setBackground(box(ctx, AppColors.BG, AppColors.OUTLINE, AppRadius.TAG));
            paint.setStyle(Paint.Style.FILL);
            paint.setColor(AppColors.BRAND_MARK);

            rawPath.setFillType(Path.FillType.EVEN_ODD);
            // 1. Tail
            rawPath.moveTo(73.5f, 75.5f);
            rawPath.cubicTo(57.5f, 91.5f, 35.5f, 99.5f, 13.0f, 92.5f);
            rawPath.cubicTo(6.5f, 90.5f, 2.5f, 85.2f, 2.0f, 79.8f);
            rawPath.cubicTo(7.5f, 82.8f, 14.5f, 84.0f, 22.5f, 82.6f);
            rawPath.cubicTo(39.5f, 79.8f, 55.2f, 69.5f, 67.8f, 53.0f);
            rawPath.cubicTo(67.0f, 61.8f, 69.2f, 69.8f, 73.5f, 75.5f);
            rawPath.close();
            // 2. Body + ears + snout
            rawPath.moveTo(72.5f, 50.2f);
            rawPath.cubicTo(83.5f, 38.2f, 98.5f, 32.2f, 114.5f, 30.5f);
            rawPath.cubicTo(119.5f, 26.5f, 122.5f, 20.8f, 123.0f, 15.8f);
            rawPath.cubicTo(118.4f, 10.2f, 114.0f, 4.8f, 115.0f, 2.2f);
            rawPath.cubicTo(116.5f, 0.2f, 122.0f, 2.8f, 127.5f, 11.8f);
            rawPath.cubicTo(128.5f, 5.2f, 131.0f, 1.2f, 134.0f, 2.2f);
            rawPath.cubicTo(136.5f, 3.2f, 137.0f, 9.8f, 135.5f, 18.8f);
            rawPath.cubicTo(143.5f, 20.2f, 151.5f, 23.8f, 158.0f, 28.2f);
            rawPath.cubicTo(160.0f, 29.8f, 159.4f, 33.4f, 156.2f, 34.6f);
            rawPath.cubicTo(150.6f, 36.8f, 143.6f, 36.8f, 137.8f, 36.2f);
            rawPath.cubicTo(134.2f, 42.4f, 131.6f, 49.4f, 130.0f, 57.2f);
            rawPath.cubicTo(127.4f, 71.4f, 116.2f, 82.8f, 99.5f, 86.2f);
            rawPath.cubicTo(84.5f, 89.2f, 71.8f, 81.8f, 70.2f, 67.8f);
            rawPath.cubicTo(69.4f, 61.2f, 70.4f, 55.0f, 72.5f, 50.2f);
            rawPath.close();
            // Eye & pouch cutouts
            rawPath.addCircle(142.0f, 27.8f, 3.4f, Path.Direction.CW);
            rawPath.moveTo(120.8f, 57.4f);
            rawPath.cubicTo(116.0f, 69.0f, 106.2f, 76.4f, 93.0f, 78.4f);
            rawPath.cubicTo(96.8f, 75.5f, 108.4f, 71.2f, 117.0f, 57.0f);
            rawPath.cubicTo(118.2f, 55.0f, 121.4f, 55.6f, 120.8f, 57.4f);
            rawPath.close();
            // 3. Forepaw
            rawPath.moveTo(134.2f, 47.4f);
            rawPath.lineTo(146.2f, 51.4f);
            rawPath.cubicTo(148.8f, 52.2f, 149.4f, 54.6f, 148.0f, 56.8f);
            rawPath.lineTo(143.2f, 63.4f);
            rawPath.cubicTo(142.0f, 65.0f, 139.4f, 64.2f, 139.8f, 62.0f);
            rawPath.lineTo(141.6f, 56.2f);
            rawPath.lineTo(132.6f, 54.4f);
            rawPath.close();
            // 4. Hind leg
            rawPath.moveTo(94.0f, 91.8f);
            rawPath.cubicTo(103.0f, 90.2f, 110.5f, 93.8f, 107.6f, 98.8f);
            rawPath.lineTo(95.8f, 108.4f);
            rawPath.lineTo(124.2f, 109.2f);
            rawPath.cubicTo(127.6f, 109.3f, 128.0f, 113.6f, 124.0f, 114.2f);
            rawPath.lineTo(83.2f, 114.2f);
            rawPath.cubicTo(77.2f, 114.2f, 74.8f, 109.2f, 78.8f, 104.6f);
            rawPath.lineTo(91.6f, 92.6f);
            rawPath.cubicTo(92.3f, 92.0f, 93.2f, 91.9f, 94.0f, 91.8f);
            rawPath.close();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float w = getWidth();
            float h = getHeight();
            if (w <= 0 || h <= 0) return;
            float scale = (Math.min(w, h) * 0.78f) / 157.4f;
            matrix.reset();
            matrix.postScale(scale, scale);
            matrix.postTranslate(w * 0.50f - 80.7f * scale, h * 0.51f - 57.85f * scale);
            rawPath.transform(matrix, drawPath);
            drawPath.setFillType(Path.FillType.EVEN_ODD);
            canvas.drawPath(drawPath, paint);
        }
    }

    /** Crisp 24dp 1.5dp-stroke linear navigation icons (0=Performance, 1=Chat, 2=Extract). */
    public static final class NavIconView extends View {
        private final int kind;
        private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path path = new Path();

        public NavIconView(Context ctx, int kind) {
            super(ctx);
            this.kind = kind;
            p.setStyle(Paint.Style.STROKE);
            p.setStrokeWidth(dp(ctx, 2) * 0.8f);
            p.setStrokeCap(Paint.Cap.ROUND);
            p.setStrokeJoin(Paint.Join.ROUND);
            p.setColor(AppColors.ON_SURFACE_VARIANT);
        }

        public void setTintColor(int color) {
            p.setColor(color);
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float w = getWidth(), h = getHeight();
            if (w <= 0 || h <= 0) return;
            float s = Math.min(w, h) / 24.0f;
            float ox = (w - 24f * s) * 0.5f;
            float oy = (h - 24f * s) * 0.5f;
            path.reset();
            if (kind == 0) {
                // Performance gauge / pulse waveform
                path.moveTo(ox + 3f * s, oy + 13f * s);
                path.lineTo(ox + 7f * s, oy + 13f * s);
                path.lineTo(ox + 10f * s, oy + 5.5f * s);
                path.lineTo(ox + 14f * s, oy + 18.5f * s);
                path.lineTo(ox + 17f * s, oy + 13f * s);
                path.lineTo(ox + 21f * s, oy + 13f * s);
                canvas.drawPath(path, p);
            } else if (kind == 1) {
                // Conversational chat bubble with 2 subtle message lines
                android.graphics.RectF r = new android.graphics.RectF(ox + 3.5f * s, oy + 4.5f * s, ox + 20.5f * s, oy + 16.5f * s);
                path.moveTo(ox + 6.5f * s, oy + 16.5f * s);
                path.lineTo(ox + 4.5f * s, oy + 20.0f * s);
                path.lineTo(ox + 10.5f * s, oy + 16.5f * s);
                canvas.drawRoundRect(r, 3.5f * s, 3.5f * s, p);
                canvas.drawPath(path, p);
                canvas.drawLine(ox + 7.5f * s, oy + 9.2f * s, ox + 16.5f * s, oy + 9.2f * s, p);
                canvas.drawLine(ox + 7.5f * s, oy + 12.6f * s, ox + 13.5f * s, oy + 12.6f * s, p);
            } else if (kind == 3) {
                // Tavern open story book / theater crest
                path.moveTo(ox + 12f * s, oy + 5.5f * s);
                path.lineTo(ox + 12f * s, oy + 19.0f * s);
                path.moveTo(ox + 12f * s, oy + 5.5f * s);
                path.cubicTo(ox + 9f * s, oy + 4.2f * s, ox + 5.5f * s, oy + 4.5f * s, ox + 3.5f * s, oy + 5.8f * s);
                path.lineTo(ox + 3.5f * s, oy + 18.2f * s);
                path.cubicTo(ox + 5.5f * s, oy + 17.0f * s, ox + 9f * s, oy + 17.0f * s, ox + 12f * s, oy + 19.0f * s);
                path.moveTo(ox + 12f * s, oy + 5.5f * s);
                path.cubicTo(ox + 15f * s, oy + 4.2f * s, ox + 18.5f * s, oy + 4.5f * s, ox + 20.5f * s, oy + 5.8f * s);
                path.lineTo(ox + 20.5f * s, oy + 18.2f * s);
                path.cubicTo(ox + 18.5f * s, oy + 17.0f * s, ox + 15f * s, oy + 17.0f * s, ox + 12f * s, oy + 19.0f * s);
                canvas.drawPath(path, p);
            } else {
                // Structured extraction document
                android.graphics.RectF r = new android.graphics.RectF(ox + 5f * s, oy + 3.5f * s, ox + 19f * s, oy + 20.5f * s);
                canvas.drawRoundRect(r, 2.5f * s, 2.5f * s, p);
                canvas.drawLine(ox + 8.5f * s, oy + 8.5f * s, ox + 15.5f * s, oy + 8.5f * s, p);
                canvas.drawLine(ox + 8.5f * s, oy + 12.0f * s, ox + 15.5f * s, oy + 12.0f * s, p);
                canvas.drawLine(ox + 8.5f * s, oy + 15.5f * s, ox + 12.5f * s, oy + 15.5f * s, p);
            }
        }
    }

    /**
     * Minimalist Vico-Spec Single/Dual-Series Curve Chart (Sparkline & Context Scaling Sweep):
     *  - Solid 2dp PRIMARY curve + 20%->0% vertical gradient for local device
     *  - Optional dashed 1.5dp CHART_SECONDARY overlay curve for imported reference device
     *  - Optional discrete point nodes + custom X-axis labels (12sp ON_SURFACE_VARIANT)
     *  - 3 subtle dashed horizontal guides (8% white)
     */
    public static final class SparklineView extends View {
        private double[] values = new double[0];
        private double[] refValues = new double[0];
        private String[] xLabels = null;
        private boolean showDots = false;
        private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint refPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint dotPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint areaPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint gridPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint labelPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path linePath = new Path();
        private final Path refPath = new Path();
        private final Path areaPath = new Path();

        public SparklineView(Context ctx) {
            super(ctx);
            linePaint.setStyle(Paint.Style.STROKE);
            linePaint.setStrokeWidth(dp(ctx, 2));
            linePaint.setStrokeCap(Paint.Cap.ROUND);
            linePaint.setStrokeJoin(Paint.Join.ROUND);
            linePaint.setColor(AppColors.PRIMARY);

            refPaint.setStyle(Paint.Style.STROKE);
            refPaint.setStrokeWidth(dp(ctx, 2));
            refPaint.setStrokeCap(Paint.Cap.ROUND);
            refPaint.setColor(AppColors.CHART_SECONDARY);
            refPaint.setPathEffect(new DashPathEffect(new float[]{dp(ctx, 8), dp(ctx, 4)}, 0));

            dotPaint.setStyle(Paint.Style.FILL);
            dotPaint.setColor(AppColors.PRIMARY);

            areaPaint.setStyle(Paint.Style.FILL);

            gridPaint.setStyle(Paint.Style.STROKE);
            gridPaint.setStrokeWidth(dp(ctx, 1));
            gridPaint.setColor(AppColors.OUTLINE);
            gridPaint.setPathEffect(new DashPathEffect(new float[]{dp(ctx, 4), dp(ctx, 4)}, 0));

            labelPaint.setColor(AppColors.ON_SURFACE_VARIANT);
            labelPaint.setTextSize(TypedValue.applyDimension(
                    TypedValue.COMPLEX_UNIT_SP, AppType.CAPTION, ctx.getResources().getDisplayMetrics()));
            labelPaint.setTypeface(font(AppType.W_REGULAR));
            labelPaint.setFontFeatureSettings("tnum");
        }

        public void setSeries(double[] series) {
            setDualSeries(series, null, null, false);
        }

        public void setDualSeries(double[] primary, double[] ref, String[] labels, boolean dots) {
            this.values = (primary != null) ? primary : new double[0];
            this.refValues = (ref != null) ? ref : new double[0];
            this.xLabels = labels;
            this.showDots = dots;
            invalidate();
        }

        private void buildSmoothPath(Path path, Path optArea, double[] pts, float w, float padTop, float chartH, double lo, double span) {
            path.reset();
            if (optArea != null) optArea.reset();
            final int n = pts.length;
            for (int i = 0; i < n; ++i) {
                float x = (n > 1) ? (w * i) / (n - 1) : (w * 0.5f);
                float norm = (float) ((pts[i] - lo) / span);
                float y = padTop + chartH * (1.0f - Math.max(0f, Math.min(1f, norm)));
                if (i == 0) {
                    path.moveTo(x, y);
                    if (optArea != null) {
                        optArea.moveTo(x, padTop + chartH);
                        optArea.lineTo(x, y);
                    }
                } else {
                    float prevX = (w * (i - 1)) / (n - 1);
                    float prevNorm = (float) ((pts[i - 1] - lo) / span);
                    float prevY = padTop + chartH * (1.0f - Math.max(0f, Math.min(1f, prevNorm)));
                    float midX = (prevX + x) * 0.5f;
                    path.cubicTo(midX, prevY, midX, y, x, y);
                    if (optArea != null) optArea.cubicTo(midX, prevY, midX, y, x, y);
                }
            }
            if (optArea != null) {
                optArea.lineTo(w, padTop + chartH);
                optArea.close();
            }
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            if (values.length < 2) return;

            final float w = getWidth();
            final float h = getHeight();
            final float padTop = dp(getContext(), AppSpacing.S8);
            final float padBot = dp(getContext(), AppSpacing.S24);
            final float chartH = Math.max(1f, h - padTop - padBot);

            for (int g = 0; g < 3; ++g) {
                float gy = padTop + chartH * (g / 2.0f);
                canvas.drawLine(0f, gy, w, gy, gridPaint);
            }

            double minV = values[0], maxV = values[0];
            for (double v : values) { if (v < minV) minV = v; if (v > maxV) maxV = v; }
            for (double v : refValues) { if (v < minV) minV = v; if (v > maxV) maxV = v; }
            double lo = Math.max(0.0, minV * 0.82);
            double hi = Math.max(lo + 1.0, maxV * 1.10);
            double span = hi - lo;

            if (refValues.length >= 2) {
                buildSmoothPath(refPath, null, refValues, w, padTop, chartH, lo, span);
                canvas.drawPath(refPath, refPaint);
            }

            buildSmoothPath(linePath, areaPath, values, w, padTop, chartH, lo, span);
            areaPaint.setShader(new LinearGradient(
                    0f, padTop, 0f, padTop + chartH,
                    AppColors.PRIMARY_AREA_TOP, AppColors.PRIMARY_AREA_BOT, Shader.TileMode.CLAMP));
            canvas.drawPath(areaPath, areaPaint);
            canvas.drawPath(linePath, linePaint);

            if (showDots) {
                float r = dp(getContext(), AppSpacing.S4) * 0.75f;
                for (int i = 0; i < values.length; ++i) {
                    float x = (w * i) / (values.length - 1);
                    float norm = (float) ((values[i] - lo) / span);
                    float y = padTop + chartH * (1.0f - Math.max(0f, Math.min(1f, norm)));
                    canvas.drawCircle(x, y, r, dotPaint);
                }
            }

            float textY = h - dp(getContext(), AppSpacing.S4);
            if (xLabels != null && xLabels.length == values.length) {
                for (int i = 0; i < xLabels.length; ++i) {
                    float x = (w * i) / (xLabels.length - 1);
                    if (i == 0) labelPaint.setTextAlign(Paint.Align.LEFT);
                    else if (i == xLabels.length - 1) labelPaint.setTextAlign(Paint.Align.RIGHT);
                    else labelPaint.setTextAlign(Paint.Align.CENTER);
                    canvas.drawText(xLabels[i], x, textY, labelPaint);
                }
            } else {
                final int n = values.length;
                labelPaint.setTextAlign(Paint.Align.LEFT);
                canvas.drawText("tok 1", 0f, textY, labelPaint);
                labelPaint.setTextAlign(Paint.Align.CENTER);
                canvas.drawText("tok " + (n / 2 + 1), w * 0.5f, textY, labelPaint);
                labelPaint.setTextAlign(Paint.Align.RIGHT);
                canvas.drawText("tok " + n, w, textY, labelPaint);
            }
        }
    }
}
