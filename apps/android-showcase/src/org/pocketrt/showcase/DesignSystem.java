package org.pocketrt.showcase;

import android.app.Dialog;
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
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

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

    // ── Semantic Color Tokens (Dark Neutral Scale — never pure #000000) ──
    public static final class AppColors {
        public static final int BG                 = Color.parseColor("#0E1116");
        public static final int SURFACE            = Color.parseColor("#161B22");
        public static final int SURFACE_HIGH       = Color.parseColor("#1F2630");
        public static final int OUTLINE            = Color.parseColor("#14FFFFFF"); // 8% hairline
        public static final int OUTLINE_STRONG     = Color.parseColor("#24FFFFFF"); // 14% active control
        public static final int ON_SURFACE         = Color.parseColor("#F0F3F8");
        public static final int ON_SURFACE_VARIANT = Color.parseColor("#9BA3B0");
        public static final int PRIMARY            = Color.parseColor("#3B82F6");
        public static final int PRIMARY_AREA_TOP   = Color.parseColor("#333B82F6"); // 20% primary
        public static final int PRIMARY_AREA_BOT   = Color.parseColor("#003B82F6"); // 0% primary
        public static final int ON_PRIMARY         = Color.parseColor("#FFFFFF");
        public static final int PRIMARY_CONTAINER  = Color.parseColor("#1A2A42");
        public static final int SUCCESS            = Color.parseColor("#22C55E");
        public static final int SUCCESS_CONTAINER  = Color.parseColor("#12281D");
        public static final int WARNING            = Color.parseColor("#F59E0B");
        public static final int WARNING_CONTAINER  = Color.parseColor("#2B2112");
        public static final int ERROR              = Color.parseColor("#EF4444");
        public static final int ERROR_CONTAINER    = Color.parseColor("#32181B");
        public static final int CHART_SECONDARY    = Color.parseColor("#64748B");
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
                b.setBackground(box(ctx, AppColors.TRANSPARENT, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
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
        b.setBackground(box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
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

    /** Dark enterprise selection dialog (24dp radius, 56dp rows, 1dp hairline dividers). */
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
                row.setBackground(box(ctx, AppColors.SURFACE_HIGH, 0, AppRadius.CONTROL));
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
        group.setBackground(box(ctx, AppColors.BG, AppColors.OUTLINE, AppRadius.TAG));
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
                btns[i].setBackground(box(ctx, sel ? AppColors.SURFACE_HIGH : AppColors.TRANSPARENT,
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

    /**
     * Minimalist Vico-Spec Per-Token Throughput Sparkline:
     *  - 2dp anti-aliased rounded stroke in PRIMARY
     *  - Vertical gradient area fill (PRIMARY 20% -> 0%)
     *  - 3 subtle dashed horizontal guides (8% white)
     *  - X-axis labels only (12sp ON_SURFACE_VARIANT)
     */
    public static final class SparklineView extends View {
        private double[] values = new double[0];
        private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint areaPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint gridPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint labelPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path linePath = new Path();
        private final Path areaPath = new Path();

        public SparklineView(Context ctx) {
            super(ctx);
            linePaint.setStyle(Paint.Style.STROKE);
            linePaint.setStrokeWidth(dp(ctx, 2));
            linePaint.setStrokeCap(Paint.Cap.ROUND);
            linePaint.setStrokeJoin(Paint.Join.ROUND);
            linePaint.setColor(AppColors.PRIMARY);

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
            this.values = (series != null) ? series : new double[0];
            invalidate();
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

            // 3 ultra-subtle 8% horizontal dashed reference guides
            for (int g = 0; g < 3; ++g) {
                float gy = padTop + chartH * (g / 2.0f);
                canvas.drawLine(0f, gy, w, gy, gridPaint);
            }

            double minV = values[0], maxV = values[0];
            for (double v : values) {
                if (v < minV) minV = v;
                if (v > maxV) maxV = v;
            }
            double lo = Math.max(0.0, minV * 0.85);
            double hi = Math.max(lo + 1.0, maxV * 1.08);
            double span = hi - lo;

            linePath.reset();
            areaPath.reset();
            final int n = values.length;
            for (int i = 0; i < n; ++i) {
                float x = (w * i) / (n - 1);
                float norm = (float) ((values[i] - lo) / span);
                float y = padTop + chartH * (1.0f - Math.max(0f, Math.min(1f, norm)));
                if (i == 0) {
                    linePath.moveTo(x, y);
                    areaPath.moveTo(x, padTop + chartH);
                    areaPath.lineTo(x, y);
                } else {
                    float prevX = (w * (i - 1)) / (n - 1);
                    float prevNorm = (float) ((values[i - 1] - lo) / span);
                    float prevY = padTop + chartH * (1.0f - Math.max(0f, Math.min(1f, prevNorm)));
                    float midX = (prevX + x) * 0.5f;
                    linePath.cubicTo(midX, prevY, midX, y, x, y);
                    areaPath.cubicTo(midX, prevY, midX, y, x, y);
                }
            }
            areaPath.lineTo(w, padTop + chartH);
            areaPath.close();

            areaPaint.setShader(new LinearGradient(
                    0f, padTop, 0f, padTop + chartH,
                    AppColors.PRIMARY_AREA_TOP, AppColors.PRIMARY_AREA_BOT, Shader.TileMode.CLAMP));
            canvas.drawPath(areaPath, areaPaint);
            canvas.drawPath(linePath, linePaint);

            // X-axis labels only (12sp ON_SURFACE_VARIANT)
            float textY = h - dp(getContext(), AppSpacing.S4);
            labelPaint.setTextAlign(Paint.Align.LEFT);
            canvas.drawText("tok 1", 0f, textY, labelPaint);
            labelPaint.setTextAlign(Paint.Align.CENTER);
            canvas.drawText("tok " + (n / 2 + 1), w * 0.5f, textY, labelPaint);
            labelPaint.setTextAlign(Paint.Align.RIGHT);
            canvas.drawText("tok " + n, w, textY, labelPaint);
        }
    }
}
