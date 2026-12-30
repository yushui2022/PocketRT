package org.pocketrt.showcase;

import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * PocketRT Enterprise Design System Tokens & Primitives (Zero External Deps).
 *
 * Enforces the 10 visual rules:
 *  - Semantic color tokens only (no raw hex in feature screens; brand primary <= 10% area)
 *  - Strict 4dp spacing grid (4 / 8 / 12 / 16 / 24 / 32)
 *  - Strict radii: Tag 8dp, Control 12dp, Card 16dp (ZERO capsules/pills)
 *  - Weights strictly 400 / 500 / 600 + tabular numerals ("tnum") on all metrics
 *  - Flat surface layering with 1dp outline (no shadows, no nested cards)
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
        public static final int ON_PRIMARY         = Color.parseColor("#FFFFFF");
        public static final int PRIMARY_CONTAINER  = Color.parseColor("#1A2A42");
        public static final int SUCCESS            = Color.parseColor("#22C55E");
        public static final int WARNING            = Color.parseColor("#F59E0B");
        public static final int ERROR              = Color.parseColor("#EF4444");
        public static final int ERROR_CONTAINER    = Color.parseColor("#32181B");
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

    public static TextView text(Context ctx, String str, float sp, int weight, int color, boolean tabular) {
        TextView tv = new TextView(ctx);
        tv.setText(str);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        tv.setTextColor(color);
        tv.setTypeface(font(weight));
        if (tabular) {
            tv.setFontFeatureSettings("tnum");
        }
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
        return b;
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
}
