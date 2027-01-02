package org.pocketrt.showcase;

import android.app.Dialog;
import android.content.Context;
import android.content.Intent;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONObject;
import org.pocketrt.showcase.DesignSystem.AppColors;
import org.pocketrt.showcase.DesignSystem.AppRadius;
import org.pocketrt.showcase.DesignSystem.AppSpacing;
import org.pocketrt.showcase.DesignSystem.AppType;
import org.pocketrt.showcase.DesignSystem.ButtonVariant;

import java.util.Iterator;
import java.util.Locale;
import java.util.UUID;

/**
 * Modular Enterprise Light UI Builders for PocketRT Android On-Device Tavern (SillyTavern V2)
 * and Doubao-style Structured Skill Cards (Offline Function Calling & Jump-Ahead Receipt Cards).
 */
public final class TavernPanelBuilder {

    public interface HostCallbacks {
        void onStartRoleplay(TavernStore.CharacterCard card);
        void onRequestImportCardFile();
        void onCardsUpdated();
    }

    public interface TextCommitCallback {
        void onCommit(String updatedText);
    }

    private TavernPanelBuilder() {}

    private static int dp(Context ctx, int v) {
        return DesignSystem.dp(ctx, v);
    }

    public static void populateTavernTab(
            Context ctx,
            LinearLayout container,
            TavernStore tavern,
            HostCallbacks cb
    ) {
        container.removeAllViews();

        // 1. Tavern Hero & Controls Card
        LinearLayout hero = DesignSystem.card(ctx);
        LinearLayout titleRow = new LinearLayout(ctx);
        titleRow.setOrientation(LinearLayout.HORIZONTAL);
        titleRow.setGravity(Gravity.CENTER_VERTICAL);
        titleRow.addView(DesignSystem.text(ctx, "端侧离线酒馆", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        TextView v2Tag = DesignSystem.tag(ctx, "SillyTavern V2", AppColors.PRIMARY, AppColors.PRIMARY_CONTAINER);
        LinearLayout.LayoutParams lpTag = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpTag.setMargins(dp(ctx, AppSpacing.S8), 0, 0, 0);
        titleRow.addView(v2Tag, lpTag);
        hero.addView(titleRow);

        TextView sub = DesignSystem.text(ctx,
                "支持直读 V2 .png / .json 角色卡、关键词世界书动态注入、多开场白切换与重Roll多分支，人设常驻 KV 缓存零遗忘。",
                AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false);
        sub.setLineSpacing(0f, 1.25f);
        sub.setPadding(0, dp(ctx, AppSpacing.S8), 0, dp(ctx, AppSpacing.S12));
        hero.addView(sub);
        hero.addView(DesignSystem.divider(ctx));

        LinearLayout actRow = new LinearLayout(ctx);
        actRow.setOrientation(LinearLayout.HORIZONTAL);
        actRow.setGravity(Gravity.CENTER_VERTICAL);
        actRow.setPadding(0, dp(ctx, AppSpacing.S12), 0, 0);

        Button btnPersona = DesignSystem.button(ctx, "身份：" + tavern.getUserName(), ButtonVariant.OUTLINED);
        btnPersona.setOnClickListener(v -> showPersonaDialog(ctx, tavern, () -> populateTavernTab(ctx, container, tavern, cb)));

        Button btnImport = DesignSystem.button(ctx, "导入 PNG/JSON", ButtonVariant.TONAL);
        btnImport.setTextColor(AppColors.PRIMARY);
        btnImport.setOnClickListener(v -> cb.onRequestImportCardFile());

        Button btnCreate = DesignSystem.button(ctx, "+ 新建", ButtonVariant.FILLED);
        btnCreate.setOnClickListener(v -> {
            TavernStore.CharacterCard fresh = new TavernStore.CharacterCard();
            fresh.id = UUID.randomUUID().toString();
            fresh.name = "新角色";
            fresh.tagline = "自定义角色卡";
            fresh.monogram = "角色";
            fresh.description = "{{char}} 的身份背景设定...";
            fresh.personality = "冷静、鲜活";
            fresh.scenario = "{{char}} 与 {{user}} 初次相遇。";
            fresh.firstMessage = "*{{char}} 看向走近的 {{user}}。*\n\n「你好，{{user}}。」";
            fresh.tags.add("自定义");
            showCardEditorDialog(ctx, tavern, fresh, true, () -> {
                populateTavernTab(ctx, container, tavern, cb);
                cb.onCardsUpdated();
            });
        });

        LinearLayout.LayoutParams lpP = new LinearLayout.LayoutParams(0, dp(ctx, 40), 1f);
        lpP.setMargins(0, 0, dp(ctx, AppSpacing.S8), 0);
        LinearLayout.LayoutParams lpI = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 40));
        lpI.setMargins(0, 0, dp(ctx, AppSpacing.S8), 0);
        actRow.addView(btnPersona, lpP);
        actRow.addView(btnImport, lpI);
        actRow.addView(btnCreate, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 40)));
        hero.addView(actRow);

        if (tavern.getLastImportStatus() != null && !tavern.getLastImportStatus().isEmpty()) {
            TextView tvImp = DesignSystem.text(ctx, tavern.getLastImportStatus(), AppType.CAPTION, AppType.W_MEDIUM, AppColors.SUCCESS, false);
            tvImp.setPadding(0, dp(ctx, AppSpacing.S8), 0, 0);
            hero.addView(tvImp);
        }

        LinearLayout.LayoutParams lpCard = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lpCard.setMargins(0, 0, 0, dp(ctx, AppSpacing.S16));
        container.addView(hero, lpCard);

        // 2. Character Cards Gallery
        String activeId = tavern.getActiveCardId();
        for (TavernStore.CharacterCard card : tavern.getCards()) {
            LinearLayout item = DesignSystem.card(ctx);
            boolean isAct = (activeId != null && activeId.equals(card.id));

            LinearLayout hdr = new LinearLayout(ctx);
            hdr.setOrientation(LinearLayout.HORIZONTAL);
            hdr.setGravity(Gravity.CENTER_VERTICAL);

            TextView avatar = DesignSystem.text(ctx, card.monogram != null ? card.monogram : "角色",
                    AppType.BODY, AppType.W_SEMIBOLD, AppColors.PRIMARY, false);
            avatar.setGravity(Gravity.CENTER);
            avatar.setBackground(DesignSystem.box(ctx, AppColors.PRIMARY_CONTAINER, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
            LinearLayout.LayoutParams lpAv = new LinearLayout.LayoutParams(dp(ctx, 44), dp(ctx, 44));
            lpAv.setMargins(0, 0, dp(ctx, AppSpacing.S12), 0);
            hdr.addView(avatar, lpAv);

            LinearLayout meta = new LinearLayout(ctx);
            meta.setOrientation(LinearLayout.VERTICAL);
            LinearLayout nameRow = new LinearLayout(ctx);
            nameRow.setOrientation(LinearLayout.HORIZONTAL);
            nameRow.setGravity(Gravity.CENTER_VERTICAL);
            nameRow.addView(DesignSystem.text(ctx, card.name, AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
            if (isAct) {
                TextView actTag = DesignSystem.tag(ctx, "演绎中", AppColors.SUCCESS, AppColors.SUCCESS_CONTAINER);
                LinearLayout.LayoutParams lpAt = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                lpAt.setMargins(dp(ctx, AppSpacing.S8), 0, 0, 0);
                nameRow.addView(actTag, lpAt);
            }
            meta.addView(nameRow);
            meta.addView(DesignSystem.text(ctx, card.tagline != null ? card.tagline : "",
                    AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false));
            hdr.addView(meta, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            item.addView(hdr);

            TextView desc = DesignSystem.text(ctx,
                    TavernStore.expandMacros(card.description, card.name, tavern.getUserName()),
                    AppType.BODY, AppType.W_REGULAR, AppColors.ON_SURFACE, false);
            desc.setMaxLines(3);
            desc.setLineSpacing(0f, 1.25f);
            desc.setPadding(0, dp(ctx, AppSpacing.S12), 0, dp(ctx, AppSpacing.S12));
            item.addView(desc);

            LinearLayout badgeRow = new LinearLayout(ctx);
            badgeRow.setOrientation(LinearLayout.HORIZONTAL);
            badgeRow.setPadding(0, 0, 0, dp(ctx, AppSpacing.S12));
            TextView b1 = DesignSystem.tag(ctx, "开场白 " + card.allGreetings().size() + " 段", AppColors.ON_SURFACE_VARIANT, AppColors.SURFACE_HIGH);
            TextView b2 = DesignSystem.tag(ctx, "世界书 " + card.lorebook.size() + " 条",
                    card.lorebook.isEmpty() ? AppColors.ON_SURFACE_VARIANT : AppColors.PRIMARY,
                    card.lorebook.isEmpty() ? AppColors.SURFACE_HIGH : AppColors.PRIMARY_CONTAINER);
            LinearLayout.LayoutParams lpB1 = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lpB1.setMargins(0, 0, dp(ctx, AppSpacing.S8), 0);
            badgeRow.addView(b1, lpB1);
            badgeRow.addView(b2);
            item.addView(badgeRow);

            item.addView(DesignSystem.divider(ctx));

            LinearLayout btns = new LinearLayout(ctx);
            btns.setOrientation(LinearLayout.HORIZONTAL);
            btns.setPadding(0, dp(ctx, AppSpacing.S12), 0, 0);

            Button btnPlay = DesignSystem.button(ctx, "开始演绎", ButtonVariant.FILLED);
            btnPlay.setOnClickListener(v -> cb.onStartRoleplay(card));

            Button btnEdit = DesignSystem.button(ctx, "编辑/世界书", ButtonVariant.OUTLINED);
            btnEdit.setOnClickListener(v -> showCardEditorDialog(ctx, tavern, card, false, () -> {
                populateTavernTab(ctx, container, tavern, cb);
                cb.onCardsUpdated();
            }));

            Button btnExp = DesignSystem.button(ctx, "导出V2", ButtonVariant.TONAL);
            btnExp.setOnClickListener(v -> {
                String json = tavern.exportCardV2Json(card);
                Intent send = new Intent(Intent.ACTION_SEND);
                send.setType("application/json");
                send.putExtra(Intent.EXTRA_TEXT, json);
                ctx.startActivity(Intent.createChooser(send, "导出 " + card.name + " V2 JSON"));
            });

            LinearLayout.LayoutParams lpPlay = new LinearLayout.LayoutParams(0, dp(ctx, 42), 1f);
            lpPlay.setMargins(0, 0, dp(ctx, AppSpacing.S8), 0);
            LinearLayout.LayoutParams lpEd = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 42));
            lpEd.setMargins(0, 0, dp(ctx, AppSpacing.S8), 0);
            btns.addView(btnPlay, lpPlay);
            btns.addView(btnEdit, lpEd);
            btns.addView(btnExp, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 42)));
            item.addView(btns);

            LinearLayout.LayoutParams lpItem = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lpItem.setMargins(0, 0, 0, dp(ctx, AppSpacing.S16));
            container.addView(item, lpItem);
        }
    }

    public static View buildStructuredSkillCard(
            Context ctx,
            String kind,
            String rawJson,
            int jumpAheadTokens,
            int forwardSteps
    ) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(DesignSystem.box(ctx, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        int p = dp(ctx, AppSpacing.S12);
        box.setPadding(p, p, p, p);

        LinearLayout hdr = new LinearLayout(ctx);
        hdr.setOrientation(LinearLayout.HORIZONTAL);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        boolean isTool = "tool".equals(kind);
        hdr.addView(DesignSystem.text(ctx,
                isTool ? "⚡ 离线指令路由卡 (Function Calling)" : "🧾 强约束票据提取卡 (Jump-Ahead FSM)",
                AppType.LABEL, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        if (jumpAheadTokens > 0) {
            hdr.addView(DesignSystem.tag(ctx, "跳步 +" + jumpAheadTokens + " tok", AppColors.SUCCESS, AppColors.SUCCESS_CONTAINER));
        }
        box.addView(hdr);

        View div = DesignSystem.divider(ctx);
        LinearLayout.LayoutParams lpDiv = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(ctx, 1));
        lpDiv.setMargins(0, dp(ctx, AppSpacing.S8), 0, dp(ctx, AppSpacing.S8));
        box.addView(div, lpDiv);

        try {
            JSONObject obj = new JSONObject(rawJson != null ? rawJson : "{}");
            if (isTool) {
                String toolName = obj.optString("tool", obj.optString("name", "offline_action"));
                box.addView(kvRow(ctx, "调用函数", toolName, AppColors.PRIMARY, true));
                JSONObject args = obj.optJSONObject("arguments");
                if (args != null) {
                    Iterator<String> it = args.keys();
                    while (it.hasNext()) {
                        String k = it.next();
                        box.addView(kvRow(ctx, k, String.valueOf(args.opt(k)), AppColors.ON_SURFACE, false));
                    }
                }
            } else {
                String merchant = obj.optString("merchant", "未知商户");
                String category = obj.optString("category", "消费");
                String currency = obj.optString("currency", "CNY");
                double total = obj.optDouble("total", 0.0);
                String summary = obj.optString("summary", "");
                LinearLayout row = new LinearLayout(ctx);
                row.setOrientation(LinearLayout.HORIZONTAL);
                row.setGravity(Gravity.CENTER_VERTICAL);
                LinearLayout left = new LinearLayout(ctx);
                left.setOrientation(LinearLayout.VERTICAL);
                left.addView(DesignSystem.text(ctx, merchant, AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
                left.addView(DesignSystem.text(ctx, summary.isEmpty() ? category : (category + " · " + summary),
                        AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false));
                row.addView(left, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
                row.addView(DesignSystem.text(ctx, String.format(Locale.US, "%s %.2f", currency, total),
                        AppType.TITLE, AppType.W_SEMIBOLD, AppColors.PRIMARY, true));
                box.addView(row);
            }
        } catch (Throwable t) {
            TextView raw = DesignSystem.text(ctx, rawJson != null ? rawJson : "", AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE, true);
            raw.setTypeface(Typeface.MONOSPACE);
            box.addView(raw);
        }

        LinearLayout foot = new LinearLayout(ctx);
        foot.setOrientation(LinearLayout.HORIZONTAL);
        foot.setGravity(Gravity.CENTER_VERTICAL);
        foot.setPadding(0, dp(ctx, AppSpacing.S8), 0, 0);

        final Button btnExec = DesignSystem.button(ctx, isTool ? "确认执行指令" : "记入本地账本", ButtonVariant.TONAL);
        btnExec.setTextColor(AppColors.PRIMARY);
        btnExec.setOnClickListener(v -> {
            btnExec.setText("✓ 已在本地确认执行");
            btnExec.setTextColor(AppColors.SUCCESS);
            btnExec.setBackground(DesignSystem.box(ctx, AppColors.SUCCESS_CONTAINER, AppColors.OUTLINE, AppRadius.TAG));
        });
        foot.addView(btnExec, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(ctx, 34)));
        foot.addView(new View(ctx), new LinearLayout.LayoutParams(0, 1, 1f));
        if (forwardSteps > 0) {
            foot.addView(DesignSystem.text(ctx, "仅 " + forwardSteps + " 步前向算子",
                    AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, true));
        }
        box.addView(foot);
        return box;
    }

    private static View kvRow(Context ctx, String k, String v, int valColor, boolean mono) {
        LinearLayout r = new LinearLayout(ctx);
        r.setOrientation(LinearLayout.HORIZONTAL);
        r.setPadding(0, dp(ctx, 2), 0, dp(ctx, 2));
        r.addView(DesignSystem.text(ctx, k, AppType.CAPTION, AppType.W_REGULAR, AppColors.ON_SURFACE_VARIANT, false),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView tv = DesignSystem.text(ctx, v, AppType.LABEL, mono ? AppType.W_SEMIBOLD : AppType.W_MEDIUM, valColor, true);
        if (mono) tv.setTypeface(Typeface.MONOSPACE);
        r.addView(tv);
        return r;
    }

    public static void showPersonaDialog(Context ctx, TavernStore tavern, Runnable onSaved) {
        Dialog dlg = new Dialog(ctx);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);
        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(DesignSystem.box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        int p = dp(ctx, AppSpacing.S16);
        sheet.setPadding(p, dp(ctx, AppSpacing.S24), p, p);

        sheet.addView(DesignSystem.text(ctx, "玩家身份设定 ({{user}})", AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        EditText etName = makeField(ctx, tavern.getUserName(), "玩家名字（如：旅人）", 1, 1);
        EditText etBio = makeField(ctx, tavern.getUserBio(), "玩家身份简介与性格背景...", 2, 4);
        LinearLayout.LayoutParams lpF = new LinearLayout.LayoutParams(dp(ctx, 304), ViewGroup.LayoutParams.WRAP_CONTENT);
        lpF.setMargins(0, dp(ctx, AppSpacing.S12), 0, 0);
        sheet.addView(etName, lpF);
        sheet.addView(etBio, lpF);

        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.END);
        row.setPadding(0, dp(ctx, AppSpacing.S16), 0, 0);
        Button bCancel = DesignSystem.button(ctx, "取消", ButtonVariant.TEXT);
        bCancel.setOnClickListener(v -> dlg.dismiss());
        Button bSave = DesignSystem.button(ctx, "保存", ButtonVariant.FILLED);
        bSave.setOnClickListener(v -> {
            tavern.savePersona(etName.getText().toString(), etBio.getText().toString());
            dlg.dismiss();
            if (onSaved != null) onSaved.run();
        });
        row.addView(bCancel);
        row.addView(bSave);
        sheet.addView(row);
        dlg.setContentView(sheet);
        if (dlg.getWindow() != null) dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        dlg.show();
    }

    public static void showTextEditDialog(Context ctx, String title, String initial, String hint, TextCommitCallback cb) {
        Dialog dlg = new Dialog(ctx);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);
        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(DesignSystem.box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        int p = dp(ctx, AppSpacing.S16);
        sheet.setPadding(p, dp(ctx, AppSpacing.S24), p, p);

        sheet.addView(DesignSystem.text(ctx, title, AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));
        final EditText et = makeField(ctx, initial, hint, 3, 8);
        LinearLayout.LayoutParams lpF = new LinearLayout.LayoutParams(dp(ctx, 304), ViewGroup.LayoutParams.WRAP_CONTENT);
        lpF.setMargins(0, dp(ctx, AppSpacing.S12), 0, 0);
        sheet.addView(et, lpF);

        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.END);
        row.setPadding(0, dp(ctx, AppSpacing.S16), 0, 0);
        Button bCancel = DesignSystem.button(ctx, "取消", ButtonVariant.TEXT);
        bCancel.setOnClickListener(v -> dlg.dismiss());
        Button bSave = DesignSystem.button(ctx, "保存", ButtonVariant.FILLED);
        bSave.setOnClickListener(v -> {
            dlg.dismiss();
            if (cb != null) cb.onCommit(et.getText().toString().trim());
        });
        row.addView(bCancel);
        row.addView(bSave);
        sheet.addView(row);
        dlg.setContentView(sheet);
        if (dlg.getWindow() != null) dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        dlg.show();
    }

    public static void showCardEditorDialog(
            Context ctx,
            TavernStore tavern,
            TavernStore.CharacterCard card,
            boolean isNew,
            Runnable onUpdated
    ) {
        Dialog dlg = new Dialog(ctx);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);

        ScrollView sv = new ScrollView(ctx);
        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(DesignSystem.box(ctx, AppColors.SURFACE, AppColors.OUTLINE_STRONG, AppRadius.DIALOG));
        int p = dp(ctx, AppSpacing.S16);
        sheet.setPadding(p, dp(ctx, AppSpacing.S24), p, p);

        sheet.addView(DesignSystem.text(ctx, isNew ? "新建酒馆角色卡" : ("编辑 · " + card.name),
                AppType.TITLE, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false));

        final EditText etName = addLabeledField(ctx, sheet, "角色名 ({{char}})", card.name, 1, 1);
        final EditText etTagline = addLabeledField(ctx, sheet, "一句话头衔", card.tagline, 1, 2);
        final EditText etDesc = addLabeledField(ctx, sheet, "角色设定 (Description)", card.description, 2, 5);
        final EditText etPers = addLabeledField(ctx, sheet, "性格特征 (Personality)", card.personality, 1, 3);
        final EditText etScen = addLabeledField(ctx, sheet, "当前场景 (Scenario)", card.scenario, 2, 4);
        final EditText etFirst = addLabeledField(ctx, sheet, "主开场白 (first_mes)", card.firstMessage, 3, 6);
        final EditText etNote = addLabeledField(ctx, sheet, "导演指令 (Author's Note)", card.authorNote, 2, 3);

        // Lorebook quick add
        TextView loreHdr = DesignSystem.text(ctx, "世界书词条 (" + card.lorebook.size() + " 条) · 新增词条：",
                AppType.LABEL, AppType.W_SEMIBOLD, AppColors.ON_SURFACE, false);
        loreHdr.setPadding(0, dp(ctx, AppSpacing.S12), 0, dp(ctx, AppSpacing.S4));
        sheet.addView(loreHdr);
        final EditText etLoreKeys = makeField(ctx, "", "触发关键词（逗号分隔，如：钟楼,怀表）", 1, 1);
        final EditText etLoreBody = makeField(ctx, "", "触发后注入的设定内容...", 2, 4);
        LinearLayout.LayoutParams lpW = new LinearLayout.LayoutParams(dp(ctx, 304), ViewGroup.LayoutParams.WRAP_CONTENT);
        lpW.setMargins(0, dp(ctx, AppSpacing.S4), 0, 0);
        sheet.addView(etLoreKeys, lpW);
        sheet.addView(etLoreBody, lpW);

        LinearLayout row = new LinearLayout(ctx);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.END);
        row.setPadding(0, dp(ctx, AppSpacing.S16), 0, 0);
        if (!isNew && !card.builtIn) {
            Button bDel = DesignSystem.button(ctx, "删除", ButtonVariant.TEXT);
            bDel.setTextColor(AppColors.ERROR);
            bDel.setOnClickListener(v -> {
                tavern.deleteCard(card.id);
                dlg.dismiss();
                if (onUpdated != null) onUpdated.run();
            });
            row.addView(bDel);
        }
        Button bCancel = DesignSystem.button(ctx, "取消", ButtonVariant.TEXT);
        bCancel.setOnClickListener(v -> dlg.dismiss());
        Button bSave = DesignSystem.button(ctx, "保存", ButtonVariant.FILLED);
        bSave.setOnClickListener(v -> {
            String nm = etName.getText().toString().trim();
            if (!nm.isEmpty()) card.name = nm;
            card.monogram = card.name.substring(0, Math.min(2, card.name.length()));
            card.tagline = etTagline.getText().toString().trim();
            card.description = etDesc.getText().toString().trim();
            card.personality = etPers.getText().toString().trim();
            card.scenario = etScen.getText().toString().trim();
            card.firstMessage = etFirst.getText().toString().trim();
            card.authorNote = etNote.getText().toString().trim();
            String lk = etLoreKeys.getText().toString().trim();
            String lb = etLoreBody.getText().toString().trim();
            if (!lk.isEmpty() && !lb.isEmpty()) {
                card.lorebook.add(new TavernStore.LoreEntry(lk, lk, lb, true, 100 + card.lorebook.size() * 10));
            }
            tavern.upsertCard(card);
            dlg.dismiss();
            if (onUpdated != null) onUpdated.run();
        });
        row.addView(bCancel);
        row.addView(bSave);
        sheet.addView(row);

        sv.addView(sheet);
        dlg.setContentView(sv);
        if (dlg.getWindow() != null) dlg.getWindow().setBackgroundDrawable(new ColorDrawable(AppColors.TRANSPARENT));
        dlg.show();
    }

    private static EditText addLabeledField(Context ctx, LinearLayout parent, String label, String val, int minL, int maxL) {
        TextView tv = DesignSystem.text(ctx, label, AppType.CAPTION, AppType.W_MEDIUM, AppColors.ON_SURFACE_VARIANT, false);
        tv.setPadding(0, dp(ctx, AppSpacing.S8), 0, dp(ctx, 2));
        parent.addView(tv);
        EditText et = makeField(ctx, val, label, minL, maxL);
        parent.addView(et, new LinearLayout.LayoutParams(dp(ctx, 304), ViewGroup.LayoutParams.WRAP_CONTENT));
        return et;
    }

    private static EditText makeField(Context ctx, String initial, String hint, int minLines, int maxLines) {
        EditText et = new EditText(ctx);
        et.setText(initial != null ? initial : "");
        et.setHint(hint);
        et.setTextColor(AppColors.ON_SURFACE);
        et.setHintTextColor(AppColors.ON_SURFACE_VARIANT);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, AppType.BODY);
        et.setTypeface(DesignSystem.font(AppType.W_REGULAR));
        et.setBackground(DesignSystem.box(ctx, AppColors.BG, AppColors.OUTLINE_STRONG, AppRadius.CONTROL));
        int p = dp(ctx, AppSpacing.S12);
        et.setPadding(p, dp(ctx, AppSpacing.S8), p, dp(ctx, AppSpacing.S8));
        et.setMinLines(minLines);
        et.setMaxLines(maxLines);
        return et;
    }
}
