package org.pocketrt.showcase;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.OutputStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Enumeration;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Opt-in on-device OpenAI-compatible HTTP server (GET /health, GET /v1/models,
 * POST /v1/chat/completions JSON + SSE streaming) built purely with JDK ServerSocket
 * inside the Showcase app layer (zero network code inside PocketRT core SDK).
 */
public final class LocalApiServer {

    public interface StreamSink {
        void onToken(String piece);
    }

    public static final class CompletionResult {
        public final String text;
        public final int promptTokens;
        public final int completionTokens;
        public final double tokPerSec;
        public final String error;

        public CompletionResult(String text, int promptTokens, int completionTokens, double tokPerSec, String error) {
            this.text = text;
            this.promptTokens = promptTokens;
            this.completionTokens = completionTokens;
            this.tokPerSec = tokPerSec;
            this.error = error;
        }
    }

    public static final class EmbeddingsResult {
        public final float[][] vectors;
        public final int promptTokens;
        public final String error;

        public EmbeddingsResult(float[][] vectors, int promptTokens, String error) {
            this.vectors = vectors;
            this.promptTokens = promptTokens;
            this.error = error;
        }
    }

    public interface Delegate {
        String getVersion();
        String getActiveModelName();
        boolean hasActiveModel();
        boolean activeModelHasVision();
        boolean isBusy();
        List<String> getAvailableModelNames();
        boolean isSkipThinking();
        float getDefaultTemperature();
        CompletionResult runChatCompletion(
                String[] roles,
                String[] contents,
                Bitmap[] images,
                int maxTokens,
                float temperature,
                int topK,
                float topP,
                float minP,
                float repeatPenalty,
                StreamSink streamSink);
        EmbeddingsResult runEmbeddings(List<String> inputs, int poolingCode);
        void onServerStateChanged(boolean running, String endpointUrl, int requestCount, String statusLine);
    }

    private final Delegate delegate;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicInteger requestCount = new AtomicInteger(0);
    private final String apiKey = "prt_" + UUID.randomUUID().toString().replace("-", "").substring(0, 20);
    private volatile boolean lanAuthRequired = false;
    private ServerSocket serverSocket;
    private Thread acceptThread;
    private ExecutorService clientPool;
    private int boundPort = 8080;
    private boolean allowLan = false;
    private String endpointUrl = "http://127.0.0.1:8080/v1";
    private String lastStatus = "Stopped";

    public LocalApiServer(Delegate delegate) {
        this.delegate = delegate;
    }

    public boolean isRunning() { return running.get(); }
    public boolean isAllowLan() { return allowLan; }
    public int getPort() { return boundPort; }
    public String getEndpointUrl() { return endpointUrl; }
    public int getRequestCount() { return requestCount.get(); }
    public String getLastStatus() { return lastStatus; }

    public String getCurlExample() {
        String m = delegate.getActiveModelName();
        return "curl " + endpointUrl + "/chat/completions \\\n"
                + "  -H \"Content-Type: application/json\" \\\n"
                + "  -d '{\"model\":\"" + m + "\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello from PocketRT\"}]}'";
    }

    public synchronized void start(boolean lan) {
        stop();
        this.allowLan = lan;
        ServerSocket sock = null;
        int chosenPort = 8080;
        for (int p = 8080; p <= 8089; ++p) {
            try {
                InetAddress bindAddr = lan ? InetAddress.getByName("0.0.0.0") : InetAddress.getByName("127.0.0.1");
                sock = new ServerSocket(p, 8, bindAddr);
                chosenPort = p;
                break;
            } catch (Throwable ignored) {}
        }
        if (sock == null) {
            lastStatus = "Failed to bind ports 8080-8089";
            delegate.onServerStateChanged(false, endpointUrl, requestCount.get(), lastStatus);
            return;
        }
        this.serverSocket = sock;
        this.boundPort = chosenPort;
        this.lanAuthRequired = lan;
        String host = lan ? getLanIpAddress() : "127.0.0.1";
        this.endpointUrl = "http://" + host + ":" + chosenPort + "/v1";
        this.lastStatus = lan
                ? ("Listening on " + host + ":" + chosenPort + " (Bearer: " + apiKey + ")")
                : ("Listening on " + host + ":" + chosenPort);
        this.running.set(true);
        this.clientPool = new ThreadPoolExecutor(2, 4, 30L, TimeUnit.SECONDS, new ArrayBlockingQueue<>(8));
        delegate.onServerStateChanged(true, endpointUrl, requestCount.get(), lastStatus);

        final ServerSocket activeSock = sock;
        final ExecutorService pool = this.clientPool;
        acceptThread = new Thread(() -> {
            while (running.get()) {
                try {
                    final Socket client = activeSock.accept();
                    client.setSoTimeout(60000);
                    try {
                        pool.execute(() -> handleClient(client));
                    } catch (RejectedExecutionException rex) {
                        try { client.close(); } catch (Throwable ignored) {}
                    }
                } catch (Throwable t) {
                    if (!running.get()) break;
                }
            }
        }, "PocketRT-LocalAPI");
        acceptThread.setDaemon(true);
        acceptThread.start();
    }

    public synchronized void stop() {
        running.set(false);
        if (serverSocket != null) {
            try { serverSocket.close(); } catch (Throwable ignored) {}
            serverSocket = null;
        }
        if (clientPool != null) {
            clientPool.shutdownNow();
            clientPool = null;
        }
        lastStatus = "Stopped";
        delegate.onServerStateChanged(false, endpointUrl, requestCount.get(), lastStatus);
    }

    private void handleClient(Socket sock) {
        try (Socket s = sock) {
            BufferedInputStream in = new BufferedInputStream(s.getInputStream());
            OutputStream out = s.getOutputStream();

            ByteArrayOutputStream hdrBuf = new ByteArrayOutputStream();
            int prev = -1, b;
            int crlfCount = 0;
            while ((b = in.read()) != -1) {
                hdrBuf.write(b);
                if (hdrBuf.size() > 32768) {
                    writeJson(out, "431 Request Header Fields Too Large", "{\"error\":\"Header too large\"}");
                    return;
                }
                if (b == '\n' && prev == '\r') {
                    crlfCount++;
                    if (crlfCount == 2) break;
                } else if (b != '\r') {
                    crlfCount = 0;
                }
                prev = b;
            }
            String headerText = hdrBuf.toString("UTF-8");
            if (headerText.isEmpty()) return;

            String[] lines = headerText.split("\r\n");
            String[] reqParts = lines[0].split(" ");
            String method = reqParts.length > 0 ? reqParts[0] : "GET";
            String path = reqParts.length > 1 ? reqParts[1] : "/";

            if ("OPTIONS".equalsIgnoreCase(method)) {
                String resp = "HTTP/1.1 204 No Content\r\n"
                        + "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        + "Access-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
                out.write(resp.getBytes(StandardCharsets.UTF_8));
                out.flush();
                return;
            }

            int contentLen = 0;
            boolean badContentLen = false;
            String authHdr = null;
            for (int i = 1; i < lines.length; ++i) {
                String low = lines[i].toLowerCase(Locale.US);
                if (low.startsWith("content-length:")) {
                    try {
                        contentLen = Integer.parseInt(lines[i].substring(15).trim());
                        if (contentLen < 0) badContentLen = true;
                    } catch (Throwable t) {
                        badContentLen = true;
                    }
                } else if (low.startsWith("authorization:")) {
                    authHdr = lines[i].substring(14).trim();
                }
            }
            if (lanAuthRequired) {
                String expected = "Bearer " + apiKey;
                if (!expected.equals(authHdr)) {
                    writeJson(out, "401 Unauthorized", "{\"error\":\"Missing or invalid Bearer token for LAN access\"}");
                    return;
                }
            }
            if (badContentLen) {
                writeJson(out, "400 Bad Request", "{\"error\":\"Invalid Content-Length\"}");
                return;
            }
            if (contentLen > 16_777_216) {
                writeJson(out, "413 Payload Too Large", "{\"error\":\"Body too large\"}");
                return;
            }
            byte[] bodyBytes = new byte[contentLen];
            int readTotal = 0;
            while (readTotal < contentLen) {
                int r = in.read(bodyBytes, readTotal, contentLen - readTotal);
                if (r <= 0) break;
                readTotal += r;
            }
            if (readTotal < contentLen) {
                writeJson(out, "400 Bad Request", "{\"error\":\"Incomplete request body\"}");
                return;
            }
            String bodyStr = new String(bodyBytes, 0, readTotal, StandardCharsets.UTF_8);
            int cnt = requestCount.incrementAndGet();

            if ("/health".equals(path) || "/".equals(path)) {
                JSONObject j = new JSONObject();
                j.put("status", "ok");
                j.put("engine", "PocketRT");
                j.put("version", delegate.getVersion());
                j.put("model", delegate.getActiveModelName());
                writeJson(out, "200 OK", j.toString());
                delegate.onServerStateChanged(true, endpointUrl, cnt, "200 /health");
                return;
            }

            if ("/v1/models".equals(path)) {
                JSONArray data = new JSONArray();
                for (String name : delegate.getAvailableModelNames()) {
                    JSONObject m = new JSONObject();
                    m.put("id", name);
                    m.put("object", "model");
                    m.put("owned_by", "pocketrt");
                    data.put(m);
                }
                JSONObject j = new JSONObject();
                j.put("object", "list");
                j.put("data", data);
                writeJson(out, "200 OK", j.toString());
                delegate.onServerStateChanged(true, endpointUrl, cnt, "200 /v1/models");
                return;
            }

            if ("POST".equalsIgnoreCase(method) && path.startsWith("/v1/chat/completions")) {
                JSONObject req;
                try {
                    req = new JSONObject(bodyStr);
                } catch (Throwable t) {
                    writeJson(out, "400 Bad Request", "{\"error\":\"Invalid JSON body\"}");
                    return;
                }
                JSONArray msgs = req.optJSONArray("messages");
                if (msgs == null || msgs.length() == 0) {
                    writeJson(out, "400 Bad Request", "{\"error\":\"Missing messages array\"}");
                    return;
                }
                if (!delegate.hasActiveModel()) {
                    writeJson(out, "400 Bad Request", "{\"error\":\"No local GGUF model imported\"}");
                    return;
                }
                if (delegate.isBusy()) {
                    writeJson(out, "429 Too Many Requests", "{\"error\":\"Engine busy\"}");
                    return;
                }
                boolean stream = req.optBoolean("stream", false);
                int maxTok = Math.max(16, Math.min(2048, req.optInt("max_tokens", 256)));
                float temp = (float) req.optDouble("temperature", delegate.getDefaultTemperature());
                int topK = Math.max(0, req.optInt("top_k", 40));
                float topP = (float) req.optDouble("top_p", 0.95);
                float minP = (float) req.optDouble("min_p", 0.05);
                float repPen = req.has("repetition_penalty")
                        ? (float) req.optDouble("repetition_penalty", 1.10)
                        : (float) req.optDouble("repeat_penalty", 1.10);
                List<String> roleList = new ArrayList<>();
                List<String> contentList = new ArrayList<>();
                List<Bitmap> imageList = new ArrayList<>();
                String imgErr = extractOpenAiMessages(msgs, roleList, contentList, imageList);
                if (imgErr != null) {
                    writeJson(out, "400 Bad Request", new JSONObject().put("error", imgErr).toString());
                    return;
                }
                if (!imageList.isEmpty() && !delegate.activeModelHasVision()) {
                    writeJson(out, "400 Bad Request", "{\"error\":\"Selected model has no multimodal mmproj loaded\"}");
                    return;
                }
                String[] roles = roleList.toArray(new String[0]);
                String[] contents = contentList.toArray(new String[0]);
                Bitmap[] images = imageList.isEmpty() ? null : imageList.toArray(new Bitmap[0]);
                String reqId = "chatcmpl-" + UUID.randomUUID().toString().substring(0, 8);
                long created = System.currentTimeMillis() / 1000L;
                String modelName = delegate.getActiveModelName();

                if (stream) {
                    String sseHdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                            + "Connection: close\r\n\r\n";
                    out.write(sseHdr.getBytes(StandardCharsets.UTF_8));
                    out.flush();
                    CompletionResult res = delegate.runChatCompletion(
                            roles, contents, images, maxTok, temp, topK, topP, minP, repPen, piece -> {
                        try {
                            JSONObject delta = new JSONObject().put("content", piece);
                            JSONObject ch = new JSONObject().put("index", 0).put("delta", delta).put("finish_reason", JSONObject.NULL);
                            JSONObject chunk = new JSONObject()
                                    .put("id", reqId)
                                    .put("object", "chat.completion.chunk")
                                    .put("created", created)
                                    .put("model", modelName)
                                    .put("choices", new JSONArray().put(ch));
                            out.write(("data: " + chunk.toString() + "\n\n").getBytes(StandardCharsets.UTF_8));
                            out.flush();
                        } catch (Throwable ignored) {}
                    });
                    JSONObject chDone = new JSONObject().put("index", 0).put("delta", new JSONObject()).put("finish_reason", "stop");
                    JSONObject doneChunk = new JSONObject()
                            .put("id", reqId).put("object", "chat.completion.chunk")
                            .put("created", created).put("model", modelName)
                            .put("choices", new JSONArray().put(chDone));
                    out.write(("data: " + doneChunk.toString() + "\n\ndata: [DONE]\n\n").getBytes(StandardCharsets.UTF_8));
                    out.flush();
                    lastStatus = (res.error != null) ? res.error : String.format(Locale.US, "200 SSE · %.1f tok/s", res.tokPerSec);
                    delegate.onServerStateChanged(true, endpointUrl, cnt, lastStatus);
                } else {
                    CompletionResult res = delegate.runChatCompletion(
                            roles, contents, images, maxTok, temp, topK, topP, minP, repPen, null);
                    if (res.error != null) {
                        writeJson(out, "503 Service Unavailable", new JSONObject().put("error", res.error).toString());
                        lastStatus = res.error;
                        delegate.onServerStateChanged(true, endpointUrl, cnt, lastStatus);
                        return;
                    }
                    JSONObject msgObj = new JSONObject().put("role", "assistant").put("content", res.text);
                    JSONObject choice = new JSONObject().put("index", 0).put("message", msgObj).put("finish_reason", "stop");
                    JSONObject usage = new JSONObject()
                            .put("prompt_tokens", res.promptTokens)
                            .put("completion_tokens", res.completionTokens)
                            .put("total_tokens", res.promptTokens + res.completionTokens);
                    JSONObject resp = new JSONObject()
                            .put("id", reqId).put("object", "chat.completion")
                            .put("created", created).put("model", modelName)
                            .put("choices", new JSONArray().put(choice))
                            .put("usage", usage);
                    writeJson(out, "200 OK", resp.toString());
                    lastStatus = String.format(Locale.US, "200 JSON · %.1f tok/s", res.tokPerSec);
                    delegate.onServerStateChanged(true, endpointUrl, cnt, lastStatus);
                }
                return;
            }

            if ("POST".equalsIgnoreCase(method) && path.startsWith("/v1/embeddings")) {
                JSONObject req = new JSONObject(bodyStr);
                List<String> inputs = new ArrayList<>();
                Object rawInput = req.opt("input");
                if (rawInput instanceof String) {
                    String sVal = (String) rawInput;
                    if (!sVal.isEmpty()) inputs.add(sVal);
                } else if (rawInput instanceof JSONArray) {
                    JSONArray arr = (JSONArray) rawInput;
                    for (int i = 0; i < arr.length(); ++i) {
                        Object item = arr.opt(i);
                        if (!(item instanceof String)) {
                            writeJson(out, "400 Bad Request", "{\"error\":\"input array items must be strings\"}");
                            return;
                        }
                        inputs.add((String) item);
                    }
                }
                if (inputs.isEmpty()) {
                    writeJson(out, "400 Bad Request", "{\"error\":\"Missing or empty input\"}");
                    return;
                }
                String poolStr = req.optString("pooling", "auto").toLowerCase(Locale.US);
                int poolingCode = 0;
                if ("mean".equals(poolStr)) poolingCode = 1;
                else if ("cls".equals(poolStr)) poolingCode = 2;
                else if ("last".equals(poolStr)) poolingCode = 3;

                EmbeddingsResult embRes = delegate.runEmbeddings(inputs, poolingCode);
                if (embRes.error != null) {
                    writeJson(out, "503 Service Unavailable", new JSONObject().put("error", embRes.error).toString());
                    lastStatus = embRes.error;
                    delegate.onServerStateChanged(true, endpointUrl, cnt, lastStatus);
                    return;
                }
                JSONArray dataArr = new JSONArray();
                for (int i = 0; i < embRes.vectors.length; ++i) {
                    JSONArray vecJson = new JSONArray();
                    float[] vec = embRes.vectors[i];
                    for (float f : vec) vecJson.put(f);
                    JSONObject entry = new JSONObject()
                            .put("object", "embedding")
                            .put("index", i)
                            .put("embedding", vecJson);
                    dataArr.put(entry);
                }
                JSONObject usage = new JSONObject()
                        .put("prompt_tokens", embRes.promptTokens)
                        .put("total_tokens", embRes.promptTokens);
                JSONObject resp = new JSONObject()
                        .put("object", "list")
                        .put("data", dataArr)
                        .put("model", delegate.getActiveModelName())
                        .put("usage", usage);
                writeJson(out, "200 OK", resp.toString());
                lastStatus = String.format(Locale.US, "200 Embeddings · %d vec", embRes.vectors.length);
                delegate.onServerStateChanged(true, endpointUrl, cnt, lastStatus);
                return;
            }

            writeJson(out, "404 Not Found", "{\"error\":\"Route not found\"}");
        } catch (Throwable ignored) {}
    }

    private void writeJson(OutputStream out, String status, String body) throws Exception {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        String hdr = "HTTP/1.1 " + status + "\r\nContent-Type: application/json\r\nContent-Length: " + bytes.length
                + "\r\nConnection: close\r\n\r\n";
        out.write(hdr.getBytes(StandardCharsets.UTF_8));
        out.write(bytes);
        out.flush();
    }

    private static Bitmap decodeDataUrlBitmap(String rawUrl) {
        if (rawUrl == null) return null;
        String s = rawUrl.trim();
        if (!s.toLowerCase(Locale.US).startsWith("data:image/")) return null;
        int comma = s.indexOf(',');
        if (comma < 0 || comma + 1 >= s.length()) return null;
        try {
            byte[] decoded = Base64.decode(s.substring(comma + 1), Base64.DEFAULT);
            BitmapFactory.Options bounds = new BitmapFactory.Options();
            bounds.inJustDecodeBounds = true;
            BitmapFactory.decodeByteArray(decoded, 0, decoded.length, bounds);
            if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null;
            int sample = 1;
            while (Math.max(bounds.outWidth / sample, bounds.outHeight / sample) > 4096) {
                sample *= 2;
            }
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inSampleSize = sample;
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            Bitmap bmp = BitmapFactory.decodeByteArray(decoded, 0, decoded.length, opts);
            if (bmp == null) return null;
            return bmp.getConfig() == Bitmap.Config.ARGB_8888 ? bmp : bmp.copy(Bitmap.Config.ARGB_8888, false);
        } catch (Throwable ignored) {
            return null;
        }
    }

    private String extractOpenAiMessages(
            JSONArray msgs,
            List<String> outRoles,
            List<String> outContents,
            List<Bitmap> outImages
    ) {
        for (int i = 0; i < msgs.length(); ++i) {
            JSONObject m = msgs.optJSONObject(i);
            if (m == null) continue;
            String role = m.optString("role", "user");
            Object rawContent = m.opt("content");
            String content = "";
            if (rawContent instanceof String) {
                content = (String) rawContent;
            } else if (rawContent instanceof JSONArray) {
                JSONArray parts = (JSONArray) rawContent;
                StringBuilder sb = new StringBuilder();
                for (int k = 0; k < parts.length(); ++k) {
                    JSONObject part = parts.optJSONObject(k);
                    if (part == null) continue;
                    String ptype = part.optString("type", "");
                    if ("text".equals(ptype)) {
                        if (sb.length() > 0) sb.append('\n');
                        sb.append(part.optString("text", ""));
                    } else if ("image_url".equals(ptype)) {
                        String urlStr = null;
                        Object iu = part.opt("image_url");
                        if (iu instanceof JSONObject) {
                            urlStr = ((JSONObject) iu).optString("url", null);
                        } else if (iu instanceof String) {
                            urlStr = (String) iu;
                        }
                        Bitmap bmp = decodeDataUrlBitmap(urlStr);
                        if (bmp == null) {
                            return "Invalid or unsupported image_url (expected data:image/...;base64,...)";
                        }
                        outImages.add(bmp);
                        if (sb.length() > 0) sb.append('\n');
                        sb.append("<image>");
                    }
                }
                content = sb.toString();
            }
            outRoles.add(role);
            outContents.add(content);
        }
        return null;
    }

    private String getLanIpAddress() {
        try {
            Enumeration<NetworkInterface> ifaces = NetworkInterface.getNetworkInterfaces();
            while (ifaces != null && ifaces.hasMoreElements()) {
                NetworkInterface nif = ifaces.nextElement();
                if (!nif.isUp() || nif.isLoopback()) continue;
                Enumeration<InetAddress> addrs = nif.getInetAddresses();
                while (addrs.hasMoreElements()) {
                    InetAddress addr = addrs.nextElement();
                    if (addr instanceof Inet4Address && !addr.isLoopbackAddress()) {
                        return addr.getHostAddress();
                    }
                }
            }
        } catch (Throwable ignored) {}
        return "127.0.0.1";
    }
}
