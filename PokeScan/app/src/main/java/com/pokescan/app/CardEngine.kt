package com.pokescan.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.os.SystemClock
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** One card found by the detector, in pixel coordinates of the camera frame. */
class Detection(val box: RectF, val conf: Float)

/** What the overlay draws for one card. [box] is normalized to 0..1 of the frame. */
class CardResult(
    val box: RectF,
    val label: String,
    val sim: Float,
    val known: Boolean,
    val detConf: Float,
    val alternatives: String,
)

class FrameResult(
    val items: List<CardResult>,
    val frameW: Int,
    val frameH: Int,
    val totalMs: Long,
    val embedded: Int,
)

/**
 * Two-stage card scanner that mirrors the desktop pipeline:
 *   1. YOLO (one class, "card") finds the cards            -> detector.onnx
 *   2. DINOv2-small embeds each crop                       -> embedder.onnx
 *   3. cosine similarity against the reference index       -> index.bin + labels.txt
 * plus a small tracker that votes over recent frames so a single blurry or glared
 * frame does not flip the label.
 */
class CardEngine(private val context: Context) {

    /** Detector confidence threshold (slider 1). */
    @Volatile var detConf: Float = 0.40f

    /** Minimum cosine similarity to show a name instead of "?" (slider 2). */
    @Volatile var matchThreshold: Float = 0.60f

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private lateinit var detector: OrtSession
    private lateinit var embedder: OrtSession
    private var detInputName = "images"
    private var embInputName = "pixel_values"
    private var detSize = 640

    private lateinit var index: FloatArray
    private var indexRows = 0
    private var dim = 0
    private lateinit var rowCard: IntArray
    private lateinit var cardNames: Array<String>

    private val tracks = ArrayList<Track>()
    private var nextTrackId = 1

    private class Vote(val card: Int, val sim: Float, val top: List<Pair<Int, Float>>)

    private class Track(val id: Int, val box: RectF) {
        val votes = ArrayDeque<Vote>()
        var misses = 0
        var sinceEmbed = 0
        var detConf = 0f
    }

    // ------------------------------------------------------------------ loading

    fun load() {
        val assetNames = context.assets.list("")?.toSet() ?: emptySet()
        for (needed in listOf("detector.onnx", "embedder.onnx", "index.bin", "labels.txt")) {
            if (needed !in assetNames) {
                throw IllegalStateException(
                    "$needed is missing from app/src/main/assets. " +
                        "Run tools/export_models.py (see README), then rebuild."
                )
            }
        }

        val dir = modelDir()
        val detFile = copyAsset("detector.onnx", dir)
        val embFile = copyAsset("embedder.onnx", dir)
        val idxFile = copyAsset("index.bin", dir)

        val threads = max(2, min(4, Runtime.getRuntime().availableProcessors()))
        detector = env.createSession(detFile.absolutePath, sessionOptions(threads))
        embedder = env.createSession(embFile.absolutePath, sessionOptions(threads))

        detInputName = detector.inputNames.first()
        val detShape = (detector.inputInfo[detInputName]!!.info as TensorInfo).shape
        detSize = if (detShape.size == 4 && detShape[2] > 0) detShape[2].toInt() else 640
        embInputName = embedder.inputNames.first()

        // index.bin: int32 rows, int32 dim, then rows*dim float32 (little endian)
        val bb = ByteBuffer.wrap(idxFile.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        indexRows = bb.int
        dim = bb.int
        index = FloatArray(indexRows * dim)
        bb.asFloatBuffer().get(index)

        val rowLabels = context.assets.open("labels.txt").bufferedReader(Charsets.UTF_8)
            .readLines().filter { it.isNotBlank() }
        if (rowLabels.size != indexRows) {
            throw IllegalStateException("labels.txt has ${rowLabels.size} lines but index.bin has $indexRows rows")
        }
        val names = LinkedHashMap<String, Int>()
        rowCard = IntArray(indexRows)
        for ((i, l) in rowLabels.withIndex()) {
            rowCard[i] = names.getOrPut(l) { names.size }
        }
        cardNames = names.keys.map { pretty(it) }.toTypedArray()
    }

    private fun sessionOptions(threads: Int) = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }

    /** A fresh folder for every installed build, so re-exported models are never stale. */
    private fun modelDir(): File {
        val stamp = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        val root = File(context.filesDir, "models")
        val dir = File(root, stamp.toString())
        root.listFiles()?.filter { it.name != stamp.toString() }?.forEach { it.deleteRecursively() }
        dir.mkdirs()
        return dir
    }

    private fun copyAsset(name: String, dir: File): File {
        val out = File(dir, name)
        if (out.exists() && out.length() > 0) return out
        val tmp = File(dir, "$name.tmp")
        context.assets.open(name).use { input -> tmp.outputStream().use { input.copyTo(it) } }
        tmp.renameTo(out)
        return out
    }

    private fun pretty(s: String) = s.replace("_s ", "'s ")

    // ------------------------------------------------------------------ per frame

    fun process(frame: Bitmap): FrameResult {
        val t0 = SystemClock.elapsedRealtime()
        val thr = detConf
        val matchThr = matchThreshold
        val fw = frame.width.toFloat()
        val fh = frame.height.toFloat()

        val dets = detect(frame, thr)

        // ---- match detections to existing tracks (greedy by IoU) ----
        val pairs = ArrayList<Triple<Float, Int, Int>>()
        for (di in dets.indices) for (ti in tracks.indices) {
            val v = iou(dets[di].box, tracks[ti].box)
            if (v >= 0.3f) pairs.add(Triple(v, di, ti))
        }
        pairs.sortByDescending { it.first }
        val usedD = BooleanArray(dets.size)
        val usedT = BooleanArray(tracks.size)
        val assign = IntArray(dets.size) { -1 }
        for ((_, di, ti) in pairs) {
            if (!usedD[di] && !usedT[ti]) {
                usedD[di] = true
                usedT[ti] = true
                assign[di] = ti
            }
        }
        for (ti in tracks.indices) if (!usedT[ti]) tracks[ti].misses++

        val current = ArrayList<Pair<Track, Detection>>()
        val fresh = ArrayList<Track>()
        for (di in dets.indices) {
            val d = dets[di]
            val tr: Track
            if (assign[di] >= 0) {
                tr = tracks[assign[di]]
                tr.misses = 0
                tr.box.set(
                    tr.box.left * 0.4f + d.box.left * 0.6f,
                    tr.box.top * 0.4f + d.box.top * 0.6f,
                    tr.box.right * 0.4f + d.box.right * 0.6f,
                    tr.box.bottom * 0.4f + d.box.bottom * 0.6f,
                )
            } else {
                tr = Track(nextTrackId++, RectF(d.box))
                fresh.add(tr)
            }
            tr.detConf = d.conf
            current.add(Pair(tr, d))
        }
        tracks.addAll(fresh)
        tracks.removeAll { it.misses > 3 }

        // ---- decide which tracks need a (new) embedding this frame ----
        val toEmbed = ArrayList<Pair<Track, Bitmap>>()
        for ((tr, d) in current) {
            if (tr.votes.size < 3 || tr.sinceEmbed >= 3) {
                val crop = cropBox(frame, d.box)
                if (crop != null) {
                    toEmbed.add(Pair(tr, crop))
                    continue
                }
            }
            tr.sinceEmbed++
        }
        if (toEmbed.isNotEmpty()) {
            val vecs = embed(toEmbed.map { it.second })
            for ((k, pair) in toEmbed.withIndex()) {
                val tr = pair.first
                val top = search(vecs[k])
                tr.votes.addLast(Vote(top[0].first, top[0].second, top))
                while (tr.votes.size > VOTE_WINDOW) tr.votes.removeFirst()
                tr.sinceEmbed = 0
            }
        }

        // ---- build what the UI shows ----
        val items = ArrayList<CardResult>()
        for ((tr, _) in current) {
            val nb = RectF(tr.box.left / fw, tr.box.top / fh, tr.box.right / fw, tr.box.bottom / fh)
            if (tr.votes.isEmpty()) {
                items.add(CardResult(nb, "…", 0f, false, tr.detConf, ""))
                continue
            }
            val sum = HashMap<Int, Float>()
            val cnt = HashMap<Int, Int>()
            for (v in tr.votes) {
                sum[v.card] = (sum[v.card] ?: 0f) + v.sim
                cnt[v.card] = (cnt[v.card] ?: 0) + 1
            }
            val best = sum.maxByOrNull { it.value }!!.key
            val mean = sum[best]!! / cnt[best]!!
            val known = mean >= matchThr
            val last = tr.votes.last()
            val alts = last.top.filter { it.first != best }.take(2)
                .joinToString("   ") { "${cardNames[it.first]} ${"%.2f".format(it.second)}" }
            items.add(
                CardResult(
                    nb,
                    if (known) cardNames[best] else "?",
                    mean,
                    known,
                    tr.detConf,
                    if (known) alts else "best guess: ${cardNames[best]}   $alts",
                )
            )
        }
        // keep the list stable: top-to-bottom, left-to-right
        items.sortWith(compareBy<CardResult>({ (it.box.top * 10).toInt() }, { it.box.left }))
        return FrameResult(items, frame.width, frame.height, SystemClock.elapsedRealtime() - t0, toEmbed.size)
    }

    // ------------------------------------------------------------------ stage 1: detector

    private fun detect(frame: Bitmap, thr: Float): List<Detection> {
        val s = detSize
        val fw = frame.width
        val fh = frame.height
        val r = min(s.toFloat() / fh, s.toFloat() / fw)
        val nw = (fw * r).roundToInt().coerceIn(1, s)
        val nh = (fh * r).roundToInt().coerceIn(1, s)
        val padX = (s - nw) / 2
        val padY = (s - nh) / 2

        val scaled = resizeSmooth(frame, nw, nh)
        val pix = IntArray(nw * nh)
        scaled.getPixels(pix, 0, nw, 0, 0, nw, nh)

        val plane = s * s
        val arr = FloatArray(3 * plane)
        java.util.Arrays.fill(arr, 114f / 255f)
        for (y in 0 until nh) {
            val rowBase = (y + padY) * s + padX
            val pBase = y * nw
            for (x in 0 until nw) {
                val p = pix[pBase + x]
                val idx = rowBase + x
                arr[idx] = ((p shr 16) and 255) / 255f
                arr[plane + idx] = ((p shr 8) and 255) / 255f
                arr[2 * plane + idx] = (p and 255) / 255f
            }
        }
        val buf: FloatBuffer = ByteBuffer.allocateDirect(arr.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        buf.put(arr)
        buf.rewind()

        val detections: List<Detection> =
            OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, s.toLong(), s.toLong())).use { input ->
                detector.run(mapOf(detInputName to input)).use { res ->
                    val out = res.get(0) as OnnxTensor
                    val shape = (out.info as TensorInfo).shape
                    val fb = out.floatBuffer
                    val data = FloatArray(fb.remaining())
                    fb.get(data)
                    decode(data, shape, thr, r, padX, padY, fw, fh)
                }
            }
        return detections
    }

    /**
     * Handles both YOLO export layouts:
     *  - raw head   [1, 4+nc, N]  -> cx, cy, w, h (input pixels), then class scores
     *  - end-to-end [1, N, 6]     -> x1, y1, x2, y2, score, class
     */
    private fun decode(
        d: FloatArray, shape: LongArray, thr: Float,
        r: Float, padX: Int, padY: Int, fw: Int, fh: Int,
    ): List<Detection> {
        val cand = ArrayList<Detection>()

        fun add(x1: Float, y1: Float, x2: Float, y2: Float, conf: Float) {
            val l = ((x1 - padX) / r).coerceIn(0f, fw.toFloat())
            val t = ((y1 - padY) / r).coerceIn(0f, fh.toFloat())
            val rr = ((x2 - padX) / r).coerceIn(0f, fw.toFloat())
            val b = ((y2 - padY) / r).coerceIn(0f, fh.toFloat())
            if (rr - l < 16f || b - t < 16f) return
            cand.add(Detection(RectF(l, t, rr, b), conf))
        }

        if (shape.size == 3 && shape[2] == 6L && shape[1] > 6L) {
            val n = shape[1].toInt()
            for (i in 0 until n) {
                val o = i * 6
                if (d[o + 4] >= thr) add(d[o], d[o + 1], d[o + 2], d[o + 3], d[o + 4])
            }
        } else if (shape.size == 3 && shape[1] >= 5L) {
            val ch = shape[1].toInt()
            val n = shape[2].toInt()
            for (i in 0 until n) {
                var conf = 0f
                for (c in 4 until ch) conf = max(conf, d[c * n + i])
                if (conf < thr) continue
                val cx = d[i]
                val cy = d[n + i]
                val w = d[2 * n + i]
                val h = d[3 * n + i]
                add(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf)
            }
        } else {
            throw IllegalStateException("Unexpected detector output shape: ${shape.joinToString()}")
        }

        cand.sortByDescending { it.conf }
        val kept = ArrayList<Detection>()
        for (c in cand) {
            if (kept.size >= MAX_CARDS) break
            if (kept.none { iou(it.box, c.box) > NMS_IOU }) kept.add(c)
        }
        return kept
    }

    // ------------------------------------------------------------------ stage 2: identify

    private fun cropBox(frame: Bitmap, b: RectF): Bitmap? {
        val px = b.width() * CROP_PAD
        val py = b.height() * CROP_PAD
        val x1 = max(0, (b.left - px).toInt())
        val y1 = max(0, (b.top - py).toInt())
        val x2 = min(frame.width, (b.right + px).toInt())
        val y2 = min(frame.height, (b.bottom + py).toInt())
        if (x2 - x1 < 16 || y2 - y1 < 16) return null
        return Bitmap.createBitmap(frame, x1, y1, x2 - x1, y2 - y1)
    }

    /** DINOv2 preprocessing identical to card_embed.py: squash to 224x224, ImageNet normalise. */
    private fun embed(crops: List<Bitmap>): List<FloatArray> {
        val n = crops.size
        val size = EMBED_SIZE
        val plane = size * size
        val fb = ByteBuffer.allocateDirect(n * 3 * plane * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val pix = IntArray(plane)
        val arr = FloatArray(3 * plane)
        for (c in crops) {
            resizeSmooth(c, size, size).getPixels(pix, 0, size, 0, 0, size, size)
            for (i in 0 until plane) {
                val p = pix[i]
                arr[i] = (((p shr 16) and 255) / 255f - 0.485f) / 0.229f
                arr[plane + i] = (((p shr 8) and 255) / 255f - 0.456f) / 0.224f
                arr[2 * plane + i] = ((p and 255) / 255f - 0.406f) / 0.225f
            }
            fb.put(arr)
        }
        fb.rewind()

        val vectors: List<FloatArray> =
            OnnxTensor.createTensor(env, fb, longArrayOf(n.toLong(), 3, size.toLong(), size.toLong())).use { input ->
                embedder.run(mapOf(embInputName to input)).use { res ->
                    val o = (res.get(0) as OnnxTensor).floatBuffer
                    val all = FloatArray(o.remaining())
                    o.get(all)
                    if (all.size != n * dim) {
                        throw IllegalStateException(
                            "embedder.onnx outputs ${all.size / n} values per card but index.bin expects $dim. " +
                                "They must come from the same model."
                        )
                    }
                    val out = ArrayList<FloatArray>(n)
                    for (k in 0 until n) {
                        val v = all.copyOfRange(k * dim, (k + 1) * dim)
                        var norm = 0f
                        for (x in v) norm += x * x
                        norm = Math.sqrt(norm.toDouble()).toFloat().coerceAtLeast(1e-12f)
                        for (j in v.indices) v[j] /= norm
                        out.add(v)
                    }
                    out
                }
            }
        return vectors
    }

    /** Best similarity per card (each card has several index rows), top 3 cards. */
    private fun search(q: FloatArray): List<Pair<Int, Float>> {
        val best = FloatArray(cardNames.size) { -2f }
        for (row in 0 until indexRows) {
            val base = row * dim
            var s = 0f
            for (k in 0 until dim) s += index[base + k] * q[k]
            val c = rowCard[row]
            if (s > best[c]) best[c] = s
        }
        return best.indices.sortedByDescending { best[it] }.take(3).map { Pair(it, best[it]) }
    }

    // ------------------------------------------------------------------ helpers

    /** Halve repeatedly (cheap box filter), then one bilinear step: avoids aliasing on big downscales. */
    private fun resizeSmooth(src: Bitmap, w: Int, h: Int): Bitmap {
        var cur = src
        while (cur.width / 2 >= w && cur.height / 2 >= h) {
            val next = Bitmap.createScaledBitmap(cur, cur.width / 2, cur.height / 2, true)
            if (cur !== src) cur.recycle()
            cur = next
        }
        if (cur.width == w && cur.height == h) return cur
        val out = Bitmap.createScaledBitmap(cur, w, h, true)
        if (cur !== src && cur !== out) cur.recycle()
        return out
    }

    private fun iou(a: RectF, b: RectF): Float {
        val x1 = max(a.left, b.left)
        val y1 = max(a.top, b.top)
        val x2 = min(a.right, b.right)
        val y2 = min(a.bottom, b.bottom)
        val inter = max(0f, x2 - x1) * max(0f, y2 - y1)
        val union = a.width() * a.height() + b.width() * b.height() - inter
        return if (union > 0f) inter / union else 0f
    }

    fun close() {
        try {
            detector.close()
            embedder.close()
        } catch (e: Throwable) {
        }
    }

    companion object {
        private const val EMBED_SIZE = 224
        private const val CROP_PAD = 0.03f   // same as PAD in live_detectV2.py
        private const val NMS_IOU = 0.5f
        private const val MAX_CARDS = 12
        private const val VOTE_WINDOW = 6
    }
}
