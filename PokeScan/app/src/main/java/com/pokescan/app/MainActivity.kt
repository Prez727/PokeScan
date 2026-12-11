package com.pokescan.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.android.material.slider.Slider
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var statusText: TextView
    private lateinit var resultsText: TextView
    private lateinit var detLabel: TextView
    private lateinit var matchLabel: TextView
    private lateinit var detSlider: Slider
    private lateinit var matchSlider: Slider

    private var engine: CardEngine? = null
    private lateinit var analysisExecutor: ExecutorService
    private val prefs by lazy { getSharedPreferences("settings", MODE_PRIVATE) }

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startEverything() else statusText.text = "Camera permission is required."
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        overlay = findViewById(R.id.overlay)
        statusText = findViewById(R.id.statusText)
        resultsText = findViewById(R.id.resultsText)
        detLabel = findViewById(R.id.detLabel)
        matchLabel = findViewById(R.id.matchLabel)
        detSlider = findViewById(R.id.detSlider)
        matchSlider = findViewById(R.id.matchSlider)
        previewView.scaleType = PreviewView.ScaleType.FIT_CENTER

        analysisExecutor = Executors.newSingleThreadExecutor()

        val det = prefs.getFloat("det", 0.40f).coerceIn(0.05f, 0.95f)
        val match = prefs.getFloat("match", 0.60f).coerceIn(0.20f, 0.95f)
        detSlider.value = det
        matchSlider.value = match
        updateLabels(det, match)

        detSlider.addOnChangeListener { _, value, _ ->
            engine?.detConf = value
            prefs.edit().putFloat("det", value).apply()
            updateLabels(value, matchSlider.value)
        }
        matchSlider.addOnChangeListener { _, value, _ ->
            engine?.matchThreshold = value
            prefs.edit().putFloat("match", value).apply()
            updateLabels(detSlider.value, value)
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startEverything()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun updateLabels(det: Float, match: Float) {
        detLabel.text = "Detection confidence: ${"%.2f".format(det)}   (lower = finds more cards)"
        matchLabel.text = "Match threshold: ${"%.2f".format(match)}   (higher = fewer wrong names, more '?')"
    }

    private fun startEverything() {
        if (engine != null) return
        statusText.text = "Loading models…"
        val det0 = detSlider.value
        val match0 = matchSlider.value
        thread(name = "model-loader") {
            try {
                val e = CardEngine(applicationContext)
                e.load()
                e.detConf = det0
                e.matchThreshold = match0
                runOnUiThread {
                    engine = e
                    statusText.text = "Ready"
                    startCamera()
                }
            } catch (t: Throwable) {
                Log.e(TAG, "Failed to load models", t)
                runOnUiThread { statusText.text = "Error: ${t.message}" }
            }
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()

            // Preview and analysis share the 4:3 aspect so the overlay lines up exactly.
            val previewSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .build()
            val analysisSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                    )
                )
                .build()

            val preview = Preview.Builder().setResolutionSelector(previewSelector).build()
            preview.setSurfaceProvider(previewView.surfaceProvider)

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(analysisSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(analysisExecutor) { proxy ->
                try {
                    val eng = engine
                    if (eng != null) {
                        val rotation = proxy.imageInfo.rotationDegrees
                        var bmp: Bitmap = proxy.toBitmap()
                        if (rotation != 0) {
                            val m = Matrix()
                            m.postRotate(rotation.toFloat())
                            bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
                        }
                        val res = eng.process(bmp)
                        runOnUiThread { showResult(res) }
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "Analysis failed", t)
                    runOnUiThread { statusText.text = "Error: ${t.message}" }
                } finally {
                    proxy.close()
                }
            }

            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun showResult(r: FrameResult) {
        overlay.setResult(r)
        val fps = if (r.totalMs > 0) 1000f / r.totalMs else 0f
        statusText.text = "${r.items.size} card(s)  ·  ${r.totalMs} ms  ·  ${"%.1f".format(fps)} fps"

        val sb = StringBuilder()
        for ((i, item) in r.items.withIndex()) {
            sb.append("${i + 1}. ${item.label}  (${"%.2f".format(item.sim)})\n")
            if (item.alternatives.isNotEmpty()) sb.append("     ${item.alternatives}\n")
        }
        resultsText.text = if (sb.isEmpty()) "Point the camera at a card." else sb.toString()
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.shutdown()
        engine?.close()
    }

    companion object {
        private const val TAG = "PokeScan"
        private const val ANALYSIS_WIDTH = 1600
        private const val ANALYSIS_HEIGHT = 1200
    }
}
