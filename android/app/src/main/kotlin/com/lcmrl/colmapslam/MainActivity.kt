package com.lcmrl.colmapslam

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Monocular ORB visual odometry, two ways to run it:
 *
 *  - "Run simulator": on an image sequence stored on the device
 *      <app external files dir>/dataset/  png or jpg images, processed in name order
 *      <app external files dir>/dataset/calibration.txt  (optional): one line
 *      "fx fy cx cy k1 k2 p1 p2" (OPENCV model, pixels of the original images).
 *      Without it, the EuRoC cam0 calibration is used.
 *  - "Run": on the embedded (back) camera. The CARLA calibration is updated first with
 *    the camera frame size, the focal length and the principal point, see
 *    [CameraCalibrator], and saved as <app external files dir>/camera_calibration.txt.
 *
 * On the device the external files dir is /sdcard/Android/data/com.lcmrl.colmapslam/files
 */
class MainActivity : ComponentActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    val datasetDir = File(getExternalFilesDir(null), "dataset").apply { mkdirs() }
    // adb shell am start -n com.lcmrl.colmapslam/.MainActivity --ez autorun true
    val autorun = intent.getBooleanExtra("autorun", false)
    // adb shell am start -n com.lcmrl.colmapslam/.MainActivity --ez ba_check true
    // Self-calibration BA against the COLMAP text model in <external files dir>/colmap/
    // (cameras.txt, images.txt, points3D.txt). Report in logcat, tag BACheck.
    if (intent.getBooleanExtra("ba_check", false)) {
      val colmapDir = File(getExternalFilesDir(null), "colmap").path
      Thread {
        val runs = listOf(
          Triple(6000.0, 0.0, "pinhole only, f0 6000") to false,
          Triple(6000.0, 0.0, "radial k1 k2, f0 6000") to true,
          Triple(3500.0, 0.0, "radial k1 k2, f0 3500") to true,
        )
        for ((cfg, distortion) in runs) {
          for (noise in listOf(0.0, 1.0)) {
            val report = runCatching {
              CalibrationCheck.run(colmapDir, cfg.first, cfg.second, 0.0, noise, distortion)
            }.getOrElse { "error: ${it.message}" }
            Log.i("BACheck", "== ${cfg.third}, noise $noise ==")
            report.lines().forEach { Log.i("BACheck", it) }
          }
        }
        Log.i("BACheck", "DONE")
      }.start()
    }
    setContent {
      MaterialTheme {
        OdometryScreen(datasetDir, autorun)
      }
    }
  }
}

private val imageExtensions = setOf("png", "jpg", "jpeg", "bmp")

private fun listImages(dir: File): List<File> =
  dir.listFiles { f -> f.isFile && f.extension.lowercase() in imageExtensions }
    ?.sortedBy { it.name } ?: emptyList()

private fun loadCalibration(dir: File, imageWidth: Int, imageHeight: Int): Calibration {
  val v = File(dir, "calibration.txt").takeIf { it.exists() }
    ?.readText()?.trim()?.split(Regex("[\\s,]+"))?.mapNotNull { it.toDoubleOrNull() }
  if (v == null || v.size < 8) return Calibration.EuRoC.copy(width = imageWidth, height = imageHeight)
  return Calibration(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], imageWidth, imageHeight)
}

private fun frameInfo(prefix: String, r: FrameResult) =
  "$prefix  ${"%.0f".format(r.timeMs)} ms  kp ${r.numKeypoints}  " +
    "f ${"%.0f".format(r.focalPx)}  verified ${r.numVerified}  " +
    "median ${"%.1f".format(r.medianDisplacementPx)} px  " +
    "inliers ${r.numInliers}  ${r.status}" +
    if (r.isKeyframe) "  [KF]" else ""

@Composable
private fun OdometryScreen(datasetDir: File, autorun: Boolean) {
  val context = LocalContext.current
  val scope = rememberCoroutineScope()
  val trajectory = remember { mutableStateListOf<TrackPoint>() }
  var plane by remember { mutableStateOf(Plane.XZ) }
  var running by remember { mutableStateOf(false) }
  var stopAction by remember { mutableStateOf<(() -> Unit)?>(null) }
  var status by remember { mutableStateOf("Choose Run simulator or Run (camera)") }
  var info by remember { mutableStateOf("") }
  // Camera stream with the keypoint displacement vectors and the keyframe light.
  var preview by remember { mutableStateOf<ImageBitmap?>(null) }

  // Main thread. After the focal-length self-calibration the odometry restarts from the
  // identity, so the trajectory drawn so far is dropped.
  fun onFrameResult(prefix: String, r: FrameResult) {
    if (r.calibrationUpdated) {
      trajectory.clear()
      status = "Self-calibration (bundle adjustment, ${r.baNumPoints} tie points): " +
        "f = ${"%.1f".format(r.focalPx)} px, reprojection RMSE " +
        "${"%.2f".format(r.baRmseBefore)} -> ${"%.2f".format(r.baRmseAfter)} px. " +
        "Trajectory restarted."
    }
    if (r.initialized && r.isKeyframe) trajectory.add(r.toTrackPoint())
    info = frameInfo(prefix, r)
    r.preview?.let { preview = it.asImageBitmap() }
  }

  fun finish(message: String) {
    running = false
    stopAction = null
    status = message
  }

  fun startSimulator() {
    trajectory.clear()
    preview = null
    running = true
    val job = scope.launch(Dispatchers.Default) {
      try {
        runSequence(
          datasetDir,
          onStatus = { s -> withContext(Dispatchers.Main) { status = s } },
          onFrame = { i, n, r ->
            withContext(Dispatchers.Main) {
              onFrameResult("frame $i/$n", r)
            }
          },
        )
      } finally {
        withContext(NonCancellable + Dispatchers.Main) {
          running = false
          stopAction = null
        }
      }
    }
    stopAction = { job.cancel() }
  }

  fun startCamera() {
    trajectory.clear()
    preview = null
    running = true
    scope.launch {
      try {
        status = "Preparing camera calibration..."
        val camera = withContext(Dispatchers.Default) { CameraSource.selectBackCamera(context) }
        val calibration = CameraCalibrator.calibrate(context, camera)
        status = "${calibration.description}\nSaved to ${calibration.file.path}"
        val session = CameraOdometrySession(
          context, camera, calibration.calibration,
          onResult = { i, r ->
            scope.launch(Dispatchers.Main) {
              onFrameResult("frame $i", r)
            }
          },
          onError = { message -> scope.launch(Dispatchers.Main) { status = message } },
        )
        session.start()
        stopAction = {
          scope.launch(Dispatchers.Default) {
            session.stop()
            withContext(Dispatchers.Main) { finish("Camera stopped") }
          }
        }
      } catch (e: Exception) {
        finish("Error: ${e.message}")
      }
    }
  }

  val cameraPermission = rememberLauncherForActivityResult(
    ActivityResultContracts.RequestPermission(),
  ) { granted ->
    if (granted) startCamera() else status = "Camera permission denied"
  }

  LaunchedEffect(Unit) { if (autorun) startSimulator() }

  Column(Modifier.fillMaxSize().statusBarsPadding().padding(16.dp)) {
    Text("Monocular ORB visual odometry", style = MaterialTheme.typography.titleLarge)
    Text(status, style = MaterialTheme.typography.bodyMedium)
    Text(info, style = MaterialTheme.typography.bodySmall)
    Row(
      Modifier.padding(vertical = 8.dp),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Button(enabled = !running, onClick = { startSimulator() }) { Text("Run simulator") }
      Button(
        enabled = !running,
        onClick = {
          val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
          if (granted) startCamera() else cameraPermission.launch(Manifest.permission.CAMERA)
        },
      ) { Text("Run") }
      Button(enabled = running, onClick = { stopAction?.invoke() }) { Text("Stop") }
    }
    Box(Modifier.fillMaxWidth().weight(1f)) {
      TrajectoryView(trajectory, plane, Modifier.fillMaxSize())
      Column(Modifier.align(Alignment.TopStart)) {
        Button(onClick = { plane = plane.next() }) { Text("View: ${plane.name}") }
        Text(plane.description, style = MaterialTheme.typography.labelSmall)
      }
      preview?.let {
        Image(
          bitmap = it,
          contentDescription = "Camera stream: keypoint displacement vectors (green), keyframe light",
          modifier = Modifier
            .align(Alignment.TopEnd)
            .width(180.dp)
            .border(1.dp, Color.Gray),
        )
      }
    }
  }
}

private suspend fun runSequence(
  dir: File,
  onStatus: suspend (String) -> Unit,
  onFrame: suspend (Int, Int, FrameResult) -> Unit,
) {
  val images = listImages(dir)
  if (images.isEmpty()) {
    onStatus("No images in ${dir.path}")
    return
  }
  val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
  BitmapFactory.decodeFile(images.first().path, bounds)
  val calibration = loadCalibration(dir, bounds.outWidth, bounds.outHeight)
  // Optional dataset/options.txt: num_features, scale, calib_keyframes (< 3: no self-calibration).
  val options = readKeyValues(File(dir, "options.txt"))
  val numFeatures = options["num_features"]?.toIntOrNull() ?: 1000
  val scale = options["scale"]?.toDoubleOrNull() ?: 1.0
  val calibKeyframes = options["calib_keyframes"]?.toIntOrNull() ?: 10
  val motionCheck = options["motion_check"] != "0"
  // Optional dataset/groundtruth.txt: "<image file name without extension> x y z" (metres).
  val groundTruth = loadGroundTruth(File(dir, "groundtruth.txt"))

  onStatus("Running on ${images.size} images (${bounds.outWidth}x${bounds.outHeight})")
  val keyframes = mutableListOf<EvalPoint>()
  val events = mutableListOf<String>()
  var lost = 0
  var processed = 0
  try {
    VisualOdometry(calibration, numFeatures, scale, calibKeyframes, motionCheck).use { vo ->
      for ((i, file) in images.withIndex()) {
        if (!currentCoroutineContext().isActive) break
        val r = vo.processFile(file.path)
        onFrame(i + 1, images.size, r)
        processed++
        val name = file.nameWithoutExtension
        if (r.status.startsWith("tracking lost")) lost++
        if (r.calibrationUpdated || r.status.startsWith("self-calibration")) {
          events += "frame ${i + 1} ($name): ${r.status}"
        }
        if (r.initialized && r.isKeyframe && r.poseUpdated) {
          keyframes += EvalPoint(r.mapId, name, doubleArrayOf(r.x, r.y, r.z), groundTruth[name])
        }
      }
    }
    val report = buildReport(
      dir, images.size, processed, lost, calibration, calibKeyframes, motionCheck, numFeatures, scale,
      events, keyframes, groundTruth.isNotEmpty(),
    )
    onStatus(report)
  } catch (e: Exception) {
    onStatus("Error: ${e.message}")
  }
}

private class EvalPoint(val map: Int, val name: String, val est: DoubleArray, val gt: DoubleArray?)

private fun readKeyValues(file: File): Map<String, String> =
  if (!file.exists()) {
    emptyMap()
  } else {
    file.readLines().mapNotNull { line ->
      val s = line.substringBefore('#').trim()
      val i = s.indexOf('=')
      if (i <= 0) null else s.substring(0, i).trim() to s.substring(i + 1).trim()
    }.toMap()
  }

private fun loadGroundTruth(file: File): Map<String, DoubleArray> {
  if (!file.exists()) return emptyMap()
  val out = HashMap<String, DoubleArray>()
  for (line in file.readLines()) {
    val f = line.trim().split(Regex("\\s+"))
    if (f.size < 4) continue
    val v = f.drop(1).take(3).map { it.toDoubleOrNull() }
    if (v.any { it == null }) continue
    out[f[0]] = doubleArrayOf(v[0]!!, v[1]!!, v[2]!!)
  }
  return out
}

// Text report: self-calibration events and, per map (each has its own scale), the keyframe
// position error after a similarity alignment onto the ground truth. Also saved next to the
// dataset folder (output/report.txt, output/keyframes.txt) and logged under the tag VOEval.
private fun buildReport(
  dir: File,
  numImages: Int,
  processed: Int,
  lost: Int,
  calibration: Calibration,
  calibKeyframes: Int,
  motionCheck: Boolean,
  numFeatures: Int,
  scale: Double,
  events: List<String>,
  keyframes: List<EvalPoint>,
  hasGroundTruth: Boolean,
): String {
  val lines = mutableListOf<String>()
  lines += "Images: $processed/$numImages processed, features $numFeatures, scale $scale, " +
    "calib_keyframes $calibKeyframes, motion_check ${if (motionCheck) 1 else 0}"
  lines += "Initial calibration: fx %.2f fy %.2f cx %.2f cy %.2f, k1 %.4f k2 %.4f".format(
    calibration.fx, calibration.fy, calibration.cx, calibration.cy, calibration.k1, calibration.k2,
  )
  lines += events
  val maps = keyframes.groupBy { it.map }.toSortedMap()
  lines += "Keyframes with a pose: ${keyframes.size} in ${maps.size} map(s), tracking lost $lost times"
  if (!hasGroundTruth) lines += "No groundtruth.txt: no error computed"
  for ((id, pts) in maps) {
    val withGt = pts.filter { it.gt != null }
    var text = "Map $id: ${pts.size} keyframes (${pts.first().name} .. ${pts.last().name})"
    if (hasGroundTruth) {
      val a = if (withGt.size >= 3) {
        TrajectoryEvaluator.align(
          withGt.flatMap { it.est.asList() }.toDoubleArray(),
          withGt.flatMap { it.gt!!.asList() }.toDoubleArray(),
        )
      } else {
        null
      }
      var path = 0.0
      for (k in 1 until withGt.size) {
        val p = withGt[k - 1].gt!!
        val q = withGt[k].gt!!
        path += Math.sqrt((p[0] - q[0]).let { it * it } + (p[1] - q[1]).let { it * it } +
          (p[2] - q[2]).let { it * it })
      }
      text += if (a == null) {
        ": too few keyframes (${withGt.size}) or no motion for an alignment"
      } else {
        ": ATE RMSE %.3f m (mean %.3f, median %.3f, max %.3f), scale %.4f, ".format(
          a.rmse, a.mean, a.median, a.max, a.scale,
        ) + "ground-truth path %.1f m (RMSE = %.1f%% of it)".format(path, 100 * a.rmse / path)
      }
    }
    lines += text
  }

  runCatching {
    val out = File(dir.parentFile, "output").apply { mkdirs() }
    File(out, "report.txt").writeText(lines.joinToString("\n") + "\n")
    File(out, "keyframes.txt").writeText(
      "# map image est_x est_y est_z gt_x gt_y gt_z\n" + keyframes.joinToString("\n") { k ->
        "${k.map} ${k.name} ${k.est.joinToString(" ")} ${k.gt?.joinToString(" ") ?: "nan nan nan"}"
      } + "\n",
    )
  }
  lines.forEach { Log.i("VOEval", it) }
  Log.i("VOEval", "DONE")
  return lines.joinToString("\n")
}

/** Camera position in the world frame (first camera frame, OpenCV axes: X right, Y down, Z forward). */
private data class TrackPoint(val x: Float, val y: Float, val z: Float)

private fun FrameResult.toTrackPoint() = TrackPoint(x.toFloat(), y.toFloat(), z.toFloat())

/** Plane of the 2D trajectory view: first axis horizontal, second axis vertical (up). */
private enum class Plane(val description: String) {
  XZ("horizontal X (right), vertical Z (forward)"),
  XY("horizontal X (right), vertical -Y (up)"),
  YZ("horizontal Y (down), vertical Z (forward)");

  fun next() = entries[(ordinal + 1) % entries.size]

  fun project(p: TrackPoint) = when (this) {
    XZ -> Offset(p.x, p.z)
    XY -> Offset(p.x, -p.y)
    YZ -> Offset(p.y, p.z)
  }
}

@Composable
private fun TrajectoryView(trackPoints: List<TrackPoint>, plane: Plane, modifier: Modifier) {
  Canvas(modifier) {
    if (trackPoints.size < 2) return@Canvas
    val points = trackPoints.map { plane.project(it) }
    val minX = points.minOf { it.x }
    val maxX = points.maxOf { it.x }
    val minY = points.minOf { it.y }
    val maxY = points.maxOf { it.y }
    val span = maxOf(maxX - minX, maxY - minY, 1e-6f)
    val s = 0.9f * minOf(size.width, size.height) / span
    val cx = (minX + maxX) / 2
    val cy = (minY + maxY) / 2
    fun map(p: Offset) = Offset(size.width / 2 + (p.x - cx) * s, size.height / 2 - (p.y - cy) * s)
    for (k in 1 until points.size) {
      drawLine(Color(0xFF2E7D32), map(points[k - 1]), map(points[k]), strokeWidth = 3f)
    }
    drawCircle(Color(0xFFE65100), 8f, map(points.last()))
  }
}
