package com.lcmrl.colmapslam

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.os.Bundle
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
    setContent {
      MaterialTheme {
        OdometryScreen(datasetDir)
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
private fun OdometryScreen(datasetDir: File) {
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
  onStatus("Running on ${images.size} images (${bounds.outWidth}x${bounds.outHeight})")
  try {
    VisualOdometry(calibration, numFeatures = 1000).use { vo ->
      for ((i, file) in images.withIndex()) {
        if (!currentCoroutineContext().isActive) break
        onFrame(i + 1, images.size, vo.processFile(file.path))
      }
    }
    onStatus("Done: ${images.size} images")
  } catch (e: Exception) {
    onStatus("Error: ${e.message}")
  }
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
