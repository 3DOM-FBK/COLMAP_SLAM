package com.lcmrl.colmapslam

import android.graphics.BitmapFactory
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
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
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Runs the monocular ORB visual odometry on an image sequence stored on the device:
 *
 *   <app external files dir>/dataset/  png or jpg images, processed in name order
 *   <app external files dir>/dataset/calibration.txt  (optional)
 *
 * On the device the external files dir is
 * /sdcard/Android/data/com.lcmrl.colmapslam/files
 *
 * calibration.txt: one line "fx fy cx cy k1 k2 p1 p2" (OPENCV model, pixels of the
 * original images). Without it, the EuRoC cam0 calibration is used.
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

@Composable
private fun OdometryScreen(datasetDir: File) {
  val scope = rememberCoroutineScope()
  val trajectory = remember { mutableStateListOf<Offset>() } // (x, z): top view
  var job by remember { mutableStateOf<Job?>(null) }
  var status by remember { mutableStateOf("Put images in ${datasetDir.path}") }
  var info by remember { mutableStateOf("") }

  Column(Modifier.fillMaxSize().statusBarsPadding().padding(16.dp)) {
    Text("Monocular ORB visual odometry", style = MaterialTheme.typography.titleLarge)
    Text(status, style = MaterialTheme.typography.bodyMedium)
    Text(info, style = MaterialTheme.typography.bodySmall)
    Row(Modifier.padding(vertical = 8.dp)) {
      Button(
        enabled = job?.isActive != true,
        onClick = {
          trajectory.clear()
          job = scope.launch(Dispatchers.Default) {
            runSequence(datasetDir, onStatus = { s -> withContext(Dispatchers.Main) { status = s } },
              onFrame = { i, n, r ->
                withContext(Dispatchers.Main) {
                  if (r.initialized) trajectory.add(Offset(r.x.toFloat(), r.z.toFloat()))
                  info = "frame $i/$n  ${"%.0f".format(r.timeMs)} ms  kp ${r.numKeypoints}  " +
                    "matches ${r.numMatches}  inliers ${r.numInliers}  ${r.status}" +
                    if (r.isKeyframe) "  [KF]" else ""
                }
              })
          }
        },
      ) { Text("Run") }
      Button(
        enabled = job?.isActive == true,
        onClick = { job?.cancel() },
        modifier = Modifier.padding(start = 8.dp),
      ) { Text("Stop") }
    }
    TrajectoryView(trajectory, Modifier.fillMaxWidth().weight(1f))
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

@Composable
private fun TrajectoryView(points: List<Offset>, modifier: Modifier) {
  Canvas(modifier) {
    if (points.size < 2) return@Canvas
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
