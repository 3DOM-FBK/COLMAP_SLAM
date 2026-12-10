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
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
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
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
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
    // ONNX model of the ALIKED extractor: <external files dir>/models/*.onnx
    val modelsDir = File(getExternalFilesDir(null), "models").apply { mkdirs() }
    // adb shell am start -n com.lcmrl.colmapslam/.MainActivity --ez autorun true
    // Optional: --es solver window_ba (default min_solver)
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
        AppRoot(datasetDir, modelsDir, autorun, intent.getStringExtra("solver"))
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

private enum class Screen { SETUP, RUN }

private enum class StartMode { SIMULATOR, CAMERA }

/** Settings for a run started with adb (autorun): dataset/options.txt, solver from the intent. */
private fun settingsFromOptions(dir: File, solverLabel: String?): RunSettings {
  val o = readKeyValues(File(dir, "options.txt"))
  return RunSettings(
    // Autorun keeps ORB unless the options ask for ALIKED, so older experiments stay comparable.
    features = if (o["features"] != null) FeatureType.fromLabel(o["features"]) else FeatureType.ORB,
    numFeatures = o["num_features"]?.toIntOrNull() ?: 1000,
    solver = Solver.fromLabel(solverLabel),
    windowSize = o["window_size"]?.toIntOrNull() ?: 10,
    useImu = o["use_imu"] != "0",
  ).normalized()
}

/** Start window first (the choices are remembered), then the run screen. adb autorun skips it. */
@Composable
private fun AppRoot(datasetDir: File, modelsDir: File, autorun: Boolean, solverExtra: String?) {
  val context = LocalContext.current
  val store = remember { SettingsStore(context) }
  var settings by remember {
    mutableStateOf(if (autorun) settingsFromOptions(datasetDir, solverExtra) else store.load())
  }
  var screen by remember { mutableStateOf(if (autorun) Screen.RUN else Screen.SETUP) }
  var mode by remember { mutableStateOf(if (autorun) StartMode.SIMULATOR else null) }
  when (screen) {
    Screen.SETUP -> SetupScreen(
      settings, modelsDir,
      onChange = { settings = it; store.save(it) },
      onStart = { mode = it; screen = Screen.RUN },
    )
    Screen.RUN -> OdometryScreen(
      datasetDir, modelsDir, settings, mode,
      onSetup = { mode = null; screen = Screen.SETUP },
    )
  }
}

@Composable
private fun SetupScreen(
  settings: RunSettings,
  modelsDir: File,
  onChange: (RunSettings) -> Unit,
  onStart: (StartMode) -> Unit,
) {
  val model = findAlikedModel(modelsDir)
  var featuresText by remember { mutableStateOf(settings.numFeatures.toString()) }
  var windowText by remember { mutableStateOf(settings.windowSize.toString()) }
  val ba = settings.solver == Solver.WINDOW_BA
  val aliked = settings.features == FeatureType.ALIKED
  val featuresOk = featuresText.toIntOrNull()?.let { it in 100..5000 } == true
  val windowOk = !ba || windowText.toIntOrNull()?.let { it in 3..30 } == true
  val modelOk = !aliked || model != null

  Column(
    Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding()
      .verticalScroll(rememberScrollState()).padding(16.dp),
    verticalArrangement = Arrangement.spacedBy(14.dp),
  ) {
    Text("Monocular visual odometry", style = MaterialTheme.typography.titleLarge)

    Text("Local features", style = MaterialTheme.typography.titleMedium)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      FeatureType.entries.forEach { f ->
        FilterChip(
          selected = settings.features == f,
          onClick = { onChange(settings.copy(features = f)) },
          label = { Text(f.label) },
        )
      }
    }
    if (aliked) {
      Text(
        if (model != null) {
          "ALIKED model: ${model.name} (${model.length() / 1024} kB)"
        } else {
          "ALIKED model not found. Copy an ONNX extractor (images -> keypoints, descriptors) to " +
            "${modelsDir.path}/ or choose ORB."
        },
        style = MaterialTheme.typography.bodySmall,
        color = if (model != null) Color.Unspecified else MaterialTheme.colorScheme.error,
      )
    }

    OutlinedTextField(
      value = featuresText,
      onValueChange = { text ->
        val digits = text.filter { c -> c.isDigit() }.take(4)
        featuresText = digits
        digits.toIntOrNull()?.let { n -> if (n in 100..5000) onChange(settings.copy(numFeatures = n)) }
      },
      label = { Text("Number of features") },
      supportingText = { Text("100 - 5000 per image") },
      isError = !featuresOk,
      singleLine = true,
      keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
    )

    Text("Solver", style = MaterialTheme.typography.titleMedium)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      Solver.entries.forEach { s ->
        FilterChip(
          selected = settings.solver == s,
          onClick = { onChange(settings.copy(solver = s)) },
          label = { Text(if (s == Solver.MIN_SOLVER) "Minimal solver (MS)" else "Windowed BA (BA)") },
        )
      }
    }
    if (ba) {
      OutlinedTextField(
        value = windowText,
        onValueChange = { text ->
          val digits = text.filter { c -> c.isDigit() }.take(2)
          windowText = digits
          digits.toIntOrNull()?.let { n -> if (n in 3..30) onChange(settings.copy(windowSize = n)) }
        },
        label = { Text("Window size (keyframes)") },
        supportingText = { Text("3 - 30") },
        isError = !windowOk,
        singleLine = true,
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
      )
    }

    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
      Switch(
        checked = settings.useImu && ba,
        enabled = ba,
        onCheckedChange = { onChange(settings.copy(useImu = it)) },
      )
      Column {
        Text("Use IMU data", style = MaterialTheme.typography.titleMedium)
        Text(
          if (ba) {
            "Windowed BA only. Simulator: dataset/imu.txt + extrinsics.txt. " +
              "The camera mode has no IMU input yet."
          } else {
            "Needs the windowed BA."
          },
          style = MaterialTheme.typography.bodySmall,
        )
      }
    }

    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      Button(
        enabled = featuresOk && windowOk && modelOk,
        onClick = { onStart(StartMode.SIMULATOR) },
      ) { Text("Run simulator") }
      Button(
        enabled = featuresOk && windowOk && modelOk,
        onClick = { onStart(StartMode.CAMERA) },
      ) { Text("Run (camera)") }
    }
  }
}

@Composable
private fun OdometryScreen(
  datasetDir: File,
  modelsDir: File,
  settings: RunSettings,
  initialMode: StartMode?,
  onSetup: () -> Unit,
) {
  val context = LocalContext.current
  val scope = rememberCoroutineScope()
  val trajectory = remember { mutableStateListOf<TrackPoint>() }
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
          modelsDir,
          settings,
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
        val modelFile = if (settings.features == FeatureType.ALIKED) findAlikedModel(modelsDir) else null
        if (settings.features == FeatureType.ALIKED && modelFile == null) {
          finish("ALIKED model not found in ${modelsDir.path}")
          return@launch
        }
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
          settings = settings,
          alikedModel = modelFile,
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

  LaunchedEffect(Unit) {
    when (initialMode) {
      StartMode.SIMULATOR -> startSimulator()
      StartMode.CAMERA -> {
        val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
          PackageManager.PERMISSION_GRANTED
        if (granted) startCamera() else cameraPermission.launch(Manifest.permission.CAMERA)
      }
      null -> Unit
    }
  }

  Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().padding(16.dp)) {
    Text("Monocular visual odometry", style = MaterialTheme.typography.titleLarge)
    Text(
      "${settings.features.label}, ${settings.numFeatures} features, ${settings.solver.shortLabel}" +
        (if (settings.solver == Solver.WINDOW_BA) " (window ${settings.windowSize})" else "") +
        ", IMU ${if (settings.useImu && settings.solver == Solver.WINDOW_BA) "on" else "off"}",
      style = MaterialTheme.typography.labelMedium,
    )
    Text(status, style = MaterialTheme.typography.bodyMedium)
    Text(info, style = MaterialTheme.typography.bodySmall)
    Row(
      Modifier.padding(vertical = 8.dp),
      horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
      Button(enabled = !running, contentPadding = compactPadding, onClick = { startSimulator() }) {
        Text("Run simulator")
      }
      Button(
        enabled = !running,
        contentPadding = compactPadding,
        onClick = {
          val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
          if (granted) startCamera() else cameraPermission.launch(Manifest.permission.CAMERA)
        },
      ) { Text("Run") }
      Button(enabled = running, contentPadding = compactPadding, onClick = { stopAction?.invoke() }) {
        Text("Stop")
      }
      Button(enabled = !running, contentPadding = compactPadding, onClick = onSetup) { Text("Setup") }
    }
    Box(Modifier.fillMaxWidth().weight(1f)) {
      TrajectoryView3D(trajectory, Modifier.fillMaxSize())
      Text(
        "drag: rotate  pinch: zoom  double tap: reset",
        style = MaterialTheme.typography.labelSmall,
        modifier = Modifier.align(Alignment.BottomStart),
      )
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
  modelsDir: File,
  settings: RunSettings,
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
  // Features, solver, window size and IMU come from the start window (settings). Optional
  // dataset/options.txt: scale, calib_keyframes (< 3: no self-calibration), motion_check, kalman...
  val options = readKeyValues(File(dir, "options.txt"))
  val solver = settings.solver
  val numFeatures = settings.numFeatures
  val windowSize = settings.windowSize
  val scale = options["scale"]?.toDoubleOrNull() ?: 1.0
  val calibKeyframes = options["calib_keyframes"]?.toIntOrNull() ?: 10
  val motionCheck = options["motion_check"] != "0"
  // Kalman filter on the reported pose: kalman=1, noises kalman_accel, kalman_pos, kalman_ang_accel,
  // kalman_rot, kalman_gate (defaults 0.2 0.3 0.005 0.01 22.5).
  val kalman = options["kalman"] == "1"
  val kalmanParams = doubleArrayOf(
    options["kalman_accel"]?.toDoubleOrNull() ?: 0.2,
    options["kalman_pos"]?.toDoubleOrNull() ?: 0.3,
    options["kalman_ang_accel"]?.toDoubleOrNull() ?: 0.005,
    options["kalman_rot"]?.toDoubleOrNull() ?: 0.01,
    options["kalman_gate"]?.toDoubleOrNull() ?: 22.5,
  )
  // Optional dataset/groundtruth.txt: "<image file name without extension> x y z" (metres).
  val groundTruth = loadGroundTruth(File(dir, "groundtruth.txt"))
  // Optional IMU (used by the window_ba solver, use_imu=0 in options.txt turns it off):
  //   dataset/imu.txt         "t gx gy gz ax ay az" per line, t in nanoseconds or seconds,
  //                           gyro rad/s, accelerometer m/s^2 (EuRoC imu0 order)
  //   dataset/extrinsics.txt  16 numbers, row-major 4x4 pose of the camera in the IMU frame (T_BS)
  // The image time is the file name (nanoseconds, as in EuRoC) or seconds.
  val imuSamples = if (!settings.useImu) emptyList() else loadImu(File(dir, "imu.txt"))
  val extrinsics = File(dir, "extrinsics.txt").takeIf { it.exists() }
    ?.readText()?.trim()?.split(Regex("[\\s,]+"))?.mapNotNull { it.toDoubleOrNull() }
  val imu = if (solver == Solver.WINDOW_BA && imuSamples.isNotEmpty() && extrinsics?.size == 16) {
    ImuConfig(
      extrinsics.toDoubleArray(),
      gyroNoise = options["imu_gyro_noise"]?.toDoubleOrNull() ?: 1.7e-3,
      gyroWalk = options["imu_gyro_walk"]?.toDoubleOrNull() ?: 1.9e-4,
      accNoise = options["imu_acc_noise"]?.toDoubleOrNull() ?: 2.0e-2,
      accWalk = options["imu_acc_walk"]?.toDoubleOrNull() ?: 3.0e-3,
    )
  } else {
    null
  }

  // ALIKED: the extractor runs here (ONNX Runtime), the odometry gets the keypoints and descriptors.
  var extractor: AlikedExtractor? = null
  if (settings.features == FeatureType.ALIKED) {
    val model = findAlikedModel(modelsDir)
    if (model == null) {
      onStatus(
        "ALIKED model not found: copy an ONNX extractor to ${modelsDir.path}/ or choose ORB.",
      )
      return
    }
    try {
      extractor = AlikedExtractor(model, numFeatures)
    } catch (e: Exception) {
      onStatus("Cannot load the ALIKED model ${model.name}: ${e.message}")
      return
    }
    Log.i("VOEval", "ALIKED ${extractor.description}")
  }

  onStatus("Running on ${images.size} images (${bounds.outWidth}x${bounds.outHeight})")
  val keyframes = mutableListOf<EvalPoint>()
  val events = mutableListOf<String>()
  var lost = 0
  var processed = 0
  try {
    VisualOdometry(
      calibration, numFeatures, scale, calibKeyframes, motionCheck,
      solver = solver, windowSize = windowSize, kalman = kalman, kalmanParams = kalmanParams,
      imu = imu,
    ).use { vo ->
      var nextImu = 0
      for ((i, file) in images.withIndex()) {
        if (!currentCoroutineContext().isActive) break
        val name = file.nameWithoutExtension
        val time = imageTime(name)
        if (imu != null && time >= 0) {  // the IMU samples up to the image time
          while (nextImu < imuSamples.size && imuSamples[nextImu][0] <= time) {
            val s = imuSamples[nextImu++]
            vo.addImu(s[0], s[1], s[2], s[3], s[4], s[5], s[6])
          }
        }
        val frameTime = if (imu != null) time else -1.0
        val r = if (extractor != null) {
          val g = decodeGray(file) ?: error("Cannot read ${file.name}")
          vo.processGrayFeatures(
            g.pixels, g.width, g.height, g.width, frameTime,
            extractor.extract(g.pixels, g.width, g.height, g.width, scale),
          )
        } else {
          vo.processFile(file.path, frameTime)
        }
        onFrame(i + 1, images.size, r)
        processed++
        if (r.status.startsWith("tracking lost")) lost++
        if (r.calibrationUpdated || r.status.startsWith("self-calibration") ||
          r.status.contains("IMU initialized")
        ) {
          events += "frame ${i + 1} ($name): ${r.status}"
        }
        if (r.initialized && r.isKeyframe && r.poseUpdated) {
          keyframes += EvalPoint(
            r.mapId, name, doubleArrayOf(r.x, r.y, r.z), groundTruth[name], r.imuScale,
          )
        }
      }
    }
    val report = buildReport(
      dir, images.size, processed, lost, calibration, calibKeyframes, motionCheck, numFeatures, scale,
      "${settings.features.label}, " + solver.label +
        (if (solver == Solver.WINDOW_BA) " (window $windowSize)" else "") +
        (if (kalman) ", kalman ${kalmanParams.joinToString(" ")}" else "") +
        (if (imu != null) ", IMU (${imuSamples.size} samples)" else ""),
      events, keyframes, groundTruth.isNotEmpty(),
    )
    onStatus(report)
  } catch (e: Exception) {
    onStatus("Error: ${e.message}")
  } finally {
    extractor?.close()
  }
}

private class GrayImage(val pixels: ByteArray, val width: Int, val height: Int)

/** 8-bit luma of an image file (for the ALIKED extractor). */
private fun decodeGray(file: File): GrayImage? {
  val bitmap = BitmapFactory.decodeFile(file.path) ?: return null
  val w = bitmap.width
  val h = bitmap.height
  val argb = IntArray(w * h)
  bitmap.getPixels(argb, 0, w, 0, 0, w, h)
  bitmap.recycle()
  val gray = ByteArray(w * h)
  for (i in argb.indices) {
    val c = argb[i]
    gray[i] = (0.299 * ((c shr 16) and 0xFF) + 0.587 * ((c shr 8) and 0xFF) + 0.114 * (c and 0xFF)).toInt().toByte()
  }
  return GrayImage(gray, w, h)
}

private class EvalPoint(
  val map: Int,
  val name: String,
  val est: DoubleArray,
  val gt: DoubleArray?,
  /** Metric scale from the IMU (metres per map unit), 0 if the IMU was not initialized. */
  val imuScale: Double = 0.0,
)

/** Image time in seconds from a file name: nanoseconds (EuRoC) or seconds, -1 if not a number. */
private fun imageTime(name: String): Double {
  val v = name.toDoubleOrNull() ?: return -1.0
  return if (v > 1e12) v * 1e-9 else v
}

/** IMU samples [t (s), gx, gy, gz, ax, ay, az] from a text file, sorted by time. */
private fun loadImu(file: File): List<DoubleArray> {
  if (!file.exists()) return emptyList()
  val out = ArrayList<DoubleArray>()
  for (line in file.readLines()) {
    val f = line.trim().split(Regex("[\\s,]+")).mapNotNull { it.toDoubleOrNull() }
    if (f.size < 7) continue
    out += doubleArrayOf(if (f[0] > 1e12) f[0] * 1e-9 else f[0], f[1], f[2], f[3], f[4], f[5], f[6])
  }
  return out.sortedBy { it[0] }
}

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
  solverText: String,
  events: List<String>,
  keyframes: List<EvalPoint>,
  hasGroundTruth: Boolean,
): String {
  val lines = mutableListOf<String>()
  lines += "Images: $processed/$numImages processed, features $numFeatures, scale $scale, " +
    "calib_keyframes $calibKeyframes, motion_check ${if (motionCheck) 1 else 0}, solver $solverText"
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
    // Metric check of the IMU scale: positions times the median IMU scale should fit the
    // ground truth with a Sim3 scale near 1.
    val ready = withGt.filter { it.imuScale > 0 }
    if (ready.size >= 3) {
      val s = ready.map { it.imuScale }.sorted()[ready.size / 2]
      val a = TrajectoryEvaluator.align(
        ready.flatMap { p -> p.est.map { it * s } }.toDoubleArray(),
        ready.flatMap { it.gt!!.asList() }.toDoubleArray(),
      )
      lines += "  IMU-ready keyframes ${ready.size}, IMU scale (median) %.4f; positions x scale: ".format(s) +
        (a?.let { "ATE RMSE %.3f m, fitted scale %.4f (1.0 = IMU scale matches the ground truth)".format(it.rmse, it.scale) }
          ?: "no alignment")
    }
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

private val compactPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp)

/**
 * 3D view of the trajectory (orbit camera): drag to rotate, pinch to zoom, double tap to
 * reset. The world frame is the first camera frame (OpenCV axes), drawn with Y pointing up:
 * x right, -y up, z forward. Axes at the origin: X red, up green, Z blue. The trajectory
 * fades from light (start) to dark green (now), the orange dot is the current position.
 */
@Composable
private fun TrajectoryView3D(trackPoints: List<TrackPoint>, modifier: Modifier) {
  var yaw by remember { mutableFloatStateOf(0.6f) }
  var pitch by remember { mutableFloatStateOf(0.5f) }
  var zoom by remember { mutableFloatStateOf(1f) }
  Canvas(
    modifier
      .pointerInput(Unit) {
        detectTransformGestures { _, pan, z, _ ->
          yaw += pan.x * 0.01f
          pitch = (pitch + pan.y * 0.01f).coerceIn(-1.5f, 1.5f)
          zoom = (zoom * z).coerceIn(0.2f, 10f)
        }
      }
      .pointerInput(Unit) {
        detectTapGestures(onDoubleTap = {
          yaw = 0.6f
          pitch = 0.5f
          zoom = 1f
        })
      },
  ) {
    // Display frame: x right, y up, z forward.
    val pts = trackPoints.map { Triple(it.x, -it.y, it.z) }
    val first = pts.firstOrNull() ?: Triple(0f, 0f, 0f)
    val all = if (pts.isEmpty()) listOf(first) else pts
    val lo = floatArrayOf(minOf(0f, all.minOf { it.first }), minOf(0f, all.minOf { it.second }),
      minOf(0f, all.minOf { it.third }))
    val hi = floatArrayOf(maxOf(0f, all.maxOf { it.first }), maxOf(0f, all.maxOf { it.second }),
      maxOf(0f, all.maxOf { it.third }))
    val c = floatArrayOf((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
    val radius = maxOf(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-3f) / 2
    val dist = 2.5f * radius / zoom
    val focal = 1.2f * minOf(size.width, size.height)
    val cosY = kotlin.math.cos(yaw)
    val sinY = kotlin.math.sin(yaw)
    val cosP = kotlin.math.cos(pitch)
    val sinP = kotlin.math.sin(pitch)

    // World (display frame) -> screen, null if behind the camera.
    fun project(x: Float, y: Float, z: Float): Offset? {
      val px = x - c[0]
      val py = y - c[1]
      val pz = z - c[2]
      val x1 = px * cosY + pz * sinY
      val z1 = -px * sinY + pz * cosY
      val y2 = py * cosP - z1 * sinP
      val z2 = py * sinP + z1 * cosP
      val depth = z2 + dist
      if (depth < 0.05f * radius) return null
      val s = focal / depth
      return Offset(size.width / 2 + x1 * s, size.height / 2 - y2 * s)
    }

    fun line(a: Triple<Float, Float, Float>, b: Triple<Float, Float, Float>, color: Color, w: Float) {
      val p = project(a.first, a.second, a.third) ?: return
      val q = project(b.first, b.second, b.third) ?: return
      drawLine(color, p, q, strokeWidth = w)
    }

    // Ground grid under the trajectory.
    val grid = Color(0x33000000)
    val floor = lo[1]
    val n = 10
    for (i in 0..n) {
      val t = -radius + 2 * radius * i / n
      line(Triple(c[0] + t, floor, c[2] - radius), Triple(c[0] + t, floor, c[2] + radius), grid, 1f)
      line(Triple(c[0] - radius, floor, c[2] + t), Triple(c[0] + radius, floor, c[2] + t), grid, 1f)
    }
    // Axes at the origin (first camera).
    val a = 0.3f * radius
    line(Triple(0f, 0f, 0f), Triple(a, 0f, 0f), Color(0xFFD32F2F), 3f)
    line(Triple(0f, 0f, 0f), Triple(0f, a, 0f), Color(0xFF388E3C), 3f)
    line(Triple(0f, 0f, 0f), Triple(0f, 0f, a), Color(0xFF1976D2), 3f)

    if (pts.size < 2) return@Canvas
    for (k in 1 until pts.size) {
      val t = k.toFloat() / (pts.size - 1)
      val color = Color(0xFFA5D6A7).let { light ->
        val dark = Color(0xFF1B5E20)
        Color(
          light.red + (dark.red - light.red) * t,
          light.green + (dark.green - light.green) * t,
          light.blue + (dark.blue - light.blue) * t,
        )
      }
      line(pts[k - 1], pts[k], color, 3f)
    }
    project(first.first, first.second, first.third)?.let { drawCircle(Color(0xFF1976D2), 6f, it) }
    val last = pts.last()
    project(last.first, last.second, last.third)?.let { drawCircle(Color(0xFFE65100), 8f, it) }
  }
}
