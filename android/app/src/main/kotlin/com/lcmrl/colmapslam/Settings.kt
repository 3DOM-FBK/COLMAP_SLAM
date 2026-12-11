package com.lcmrl.colmapslam

import android.content.Context
import java.io.File

/** Local features used by the odometry. */
enum class FeatureType(val label: String) {
  /** Learned keypoints and 128-D descriptors from an ONNX model, see [AlikedExtractor]. */
  ALIKED("ALIKED"),

  /** Binary ORB features (OpenCV). */
  ORB("ORB"),

  /** OpenCV SIFT (float descriptors, computed natively). */
  SIFT("SIFT"),
  ;

  companion object {
    fun fromLabel(label: String?) = entries.firstOrNull { it.label.equals(label, ignoreCase = true) } ?: ALIKED
  }
}

/** Choices made in the start window. */
data class RunSettings(
  val features: FeatureType = FeatureType.ALIKED,
  /** Features per image (ORB: requested count, ALIKED: at most this many of the model's output). */
  val numFeatures: Int = 1000,
  val solver: Solver = Solver.WINDOW_BA,
  /** Keyframes of the windowed bundle adjustment ([Solver.WINDOW_BA] only). */
  val windowSize: Int = 10,
  /** Use IMU data if available (simulator: dataset/imu.txt + extrinsics.txt; [Solver.WINDOW_BA] only). */
  val useImu: Boolean = true,
  /** Reject PnP poses far from the constant-velocity prediction (replaced by the prediction). */
  val motionCheck: Boolean = false,
  /** IMU: camera-IMU pose known (dataset/extrinsics.txt) or estimated online (rotation only). */
  val imuExtrinsicsKnown: Boolean = true,
  /** Constant-velocity Kalman filter on the reported pose. */
  val kalman: Boolean = false,
) {
  fun normalized() = copy(
    numFeatures = numFeatures.coerceIn(100, 5000),
    windowSize = windowSize.coerceIn(3, 30),
  )
}

/** Remembers the last choices of the start window. */
class SettingsStore(context: Context) {
  private val prefs = context.getSharedPreferences("run_settings", Context.MODE_PRIVATE)

  fun load() = RunSettings(
    features = FeatureType.fromLabel(prefs.getString("features", null)),
    numFeatures = prefs.getInt("numFeatures", 1000),
    solver = Solver.fromLabel(prefs.getString("solver", Solver.WINDOW_BA.label)),
    windowSize = prefs.getInt("windowSize", 10),
    useImu = prefs.getBoolean("useImu", true),
    motionCheck = prefs.getBoolean("motionCheck", false),
    imuExtrinsicsKnown = prefs.getBoolean("imuExtrinsicsKnown", true),
    kalman = prefs.getBoolean("kalman", false),
  ).normalized()

  fun save(s: RunSettings) {
    prefs.edit()
      .putString("features", s.features.label)
      .putInt("numFeatures", s.numFeatures)
      .putString("solver", s.solver.label)
      .putInt("windowSize", s.windowSize)
      .putBoolean("useImu", s.useImu)
      .putBoolean("motionCheck", s.motionCheck)
      .putBoolean("imuExtrinsicsKnown", s.imuExtrinsicsKnown)
      .putBoolean("kalman", s.kalman)
      .apply()
  }
}

/** The ALIKED model: the first *.onnx file in <external files dir>/models/. */
fun findAlikedModel(modelsDir: File): File? =
  modelsDir.listFiles { f -> f.isFile && f.extension.equals("onnx", ignoreCase = true) }
    ?.minByOrNull { it.name }
