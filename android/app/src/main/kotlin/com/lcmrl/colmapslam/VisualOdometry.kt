package com.lcmrl.colmapslam

import android.graphics.Bitmap

/** OPENCV camera model (fx fy cx cy k1 k2 p1 p2) of the images that are processed. */
data class Calibration(
  val fx: Double,
  val fy: Double,
  val cx: Double,
  val cy: Double,
  val k1: Double = 0.0,
  val k2: Double = 0.0,
  val p1: Double = 0.0,
  val p2: Double = 0.0,
  val width: Int,
  val height: Int,
) {
  companion object {
    /** EuRoC MAV cam0 (same as calibration_euroc.yaml). */
    val EuRoC = Calibration(
      458.654, 457.296, 367.215, 248.375, -0.283408, 0.073959, 0.000194, 0.000018, 752, 480,
    )
  }
}

data class FrameResult(
  val poseUpdated: Boolean,
  val initialized: Boolean,
  /**
   * The frame is a keyframe: its median keypoint displacement since the last keyframe is
   * at least 10 px, so it was passed to the odometry. Other frames are skipped.
   */
  val isKeyframe: Boolean,
  val numMatches: Int,
  val numPoints: Int,
  val numInliers: Int,
  val timeMs: Double,
  val numKeypoints: Int,
  /** Median length (px) of the displacement vectors of the verified keypoints. */
  val medianDisplacementPx: Double,
  /** Matches with the last keyframe that passed the essential-matrix check. */
  val numVerified: Int,
  /** Focal length in use, in pixels of the processed image (fx = fy). */
  val focalPx: Double,
  /**
   * The bundle adjustment of the first keyframes just replaced the focal length (principal
   * point at the image centre, no distortion) and the odometry restarted: the trajectory
   * starts again from the identity. [baRmseBefore] and [baRmseAfter] are the reprojection
   * RMSE (px) of the adjustment, [baNumPoints] the tie points it used.
   */
  val calibrationUpdated: Boolean,
  val baRmseBefore: Double,
  val baRmseAfter: Double,
  val baNumPoints: Int,
  /** Number of the current map, it increases at every (re)initialization (own scale per map). */
  val mapId: Int,
  /** T_world_cam (camera to world), row-major 4x4. Map units (arbitrary scale, monocular). */
  val pose: DoubleArray,
  val status: String,
  /** IMU initialized (visual-inertial window adjustment running). */
  val imuReady: Boolean = false,
  /** Metric scale: metres = imuScale * map units. 0 until the IMU is initialized. */
  val imuScale: Double = 0.0,
  /** Frame with the displacement vectors (green) and the keyframe light, for display. */
  val preview: Bitmap? = null,
) {
  val x get() = pose[3]
  val y get() = pose[7]
  val z get() = pose[11]
}

/**
 * IMU configuration. [tBodyCamera]: row-major 4x4 pose of the camera in the IMU (body) frame
 * (EuRoC: T_BS of cam0). Noise densities: gyro (rad/s/sqrt(Hz)), gyro bias walk, accelerometer
 * (m/s^2/sqrt(Hz)), accelerometer bias walk. The defaults were tuned on EuRoC MH_01_easy (see ImuNoise).
 */
class ImuConfig(
  /** Null: the camera-IMU pose is unknown, its rotation is estimated online (lever arm taken as 0). */
  val tBodyCamera: DoubleArray? = null,
  val gyroNoise: Double = 5.0e-4,
  val gyroWalk: Double = 6.0e-5,
  val accNoise: Double = 6.0e-3,
  val accWalk: Double = 1.0e-3,
) {
  init {
    require(tBodyCamera == null || tBodyCamera.size == 16) { "tBodyCamera must have 16 values" }
  }

  internal fun toArray(): DoubleArray {
    val identity = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    return (tBodyCamera ?: identity) + doubleArrayOf(
      gyroNoise, gyroWalk, accNoise, accWalk, if (tBodyCamera == null) 1.0 else 0.0,
    )
  }
}

/** Result of [VisualOdometry.calibrate]. [ok] false: nothing usable, see [message]. */
data class CalibrationEstimate(
  val ok: Boolean,
  val focalPx: Double,
  val k1: Double,
  val k2: Double,
  val cx: Double,
  val cy: Double,
  /** Reprojection RMSE (px) with the initial and with the estimated intrinsics. */
  val rmseBefore: Double,
  val rmseAfter: Double,
  val keyframes: Int,
  val points: Int,
  val observations: Int,
  val iterations: Int,
  val message: String,
)

/** Solver that estimates the pose of a tracked keyframe. */
enum class Solver(val id: Int, val label: String, val shortLabel: String) {
  /** PnP (minimal solver, PoseLib) against the points of the previous keyframe only. */
  MIN_SOLVER(0, "min_solver", "MS"),

  /** PnP, then bundle adjustment over the last keyframes (poses and points). */
  WINDOW_BA(1, "window_ba", "BA"),
  ;

  fun next() = entries[(ordinal + 1) % entries.size]

  companion object {
    fun fromLabel(label: String?) = entries.firstOrNull { it.label == label } ?: MIN_SOLVER
  }
}

/**
 * Monocular visual odometry with ORB features (native, OpenCV + PoseLib).
 * Not thread safe: call from one thread at a time.
 */
class VisualOdometry(
  calibration: Calibration,
  numFeatures: Int = 1000,
  /** Images are resized by this factor before processing, intrinsics follow. */
  scale: Double = 1.0,
  /**
   * Keyframes used by the automatic focal length self-calibration (bundle adjustment), < 3 turns
   * it off (default: the camera internals are fixed). A large value only records the keyframes for
   * [calibrate], the automatic restart then never happens.
   */
  calibKeyframes: Int = 0,
  /** Constant-velocity check: a PnP pose far from the prediction is replaced by it. */
  motionCheck: Boolean = true,
  /** Fills [FrameResult.preview]. */
  private val withPreview: Boolean = true,
  /** [Solver.WINDOW_BA]: number of keyframes in the sliding window. */
  solver: Solver = Solver.MIN_SOLVER,
  windowSize: Int = 10,
  /** Constant-velocity Kalman filter on the reported pose, see [kalmanParams]. */
  kalman: Boolean = false,
  /** Filter noises: accel (fraction of step), position (fraction of step), angular accel (rad), rotation (rad), gate (chi2, 6 dof). */
  kalmanParams: DoubleArray = doubleArrayOf(0.2, 0.3, 0.005, 0.01, 22.5),
  /** Visual-inertial window adjustment ([Solver.WINDOW_BA] only): feed [addImu] and timestamps. */
  imu: ImuConfig? = null,
  /** OpenCV SIFT instead of ORB (computed natively). */
  sift: Boolean = false,
) : AutoCloseable {

  private var handle: Long = nativeCreate(
    calibration.fx, calibration.fy, calibration.cx, calibration.cy,
    calibration.k1, calibration.k2, calibration.p1, calibration.p2,
    calibration.width, calibration.height, numFeatures, scale, calibKeyframes,
    motionCheck, solver.id, windowSize, kalman, kalmanParams, imu?.toArray(), sift,
  )

  /**
   * Processes an image file (any format OpenCV reads), read as grayscale. [timestamp]: time of
   * the image in seconds, same clock as [addImu] (negative: unknown, no IMU for this frame).
   */
  fun processFile(path: String, timestamp: Double = -1.0): FrameResult =
    unpack(nativeProcessFile(handle, path, timestamp))

  /** Processes raw 8-bit grayscale pixels, e.g. the Y plane of a camera frame. */
  fun processGray(
    pixels: ByteArray, width: Int, height: Int, rowStride: Int = width, timestamp: Double = -1.0,
  ): FrameResult = unpack(nativeProcessGray(handle, pixels, width, height, rowStride, timestamp))

  /**
   * Like [processGray] with the local features computed outside (see [AlikedExtractor]): they
   * replace the ORB extraction, matching then uses the L2 distance of the descriptors. The
   * keypoints are in pixels of the processed image (image times the `scale` of this object).
   */
  fun processGrayFeatures(
    pixels: ByteArray, width: Int, height: Int, rowStride: Int, timestamp: Double,
    features: ExtractedFeatures,
  ): FrameResult = unpack(
    nativeProcessGrayFeatures(
      handle, pixels, width, height, rowStride, timestamp, features.points, features.descriptors,
      features.count, features.dim,
    ),
  )

  /** One IMU sample: time (s), gyroscope (rad/s), accelerometer (m/s^2, gravity included). */
  fun addImu(t: Double, gx: Double, gy: Double, gz: Double, ax: Double, ay: Double, az: Double) =
    nativeAddImu(handle, t, gx, gy, gz, ax, ay, az)

  /**
   * Camera pose in the IMU frame (row-major 4x4 T_bc): the given one, or the one estimated at the
   * start (rotation only). Null while it is being estimated or without IMU.
   */
  fun imuExtrinsics(): DoubleArray? = nativeImuExtrinsics(handle)

  fun reset() = nativeReset(handle)

  /**
   * Camera calibration (f, k1, k2; principal point at the image centre) by bundle adjustment of
   * the keyframes recorded since the last initialization. Needs `calibKeyframes` large, see above.
   * With [apply], a successful estimate becomes the intrinsics of the odometry and tracking
   * restarts with them (next round). Takes seconds with many keyframes, not for the main thread.
   */
  fun calibrate(apply: Boolean = false): CalibrationEstimate {
    val v = nativeCalibrate(handle, apply)
    return CalibrationEstimate(
      ok = v[0] != 0.0, focalPx = v[1], k1 = v[2], k2 = v[3], cx = v[4], cy = v[5],
      rmseBefore = v[6], rmseAfter = v[7], keyframes = v[8].toInt(), points = v[9].toInt(),
      observations = v[10].toInt(), iterations = v[11].toInt(), message = nativeLastStatus(handle),
    )
  }

  override fun close() {
    if (handle != 0L) {
      nativeDestroy(handle)
      handle = 0L
    }
  }

  private fun unpack(v: DoubleArray): FrameResult = FrameResult(
    poseUpdated = v[0] != 0.0,
    initialized = v[1] != 0.0,
    isKeyframe = v[2] != 0.0,
    numMatches = v[3].toInt(),
    numPoints = v[4].toInt(),
    numInliers = v[5].toInt(),
    timeMs = v[6],
    numKeypoints = v[7].toInt(),
    medianDisplacementPx = v[8],
    numVerified = v[9].toInt(),
    focalPx = v[26],
    calibrationUpdated = v[27] != 0.0,
    baRmseBefore = v[28],
    baRmseAfter = v[29],
    baNumPoints = v[30].toInt(),
    mapId = v[31].toInt(),
    imuScale = v[32],
    imuReady = v[33] != 0.0,
    pose = v.copyOfRange(10, 26),
    status = nativeLastStatus(handle),
    preview = if (withPreview) readPreview() else null,
  )

  // nativePreview returns [width, height, ARGB pixels...]
  private fun readPreview(): Bitmap? {
    val data = nativePreview(handle) ?: return null
    val w = data[0]
    val h = data[1]
    return Bitmap.createBitmap(data, 2, w, w, h, Bitmap.Config.ARGB_8888)
  }

  private external fun nativeCreate(
    fx: Double, fy: Double, cx: Double, cy: Double,
    k1: Double, k2: Double, p1: Double, p2: Double,
    width: Int, height: Int, numFeatures: Int, scale: Double, calibKeyframes: Int,
    motionCheck: Boolean, solver: Int, windowSize: Int,
    kalman: Boolean, kalmanParams: DoubleArray, imuParams: DoubleArray?, sift: Boolean,
  ): Long

  private external fun nativeDestroy(handle: Long)
  private external fun nativeReset(handle: Long)
  private external fun nativeCalibrate(handle: Long, apply: Boolean): DoubleArray
  private external fun nativeProcessFile(handle: Long, path: String, timestamp: Double): DoubleArray
  private external fun nativeProcessGray(
    handle: Long, data: ByteArray, width: Int, height: Int, rowStride: Int, timestamp: Double,
  ): DoubleArray
  private external fun nativeProcessGrayFeatures(
    handle: Long, data: ByteArray, width: Int, height: Int, rowStride: Int, timestamp: Double,
    points: FloatArray, desc: FloatArray, n: Int, dim: Int,
  ): DoubleArray
  private external fun nativeAddImu(
    handle: Long, t: Double, gx: Double, gy: Double, gz: Double, ax: Double, ay: Double, az: Double,
  )
  private external fun nativeImuExtrinsics(handle: Long): DoubleArray?
  private external fun nativeLastStatus(handle: Long): String
  private external fun nativePreview(handle: Long): IntArray?

  companion object {
    init {
      System.loadLibrary("cslam_vo")
    }
  }
}
