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
  /** T_world_cam (camera to world), row-major 4x4. Arbitrary scale (monocular). */
  val pose: DoubleArray,
  val status: String,
  /** Frame with the displacement vectors (green) and the keyframe light, for display. */
  val preview: Bitmap? = null,
) {
  val x get() = pose[3]
  val y get() = pose[7]
  val z get() = pose[11]
}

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
  /** Keyframes used by the focal length self-calibration (bundle adjustment), < 3 turns it off. */
  calibKeyframes: Int = 10,
  /** Constant-velocity check: a PnP pose far from the prediction is replaced by it. */
  motionCheck: Boolean = true,
  /** Fills [FrameResult.preview]. */
  private val withPreview: Boolean = true,
  /** [Solver.WINDOW_BA]: number of keyframes in the sliding window. */
  solver: Solver = Solver.MIN_SOLVER,
  windowSize: Int = 10,
) : AutoCloseable {

  private var handle: Long = nativeCreate(
    calibration.fx, calibration.fy, calibration.cx, calibration.cy,
    calibration.k1, calibration.k2, calibration.p1, calibration.p2,
    calibration.width, calibration.height, numFeatures, scale, calibKeyframes,
    motionCheck, solver.id, windowSize,
  )

  /** Processes an image file (any format OpenCV reads), read as grayscale. */
  fun processFile(path: String): FrameResult = unpack(nativeProcessFile(handle, path))

  /** Processes raw 8-bit grayscale pixels, e.g. the Y plane of a camera frame. */
  fun processGray(pixels: ByteArray, width: Int, height: Int, rowStride: Int = width): FrameResult =
    unpack(nativeProcessGray(handle, pixels, width, height, rowStride))

  fun reset() = nativeReset(handle)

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
  ): Long

  private external fun nativeDestroy(handle: Long)
  private external fun nativeReset(handle: Long)
  private external fun nativeProcessFile(handle: Long, path: String): DoubleArray
  private external fun nativeProcessGray(
    handle: Long, data: ByteArray, width: Int, height: Int, rowStride: Int,
  ): DoubleArray
  private external fun nativeLastStatus(handle: Long): String
  private external fun nativePreview(handle: Long): IntArray?

  companion object {
    init {
      System.loadLibrary("cslam_vo")
    }
  }
}
