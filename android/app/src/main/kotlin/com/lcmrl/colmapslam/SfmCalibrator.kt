package com.lcmrl.colmapslam

/** Result of [SfmCalibrator.run]. [ok] false: nothing usable, see [message]. */
data class SfmCalibration(
  val ok: Boolean,
  val focalPx: Double,
  val k1: Double,
  val k2: Double,
  val cx: Double,
  val cy: Double,
  /** Reprojection RMSE (px) of the first and of the last bundle adjustment. */
  val rmseBefore: Double,
  val rmseAfter: Double,
  val images: Int,
  val registered: Int,
  val pairs: Int,
  val verifiedPairs: Int,
  val tracks: Int,
  val points: Int,
  val observations: Int,
  val rounds: Int,
  val message: String,
)

/**
 * Camera calibration from still images: local features of every image, exhaustive matching of all
 * the pairs (not only consecutive ones), tracks, a small reconstruction and a Ceres bundle
 * adjustment of poses, points and intrinsics (f, k1, k2), repeated with the new intrinsics.
 * See calibration_sfm.h. Not thread safe except [progress].
 */
class SfmCalibrator(
  width: Int,
  height: Int,
  /** Starting intrinsics (only the focal length and k1, k2 are used). */
  start: Calibration,
  rounds: Int = 3,
  /** Keep f, k1, k2 at the starting values (only the reprojection error is measured). */
  fixIntrinsics: Boolean = false,
) : AutoCloseable {
  private var handle: Long = nativeCreate(width, height, start.fx, start.k1, start.k2, rounds, fixIntrinsics)

  /** ORB (or SIFT) features computed natively. */
  fun addImageOrb(
    gray: ByteArray, width: Int, height: Int, rowStride: Int, numFeatures: Int, sift: Boolean = false,
  ) = nativeAddOrb(handle, gray, width, height, rowStride, numFeatures, sift)

  /** Features computed outside (ALIKED), see [AlikedExtractor]. */
  fun addImageFeatures(f: ExtractedFeatures) = nativeAddFeatures(handle, f.points, f.descriptors, f.count, f.dim)

  /** Matches, reconstructs and adjusts. Blocks for seconds to a minute: not for the main thread. */
  fun run(): SfmCalibration {
    val v = nativeRun(handle)
    return SfmCalibration(
      ok = v[0] != 0.0, focalPx = v[1], k1 = v[2], k2 = v[3], cx = v[4], cy = v[5],
      rmseBefore = v[6], rmseAfter = v[7], images = v[8].toInt(), registered = v[9].toInt(),
      pairs = v[10].toInt(), verifiedPairs = v[11].toInt(), tracks = v[12].toInt(),
      points = v[13].toInt(), observations = v[14].toInt(), rounds = v[15].toInt(),
      message = nativeMessage(handle),
    )
  }

  /** What [run] is doing; may be called from another thread while it runs. */
  fun progress(): String = if (handle != 0L) nativeProgress(handle) else ""

  override fun close() {
    if (handle != 0L) {
      nativeDestroy(handle)
      handle = 0L
    }
  }

  private external fun nativeCreate(
    width: Int, height: Int, f0: Double, k1: Double, k2: Double, rounds: Int, fixIntrinsics: Boolean,
  ): Long

  private external fun nativeDestroy(handle: Long)
  private external fun nativeAddOrb(
    handle: Long, data: ByteArray, width: Int, height: Int, rowStride: Int, numFeatures: Int, sift: Boolean,
  )

  private external fun nativeAddFeatures(handle: Long, points: FloatArray, desc: FloatArray, n: Int, dim: Int)
  private external fun nativeRun(handle: Long): DoubleArray
  private external fun nativeMessage(handle: Long): String
  private external fun nativeProgress(handle: Long): String

  companion object {
    init {
      System.loadLibrary("cslam_vo")
    }
  }
}
