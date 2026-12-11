package com.lcmrl.colmapslam

/** Position error of an estimated trajectory after a similarity alignment onto ground truth. */
data class AlignmentError(
  val scale: Double,
  val rmse: Double,
  val mean: Double,
  val median: Double,
  val max: Double,
  val count: Int,
)

object TrajectoryEvaluator {
  init {
    System.loadLibrary("cslam_vo")
  }

  /**
   * Aligns [estimated] to [groundTruth] (same length and order, x y z per point) with a
   * similarity transform (rotation, translation, scale: the scale of a monocular
   * trajectory is arbitrary) and returns the remaining position error in the units of
   * the ground truth (metres), or null with fewer than 3 points / points on a line.
   */
  fun align(estimated: DoubleArray, groundTruth: DoubleArray, fixScale: Boolean = false): AlignmentError? {
    val r = nativeAlign(estimated, groundTruth, fixScale) ?: return null
    if (r[0] == 0.0) return null
    return AlignmentError(r[1], r[2], r[3], r[4], r[5], r[6].toInt())
  }

  private external fun nativeAlign(est: DoubleArray, gt: DoubleArray, fixScale: Boolean): DoubleArray?
}
