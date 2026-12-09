package com.lcmrl.colmapslam

/**
 * Test of the self-calibration bundle adjustment against a COLMAP reconstruction: poses, 3D
 * points and 2D observations come from a COLMAP text model (cameras.txt, images.txt,
 * points3D.txt in one folder), the adjustment starts from wrong intrinsics and its focal
 * length and radial distortion are compared with the COLMAP camera.
 */
object CalibrationCheck {
  init {
    System.loadLibrary("cslam_vo")
  }

  fun run(
    dir: String,
    focal0: Double,
    k1: Double = 0.0,
    k2: Double = 0.0,
    noise: Double = 0.0,
    refineDistortion: Boolean = true,
  ): String = nativeRun(dir, focal0, k1, k2, noise, refineDistortion)

  private external fun nativeRun(
    dir: String,
    f0: Double,
    k1: Double,
    k2: Double,
    noise: Double,
    refineDistortion: Boolean,
  ): String
}
