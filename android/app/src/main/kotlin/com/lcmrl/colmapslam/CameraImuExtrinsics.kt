package com.lcmrl.colmapslam

import android.content.Context
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** Where the camera-IMU pose used by the real-time visual-inertial odometry comes from. */
enum class ImuPoseSource(val text: String) {
  /** camera_imu_extrinsics.txt: calibrated by the user (Kalibr or similar). */
  CALIBRATION_FILE("calibration file camera_imu_extrinsics.txt"),

  /** camera_imu_extrinsics_estimated.txt: saved by an earlier run that estimated it. */
  ESTIMATED_FILE("pose estimated by an earlier run (camera_imu_extrinsics_estimated.txt)"),

  /** Rotation derived from the sensor orientation of the camera (lever arm 0): approximate. */
  DEVICE_DEFAULT("approximate pose from the camera sensor orientation"),

  /** Estimated while running (rotation only, lever arm 0). */
  ESTIMATE_AT_START("estimated at the start of the run"),
}

/**
 * Pose of the camera in the IMU (body) frame, T_bc, 4x4 row-major with OpenCV camera axes (x right,
 * y down, z forward in the sensor image) and the Android device axes for the IMU (x right, y up,
 * z out of the screen). Same convention as the EuRoC T_BS used by the simulator.
 *
 * Files in <external files dir>, one data line of 16 numbers, '#' lines are comments:
 *  - camera_imu_extrinsics.txt            calibrated (put it there by hand), always preferred,
 *  - camera_imu_extrinsics_estimated.txt  written by a run that estimated the pose at the start.
 */
object CameraImuExtrinsics {
  const val CALIBRATED_FILE = "camera_imu_extrinsics.txt"
  const val ESTIMATED_FILE = "camera_imu_extrinsics_estimated.txt"

  private fun dir(context: Context) = context.getExternalFilesDir(null) ?: context.filesDir

  private fun read(f: File): DoubleArray? {
    if (!f.exists()) return null
    val line = f.readLines().map { it.trim() }.firstOrNull { it.isNotEmpty() && !it.startsWith("#") } ?: return null
    val v = line.split(Regex("[\\s,]+")).mapNotNull { it.toDoubleOrNull() }
    return if (v.size == 16) v.toDoubleArray() else null
  }

  /** The pose to use and where it comes from: calibrated file, estimated file, else the device default. */
  fun resolve(context: Context, camera: CameraInfo): Pair<DoubleArray, ImuPoseSource> {
    read(File(dir(context), CALIBRATED_FILE))?.let { return it to ImuPoseSource.CALIBRATION_FILE }
    read(File(dir(context), ESTIMATED_FILE))?.let { return it to ImuPoseSource.ESTIMATED_FILE }
    return deviceDefault(camera.sensorOrientation) to ImuPoseSource.DEVICE_DEFAULT
  }

  /** Saves a pose estimated while running, for the next runs with a known pose. */
  fun saveEstimated(context: Context, tBodyCamera: DoubleArray, note: String) {
    File(dir(context), ESTIMATED_FILE).writeText(
      "# T_bc (camera pose in the IMU frame), 4x4 row-major; rotation estimated at the start of a run, lever arm 0\n" +
        "# $note\n" + tBodyCamera.joinToString(" ") + "\n",
    )
  }

  /**
   * Back camera of a phone held in portrait: the sensor image has to be rotated clockwise by
   * [sensorOrientation] to be upright. With the upright image's right = device +x and down = device -y,
   * the sensor image axes are x_c = (cos a, -sin a, 0), y_c = (-sin a, -cos a, 0) and the camera
   * looks along -z of the device. Lever arm 0.
   */
  fun deviceDefault(sensorOrientation: Int): DoubleArray {
    val a = sensorOrientation * PI / 180.0
    val c = cos(a)
    val s = sin(a)
    // Columns of R_bc: camera x, y, z axes in the device frame.
    return doubleArrayOf(
      c, -s, 0.0, 0.0,
      -s, -c, 0.0, 0.0,
      0.0, 0.0, -1.0, 0.0,
      0.0, 0.0, 0.0, 1.0,
    )
  }
}
