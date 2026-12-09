package com.lcmrl.colmapslam

import android.content.Context
import android.os.Build
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/** Default calibration: CARLA, same as calibration/calibration_carla.yaml. */
val CarlaCalibration = Calibration(
  fx = 960.0, fy = 960.0, cx = 960.0, cy = 540.0, width = 1920, height = 1080,
)

/** What Camera2 reports about the camera that is used. */
data class CameraInfo(
  val id: String,
  /** Size of the frames that are processed (pixels). */
  val width: Int,
  val height: Int,
  val focalLengthMm: Double?,
  /** Physical sensor size reported by the device, used when the online database has no entry. */
  val sensorWidthMm: Double?,
)

data class CalibrationResult(val calibration: Calibration, val description: String, val file: File)

/**
 * Builds the calibration of the embedded camera from the CARLA defaults:
 *  - image size: the size of the frames coming from the camera,
 *  - focal length: fx = fy = focal_mm * width_px / sensor_width_mm, with the sensor width
 *    from the openMVG camera sensor database (online, cached), else the device's own value,
 *  - principal point: the image centre.
 * Distortion is left at 0 (pinhole). The result is written to camera_calibration.txt.
 */
object CameraCalibrator {
  private const val DATABASE_URL =
    "https://raw.githubusercontent.com/openMVG/openMVG/develop/src/openMVG/exif/" +
      "sensor_width_database/sensor_width_camera_database.txt"
  private const val DATABASE_FILE = "sensor_width_camera_database.txt"
  const val CALIBRATION_FILE = "camera_calibration.txt"

  suspend fun calibrate(context: Context, camera: CameraInfo): CalibrationResult =
    withContext(Dispatchers.IO) {
      val base = CarlaCalibration
      val dbWidth = lookupSensorWidthMm(context)
      val sensorWidth = dbWidth ?: camera.sensorWidthMm
      val focalMm = camera.focalLengthMm

      val focalPx: Double
      val source: String
      if (focalMm != null && sensorWidth != null && sensorWidth > 0) {
        focalPx = focalMm * camera.width / sensorWidth
        source = "focal %.2f mm, sensor width %.2f mm (%s)".format(
          focalMm, sensorWidth, if (dbWidth != null) "online database" else "from device",
        )
      } else {
        // Keep the field of view of the default calibration.
        focalPx = base.fx * camera.width / base.width
        source = "default (CARLA) field of view"
      }

      val calibration = base.copy(
        fx = focalPx, fy = focalPx,
        cx = camera.width / 2.0, cy = camera.height / 2.0,
        width = camera.width, height = camera.height,
      )
      val file = File(context.getExternalFilesDir(null) ?: context.filesDir, CALIBRATION_FILE)
      file.writeText(
        "${calibration.fx} ${calibration.fy} ${calibration.cx} ${calibration.cy} " +
          "${calibration.k1} ${calibration.k2} ${calibration.p1} ${calibration.p2} " +
          "${calibration.width} ${calibration.height}\n",
      )
      CalibrationResult(
        calibration,
        "Camera ${camera.width}x${camera.height}, f = %.1f px, $source".format(focalPx),
        file,
      )
    }

  /**
   * Sensor width (mm) of this phone in the openMVG database ("Make Model;width" lines).
   * The whole file is downloaded and searched locally, nothing about the device is sent.
   * Falls back to the cached copy when offline. Null when the phone is not listed.
   */
  private fun lookupSensorWidthMm(context: Context): Double? {
    val cache = File(context.filesDir, DATABASE_FILE)
    try {
      val conn = URL(DATABASE_URL).openConnection() as HttpURLConnection
      conn.connectTimeout = 8000
      conn.readTimeout = 8000
      try {
        if (conn.responseCode == 200) cache.writeText(conn.inputStream.bufferedReader().readText())
      } finally {
        conn.disconnect()
      }
    } catch (_: Exception) {
      // offline: use the cached copy, if any
    }
    if (!cache.exists()) return null

    val wanted = normalize("${Build.MANUFACTURER} ${Build.MODEL}")
    cache.useLines { lines ->
      for (line in lines) {
        val sep = line.lastIndexOf(';')
        if (sep <= 0) continue
        if (normalize(line.substring(0, sep)) == wanted) {
          return line.substring(sep + 1).trim().toDoubleOrNull()
        }
      }
    }
    return null
  }

  private fun normalize(s: String) = s.lowercase().filter { it.isLetterOrDigit() }
}
