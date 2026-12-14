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
  /** SENSOR_ORIENTATION: clockwise rotation (degrees) that makes the sensor image upright. */
  val sensorOrientation: Int = 90,
  /** Frame timestamps are on the elapsedRealtime clock (same as the sensor events), needed for the IMU. */
  val timestampRealtime: Boolean = false,
)

/** [fromUser]: the calibration comes from the user's calibration file, else it is the default guess. */
data class CalibrationResult(
  val calibration: Calibration,
  val description: String,
  val fromUser: Boolean = false,
)

/**
 * Camera intrinsics of the embedded camera. The odometry always runs with fixed internals, taken
 * from the user's calibration file <external files dir>/camera_intrinsics.txt (written by the
 * calibration of the start window, or copied there by hand):
 *   one data line "width height fx fy cx cy k1 k2 p1 p2" (OPENCV model, pixels of that size),
 *   lines starting with # are comments.
 * Without that file a default guess is used, see [defaultFor].
 *
 * The default guess is built from the CARLA defaults:
 *  - image size: the size of the frames coming from the camera,
 *  - focal length: fx = fy = focal_mm * width_px / sensor_width_mm, with the sensor width
 *    from the openMVG camera sensor database (online, cached), else the device's own value,
 *  - principal point: the image centre.
 * Distortion is left at 0 (pinhole).
 */
object CameraCalibrator {
  private const val DATABASE_URL =
    "https://raw.githubusercontent.com/openMVG/openMVG/develop/src/openMVG/exif/" +
      "sensor_width_database/sensor_width_camera_database.txt"
  private const val DATABASE_FILE = "sensor_width_camera_database.txt"
  const val USER_FILE = "camera_intrinsics.txt"

  fun userFile(context: Context) = File(context.getExternalFilesDir(null) ?: context.filesDir, USER_FILE)

  /**
   * Default calibration of the phone camera video (COLMAP on a recorded sequence, 1280x720),
   * used until the user runs a calibration: f 851.5 px, k1 0.0137, k2 -0.0123.
   */
  val BuiltIn = Calibration(851.468, 851.468, 640.0, 360.0, 0.0137, -0.0123, 0.0, 0.0, 1280, 720)

  /** The calibration of the user's file (or the built-in one without a file), with its size. */
  fun loadUser(context: Context): Calibration? {
    val f = userFile(context)
    if (!f.exists()) return BuiltIn
    val line = f.readLines().map { it.trim() }.firstOrNull { it.isNotEmpty() && !it.startsWith("#") }
      ?: return null
    val v = line.split(Regex("[\\s,]+")).mapNotNull { it.toDoubleOrNull() }
    if (v.size < 10 || v[0] < 1 || v[1] < 1) return null
    return Calibration(v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[0].toInt(), v[1].toInt())
  }

  fun saveUser(context: Context, c: Calibration, note: String) {
    userFile(context).writeText(
      "# width height fx fy cx cy k1 k2 p1 p2 (OPENCV model, pixels of the given size)\n" +
        "# $note\n" +
        "${c.width} ${c.height} ${c.fx} ${c.fy} ${c.cx} ${c.cy} ${c.k1} ${c.k2} ${c.p1} ${c.p2}\n",
    )
  }

  /** One line for the start window. */
  fun describeUser(context: Context): String {
    val c = loadUser(context)
      ?: return "No calibration yet: a default guess is used (focal length from the device data). " +
        "Press Calibrate camera."
    val source = if (userFile(context).exists()) USER_FILE else "built-in default, Calibrate camera overrides it"
    return "Calibration: ${c.width}x${c.height}, f %.1f px, k1 %.4f, k2 %.4f ($source)".format(
      c.fx, c.k1, c.k2,
    )
  }

  /**
   * Intrinsics for a run: the user's file, scaled to the camera frame size if that differs with
   * the same aspect ratio, else (no file, or another aspect ratio) the default guess.
   */
  suspend fun resolve(context: Context, camera: CameraInfo): CalibrationResult {
    val user = loadUser(context)
    if (user != null) {
      val sx = camera.width.toDouble() / user.width
      val sy = camera.height.toDouble() / user.height
      if (Math.abs(sx / sy - 1.0) < 0.01) {
        val c = user.copy(
          fx = user.fx * sx, fy = user.fy * sx, cx = user.cx * sx, cy = user.cy * sy,
          width = camera.width, height = camera.height,
        )
        val scaled = if (Math.abs(sx - 1.0) > 1e-6) " (scaled from ${user.width}x${user.height})" else ""
        return CalibrationResult(
          c,
          "Camera ${camera.width}x${camera.height}, calibration from $USER_FILE: f = %.1f px, k1 %.4f, k2 %.4f$scaled"
            .format(c.fx, c.k1, c.k2),
          fromUser = true,
        )
      }
    }
    val d = defaultFor(context, camera)
    val why = if (user != null) {
      " Calibration file is for ${user.width}x${user.height}, not ${camera.width}x${camera.height}."
    } else {
      " No calibration file, press Calibrate camera in the start window."
    }
    return d.copy(description = d.description + why)
  }

  /** Default guess: focal length from the device data, no distortion, principal point at the centre. */
  suspend fun defaultFor(context: Context, camera: CameraInfo): CalibrationResult =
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
      CalibrationResult(
        calibration,
        "Camera ${camera.width}x${camera.height}, default guess: f = %.1f px, $source".format(focalPx),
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
