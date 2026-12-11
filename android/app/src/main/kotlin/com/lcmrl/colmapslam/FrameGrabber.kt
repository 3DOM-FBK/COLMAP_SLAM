package com.lcmrl.colmapslam

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread

/** A grayscale (Y plane) camera frame. [timestampNs]: sensor timestamp, 0 if unknown. */
class GrayFrame(
  val pixels: ByteArray,
  val width: Int,
  val height: Int,
  val stride: Int,
  val timestampNs: Long = 0L,
)

/**
 * Delivers the grayscale frames of the camera (same size as for the odometry) to [onFrame], on a
 * camera thread, newest frame only. Used to take the photos of the calibration.
 */
class FrameGrabber(
  private val context: Context,
  private val camera: CameraInfo,
  private val onFrame: (GrayFrame) -> Unit,
  private val onError: (String) -> Unit,
) {
  private val thread = HandlerThread("grabber").apply { start() }
  private val handler = Handler(thread.looper)

  @Volatile private var closed = false
  private var device: CameraDevice? = null
  private var session: CameraCaptureSession? = null
  private var reader: ImageReader? = null

  /** The CAMERA permission must be granted. */
  @SuppressLint("MissingPermission")
  fun start() {
    val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    manager.openCamera(camera.id, object : CameraDevice.StateCallback() {
      override fun onOpened(d: CameraDevice) {
        device = d
        if (closed) d.close() else createSession(d)
      }

      override fun onDisconnected(d: CameraDevice) {
        d.close()
        if (!closed) onError("Camera disconnected")
      }

      override fun onError(d: CameraDevice, error: Int) {
        d.close()
        if (!closed) onError("Camera error $error")
      }
    }, handler)
  }

  @Suppress("DEPRECATION")
  private fun createSession(d: CameraDevice) {
    val imageReader = ImageReader.newInstance(camera.width, camera.height, ImageFormat.YUV_420_888, 3)
    reader = imageReader
    imageReader.setOnImageAvailableListener({ r ->
      val image = r.acquireLatestImage() ?: return@setOnImageAvailableListener
      try {
        if (closed) return@setOnImageAvailableListener
        val plane = image.planes[0]
        val stride = plane.rowStride
        val pixels = ByteArray(stride * image.height)
        plane.buffer.get(pixels, 0, minOf(plane.buffer.remaining(), pixels.size))
        onFrame(GrayFrame(pixels, image.width, image.height, stride, image.timestamp))
      } finally {
        image.close()
      }
    }, handler)
    d.createCaptureSession(listOf(imageReader.surface), object : CameraCaptureSession.StateCallback() {
      override fun onConfigured(s: CameraCaptureSession) {
        if (closed) return
        session = s
        val request = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
          addTarget(imageReader.surface)
          set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
        }
        s.setRepeatingRequest(request.build(), null, handler)
      }

      override fun onConfigureFailed(s: CameraCaptureSession) {
        onError("Camera session configuration failed")
      }
    }, handler)
  }

  /** Blocks briefly: call it off the main thread. */
  fun stop() {
    closed = true
    runCatching { session?.stopRepeating() }
    runCatching { session?.close() }
    runCatching { device?.close() }
    runCatching { reader?.close() }
    thread.quitSafely()
  }
}
