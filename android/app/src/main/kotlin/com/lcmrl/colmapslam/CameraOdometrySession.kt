package com.lcmrl.colmapslam

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

/** Camera2 helpers (no extra dependency). */
object CameraSource {
  private const val TARGET_WIDTH = 1280

  /** Back camera, with a YUV frame size of at most 1280 px wide (16:9 preferred). */
  fun selectBackCamera(context: Context): CameraInfo {
    val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    val id = manager.cameraIdList.firstOrNull {
      manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) ==
        CameraCharacteristics.LENS_FACING_BACK
    } ?: manager.cameraIdList.firstOrNull() ?: error("No camera found")

    val ch = manager.getCameraCharacteristics(id)
    val sizes = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
      ?.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
    check(sizes.isNotEmpty()) { "Camera $id has no YUV output" }
    val small = sizes.filter { it.width <= TARGET_WIDTH }
    val size = small.filter { abs(it.width.toDouble() / it.height - 16.0 / 9.0) < 0.02 }
      .maxByOrNull { it.width }
      ?: small.maxByOrNull { it.width * it.height }
      ?: sizes.minByOrNull { it.width * it.height }!!

    val sensor = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
    return CameraInfo(
      id = id,
      width = size.width,
      height = size.height,
      focalLengthMm = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
        ?.firstOrNull()?.toDouble(),
      sensorWidthMm = sensor?.width?.toDouble(),
      sensorOrientation = ch.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
      timestampRealtime = ch.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE) ==
        CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME,
    )
  }
}

/**
 * Runs the visual odometry on the frames of the camera. Frames that arrive while the
 * previous one is still being processed are dropped. Results are delivered on a worker
 * thread, post to the UI thread yourself.
 */
class CameraOdometrySession(
  private val context: Context,
  private val camera: CameraInfo,
  calibration: Calibration,
  private val onResult: (frame: Int, result: FrameResult) -> Unit,
  private val onError: (String) -> Unit,
  settings: RunSettings = RunSettings(),
  /** ONNX model for [FeatureType.ALIKED]. */
  alikedModel: File? = null,
  /** Records the keyframes for [calibrate] (the intrinsics are never changed during a run). */
  calibrationMode: Boolean = false,
  /** Called on the processing thread with the pixels of each frame the keyframe gate selected. */
  private val onKeyframe: ((GrayFrame) -> Unit)? = null,
  /**
   * Visual-inertial: the IMU configuration ([ImuConfig.tBodyCamera] null: the camera-IMU rotation is
   * estimated at the start). Needs the windowed BA and camera timestamps on the sensor clock
   * ([CameraInfo.timestampRealtime]); otherwise the run is visual only and [onInfo] says why.
   */
  imu: ImuConfig? = null,
  /** Messages about the IMU (not an error). Called on any thread. */
  private val onInfo: (String) -> Unit = {},
  /** Called once with T_bc when a camera-IMU pose estimated at the start is available. */
  private val onImuExtrinsics: ((DoubleArray) -> Unit)? = null,
) {
  private val imuSource: ImuSource? = when {
    imu == null -> null
    settings.solver != Solver.WINDOW_BA -> {
      onInfo("IMU off: it needs the windowed BA")
      null
    }
    !camera.timestampRealtime -> {
      onInfo("IMU off: the camera timestamps are not on the sensor clock (cannot be synchronised)")
      null
    }
    else -> ImuSource(context).takeIf { it.available } ?: run {
      onInfo("IMU off: no gyroscope / accelerometer")
      null
    }
  }
  private val estimateExtrinsics = imuSource != null && imu?.tBodyCamera == null
  private var extrinsicsReported = false

  private val vo = VisualOdometry(
    calibration, numFeatures = settings.numFeatures, solver = settings.solver,
    windowSize = settings.windowSize, calibKeyframes = if (calibrationMode) 2000 else 0,
    motionCheck = settings.motionCheck, kalman = settings.kalman,
    sift = settings.features == FeatureType.SIFT,
    imu = if (imuSource != null) imu else null,
  )
  private val extractor: AlikedExtractor? =
    if (settings.features == FeatureType.ALIKED && alikedModel != null) {
      AlikedExtractor(alikedModel, settings.numFeatures)
    } else {
      null
    }
  private val worker = Executors.newSingleThreadExecutor()
  private val busy = AtomicBoolean(false)
  private val cameraThread = HandlerThread("camera").apply { start() }
  private val handler = Handler(cameraThread.looper)

  @Volatile private var closed = false

  /** Frames are dropped while paused (the odometry state stays as it is). */
  @Volatile var paused = false
  private var device: CameraDevice? = null
  private var session: CameraCaptureSession? = null
  private var reader: ImageReader? = null
  private var frameCount = 0

  // Gives the odometry the IMU samples up to the frame time. The sensor events can arrive a few
  // milliseconds after the frame, so wait a little for the last ones.
  private fun feedImu(source: ImuSource, frameTime: Double) {
    var waited = 0
    while (source.lastTime < frameTime && waited < 80 && !closed) {
      Thread.sleep(5)
      waited += 5
    }
    source.drain { s -> vo.addImu(s.t, s.gx, s.gy, s.gz, s.ax, s.ay, s.az) }
  }

  /** The CAMERA permission must be granted. */
  @SuppressLint("MissingPermission")
  fun start() {
    imuSource?.let {
      if (!it.start()) onInfo("IMU sensors could not be started")
    }
    val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    manager.openCamera(camera.id, object : CameraDevice.StateCallback() {
      override fun onOpened(d: CameraDevice) {
        device = d
        if (closed) {
          d.close()
          return
        }
        createSession(d)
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
        if (closed || paused || !busy.compareAndSet(false, true)) return@setOnImageAvailableListener
        // Plane 0 of YUV_420_888 is the grayscale (Y) image.
        val plane = image.planes[0]
        val stride = plane.rowStride
        val pixels = ByteArray(stride * image.height)
        plane.buffer.get(pixels, 0, minOf(plane.buffer.remaining(), pixels.size))
        val w = image.width
        val h = image.height
        // Image time on the sensor clock (seconds), -1: no IMU for this frame.
        val ts = if (imuSource != null) image.timestamp * 1e-9 else -1.0
        worker.execute {
          try {
            if (!closed) {
              if (imuSource != null) feedImu(imuSource, ts)
              val r = if (extractor != null) {
                vo.processGrayFeatures(pixels, w, h, stride, ts, extractor.extract(pixels, w, h, stride, 1.0))
              } else {
                vo.processGray(pixels, w, h, stride, ts)
              }
              if (estimateExtrinsics && !extrinsicsReported) {
                vo.imuExtrinsics()?.let {
                  extrinsicsReported = true
                  onImuExtrinsics?.invoke(it)
                }
              }
              if (r.isKeyframe) onKeyframe?.invoke(GrayFrame(pixels, w, h, stride))
              onResult(++frameCount, r)
            }
          } catch (e: Exception) {
            onError("Odometry error: ${e.message}")
          } finally {
            busy.set(false)
          }
        }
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
          set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
        }
        s.setRepeatingRequest(request.build(), null, handler)
      }

      override fun onConfigureFailed(s: CameraCaptureSession) {
        onError("Camera session configuration failed")
      }
    }, handler)
  }

  /**
   * Calibration by bundle adjustment of the keyframes recorded so far (needs `calibrationMode`).
   * Runs on the processing thread after the frame in progress, blocks until done: call it off the
   * main thread, after [paused] = true.
   */
  fun calibrate(apply: Boolean = false): CalibrationEstimate =
    worker.submit<CalibrationEstimate> { vo.calibrate(apply) }.get()

  /** Blocks for up to a couple of seconds: call it off the main thread. */
  fun stop() {
    closed = true
    runCatching { session?.stopRepeating() }
    runCatching { session?.close() }
    runCatching { device?.close() }
    runCatching { reader?.close() }
    imuSource?.stop()
    cameraThread.quitSafely()
    worker.shutdown()
    worker.awaitTermination(3, TimeUnit.SECONDS)
    extractor?.close()
    vo.close()
  }
}
