package com.lcmrl.colmapslam

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import java.util.concurrent.ConcurrentLinkedQueue

/** One IMU sample: time in seconds (device boot clock, as the camera timestamps), gyro rad/s, accel m/s^2. */
class ImuReading(
  val t: Double,
  val gx: Double, val gy: Double, val gz: Double,
  val ax: Double, val ay: Double, val az: Double,
)

/**
 * Gyroscope + accelerometer of the phone as one stream of samples at the gyroscope rate: the
 * accelerometer is interpolated at each gyroscope time. Sensor events carry timestamps of the
 * elapsedRealtime clock, the same one the camera uses when SENSOR_INFO_TIMESTAMP_SOURCE is REALTIME
 * (see [CameraInfo.timestampRealtime]). Axes are the device axes (x right, y up, z out of the screen),
 * which is the frame [CameraImuExtrinsics] refers to.
 *
 * Samples are collected in a queue, drain it from the thread that runs the odometry ([drain]).
 */
class ImuSource(context: Context) : SensorEventListener {
  private val manager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
  private val gyroSensor: Sensor? = manager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
  private val accSensor: Sensor? = manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
  private val thread = HandlerThread("imu").apply { start() }
  private val queue = ConcurrentLinkedQueue<ImuReading>()

  // Accelerometer samples before/after the pending gyroscope samples (sensor thread only).
  private var accPrevT = -1.0
  private var accPrev = DoubleArray(3)
  private val pendingGyro = ArrayDeque<DoubleArray>()  // t, gx, gy, gz

  /** Time (s) of the newest sample in the queue or already drained, -1 before the first one. */
  @Volatile var lastTime = -1.0
    private set

  val available: Boolean get() = gyroSensor != null && accSensor != null

  /** Registers the listeners (SENSOR_DELAY_FASTEST; HIGH_SAMPLING_RATE_SENSORS is in the manifest). */
  fun start(): Boolean {
    if (!available) return false
    val handler = Handler(thread.looper)
    val a = manager.registerListener(this, accSensor, SensorManager.SENSOR_DELAY_FASTEST, handler)
    val g = manager.registerListener(this, gyroSensor, SensorManager.SENSOR_DELAY_FASTEST, handler)
    return a && g
  }

  fun stop() {
    manager.unregisterListener(this)
    thread.quitSafely()
    queue.clear()
  }

  /** Moves the samples collected so far to [out] (oldest first). */
  fun drain(out: (ImuReading) -> Unit) {
    while (true) out(queue.poll() ?: break)
  }

  override fun onSensorChanged(e: SensorEvent) {
    val t = e.timestamp * 1e-9
    when (e.sensor.type) {
      Sensor.TYPE_GYROSCOPE -> {
        pendingGyro.addLast(doubleArrayOf(t, e.values[0].toDouble(), e.values[1].toDouble(), e.values[2].toDouble()))
        if (pendingGyro.size > 2000) pendingGyro.removeFirst()
      }
      Sensor.TYPE_ACCELEROMETER -> {
        val a = doubleArrayOf(e.values[0].toDouble(), e.values[1].toDouble(), e.values[2].toDouble())
        if (accPrevT >= 0) {
          // Gyroscope samples between the previous and this accelerometer sample.
          while (pendingGyro.isNotEmpty() && pendingGyro.first()[0] <= t) {
            val g = pendingGyro.removeFirst()
            if (g[0] < accPrevT) continue
            val u = if (t > accPrevT) (g[0] - accPrevT) / (t - accPrevT) else 0.0
            queue.add(
              ImuReading(
                g[0], g[1], g[2], g[3],
                accPrev[0] + u * (a[0] - accPrev[0]),
                accPrev[1] + u * (a[1] - accPrev[1]),
                accPrev[2] + u * (a[2] - accPrev[2]),
              ),
            )
            lastTime = g[0]
          }
        }
        accPrevT = t
        accPrev = a
      }
    }
  }

  override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
