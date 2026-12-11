package com.lcmrl.colmapslam

import android.graphics.Bitmap
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionHandler
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

/** Lossless PNG of a grayscale frame (stored as gray RGB, readable by any image reader). */
object GrayPng {
  fun write(f: GrayFrame, file: File) {
    val w = f.width
    val h = f.height
    val argb = IntArray(w * h)
    for (y in 0 until h) {
      val row = y * f.stride
      for (x in 0 until w) {
        val v = f.pixels[row + x].toInt() and 0xFF
        argb[y * w + x] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
      }
    }
    val bitmap = Bitmap.createBitmap(argb, w, h, Bitmap.Config.ARGB_8888)
    FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    bitmap.recycle()
  }
}

/**
 * Records the frames of the camera as PNG files named by their sensor timestamp in nanoseconds
 * (`<timestamp>.png`, the EuRoC naming, so the folder can be copied to dataset/ and replayed with
 * the simulator). At most about 15 frames per second are kept; encoding runs on two background
 * threads and a frame that finds them busy is dropped and counted in [dropped].
 */
class SequenceRecorder(private val dir: File, private val minIntervalNs: Long = 66_000_000L) {
  val saved = AtomicInteger()
  val dropped = AtomicInteger()
  private var lastNs = -1L  // timestamp of the last kept frame, -1: none yet
  private val pool = ThreadPoolExecutor(
    2, 2, 0L, TimeUnit.MILLISECONDS, ArrayBlockingQueue(6),
    RejectedExecutionHandler { _, _ -> dropped.incrementAndGet() },
  )

  init {
    dir.mkdirs()
  }

  /** Called with every camera frame (on the camera thread). */
  fun offer(f: GrayFrame) {
    if (lastNs >= 0 && f.timestampNs - lastNs < minIntervalNs) return  // frame rate cap, not a drop
    lastNs = f.timestampNs
    pool.execute {
      try {
        GrayPng.write(f, File(dir, "${f.timestampNs}.png"))
        saved.incrementAndGet()
      } catch (_: Exception) {
        dropped.incrementAndGet()
      }
    }
  }

  /** Waits until the queued frames are written. Not for the main thread. */
  fun close() {
    pool.shutdown()
    pool.awaitTermination(120, TimeUnit.SECONDS)
  }
}
