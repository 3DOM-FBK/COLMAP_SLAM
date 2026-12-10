package com.lcmrl.colmapslam

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer

/** Keypoints (x0, y0, x1, y1, ...) and descriptors (count x dim, row per keypoint). */
class ExtractedFeatures(val points: FloatArray, val descriptors: FloatArray, val count: Int, val dim: Int)

/**
 * ALIKED-style local feature extractor run with ONNX Runtime.
 *
 * Expected model (as the kornia/raco-aliked extractor graphs): input "images" float32
 * (1, 3, H, W), RGB in [0, 1], H and W multiples of 32; outputs "keypoints" (1, K, 2) pixel
 * coordinates (x, y) of the input, "descriptors" (1, K, D) L2-normalized floats (the optional
 * "normalized_keypoints" output is ignored). The image is padded with zeros on the right and
 * bottom to a multiple of 32, keypoints in the padding are dropped. The first
 * [maxFeatures] keypoints of the output are kept (the graph returns its top-K, assumed
 * ordered by score).
 */
class AlikedExtractor(modelFile: File, private val maxFeatures: Int) : AutoCloseable {
  private val env = OrtEnvironment.getEnvironment()
  private val session: OrtSession
  private val inputName: String
  private val keypointsName: String
  private val descriptorsName: String

  /** Names and shapes of the model, for the log / status line. */
  val description: String

  init {
    val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
    session = env.createSession(modelFile.path, options)
    inputName = session.inputNames.firstOrNull { it == "images" } ?: session.inputNames.first()
    val outs = session.outputNames.toList()
    keypointsName = outs.firstOrNull { it == "keypoints" }
      ?: outs.firstOrNull { it.contains("keypoint") && !it.contains("norm") } ?: outs.first()
    descriptorsName = outs.firstOrNull { it == "descriptors" }
      ?: outs.firstOrNull { it.contains("desc") } ?: outs.last()
    description = "${modelFile.name}: input $inputName, outputs $keypointsName / $descriptorsName"
  }

  private var buffer = FloatArray(0)

  /**
   * Features of an 8-bit grayscale image. The keypoint coordinates are multiplied by [scale]
   * (the odometry works on images resized by that factor, here only the coordinates follow).
   */
  fun extract(gray: ByteArray, width: Int, height: Int, rowStride: Int, scale: Double): ExtractedFeatures {
    val w = (width + 31) / 32 * 32
    val h = (height + 31) / 32 * 32
    val plane = w * h
    if (buffer.size != 3 * plane) buffer = FloatArray(3 * plane)
    java.util.Arrays.fill(buffer, 0f)
    for (y in 0 until height) {
      val src = y * rowStride
      val dst = y * w
      for (x in 0 until width) {
        val v = (gray[src + x].toInt() and 0xFF) / 255f
        buffer[dst + x] = v
        buffer[plane + dst + x] = v
        buffer[2 * plane + dst + x] = v
      }
    }
    OnnxTensor.createTensor(env, FloatBuffer.wrap(buffer), longArrayOf(1, 3, h.toLong(), w.toLong())).use { input ->
      session.run(mapOf(inputName to input)).use { result ->
        val kp = result.get(keypointsName).get() as OnnxTensor
        val ds = result.get(descriptorsName).get() as OnnxTensor
        val k = kp.info.shape[1].toInt()
        val dim = ds.info.shape[2].toInt()
        val kpBuf = kp.floatBuffer
        val dsBuf = ds.floatBuffer
        val limit = minOf(k, maxFeatures * 2)
        val points = FloatArray(2 * maxFeatures)
        val desc = FloatArray(maxFeatures * dim)
        var n = 0
        for (i in 0 until limit) {
          if (n >= maxFeatures) break
          val x = kpBuf.get(2 * i)
          val y = kpBuf.get(2 * i + 1)
          if (!(x >= 0f && y >= 0f && x < width && y < height)) continue  // padding or invalid
          var norm = 0f
          for (j in 0 until dim) {
            val d = dsBuf.get(i * dim + j)
            desc[n * dim + j] = d
            norm += d * d
          }
          if (norm < 1e-6f) continue  // empty slot
          points[2 * n] = (x * scale).toFloat()
          points[2 * n + 1] = (y * scale).toFloat()
          n++
        }
        return ExtractedFeatures(points, desc, n, dim)
      }
    }
  }

  override fun close() {
    session.close()
  }
}
