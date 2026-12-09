// JNI bridge for com.lcmrl.colmapslam.VisualOdometry.
//
// A frame result is returned as a double array:
//   [0] pose_updated  [1] initialized  [2] is_keyframe
//   [3] matches  [4] points (PnP)  [5] inliers  [6] time ms  [7] keypoints
//   [8] median keypoint displacement (px)  [9] verified matches of the keyframe gate
//   [10..25] T_world_cam, row-major 4x4
//   [26] focal_px  [27] calibration_updated  [28] BA RMSE before  [29] BA RMSE after
//   [30] BA tie points  [31] map id
#include <jni.h>

#include <android/log.h>
#include <opencv2/imgcodecs.hpp>

#include "colmap_ba_check.h"
#include "mono_odometry.h"
#include "preview.h"
#include "trajectory_eval.h"

namespace {

constexpr const char* kTag = "ColmapSlamVO";
constexpr int kResultSize = 32;

struct Handle {
    cslam::MonoOdometry vo;
    cv::Mat preview;  // BGRA: last frame, displacement vectors, keyframe light
    std::string last_status;
    Handle(const cslam::Calibration& c, const cslam::OdometryOptions& o) : vo(c, o) {}

    cslam::FrameResult process(const cv::Mat& gray) {
        cslam::FrameResult r = vo.process(gray);
        preview = cslam::renderPreview(gray, r);
        return r;
    }
};

Handle* toHandle(jlong h) { return reinterpret_cast<Handle*>(h); }

jdoubleArray pack(JNIEnv* env, Handle& h, const cslam::FrameResult& r) {
    double v[kResultSize] = {r.pose_updated ? 1.0 : 0.0,
                             r.initialized ? 1.0 : 0.0,
                             r.is_keyframe ? 1.0 : 0.0,
                             static_cast<double>(r.num_matches),
                             static_cast<double>(r.num_points),
                             static_cast<double>(r.num_inliers),
                             r.time_ms,
                             static_cast<double>(r.num_keypoints),
                             r.median_disp_px,
                             static_cast<double>(r.num_verified)};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) v[10 + 4 * i + j] = r.T_world_cam(i, j);
    }
    v[26] = r.focal_px;
    v[27] = r.calibration_updated ? 1.0 : 0.0;
    v[28] = r.ba_rmse_before;
    v[29] = r.ba_rmse_after;
    v[30] = static_cast<double>(r.ba_num_points);
    v[31] = static_cast<double>(r.map_id);
    h.last_status = r.status;
    __android_log_print(ANDROID_LOG_INFO, kTag,
                        "kp=%d matches=%d verified=%d median=%.1fpx points=%d inliers=%d "
                        "updated=%d kf=%d %.1fms | %s",
                        r.num_keypoints, r.num_matches, r.num_verified, r.median_disp_px,
                        r.num_points, r.num_inliers, r.pose_updated, r.is_keyframe, r.time_ms,
                        r.status.c_str());
    jdoubleArray out = env->NewDoubleArray(kResultSize);
    if (out) env->SetDoubleArrayRegion(out, 0, kResultSize, v);
    return out;
}

void throwJava(JNIEnv* env, const char* msg) {
    __android_log_print(ANDROID_LOG_ERROR, kTag, "%s", msg);
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls) env->ThrowNew(cls, msg);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeCreate(
    JNIEnv* env, jobject, jdouble fx, jdouble fy, jdouble cx, jdouble cy, jdouble k1, jdouble k2,
    jdouble p1, jdouble p2, jint width, jint height, jint numFeatures, jdouble scale,
    jint calibKeyframes, jboolean motionCheck, jint solver, jint windowSize) {
    try {
        cslam::Calibration c;
        c.fx = fx;
        c.fy = fy;
        c.cx = cx;
        c.cy = cy;
        c.dist = {k1, k2, p1, p2};
        c.width = width;
        c.height = height;
        cslam::OdometryOptions o;
        o.num_features = numFeatures;
        o.scale = scale;
        o.calib_num_keyframes = calibKeyframes;
        o.motion_check = motionCheck;
        o.solver = solver == 1 ? cslam::Solver::WindowBa : cslam::Solver::MinSolver;
        o.window_size = windowSize;
        o.self_calibrate = calibKeyframes >= 3;  // fewer: self-calibration off
        return reinterpret_cast<jlong>(new Handle(c, o));
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return 0;
    }
}

JNIEXPORT void JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeDestroy(JNIEnv*, jobject,
                                                                              jlong handle) {
    delete toHandle(handle);
}

JNIEXPORT void JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeReset(JNIEnv*, jobject,
                                                                            jlong handle) {
    toHandle(handle)->vo.reset();
}

// Image file (jpg, png, ...), read in grayscale.
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeProcessFile(
    JNIEnv* env, jobject, jlong handle, jstring path) {
    const char* chars = env->GetStringUTFChars(path, nullptr);
    const std::string file(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(path, chars);
    try {
        const cv::Mat gray = cv::imread(file, cv::IMREAD_GRAYSCALE);
        if (gray.empty()) {
            throwJava(env, ("Cannot read image " + file).c_str());
            return nullptr;
        }
        Handle& h = *toHandle(handle);
        return pack(env, h, h.process(gray));
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return nullptr;
    }
}

// Raw 8-bit grayscale pixels (for example the Y plane of a camera frame).
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeProcessGray(
    JNIEnv* env, jobject, jlong handle, jbyteArray data, jint width, jint height, jint rowStride) {
    jbyte* pixels = env->GetByteArrayElements(data, nullptr);
    if (!pixels) return nullptr;
    jdoubleArray out = nullptr;
    try {
        const cv::Mat gray(height, width, CV_8UC1, pixels, static_cast<size_t>(rowStride));
        Handle& h = *toHandle(handle);
        out = pack(env, h, h.process(gray));
    } catch (const std::exception& e) {
        throwJava(env, e.what());
    }
    env->ReleaseByteArrayElements(data, pixels, JNI_ABORT);
    return out;
}

// Preview of the last frame: [width, height, ARGB_8888 pixels...], or null.
JNIEXPORT jintArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativePreview(
    JNIEnv* env, jobject, jlong handle) {
    const cv::Mat& img = toHandle(handle)->preview;
    if (img.empty() || img.type() != CV_8UC4 || !img.isContinuous()) return nullptr;
    const jsize count = static_cast<jsize>(img.total());
    jintArray out = env->NewIntArray(2 + count);
    if (!out) return nullptr;
    const jint size[2] = {img.cols, img.rows};
    env->SetIntArrayRegion(out, 0, 2, size);
    env->SetIntArrayRegion(out, 2, count, reinterpret_cast<const jint*>(img.data));
    return out;
}

// Sim3 alignment of estimated positions onto ground truth positions (x y z, interleaved).
// Returns [ok, scale, rmse, mean, median, max, count].
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_TrajectoryEvaluator_nativeAlign(
    JNIEnv* env, jobject, jdoubleArray est, jdoubleArray gt) {
    const jsize n = env->GetArrayLength(est) / 3;
    if (env->GetArrayLength(gt) / 3 != n) return nullptr;
    std::vector<double> e(3 * static_cast<size_t>(n)), g(3 * static_cast<size_t>(n));
    env->GetDoubleArrayRegion(est, 0, 3 * n, e.data());
    env->GetDoubleArrayRegion(gt, 0, 3 * n, g.data());
    std::vector<cv::Point3d> pe, pg;
    for (jsize i = 0; i < n; ++i) {
        pe.emplace_back(e[3 * i], e[3 * i + 1], e[3 * i + 2]);
        pg.emplace_back(g[3 * i], g[3 * i + 1], g[3 * i + 2]);
    }
    const cslam::AlignResult a = cslam::alignSim3(pe, pg);
    const double v[7] = {a.ok ? 1.0 : 0.0, a.scale, a.rmse, a.mean, a.median, a.max,
                         static_cast<double>(a.count)};
    jdoubleArray out = env->NewDoubleArray(7);
    if (out) env->SetDoubleArrayRegion(out, 0, 7, v);
    return out;
}

// Self-calibration BA against a COLMAP text model, see colmap_ba_check.h.
JNIEXPORT jstring JNICALL Java_com_lcmrl_colmapslam_CalibrationCheck_nativeRun(
    JNIEnv* env, jobject, jstring dir, jdouble f0, jdouble k1, jdouble k2, jdouble noise,
    jboolean refineDistortion) {
    const char* d = env->GetStringUTFChars(dir, nullptr);
    const std::string path(d);
    env->ReleaseStringUTFChars(dir, d);
    const std::string report =
        cslam::runColmapBaCheck(path, f0, k1, k2, noise, refineDistortion == JNI_TRUE);
    return env->NewStringUTF(report.c_str());
}

JNIEXPORT jstring JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeLastStatus(
    JNIEnv* env, jobject, jlong handle) {
    return env->NewStringUTF(toHandle(handle)->last_status.c_str());
}

}  // extern "C"
