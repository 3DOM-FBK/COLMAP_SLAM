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
#include <algorithm>
#include <opencv2/imgcodecs.hpp>

#include "calibration_sfm.h"
#include "colmap_ba_check.h"
#include "mono_odometry.h"
#include "preview.h"
#include "trajectory_eval.h"

namespace {

constexpr const char* kTag = "ColmapSlamVO";
constexpr int kResultSize = 34;

struct Handle {
    cslam::MonoOdometry vo;
    cv::Mat preview;  // BGRA: last frame, displacement vectors, keyframe light
    std::string last_status;
    Handle(const cslam::Calibration& c, const cslam::OdometryOptions& o) : vo(c, o) {}

    cslam::FrameResult process(const cv::Mat& gray, double timestamp,
                               const cslam::ExternalFeatures* features = nullptr) {
        cslam::FrameResult r = vo.process(gray, timestamp, features);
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
    v[32] = r.imu_scale;
    v[33] = r.imu_ready ? 1.0 : 0.0;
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
    jint calibKeyframes, jboolean motionCheck, jint solver, jint windowSize,
    jboolean kalman, jdoubleArray kalmanParams, jdoubleArray imuParams, jboolean sift) {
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
        o.kalman = kalman == JNI_TRUE;
        o.use_sift = sift == JNI_TRUE;
        // imuParams (optional): T_bc row-major (16), gyro noise, gyro walk, accel noise, accel walk.
        if (imuParams && env->GetArrayLength(imuParams) >= 20) {
            double m[21] = {0};
            env->GetDoubleArrayRegion(imuParams, 0, std::min<jsize>(21, env->GetArrayLength(imuParams)), m);
            o.imu_extrinsics_unknown = m[20] > 0.5;  // 21st value: 1 = camera-IMU pose unknown
            o.use_imu = true;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) o.imu_T_bc(i, j) = m[4 * i + j];
            }
            o.imu_noise.gyro = m[16];
            o.imu_noise.gyro_walk = m[17];
            o.imu_noise.acc = m[18];
            o.imu_noise.acc_walk = m[19];
        }
        if (kalmanParams && env->GetArrayLength(kalmanParams) >= 5) {
            double k[5];
            env->GetDoubleArrayRegion(kalmanParams, 0, 5, k);
            o.kalman_filter.accel_noise = k[0];
            o.kalman_filter.pos_noise = k[1];
            o.kalman_filter.ang_accel_noise = k[2];
            o.kalman_filter.rot_noise = k[3];
            o.kalman_filter.gate_chi2 = k[4];
        }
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

// Camera calibration from the recorded keyframes: [ok, f, k1, k2, cx, cy, rmse before, rmse
// after, keyframes, points, observations, iterations]; the message goes to nativeLastStatus.
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeCalibrate(
    JNIEnv* env, jobject, jlong handle, jboolean apply) {
    Handle& h = *toHandle(handle);
    const cslam::CalibrationEstimate e = h.vo.calibrate(apply == JNI_TRUE);
    h.last_status = e.message;
    const double v[12] = {e.ok ? 1.0 : 0.0, e.focal, e.k1, e.k2, e.cx, e.cy, e.rmse_before,
                          e.rmse_after, static_cast<double>(e.num_keyframes),
                          static_cast<double>(e.num_points),
                          static_cast<double>(e.num_observations),
                          static_cast<double>(e.iterations)};
    jdoubleArray out = env->NewDoubleArray(12);
    if (out) env->SetDoubleArrayRegion(out, 0, 12, v);
    return out;
}

// Image file (jpg, png, ...), read in grayscale.
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeProcessFile(
    JNIEnv* env, jobject, jlong handle, jstring path, jdouble timestamp) {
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
        return pack(env, h, h.process(gray, timestamp));
    } catch (const std::exception& e) {
        throwJava(env, e.what());
        return nullptr;
    }
}

// Camera pose in the IMU frame (row-major 4x4), null while unknown / without IMU.
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeImuExtrinsics(
    JNIEnv* env, jobject, jlong handle) {
    cv::Matx44d T;
    if (!toHandle(handle)->vo.imuExtrinsics(T)) return nullptr;
    jdoubleArray out = env->NewDoubleArray(16);
    if (out) env->SetDoubleArrayRegion(out, 0, 16, T.val);
    return out;
}

// One IMU sample: time (s), gyro (rad/s), accelerometer (m/s^2).
JNIEXPORT void JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeAddImu(
    JNIEnv*, jobject, jlong handle, jdouble t, jdouble gx, jdouble gy, jdouble gz, jdouble ax,
    jdouble ay, jdouble az) {
    cslam::ImuSample s;
    s.t = t;
    s.gyro = Eigen::Vector3d(gx, gy, gz);
    s.acc = Eigen::Vector3d(ax, ay, az);
    toHandle(handle)->vo.addImu(s);
}

// Raw 8-bit grayscale pixels (for example the Y plane of a camera frame).
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeProcessGray(
    JNIEnv* env, jobject, jlong handle, jbyteArray data, jint width, jint height, jint rowStride,
    jdouble timestamp) {
    jbyte* pixels = env->GetByteArrayElements(data, nullptr);
    if (!pixels) return nullptr;
    jdoubleArray out = nullptr;
    try {
        const cv::Mat gray(height, width, CV_8UC1, pixels, static_cast<size_t>(rowStride));
        Handle& h = *toHandle(handle);
        out = pack(env, h, h.process(gray, timestamp));
    } catch (const std::exception& e) {
        throwJava(env, e.what());
    }
    env->ReleaseByteArrayElements(data, pixels, JNI_ABORT);
    return out;
}

// Raw grayscale pixels plus features computed in Kotlin (ALIKED): points = [x0, y0, x1, y1, ...]
// in pixels of the processed image, desc = n * dim floats (row per keypoint).
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_VisualOdometry_nativeProcessGrayFeatures(
    JNIEnv* env, jobject, jlong handle, jbyteArray data, jint width, jint height, jint rowStride,
    jdouble timestamp, jfloatArray points, jfloatArray desc, jint n, jint dim) {
    jbyte* pixels = env->GetByteArrayElements(data, nullptr);
    if (!pixels) return nullptr;
    jdoubleArray out = nullptr;
    try {
        const cv::Mat gray(height, width, CV_8UC1, pixels, static_cast<size_t>(rowStride));
        cslam::ExternalFeatures f;
        f.points.resize(static_cast<size_t>(n));
        f.descriptors = cv::Mat(n, dim, CV_32F);
        std::vector<float> p(2 * static_cast<size_t>(n));
        env->GetFloatArrayRegion(points, 0, 2 * n, p.data());
        for (int i = 0; i < n; ++i) f.points[static_cast<size_t>(i)] = cv::Point2f(p[2 * i], p[2 * i + 1]);
        env->GetFloatArrayRegion(desc, 0, n * dim, reinterpret_cast<jfloat*>(f.descriptors.data));
        Handle& h = *toHandle(handle);
        out = pack(env, h, h.process(gray, timestamp, &f));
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
    JNIEnv* env, jobject, jdoubleArray est, jdoubleArray gt, jboolean fixScale) {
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
    const cslam::AlignResult a = cslam::alignSim3(pe, pg, fixScale == JNI_TRUE);
    const double v[7] = {a.ok ? 1.0 : 0.0, a.scale, a.rmse, a.mean, a.median, a.max,
                         static_cast<double>(a.count)};
    jdoubleArray out = env->NewDoubleArray(7);
    if (out) env->SetDoubleArrayRegion(out, 0, 7, v);
    return out;
}

// ---- Camera calibration from still images (calibration_sfm.h) -----------------------------
struct SfmHandle {
    cslam::CalibrationSfm sfm;
    std::string message;
    explicit SfmHandle(const cslam::SfmCalibrationOptions& o) : sfm(o) {}
};

JNIEXPORT jlong JNICALL Java_com_lcmrl_colmapslam_SfmCalibrator_nativeCreate(
    JNIEnv*, jobject, jint width, jint height, jdouble f0, jdouble k1, jdouble k2, jint rounds,
    jboolean fixIntrinsics) {
    cslam::SfmCalibrationOptions o;
    o.image_width = width;
    o.image_height = height;
    o.focal0 = f0;
    o.k1_0 = k1;
    o.k2_0 = k2;
    o.rounds = rounds;
    o.fix_intrinsics = fixIntrinsics == JNI_TRUE;
    return reinterpret_cast<jlong>(new SfmHandle(o));
}

JNIEXPORT void JNICALL Java_com_lcmrl_colmapslam_SfmCalibrator_nativeDestroy(JNIEnv*, jobject,
                                                                             jlong handle) {
    delete reinterpret_cast<SfmHandle*>(handle);
}

JNIEXPORT void JNICALL Java_com_lcmrl_colmapslam_SfmCalibrator_nativeAddOrb(
    JNIEnv* env, jobject, jlong handle, jbyteArray data, jint width, jint height, jint rowStride,
    jint numFeatures, jboolean sift) {
    jbyte* pixels = env->GetByteArrayElements(data, nullptr);
    if (!pixels) return;
    const cv::Mat gray(height, width, CV_8UC1, pixels, static_cast<size_t>(rowStride));
    reinterpret_cast<SfmHandle*>(handle)->sfm.addImageOrb(gray, numFeatures, sift == JNI_TRUE);
    env->ReleaseByteArrayElements(data, pixels, JNI_ABORT);
}

JNIEXPORT void JNICALL Java_com_lcmrl_colmapslam_SfmCalibrator_nativeAddFeatures(
    JNIEnv* env, jobject, jlong handle, jfloatArray points, jfloatArray desc, jint n, jint dim) {
    std::vector<float> p(2 * static_cast<size_t>(n));
    env->GetFloatArrayRegion(points, 0, 2 * n, p.data());
    std::vector<cv::Point2f> pts(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) pts[static_cast<size_t>(i)] = cv::Point2f(p[2 * i], p[2 * i + 1]);
    cv::Mat d(n, dim, CV_32F);
    env->GetFloatArrayRegion(desc, 0, n * dim, reinterpret_cast<jfloat*>(d.data));
    reinterpret_cast<SfmHandle*>(handle)->sfm.addImageFeatures(pts, d);
}

// [ok, f, k1, k2, cx, cy, rmse before, rmse after, images, registered, pairs, verified pairs,
//  tracks, points, observations, rounds]
JNIEXPORT jdoubleArray JNICALL Java_com_lcmrl_colmapslam_SfmCalibrator_nativeRun(JNIEnv* env, jobject,
                                                                                 jlong handle) {
    SfmHandle& h = *reinterpret_cast<SfmHandle*>(handle);
    const cslam::SfmCalibrationResult r = h.sfm.run();
    h.message = r.message;
    const double v[16] = {r.ok ? 1.0 : 0.0, r.focal, r.k1, r.k2, r.cx, r.cy, r.rmse_before,
                          r.rmse_after, static_cast<double>(r.num_images),
                          static_cast<double>(r.num_registered), static_cast<double>(r.num_pairs),
                          static_cast<double>(r.num_verified_pairs), static_cast<double>(r.num_tracks),
                          static_cast<double>(r.num_points), static_cast<double>(r.num_observations),
                          static_cast<double>(r.rounds_done)};
    jdoubleArray out = env->NewDoubleArray(16);
    if (out) env->SetDoubleArrayRegion(out, 0, 16, v);
    return out;
}

JNIEXPORT jstring JNICALL Java_com_lcmrl_colmapslam_SfmCalibrator_nativeMessage(JNIEnv* env, jobject,
                                                                                jlong handle) {
    return env->NewStringUTF(reinterpret_cast<SfmHandle*>(handle)->message.c_str());
}

JNIEXPORT jstring JNICALL Java_com_lcmrl_colmapslam_SfmCalibrator_nativeProgress(JNIEnv* env, jobject,
                                                                                 jlong handle) {
    return env->NewStringUTF(reinterpret_cast<SfmHandle*>(handle)->sfm.progress().c_str());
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
