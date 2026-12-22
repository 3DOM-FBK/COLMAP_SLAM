// ROS 2 node of COLMAP-SLAM: visual odometry, loop detection and pose-graph
// optimization, wired as the C++ full pipeline (c++/apps/colmap_slam.cpp).
//
// The modules are the C++ ones (../../c++), linked from the C++ build folder:
// cslam::OdometryModule, cslam::VLoopDetector and cslam::PoseGraph. This node
// only converts ROS messages, connects the modules and publishes the results.
// Each module runs on its own thread, connected by cslam::Channel queues, so
// the odometry never waits for the loop detection or the optimization:
//
//   ROS callbacks ──images──> odometry thread (OdometryModule::process)
//                               ├──keyframes──> vloop thread (VLoopDetector) ──loops──┐
//                               └──every frame──────────────────────────> pgo thread (PoseGraph, iSAM2)
//
// Mono when rig_file is empty (one topic, image0), stereo otherwise (image0 and
// image1, synchronized by timestamp). Mono loops are never verified (no stereo
// 3D points), so in mono the pose graph only uses the odometry.
// loop_closure: false runs the odometry only.
//
// Subscribes:  image0, image1 (sensor_msgs/Image; remap them in the launch file)
// Publishes:   ~/odometry        nav_msgs/Odometry, odometry pose of cam0
//              ~/path            nav_msgs/Path, odometry poses
//              ~/keyframes       geometry_msgs/PoseArray, keyframe odometry poses
//              ~/path_optimized  nav_msgs/Path, pose-graph estimate of every frame
//              ~/loops           visualization_msgs/MarkerArray, loops (verified, tentative)
//              TF world_frame -> camera_frame (odometry pose, publish_tf)
// world_frame is the cam0 frame of the first image (optical convention: x right,
// y down, z forward), in metres for stereo and arbitrary units for mono. The
// optimized poses are in the same frame (the pose graph fixes the first frame).
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include <cv_bridge/cv_bridge.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/synchronizer.h>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <visualization_msgs/msg/marker_array.hpp>

#include "cslam/channel.h"
#include "cslam/io.h"
#include "cslam/odometry/odometry_module.h"
#include "cslam/pgo/pose_graph.h"
#include "cslam/vloop/vloop_detector.h"

#ifndef CSLAM_DEFAULT_NETVLAD_MODEL  // set by CMakeLists.txt
#define CSLAM_DEFAULT_NETVLAD_MODEL "models/netvlad_pitts30k.onnx"
#endif

namespace {

using builtin_interfaces::msg::Time;
using sensor_msgs::msg::Image;
using ExactPolicy = message_filters::sync_policies::ExactTime<Image, Image>;
using ApproxPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

// One frame waiting for the odometry: images (8-bit, as received) and stamp.
struct ImageInput {
    cv_bridge::CvImageConstPtr img0, img1;  // img1 null in mono
    Time stamp;
};

// Inputs of the pose-graph thread: an odometry frame or a loop.
struct FrameInput {
    std::size_t frame_index;
    std::string name;
    Time stamp;
    cv::Matx44d T_world_cam;
    bool pose_updated;
};
using PoseGraphInput = std::variant<FrameInput, cslam::LoopCandidate>;

geometry_msgs::msg::Pose toPose(const cv::Matx44d& T) {
    const cv::Vec4d q = cslam::rotationToQuaternion(T);  // w, x, y, z
    geometry_msgs::msg::Pose p;
    p.position.x = T(0, 3);
    p.position.y = T(1, 3);
    p.position.z = T(2, 3);
    p.orientation.w = q[0];
    p.orientation.x = q[1];
    p.orientation.y = q[2];
    p.orientation.z = q[3];
    return p;
}

geometry_msgs::msg::Point position(const cv::Matx44d& T) {
    geometry_msgs::msg::Point p;
    p.x = T(0, 3);
    p.y = T(1, 3);
    p.z = T(2, 3);
    return p;
}

// Frame name for the modules and the output files: the stamp in nanoseconds,
// as the EuRoC image file names.
std::string stampName(const Time& t) {
    return std::to_string(static_cast<int64_t>(t.sec) * 1000000000LL + t.nanosec);
}

double elapsedMs(int64 start_ticks) {
    return (cv::getTickCount() - start_ticks) * 1000.0 / cv::getTickFrequency();
}

}  // namespace

class SlamNode : public rclcpp::Node {
public:
    SlamNode() : Node("cslam") {
        // ------------------------------------------------- odometry options --
        cslam::OdometryOptions o;  // dataset_dir empty: streaming
        o.calibration_file = declare_parameter<std::string>("calibration_file", "");
        o.rig_file = declare_parameter<std::string>("rig_file", "");
        o.scale = declare_parameter("scale", o.scale);
        o.pnp = declare_parameter("pnp", o.pnp);
        o.detector = declare_parameter("detector", o.detector);
        o.num_features = static_cast<int>(declare_parameter("num_features", o.num_features));
        o.models_dir = declare_parameter("models_dir", o.models_dir);
        o.feature_device = declare_parameter("feature_device", o.feature_device);
        o.geometric_check = declare_parameter("geometric_check", o.geometric_check);
        o.parallel_cameras = declare_parameter("parallel_cameras", o.parallel_cameras);
        o.opencv_threads = declare_parameter("opencv_threads", o.opencv_threads);
        o.kf_min_translation = declare_parameter("kf_min_translation", o.kf_min_translation);
        o.kf_min_rotation_deg = declare_parameter("kf_min_rotation_deg", o.kf_min_rotation_deg);
        o.kf_max_frame_gap = static_cast<int>(declare_parameter("kf_max_frame_gap", o.kf_max_frame_gap));
        o.motion_check = declare_parameter("motion_check", o.motion_check);
        o.cv_max_rotation_deg = declare_parameter("cv_max_rotation_deg", o.cv_max_rotation_deg);
        o.cv_max_translation = declare_parameter("cv_max_translation", o.cv_max_translation);
        if (o.calibration_file.empty()) {
            throw std::runtime_error("Parameter calibration_file is required");
        }

        // ---------------------------------------------- vloop-detector options --
        loop_closure_ = declare_parameter("loop_closure", true);
        cslam::VLoopOptions& v = vloop_options_;
        v.model_path = declare_parameter<std::string>("netvlad_model", "");
        if (v.model_path.empty()) v.model_path = CSLAM_DEFAULT_NETVLAD_MODEL;
        v.device = declare_parameter("vloop_device", v.device);
        v.image_scale = declare_parameter("vloop_scale", v.image_scale);
        v.num_threads = static_cast<int>(declare_parameter("vloop_threads", v.num_threads));
        v.min_similarity = declare_parameter("loop_similarity", v.min_similarity);
        v.exclude_recent = static_cast<int>(declare_parameter("loop_exclude", v.exclude_recent));
        v.verify = declare_parameter("loop_verify", v.verify);
        v.min_inliers = static_cast<int>(declare_parameter("loop_inliers", v.min_inliers));
        v.max_reproj_error = declare_parameter("loop_reproj", v.max_reproj_error);
        v.ratio_test = declare_parameter("loop_ratio_test", v.ratio_test);
        // (color_from_disk is not available: streamed keyframes have no file.)

        // -------------------------------------------------- pose-graph options --
        cslam::PoseGraphOptions p;
        p.odom_sigma_rot = declare_parameter("odom_sigma_rot", p.odom_sigma_rot);
        p.odom_sigma_trans = declare_parameter("odom_sigma_trans", p.odom_sigma_trans);
        p.lost_sigma_rot = declare_parameter("lost_sigma_rot", p.lost_sigma_rot);
        p.lost_sigma_trans = declare_parameter("lost_sigma_trans", p.lost_sigma_trans);
        p.loop_sigma_rot = declare_parameter("loop_sigma_rot", p.loop_sigma_rot);
        p.loop_sigma_trans = declare_parameter("loop_sigma_trans", p.loop_sigma_trans);
        p.loop_cauchy = declare_parameter("loop_cauchy", p.loop_cauchy);
        p.odom_rel_trans = declare_parameter("odom_rel_trans", p.odom_rel_trans);
        p.odom_sigma_scale = declare_parameter("odom_sigma_scale", p.odom_sigma_scale);
        publish_period_s_ = declare_parameter("optimized_publish_period", 0.5);

        // ----------------------------------------------------- ROS options --
        world_frame_ = declare_parameter<std::string>("world_frame", "odom");
        camera_frame_ = declare_parameter<std::string>("camera_frame", "cam0");
        publish_tf_ = declare_parameter("publish_tf", true);
        max_queue_ = static_cast<std::size_t>(declare_parameter("max_queue", 100));
        output_dir_ = declare_parameter<std::string>("output_dir", "");
        const bool approximate_sync = declare_parameter("approximate_sync", false);
        const bool best_effort = declare_parameter("best_effort", true);
        const int sync_queue = static_cast<int>(declare_parameter("sync_queue", 10));

        // --------------------------------------------------------- modules --
        odometry_ = std::make_unique<cslam::OdometryModule>(o);
        mono_ = odometry_->isMono();
        RCLCPP_INFO(get_logger(), "odometry: %s, %s features: %d, calibration: %s%s%s",
                    mono_ ? "mono (arbitrary scale)" : "stereo", o.detector.c_str(),
                    o.num_features, o.calibration_file.c_str(), mono_ ? "" : ", rig: ",
                    mono_ ? "" : o.rig_file.c_str());
        if (loop_closure_) {
            if (!std::filesystem::is_regular_file(v.model_path)) {
                throw std::runtime_error("NetVLAD model " + v.model_path +
                                         " not found (see c++/README.md to export it), or set "
                                         "loop_closure: false");
            }
            // Mono has no metric scale: scale-aware (Similarity3) pose graph.
            p.similarity = mono_;
            pose_graph_ = std::make_unique<cslam::PoseGraph>(p);
            RCLCPP_INFO(get_logger(), "loop closure: NetVLAD %s, pose graph %s", v.model_path.c_str(),
                        mono_ ? "scale-aware (Similarity3; mono loops are never verified)"
                              : "Pose3");
        } else {
            RCLCPP_INFO(get_logger(), "loop closure off: odometry only");
        }

        if (!output_dir_.empty()) {
            std::filesystem::create_directories(output_dir_);
            trajectory_.emplace(outputPath("trajectory.txt"));
            keyframe_names_.open(outputPath("keyframes.txt"));
        }

        // ------------------------------------------------------ publishers --
        const auto latched = rclcpp::QoS(1).transient_local();
        odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("~/odometry", 10);
        path_pub_ = create_publisher<nav_msgs::msg::Path>("~/path", latched);
        kf_pub_ = create_publisher<geometry_msgs::msg::PoseArray>("~/keyframes", latched);
        if (loop_closure_) {
            optimized_pub_ = create_publisher<nav_msgs::msg::Path>("~/path_optimized", latched);
            loops_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("~/loops", latched);
        }
        if (publish_tf_) tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
        path_.header.frame_id = world_frame_;
        keyframes_msg_.header.frame_id = world_frame_;

        // ------------------------------------------------------- threads --
        // Started before the subscriptions, so no frame arrives before them.
        // NetVLAD is loaded on the vloop thread: keyframes wait in their queue
        // meanwhile, and the odometry starts at once.
        odometry_thread_ = std::thread([this] { odometryLoop(); });
        if (loop_closure_) {
            vloop_thread_ = std::thread([this] { vloopLoop(); });
            pgo_thread_ = std::thread([this] { poseGraphLoop(); });
        }

        // ---------------------------------------------------- subscriptions --
        // Best effort (default) works with both camera drivers and ros2 bag play.
        rmw_qos_profile_t qos = rmw_qos_profile_sensor_data;
        qos.depth = 10;
        if (!best_effort) qos.reliability = RMW_QOS_POLICY_RELIABILITY_RELIABLE;
        if (mono_) {
            mono_sub_ = create_subscription<Image>(
                "image0", rclcpp::QoS(rclcpp::QoSInitialization::from_rmw(qos), qos),
                [this](Image::ConstSharedPtr msg) { enqueue(msg, nullptr); });
        } else {
            sub0_.subscribe(this, "image0", qos);
            sub1_.subscribe(this, "image1", qos);
            if (approximate_sync) {
                approx_sync_ = std::make_unique<message_filters::Synchronizer<ApproxPolicy>>(
                    ApproxPolicy(sync_queue), sub0_, sub1_);
                approx_sync_->registerCallback(&SlamNode::onStereo, this);
            } else {
                exact_sync_ = std::make_unique<message_filters::Synchronizer<ExactPolicy>>(
                    ExactPolicy(sync_queue), sub0_, sub1_);
                exact_sync_->registerCallback(&SlamNode::onStereo, this);
            }
        }
        RCLCPP_INFO(get_logger(), "Waiting for images on %s%s%s", resolve("image0").c_str(),
                    mono_ ? "" : " and ", mono_ ? "" : resolve("image1").c_str());
    }

    ~SlamNode() override {
        // Frames still waiting for the odometry are not processed; the loop
        // detection and the pose graph finish what the odometry gave them
        // (without publishing: ROS is shutting down), for the output files.
        stopping_ = true;
        images_.close();
        if (odometry_thread_.joinable()) odometry_thread_.join();
        if (loop_closure_) {
            if (keyframes_.size() > 0) {
                RCLCPP_INFO(get_logger(), "vloop-detector: finishing %zu queued keyframes",
                            keyframes_.size());
            }
            keyframes_.close();
            if (vloop_thread_.joinable()) vloop_thread_.join();
            pose_graph_inputs_.close();  // after the last loop
            if (pgo_thread_.joinable()) pgo_thread_.join();
        }
        writeOptimizedTrajectory();
        printSummary();
    }

private:
    // ================================================== ROS callbacks ===
    std::string resolve(const std::string& topic) {
        return get_node_topics_interface()->resolve_topic_name(topic);
    }

    void onStereo(const Image::ConstSharedPtr& msg0, const Image::ConstSharedPtr& msg1) {
        enqueue(msg0, msg1);
    }

    // Convert and queue, never block (the odometry runs on its own thread).
    void enqueue(const Image::ConstSharedPtr& msg0, const Image::ConstSharedPtr& msg1) {
        if (images_.size() >= max_queue_) {
            ++dropped_;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                                 "Odometry slower than the images: frame dropped (%zu so far). "
                                 "Play bags slower (rate:=0.5) or raise max_queue.",
                                 dropped_.load());
            return;
        }
        ImageInput in;
        try {
            in.img0 = toCv(msg0);
            if (msg1) in.img1 = toCv(msg1);
        } catch (const std::exception& e) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Image conversion: %s", e.what());
            return;
        }
        in.stamp = msg0->header.stamp;
        images_.push(std::move(in));
    }

    // 8-bit images are passed as they are (gray, BGR, BGRA; colour is converted
    // to gray by the odometry); other encodings are converted to mono8.
    static cv_bridge::CvImageConstPtr toCv(const Image::ConstSharedPtr& msg) {
        const std::string& e = msg->encoding;
        if (e == "mono8" || e == "bgr8" || e == "bgra8") return cv_bridge::toCvShare(msg);
        return cv_bridge::toCvShare(msg, "mono8");
    }

    // ================================================ odometry thread ===
    void odometryLoop() {
        cslam::OdometryCallbacks callbacks;
        Time stamp;
        callbacks.on_keyframe = [&](cslam::KeyframePtr kf) {
            ++num_keyframes_;
            if (keyframe_names_.is_open()) keyframe_names_ << kf->name << '\n';
            keyframes_msg_.header.stamp = stamp;
            keyframes_msg_.poses.push_back(toPose(kf->T_world_cam));
            if (rclcpp::ok()) kf_pub_->publish(keyframes_msg_);
            if (loop_closure_) keyframes_.push(std::move(kf));
        };
        callbacks.on_frame = [&](const cslam::FrameResult& r) {
            publishOdometry(r, stamp);
            if (trajectory_) trajectory_->write(r.name, r.T_world_cam);
            if (loop_closure_) {
                pose_graph_inputs_.push(
                    FrameInput{r.frame_index, r.name, stamp, r.T_world_cam, r.pose_updated});
            }
        };

        while (auto in = images_.pop()) {
            if (stopping_) break;
            stamp = in->stamp;
            try {
                odometry_->process(in->img0->image, in->img1 ? in->img1->image : cv::Mat(),
                                   stampName(in->stamp), callbacks);
                ++processed_;
            } catch (const std::exception& e) {
                RCLCPP_ERROR(get_logger(), "Odometry: %s", e.what());
            }
        }
    }

    void publishOdometry(const cslam::FrameResult& r, const Time& stamp) {
        RCLCPP_DEBUG(get_logger(), "%s: %zu points, %d inliers (%s)%s", r.name.c_str(),
                     r.num_points, r.num_inliers, r.status.c_str(), r.is_keyframe ? " keyframe" : "");
        if (!r.pose_updated && r.frame_index > 0) {
            RCLCPP_WARN(get_logger(), "%s: pose not updated (%s)", r.name.c_str(), r.status.c_str());
        }
        if (!rclcpp::ok()) return;
        const geometry_msgs::msg::Pose pose = toPose(r.T_world_cam);

        nav_msgs::msg::Odometry odom;
        odom.header.stamp = stamp;
        odom.header.frame_id = world_frame_;
        odom.child_frame_id = camera_frame_;
        odom.pose.pose = pose;
        odom_pub_->publish(odom);

        geometry_msgs::msg::PoseStamped ps;
        ps.header = odom.header;
        ps.pose = pose;
        path_.header.stamp = stamp;
        path_.poses.push_back(ps);
        path_pub_->publish(path_);

        if (tf_) {
            geometry_msgs::msg::TransformStamped t;
            t.header = odom.header;
            t.child_frame_id = camera_frame_;
            t.transform.translation.x = pose.position.x;
            t.transform.translation.y = pose.position.y;
            t.transform.translation.z = pose.position.z;
            t.transform.rotation = pose.orientation;
            tf_->sendTransform(t);
        }
    }

    // ================================================== vloop thread ===
    void vloopLoop() {
        try {
            cslam::VLoopDetector vloop(vloop_options_);
            RCLCPP_INFO(get_logger(), "vloop-detector: NetVLAD on %s", vloop.device().c_str());
            std::optional<cslam::LoopWriter> loops_file;
            if (!output_dir_.empty()) loops_file.emplace(outputPath("loops.txt"));
            std::vector<std::string> names;  // keyframe id -> frame name

            while (auto item = keyframes_.pop()) {
                cslam::KeyframePtr kf = std::move(*item);
                names.push_back(kf->name);
                const cslam::VLoopResult r = vloop.process(*kf);
                // Done with this keyframe: the vloop-detector keeps only its
                // global descriptor, local features and 3D points.
                kf.reset();
                ++vloop_keyframes_;
                vloop_ms_sum_ += r.time_ms;

                if (!r.loop) continue;
                const cslam::LoopCandidate& loop = *r.loop;
                RCLCPP_INFO(get_logger(),
                            "%s loop: keyframe %u (%s) <-> %u (%s), similarity %.3f, inliers %d",
                            loop.verified ? "Verified" : "Tentative", loop.query,
                            names[loop.query].c_str(), loop.match, names[loop.match].c_str(),
                            loop.score, loop.num_inliers);
                if (loops_file) loops_file->write(loop, names[loop.query], names[loop.match]);
                pose_graph_inputs_.push(loop);  // tentative ones only for the display
            }
            num_verified_loops_ = vloop.verifiedLoops().size();
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "vloop-detector: %s. Loop detection stopped.", e.what());
            keyframes_.close();
        }
    }

    // ==================================================== pgo thread ===
    void poseGraphLoop() {
        try {
            std::vector<Time> stamps;  // frame index -> stamp
            std::vector<cslam::LoopCandidate> loops;
            auto last_publish = std::chrono::steady_clock::now();
            bool pending = false;  // estimate changed since the last publication
            while (auto input = pose_graph_inputs_.pop()) {
                // Take everything queued, then one iSAM2 update for all of it.
                do {
                    if (const auto* f = std::get_if<FrameInput>(&*input)) {
                        pose_graph_->addFrame(f->frame_index, f->T_world_cam, f->pose_updated);
                        if (frame_names_.size() <= f->frame_index) {
                            frame_names_.resize(f->frame_index + 1);
                            stamps.resize(f->frame_index + 1);
                        }
                        frame_names_[f->frame_index] = f->name;
                        stamps[f->frame_index] = f->stamp;
                    } else {
                        const auto& loop = std::get<cslam::LoopCandidate>(*input);
                        loops.push_back(loop);
                        pose_graph_->addLoop(loop);  // ignores tentative loops
                    }
                } while ((input = pose_graph_inputs_.tryPop()));

                const bool big_change = pose_graph_->update();
                ++pgo_updates_;
                pgo_ms_sum_ += pose_graph_->lastUpdateMs();
                if (big_change) {
                    RCLCPP_INFO(get_logger(), "pose graph: %zu frames, %zu loop edges, update %.1f ms",
                                pose_graph_->numFrames(), pose_graph_->numLoops(),
                                pose_graph_->lastUpdateMs());
                }
                pending = true;
                // Publish after a loop, otherwise at most every publish period.
                const auto now = std::chrono::steady_clock::now();
                if (big_change ||
                    std::chrono::duration<double>(now - last_publish).count() >= publish_period_s_) {
                    publishOptimized(stamps, loops);
                    last_publish = now;
                    pending = false;
                }
            }
            if (pending) publishOptimized(stamps, loops);
        } catch (const std::exception& e) {
            RCLCPP_ERROR(get_logger(), "pose graph: %s. Optimization stopped.", e.what());
            pose_graph_inputs_.close();
        }
    }

    void publishOptimized(const std::vector<Time>& stamps,
                          const std::vector<cslam::LoopCandidate>& loops) {
        if (!rclcpp::ok()) return;
        const auto estimate = pose_graph_->estimate();
        nav_msgs::msg::Path path;
        path.header.frame_id = world_frame_;
        std::vector<const cv::Matx44d*> by_frame(stamps.size(), nullptr);
        for (const auto& [frame, T] : estimate) {
            geometry_msgs::msg::PoseStamped ps;
            ps.header.frame_id = world_frame_;
            ps.header.stamp = stamps[frame];
            ps.pose = toPose(T);
            path.poses.push_back(ps);
            by_frame[frame] = &T;
        }
        if (!path.poses.empty()) path.header.stamp = path.poses.back().header.stamp;
        optimized_pub_->publish(path);

        // Loops: a line between the optimized positions of the two keyframes.
        visualization_msgs::msg::MarkerArray markers;
        for (const bool verified : {true, false}) {
            visualization_msgs::msg::Marker m;
            m.header = path.header;
            m.ns = verified ? "verified" : "tentative";
            m.type = visualization_msgs::msg::Marker::LINE_LIST;
            m.action = visualization_msgs::msg::Marker::ADD;
            m.pose.orientation.w = 1.0;
            m.scale.x = verified ? 0.03 : 0.015;
            m.color.a = 1.0;  // verified: blue, tentative: yellow
            m.color.r = verified ? 0.1f : 1.0f;
            m.color.g = verified ? 0.6f : 0.9f;
            m.color.b = verified ? 1.0f : 0.0f;
            for (const auto& loop : loops) {
                if (loop.verified != verified || loop.query_frame >= by_frame.size() ||
                    loop.match_frame >= by_frame.size() || !by_frame[loop.query_frame] ||
                    !by_frame[loop.match_frame]) {
                    continue;
                }
                m.points.push_back(position(*by_frame[loop.query_frame]));
                m.points.push_back(position(*by_frame[loop.match_frame]));
            }
            if (!m.points.empty()) markers.markers.push_back(m);
        }
        if (!markers.markers.empty()) loops_pub_->publish(markers);
    }

    // ======================================================== output ===
    std::string outputPath(const std::string& name) const {
        return (std::filesystem::path(output_dir_) / name).string();
    }

    void writeOptimizedTrajectory() {
        if (!loop_closure_ || output_dir_.empty() || !pose_graph_) return;
        cslam::TrajectoryWriter writer(outputPath("trajectory_optimized.txt"));
        for (const auto& [frame, T] : pose_graph_->estimate()) writer.write(frame_names_[frame], T);
    }

    void printSummary() {
        RCLCPP_INFO(get_logger(), "odometry: %zu frames processed, %zu dropped, %zu keyframes",
                    processed_, dropped_.load(), num_keyframes_);
        if (loop_closure_) {
            RCLCPP_INFO(get_logger(), "vloop-detector: %zu keyframes, %.1f ms per keyframe, %zu verified loops",
                        vloop_keyframes_, vloop_ms_sum_ / std::max<std::size_t>(vloop_keyframes_, 1),
                        num_verified_loops_);
            RCLCPP_INFO(get_logger(), "pose graph: %zu frames, %zu loop edges, %zu updates, %.1f ms mean",
                        pose_graph_->numFrames(), pose_graph_->numLoops(), pgo_updates_,
                        pgo_ms_sum_ / std::max<std::size_t>(pgo_updates_, 1));
        }
        if (!output_dir_.empty()) RCLCPP_INFO(get_logger(), "Results in %s", output_dir_.c_str());
        if (processed_ > 0) odometry_->printTimings();
    }

    // ======================================================== members ===
    // Modules (the vloop-detector lives on its thread)
    std::unique_ptr<cslam::OdometryModule> odometry_;
    std::unique_ptr<cslam::PoseGraph> pose_graph_;  // pgo thread (and the destructor, after it)
    cslam::VLoopOptions vloop_options_;
    bool mono_ = true;
    bool loop_closure_ = true;

    // Options
    std::string world_frame_, camera_frame_, output_dir_;
    bool publish_tf_ = true;
    std::size_t max_queue_ = 100;
    double publish_period_s_ = 0.5;

    // Queues and threads
    cslam::Channel<ImageInput> images_;
    cslam::Channel<cslam::KeyframePtr> keyframes_;
    cslam::Channel<PoseGraphInput> pose_graph_inputs_;
    std::thread odometry_thread_, vloop_thread_, pgo_thread_;
    std::atomic<bool> stopping_{false};

    // Statistics (each written by one thread, read after the joins)
    std::atomic<std::size_t> dropped_{0};
    std::size_t processed_ = 0, num_keyframes_ = 0;
    std::size_t vloop_keyframes_ = 0, num_verified_loops_ = 0;
    double vloop_ms_sum_ = 0.0;
    std::size_t pgo_updates_ = 0;
    double pgo_ms_sum_ = 0.0;

    // ROS
    rclcpp::Subscription<Image>::SharedPtr mono_sub_;
    message_filters::Subscriber<Image> sub0_, sub1_;
    std::unique_ptr<message_filters::Synchronizer<ExactPolicy>> exact_sync_;
    std::unique_ptr<message_filters::Synchronizer<ApproxPolicy>> approx_sync_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_, optimized_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr kf_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr loops_pub_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
    nav_msgs::msg::Path path_;                     // odometry thread only
    geometry_msgs::msg::PoseArray keyframes_msg_;  // odometry thread only

    // Output files
    std::optional<cslam::TrajectoryWriter> trajectory_;  // odometry thread
    std::ofstream keyframe_names_;                       // odometry thread
    std::vector<std::string> frame_names_;               // pgo thread: frame index -> name
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    int status = 0;
    try {
        auto node = std::make_shared<SlamNode>();
        rclcpp::spin(node);
    } catch (const std::exception& e) {
        RCLCPP_FATAL(rclcpp::get_logger("cslam"), "%s", e.what());
        status = 1;
    }
    rclcpp::shutdown();
    return status;
}
