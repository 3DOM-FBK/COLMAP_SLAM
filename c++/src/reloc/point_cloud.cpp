#include "cslam/reloc/point_cloud.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include <E57Format/E57SimpleReader.h>

namespace fs = std::filesystem;

namespace cslam::reloc {

namespace {

template <typename T>
T readAt(const std::vector<char>& buffer, size_t offset) {
    T value;
    std::memcpy(&value, buffer.data() + offset, sizeof(T));
    return value;
}

// Size of the fixed part of each LAS point format (the extra bytes follow).
size_t lasBaseRecordSize(int format) {
    static const size_t sizes[] = {20, 28, 26, 34, 57, 63, 30, 36, 38, 59, 67};
    if (format < 0 || format > 10) throw std::runtime_error("LAS point format " + std::to_string(format));
    return sizes[format];
}

// Offset of the GPS time in a record, or -1 if the format has none.
int lasGpsTimeOffset(int format) {
    if (format == 1 || format == 3 || format == 4 || format == 5) return 20;
    if (format >= 6) return 22;
    return -1;
}

// One dimension of the "Extra Bytes" VLR (LAS 1.4, record id 4).
struct ExtraDimension {
    std::string name;
    int type = 0;       // 1-10: uchar, char, ushort, short, ulong, long, ulonglong, longlong, float, double
    size_t offset = 0;  // in the record
    size_t size = 0;
    double scale = 1.0, add = 0.0;

    double value(const char* record) const {
        const char* p = record + offset;
        double v = 0.0;
        switch (type) {
            case 1: v = *reinterpret_cast<const uint8_t*>(p); break;
            case 2: v = *reinterpret_cast<const int8_t*>(p); break;
            case 3: { uint16_t x; std::memcpy(&x, p, 2); v = x; break; }
            case 4: { int16_t x; std::memcpy(&x, p, 2); v = x; break; }
            case 5: { uint32_t x; std::memcpy(&x, p, 4); v = x; break; }
            case 6: { int32_t x; std::memcpy(&x, p, 4); v = x; break; }
            case 7: { uint64_t x; std::memcpy(&x, p, 8); v = static_cast<double>(x); break; }
            case 8: { int64_t x; std::memcpy(&x, p, 8); v = static_cast<double>(x); break; }
            case 9: { float x; std::memcpy(&x, p, 4); v = x; break; }
            case 10: { double x; std::memcpy(&x, p, 8); v = x; break; }
            default: throw std::runtime_error("LAS extra dimension " + name + ": unsupported type");
        }
        return v * scale + add;
    }
};

size_t extraTypeSize(int type) {
    static const size_t sizes[] = {0, 1, 1, 2, 2, 4, 4, 8, 8, 4, 8};
    return (type >= 1 && type <= 10) ? sizes[type] : 0;
}

// Keeps one point per voxel.
class VoxelFilter {
public:
    explicit VoxelFilter(double voxel) : voxel_(voxel) {}
    bool keep(const cv::Vec3d& p) {
        if (voxel_ <= 0) return true;
        auto cell = [&](double v) {
            return static_cast<uint64_t>(static_cast<int64_t>(std::floor(v / voxel_)) + (1 << 20)) & 0x1FFFFF;
        };
        return cells_.insert(cell(p[0]) | (cell(p[1]) << 21) | (cell(p[2]) << 42)).second;
    }

private:
    double voxel_;
    std::unordered_set<uint64_t> cells_;
};

void readE57(const std::string& path, const cv::Vec3d& origin, VoxelFilter& filter, PointCloud& cloud) {
    e57::Reader reader(path, e57::ReaderOptions{});
    if (!reader.IsOpen()) throw std::runtime_error("Cannot open " + path);
    const int64_t scans = reader.GetData3DCount();
    constexpr size_t kChunk = 1 << 20;
    for (int64_t s = 0; s < scans; ++s) {
        e57::Data3D header;
        reader.ReadData3D(s, header);
        if (!header.pointFields.cartesianXField) {
            std::cerr << "E57 scan " << s << ": no cartesian coordinates, skipped\n";
            continue;
        }
        const auto& q = header.pose.rotation;
        const auto& t = header.pose.translation;
        const cv::Matx33d R(1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.z * q.w), 2 * (q.x * q.z + q.y * q.w),
                            2 * (q.x * q.y + q.z * q.w), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.x * q.w),
                            2 * (q.x * q.z - q.y * q.w), 2 * (q.y * q.z + q.x * q.w), 1 - 2 * (q.x * q.x + q.y * q.y));
        const cv::Vec3d translation(t.x, t.y, t.z);
        // Buffers for kChunk points only (the constructor sizes them from pointCount).
        e57::Data3D chunk_header = header;
        chunk_header.pointCount = static_cast<int64_t>(kChunk);
        e57::Data3DPointsDouble buffers(chunk_header);
        e57::CompressedVectorReader vectors = reader.SetUpData3DPointsData(s, kChunk, buffers);
        unsigned n = 0;
        while ((n = vectors.read()) > 0) {
            for (unsigned i = 0; i < n; ++i) {
                if (buffers.cartesianInvalidState && buffers.cartesianInvalidState[i] != 0) continue;
                const cv::Vec3d p = R * cv::Vec3d(buffers.cartesianX[i], buffers.cartesianY[i],
                                                  buffers.cartesianZ[i]) + translation;
                if (filter.keep(p)) cloud.points.emplace_back(cv::Vec3f(p - origin));
            }
        }
        vectors.close();
        std::cout << "E57 scan " << s + 1 << "/" << scans << ": " << header.pointCount << " points\n";
    }
}

}  // namespace

size_t readLas(const std::string& path, const std::vector<std::string>& extra_names,
               const std::function<void(const LasPoint&)>& callback) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read " + path);
    std::vector<char> header(375, 0);
    file.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (std::string(header.data(), 4) != "LASF") throw std::runtime_error(path + ": not a LAS file");
    const int minor = static_cast<uint8_t>(header[25]);
    const uint16_t header_size = readAt<uint16_t>(header, 94);
    const uint32_t point_offset = readAt<uint32_t>(header, 96);
    const uint32_t num_vlrs = readAt<uint32_t>(header, 100);
    const uint8_t format_byte = readAt<uint8_t>(header, 104);
    if (format_byte & 0x80) throw std::runtime_error(path + ": compressed (LAZ) points are not supported");
    const int format = format_byte & 0x3F;
    const uint16_t record_length = readAt<uint16_t>(header, 105);
    uint64_t count = readAt<uint32_t>(header, 107);
    if (minor >= 4 && count == 0) count = readAt<uint64_t>(header, 247);
    const cv::Vec3d scale(readAt<double>(header, 131), readAt<double>(header, 139), readAt<double>(header, 147));
    const cv::Vec3d offset(readAt<double>(header, 155), readAt<double>(header, 163), readAt<double>(header, 171));

    // Extra-bytes dimensions, from the VLRs.
    std::vector<ExtraDimension> extras;
    file.seekg(header_size);
    for (uint32_t v = 0; v < num_vlrs; ++v) {
        std::vector<char> vlr(54);
        file.read(vlr.data(), 54);
        const std::string user_id(vlr.data() + 2, strnlen(vlr.data() + 2, 16));
        const uint16_t record_id = readAt<uint16_t>(vlr, 18);
        const uint16_t length = readAt<uint16_t>(vlr, 20);
        std::vector<char> data(length);
        file.read(data.data(), length);
        if (user_id != "LASF_Spec" || record_id != 4) continue;
        size_t record_offset = lasBaseRecordSize(format);
        for (size_t d = 0; d + 192 <= data.size(); d += 192) {
            ExtraDimension e;
            e.type = static_cast<uint8_t>(data[d + 2]);
            const uint8_t options = static_cast<uint8_t>(data[d + 3]);
            e.name = std::string(data.data() + d + 4, strnlen(data.data() + d + 4, 32));
            e.size = e.type == 0 ? options : extraTypeSize(e.type);
            if (options & 0x08) e.scale = readAt<double>(data, d + 112);
            if (options & 0x10) e.add = readAt<double>(data, d + 136);
            e.offset = record_offset;
            record_offset += e.size;
            extras.push_back(e);
        }
    }
    std::vector<const ExtraDimension*> wanted;
    for (const auto& name : extra_names) {
        auto it = std::find_if(extras.begin(), extras.end(), [&](const ExtraDimension& e) { return e.name == name; });
        if (it == extras.end()) throw std::runtime_error(path + ": no extra dimension '" + name + "'");
        wanted.push_back(&*it);
    }

    const int time_offset = lasGpsTimeOffset(format);
    file.seekg(point_offset);
    constexpr size_t kChunk = 1 << 16;
    std::vector<char> buffer(kChunk * record_length);
    LasPoint point;
    point.extra.resize(wanted.size());
    for (uint64_t done = 0; done < count;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, count - done));
        file.read(buffer.data(), static_cast<std::streamsize>(n * record_length));
        if (!file) throw std::runtime_error(path + ": truncated point data");
        for (size_t i = 0; i < n; ++i) {
            const char* r = buffer.data() + i * record_length;
            int32_t X, Y, Z;
            std::memcpy(&X, r, 4);
            std::memcpy(&Y, r + 4, 4);
            std::memcpy(&Z, r + 8, 4);
            point.xyz = {X * scale[0] + offset[0], Y * scale[1] + offset[1], Z * scale[2] + offset[2]};
            point.gps_time = std::numeric_limits<double>::quiet_NaN();
            if (time_offset >= 0) std::memcpy(&point.gps_time, r + time_offset, 8);
            for (size_t k = 0; k < wanted.size(); ++k) point.extra[k] = wanted[k]->value(r);
            callback(point);
        }
        done += n;
    }
    return static_cast<size_t>(count);
}

PointCloud readPointCloud(const std::string& path, const cv::Vec3d& origin, double voxel) {
    PointCloud cloud;
    cloud.origin = origin;
    VoxelFilter filter(voxel);
    std::string ext = fs::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".e57") {
        readE57(path, origin, filter, cloud);
    } else if (ext == ".las") {
        readLas(path, {}, [&](const LasPoint& p) {
            if (filter.keep(p.xyz)) cloud.points.emplace_back(cv::Vec3f(p.xyz - origin));
        });
    } else {
        throw std::runtime_error(path + ": point cloud must be .las or .e57");
    }
    if (cloud.points.empty()) throw std::runtime_error(path + ": no points");
    return cloud;
}

}  // namespace cslam::reloc
