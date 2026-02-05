#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "shared_ring_buffer.h"

#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/framework/port/statusor.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h"
#include "mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker_result.h"

namespace {

struct Args {
  std::string model_path;
  std::string shm_path;
  int device_index = 0;
  int min_interval_ms = 16;
  bool use_gpu = true;
  int num_hands = 2;
  float min_hand_detection_confidence = 0.75f;
  float min_hand_presence_confidence = 0.9f;
  float min_tracking_confidence = 0.75f;
  float hand_position_scale[3] = {7.0f, 7.0f, 3.5f};
  float hand_position_offset[3] = {0.0f, -0.14f, 0.0f};
  float hand_to_head_scale = 2.0f;
};

Args ParseArgs(int argc, char** argv) {
  Args args;
  args.model_path = "Mods/MediaPipe/_tracker/Project/hand_landmarker.task";
  args.shm_path = "/tmp/snekstudio_tracking_shm_hands.bin";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) return "";
      return argv[++i];
    };

    if (arg == "--model") {
      args.model_path = next();
    } else if (arg == "--shm-path") {
      args.shm_path = next();
    } else if (arg == "--device") {
      args.device_index = std::stoi(next());
    } else if (arg == "--min-interval-ms") {
      args.min_interval_ms = std::stoi(next());
    } else if (arg == "--cpu-only") {
      args.use_gpu = false;
    } else if (arg == "--num-hands") {
      args.num_hands = std::stoi(next());
    } else if (arg == "--min-hand-detection-confidence") {
      args.min_hand_detection_confidence = std::stof(next());
    } else if (arg == "--min-hand-presence-confidence") {
      args.min_hand_presence_confidence = std::stof(next());
    } else if (arg == "--min-tracking-confidence") {
      args.min_tracking_confidence = std::stof(next());
    } else if (arg == "--hand-position-scale") {
      std::string val = next();
      if (!val.empty()) {
        sscanf(val.c_str(), "%f,%f,%f",
               &args.hand_position_scale[0],
               &args.hand_position_scale[1],
               &args.hand_position_scale[2]);
      }
    } else if (arg == "--hand-position-offset") {
      std::string val = next();
      if (!val.empty()) {
        sscanf(val.c_str(), "%f,%f,%f",
               &args.hand_position_offset[0],
               &args.hand_position_offset[1],
               &args.hand_position_offset[2]);
      }
    } else if (arg == "--hand-to-head-scale") {
      args.hand_to_head_scale = std::stof(next());
    }
  }

  return args;
}

struct Vec3 {
  float x;
  float y;
  float z;
};

Vec3 Normalize(const Vec3& v) {
  const float mag = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (mag <= 0.0f) return {0.0f, 0.0f, 0.0f};
  return {v.x / mag, v.y / mag, v.z / mag};
}

Vec3 Cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

Vec3 Sub(const Vec3& a, const Vec3& b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 Add(const Vec3& a, const Vec3& b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 Mul(const Vec3& a, float s) {
  return {a.x * s, a.y * s, a.z * s};
}

void FillHandFrame(const mediapipe::tasks::vision::hand_landmarker::HandLandmarkerResult& result,
                   int index,
                   snekstudio::HandFrame* out,
                   bool mirror_handedness,
                   const float* hand_position_scale,
                   const float* hand_position_offset,
                   float hand_to_head_scale) {
  using mediapipe::NormalizedLandmark;
  using mediapipe::Landmark;

  const auto& landmarks = result.hand_landmarks.at(index);
  const auto& world_landmarks = result.hand_world_landmarks.at(index);
  const auto& handedness = result.handedness.at(index);

  auto landmark_to_vec = [](const auto& lm) -> Vec3 {
    return {lm.x(), -lm.y(), -lm.z()};
  };

  const float camera_aspect_ratio = 4.0f / 3.0f;

  auto ndc_to_viewspace = [&](const Vec3& v, float z_offset) -> Vec3 {
    const float px = 0.5f;
    const float py = 0.5f;
    const float fx = 1.0f;
    const float fy = camera_aspect_ratio;
    const float z_scale = 1.0f;
    Vec3 viewspace = {0.0f, 0.0f, 0.0f};
    viewspace.z = 1.0f / (-v.z + (1.0f / z_offset) * z_scale);
    viewspace.x = (v.x - px) * viewspace.z / fx;
    viewspace.y = (-v.y - py) * viewspace.z / fy;
    return viewspace;
  };

  auto guess_depth_from_known_distance = [&](int idx0, int idx1, float distance) -> float {
    Vec3 pt0 = landmark_to_vec(landmarks.landmark(idx0));
    Vec3 pt1 = landmark_to_vec(landmarks.landmark(idx1));
    const float dx = (pt0.x - pt1.x) * camera_aspect_ratio;
    const float dy = (pt0.y - pt1.y);
    const float dz = (pt0.z - pt1.z);
    const float left_right_dist_clip = std::sqrt(dx * dx + dy * dy + dz * dz);
    const float scale = left_right_dist_clip / distance;
    return 1.0f / scale;
  };

  struct KnownDistance {
    int a;
    int b;
    float dist;
  };

  std::vector<KnownDistance> known_distances = {
      {0, 1, 0.053861f},
      {1, 2, 0.057096f},
      {2, 3, 0.048795f},
      {3, 4, 0.039851f},
      {0, 5, 0.152538f},
      {0, 17, 0.138711f},
      {5, 9, 0.029368f},
      {9, 13, 0.027699f},
      {13, 17, 0.032673f},
  };

  for (auto& d : known_distances) {
    d.dist *= 0.25f;
  }

  float fake_z_avg = 0.0f;
  float total_avg_weight = 0.0f;
  for (const auto& d : known_distances) {
    Vec3 pt0 = landmark_to_vec(landmarks.landmark(d.a));
    Vec3 pt1 = landmark_to_vec(landmarks.landmark(d.b));
    Vec3 normvec = Normalize(Sub(pt0, pt1));
    float weight = std::clamp(1.0f - 2.0f * std::abs(normvec.z), 0.0f, 1.0f);
    fake_z_avg += guess_depth_from_known_distance(d.a, d.b, d.dist / hand_to_head_scale) * weight;
    total_avg_weight += weight;
  }
  if (std::abs(total_avg_weight) < 0.000001f) {
    total_avg_weight = 0.01f;
  }
  fake_z_avg /= total_avg_weight;

  Vec3 viewspace_origin = ndc_to_viewspace(
      landmark_to_vec(landmarks.landmark(0)),
      -fake_z_avg);

  viewspace_origin.x = viewspace_origin.x * hand_position_scale[0] + hand_position_offset[0];
  viewspace_origin.y = viewspace_origin.y * hand_position_scale[1] + hand_position_offset[1];
  viewspace_origin.z = viewspace_origin.z * hand_position_scale[2] + hand_position_offset[2];

  Vec3 wrist = {
      world_landmarks.landmark(0).x(),
      world_landmarks.landmark(0).y(),
      world_landmarks.landmark(0).z()
  };

  Vec3 knuckle_a = {
      world_landmarks.landmark(5).x(),
      world_landmarks.landmark(5).y(),
      world_landmarks.landmark(5).z()
  };
  Vec3 knuckle_b = {
      world_landmarks.landmark(17).x(),
      world_landmarks.landmark(17).y(),
      world_landmarks.landmark(17).z()
  };

  Vec3 mid_knuckles = Mul(Add(knuckle_a, knuckle_b), 0.5f);
  Vec3 wrist_to_knuckles = Normalize(Sub(mid_knuckles, wrist));
  Vec3 knuckle_dir = Normalize(Sub(knuckle_a, knuckle_b));
  Vec3 up = Normalize(Cross(wrist_to_knuckles, knuckle_dir));
  Vec3 towards_thumb = Normalize(Cross(wrist_to_knuckles, up));

  // Determine handedness label.
  bool is_left = false;
  if (handedness.classification_size() > 0) {
    const auto& classification = handedness.classification(0);
    const auto label = classification.label();
    if (label == "Left") is_left = true;
  }
  if (mirror_handedness) is_left = !is_left;

  Vec3 horizontal = towards_thumb;
  if (is_left) {
    horizontal = Mul(horizontal, -1.0f);
  }
  up = Mul(up, -1.0f);

  // Rotation rows.
  out->rotation[0] = wrist_to_knuckles.x;
  out->rotation[1] = wrist_to_knuckles.y;
  out->rotation[2] = wrist_to_knuckles.z;
  out->rotation[3] = up.x;
  out->rotation[4] = up.y;
  out->rotation[5] = up.z;
  out->rotation[6] = horizontal.x;
  out->rotation[7] = horizontal.y;
  out->rotation[8] = horizontal.z;

  out->origin[0] = viewspace_origin.x;
  out->origin[1] = viewspace_origin.y;
  out->origin[2] = viewspace_origin.z;

  float score = 0.0f;
  if (handedness.classification_size() > 0) {
    score = handedness.classification(0).score();
  }
  out->score = score;

  // Landmarks in hand-local space.
  for (int i = 0; i < 21; ++i) {
    Vec3 p = {
        world_landmarks.landmark(i).x(),
        world_landmarks.landmark(i).y(),
        world_landmarks.landmark(i).z()
    };
    Vec3 local = Sub(p, wrist);
    // Apply rotation rows (matrix * vector).
    const float x = out->rotation[0] * local.x +
                    out->rotation[1] * local.y +
                    out->rotation[2] * local.z;
    const float y = out->rotation[3] * local.x +
                    out->rotation[4] * local.y +
                    out->rotation[5] * local.z;
    const float z = out->rotation[6] * local.x +
                    out->rotation[7] * local.y +
                    out->rotation[8] * local.z;

    out->landmarks[i * 3 + 0] = x;
    out->landmarks[i * 3 + 1] = y;
    out->landmarks[i * 3 + 2] = z;
  }
}

}  // namespace

int main(int argc, char** argv) {
  auto args = ParseArgs(argc, argv);

  snekstudio::SharedTrackingRingBufferWriter writer(args.shm_path);
  if (!writer.IsValid()) {
    std::cerr << "Failed to open shared memory ring buffer." << std::endl;
    return 1;
  }
  writer.SetStatus("Starting MediaPipe Metal tracker");

  auto options = std::make_unique<mediapipe::tasks::vision::hand_landmarker::HandLandmarkerOptions>();
  options->base_options.model_asset_path = args.model_path;
  if (args.use_gpu) {
    options->base_options.delegate = mediapipe::tasks::core::BaseOptions::Delegate::GPU;
  }
  options->running_mode =
      mediapipe::tasks::vision::core::RunningMode::VIDEO;
  options->num_hands = args.num_hands;
  options->min_hand_detection_confidence = args.min_hand_detection_confidence;
  options->min_hand_presence_confidence = args.min_hand_presence_confidence;
  options->min_tracking_confidence = args.min_tracking_confidence;

  auto landmarker_or =
      mediapipe::tasks::vision::hand_landmarker::HandLandmarker::Create(
          std::move(options));
  if (!landmarker_or.ok()) {
    writer.SetError("Failed to create HandLandmarker: " + landmarker_or.status().message());
    return 1;
  }
  auto landmarker = std::move(landmarker_or.value());

  cv::VideoCapture cap(args.device_index);
  if (!cap.isOpened()) {
    writer.SetError("Failed to open camera device.");
    return 1;
  }

  const int min_interval_ms = std::max(1, args.min_interval_ms);
  int64_t last_time_ms = 0;

  while (true) {
    cv::Mat bgr;
    cap >> bgr;
    if (bgr.empty()) {
      continue;
    }

    const int64_t now_ms =
        static_cast<int64_t>(cv::getTickCount() * 1000.0 / cv::getTickFrequency());
    if (now_ms - last_time_ms < min_interval_ms) {
      continue;
    }
    last_time_ms = now_ms;

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    auto frame = std::make_unique<mediapipe::ImageFrame>(
        mediapipe::ImageFormat::SRGB, rgb.cols, rgb.rows,
        mediapipe::ImageFrame::kDefaultAlignmentBoundary);
    std::memcpy(frame->MutablePixelData(), rgb.data,
                rgb.total() * rgb.elemSize());

    mediapipe::Image image(std::move(frame));
    auto result_or = landmarker->DetectForVideo(image, now_ms);
    if (!result_or.ok()) {
      writer.SetError("HandLandmarker failed: " + result_or.status().message());
      continue;
    }
    const auto& result = result_or.value();

    snekstudio::HandFrame left = {};
    snekstudio::HandFrame right = {};
    bool have_left = false;
    bool have_right = false;

    for (int i = 0; i < result.hand_landmarks.size(); ++i) {
      snekstudio::HandFrame temp = {};
      FillHandFrame(result, i, &temp, false,
                    args.hand_position_scale,
                    args.hand_position_offset,
                    args.hand_to_head_scale);
      bool is_left = false;
      if (result.handedness.at(i).classification_size() > 0) {
        const auto label = result.handedness.at(i).classification(0).label();
        is_left = (label == "Left");
      }
      if (is_left && !have_left) {
        left = temp;
        have_left = true;
      } else if (!is_left && !have_right) {
        right = temp;
        have_right = true;
      }
    }

    writer.WriteHands(have_left ? &left : nullptr, have_right ? &right : nullptr);
  }

  return 0;
}
