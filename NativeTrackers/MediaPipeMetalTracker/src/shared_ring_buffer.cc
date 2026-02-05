#include "shared_ring_buffer.h"

#include <algorithm>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

constexpr uint8_t kMagic[4] = { 'S', 'N', 'T', 'R' };
constexpr uint32_t kVersion = 1;
constexpr uint32_t kHeaderSize = 256;
constexpr uint32_t kFrameSize = 3072;
constexpr uint32_t kRingSize = 256;
constexpr uint32_t kStatusMax = 96;
constexpr uint32_t kErrorMax = 96;

constexpr uint32_t kHeaderMagicOffset = 0;
constexpr uint32_t kHeaderVersionOffset = 4;
constexpr uint32_t kHeaderFrameSizeOffset = 8;
constexpr uint32_t kHeaderRingSizeOffset = 12;
constexpr uint32_t kHeaderWriteIndexOffset = 16;
constexpr uint32_t kHeaderSequenceOffset = 20;
constexpr uint32_t kHeaderStatusLenOffset = 24;
constexpr uint32_t kHeaderErrorLenOffset = 28;
constexpr uint32_t kHeaderStatusOffset = 32;
constexpr uint32_t kHeaderErrorOffset = kHeaderStatusOffset + kStatusMax;

constexpr uint32_t kFrameTimestampOffset = 0;
constexpr uint32_t kFrameHeadOriginOffset = 8;
constexpr uint32_t kFrameHeadQuatOffset = 20;
constexpr uint32_t kFrameHeadMissingOffset = 36;
constexpr uint32_t kFrameHandLeftOriginOffset = 40;
constexpr uint32_t kFrameHandLeftRotOffset = 52;
constexpr uint32_t kFrameHandLeftScoreOffset = 88;
constexpr uint32_t kFrameHandRightOriginOffset = 92;
constexpr uint32_t kFrameHandRightRotOffset = 104;
constexpr uint32_t kFrameHandRightScoreOffset = 140;
constexpr uint32_t kFrameHandLandmarksLeftOffset = 144;
constexpr uint32_t kFrameHandLandmarksRightOffset = 396;
constexpr uint32_t kFrameBlendCountOffset = 648;

void WriteU32(uint8_t* base, uint32_t offset, uint32_t value) {
  std::memcpy(base + offset, &value, sizeof(uint32_t));
}

void WriteU64(uint8_t* base, uint32_t offset, uint64_t value) {
  std::memcpy(base + offset, &value, sizeof(uint64_t));
}

void WriteF32(uint8_t* base, uint32_t offset, float value) {
  std::memcpy(base + offset, &value, sizeof(float));
}

}  // namespace

namespace snekstudio {

SharedTrackingRingBufferWriter::SharedTrackingRingBufferWriter(const std::string& path) {
  fd_ = open(path.c_str(), O_RDWR | O_CREAT, 0666);
  if (fd_ == -1) {
    return;
  }

  const size_t total_size = kHeaderSize + (kFrameSize * kRingSize);
  if (ftruncate(fd_, static_cast<off_t>(total_size)) != 0) {
    close(fd_);
    fd_ = -1;
    return;
  }

  map_ = mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    close(fd_);
    fd_ = -1;
    return;
  }

  valid_ = true;
  WriteHeader("Initialized", "", true);
}

SharedTrackingRingBufferWriter::~SharedTrackingRingBufferWriter() {
  if (map_) {
    const size_t total_size = kHeaderSize + (kFrameSize * kRingSize);
    munmap(map_, total_size);
    map_ = nullptr;
  }
  if (fd_ != -1) {
    close(fd_);
    fd_ = -1;
  }
}

void SharedTrackingRingBufferWriter::WriteHeader(const std::string& status,
                                                 const std::string& error,
                                                 bool reset) {
  if (!valid_ || !map_) {
    return;
  }

  if (reset) {
    write_index_ = 0;
    sequence_ = 0;
  }

  auto* base = reinterpret_cast<uint8_t*>(map_);
  std::memcpy(base + kHeaderMagicOffset, kMagic, sizeof(kMagic));
  WriteU32(base, kHeaderVersionOffset, kVersion);
  WriteU32(base, kHeaderFrameSizeOffset, kFrameSize);
  WriteU32(base, kHeaderRingSizeOffset, kRingSize);
  WriteU32(base, kHeaderWriteIndexOffset, write_index_);
  WriteU32(base, kHeaderSequenceOffset, sequence_);

  const uint32_t status_len = std::min<uint32_t>(kStatusMax, status.size());
  const uint32_t error_len = std::min<uint32_t>(kErrorMax, error.size());
  WriteU32(base, kHeaderStatusLenOffset, status_len);
  WriteU32(base, kHeaderErrorLenOffset, error_len);

  std::memset(base + kHeaderStatusOffset, 0, kStatusMax);
  std::memset(base + kHeaderErrorOffset, 0, kErrorMax);

  if (status_len > 0) {
    std::memcpy(base + kHeaderStatusOffset, status.data(), status_len);
  }
  if (error_len > 0) {
    std::memcpy(base + kHeaderErrorOffset, error.data(), error_len);
  }
}

void SharedTrackingRingBufferWriter::SetStatus(const std::string& status) {
  last_status_ = status;
  last_error_.clear();
  WriteHeader(last_status_, last_error_, false);
}

void SharedTrackingRingBufferWriter::SetError(const std::string& error) {
  last_error_ = error;
  WriteHeader(last_status_, last_error_, false);
}

void SharedTrackingRingBufferWriter::WriteHands(const HandFrame* left,
                                                const HandFrame* right) {
  if (!valid_ || !map_) {
    return;
  }

  const uint32_t next_index = (write_index_ + 1) % kRingSize;
  const size_t frame_offset = kHeaderSize + (kFrameSize * next_index);
  auto* frame = reinterpret_cast<uint8_t*>(map_) + frame_offset;
  std::memset(frame, 0, kFrameSize);

  const uint64_t timestamp_ms =
      static_cast<uint64_t>(time(nullptr)) * 1000ULL;
  WriteU64(frame, kFrameTimestampOffset, timestamp_ms);

  WriteF32(frame, kFrameHeadOriginOffset + 0, 0.0f);
  WriteF32(frame, kFrameHeadOriginOffset + 4, 0.0f);
  WriteF32(frame, kFrameHeadOriginOffset + 8, 0.0f);
  WriteF32(frame, kFrameHeadQuatOffset + 0, 0.0f);
  WriteF32(frame, kFrameHeadQuatOffset + 4, 0.0f);
  WriteF32(frame, kFrameHeadQuatOffset + 8, 0.0f);
  WriteF32(frame, kFrameHeadQuatOffset + 12, 1.0f);
  WriteF32(frame, kFrameHeadMissingOffset, 9999.0f);

  auto write_hand = [&](const HandFrame* hand,
                        uint32_t origin_offset,
                        uint32_t rot_offset,
                        uint32_t score_offset,
                        uint32_t lms_offset) {
    const HandFrame empty = {};
    const HandFrame& src = hand ? *hand : empty;

    for (int i = 0; i < 3; ++i) {
      WriteF32(frame, origin_offset + (i * 4), src.origin[i]);
    }
    for (int i = 0; i < 9; ++i) {
      WriteF32(frame, rot_offset + (i * 4), src.rotation[i]);
    }
    WriteF32(frame, score_offset, src.score);

    for (int i = 0; i < 63; ++i) {
      WriteF32(frame, lms_offset + (i * 4), src.landmarks[i]);
    }
  };

  write_hand(left, kFrameHandLeftOriginOffset, kFrameHandLeftRotOffset,
             kFrameHandLeftScoreOffset, kFrameHandLandmarksLeftOffset);
  write_hand(right, kFrameHandRightOriginOffset, kFrameHandRightRotOffset,
             kFrameHandRightScoreOffset, kFrameHandLandmarksRightOffset);

  WriteU32(frame, kFrameBlendCountOffset, 0);

  write_index_ = next_index;
  sequence_ = sequence_ + 1;
  WriteHeader(last_status_, last_error_, false);
}

}  // namespace snekstudio
