#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace snekstudio {

struct HandFrame {
  float origin[3];
  float rotation[9];
  float score;
  float landmarks[63]; // 21 * 3
};

class SharedTrackingRingBufferWriter {
 public:
  explicit SharedTrackingRingBufferWriter(const std::string& path);
  ~SharedTrackingRingBufferWriter();

  void SetStatus(const std::string& status);
  void SetError(const std::string& error);

  void WriteHands(const HandFrame* left, const HandFrame* right);

  bool IsValid() const { return valid_; }

 private:
  void WriteHeader(const std::string& status, const std::string& error, bool reset);

  int fd_ = -1;
  void* map_ = nullptr;
  bool valid_ = false;
  uint32_t write_index_ = 0;
  uint32_t sequence_ = 0;
  std::string last_status_;
  std::string last_error_;
};

}  // namespace snekstudio

