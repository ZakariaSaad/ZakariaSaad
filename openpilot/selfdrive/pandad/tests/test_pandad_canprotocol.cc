#include <climits>

#include "common/tests/native_test.h"
#include "openpilot/cereal/messaging/messaging.h"
#include "selfdrive/pandad/pandad.h"
#include "opendbc/safety/modes/honda_insight_gas_offset.h"

struct PandaTest : public Panda {
  PandaTest(int can_list_size, cereal::PandaState::PandaType hw_type);
  void test_can_send();
  void test_can_recv(uint32_t chunk_size = 0);
  void test_chunked_can_recv();

  std::map<int, std::string> test_data;
  int can_list_size = 0;
  int total_pakets_size = 0;
  MessageBuilder msg;
  capnp::List<cereal::CanData>::Reader can_data_list;
};

PandaTest::PandaTest(int can_list_size_, cereal::PandaState::PandaType hw_type_) : can_list_size(can_list_size_), Panda() {
  this->hw_type = hw_type_;
  int data_limit = ((hw_type == cereal::PandaState::PandaType::RED_PANDA) ? std::size(dlc_to_len) : 8);
  // prepare test data
  for (int i = 0; i < data_limit; ++i) {
    int data_len = dlc_to_len[i];
    std::string bytes(data_len, '\0');
    for (int j = 0; j < data_len; ++j) bytes[j] = static_cast<char>((i * 31 + j) & 0xff);
    test_data[data_len] = bytes;
  }

  // generate can messages for this panda
  auto can_list = msg.initEvent().initSendcan(can_list_size);
  for (uint8_t i = 0; i < can_list_size; ++i) {
    auto can = can_list[i];
    uint32_t id = i % data_limit;
    const std::string &dat = test_data[dlc_to_len[id]];
    can.setAddress(i);
    can.setSrc(i % 3);
    can.setDat(kj::ArrayPtr((uint8_t *)dat.data(), dat.size()));
    total_pakets_size += sizeof(can_header) + dat.size();
  }

  can_data_list = can_list.asReader();
}

void PandaTest::test_can_send() {
  std::vector<uint8_t> unpacked_data;
  this->pack_can_buffer(can_data_list, [&](uint8_t *chunk, size_t size) {
    unpacked_data.insert(unpacked_data.end(), chunk, &chunk[size]);
  });
  CHECK(unpacked_data.size() == total_pakets_size);

  int cnt = 0;
  for (int pos = 0, pckt_len = 0; pos < unpacked_data.size(); pos += pckt_len) {
    can_header header;
    memcpy(&header, &unpacked_data[pos], sizeof(can_header));
    const uint8_t data_len = dlc_to_len[header.data_len_code];
    pckt_len = sizeof(can_header) + data_len;

    CHECK(header.addr == cnt);
    CHECK(test_data.find(data_len) != test_data.end());
    const std::string &dat = test_data[data_len];
    CHECK(memcmp(dat.data(), &unpacked_data[pos + sizeof(can_header)], dat.size()) == 0);
    ++cnt;
  }
  CHECK(cnt == can_list_size);
}

void PandaTest::test_can_recv(uint32_t rx_chunk_size) {
  std::vector<can_frame> frames;
  this->pack_can_buffer(can_data_list, [&](uint8_t *data, uint32_t size) {
    if (rx_chunk_size == 0) {
      CHECK(this->unpack_can_buffer(data, size, frames));
    } else {
      this->receive_buffer_size = 0;
      uint32_t pos = 0;

      while (pos < size) {
        uint32_t chunk_size = std::min(rx_chunk_size, size - pos);
        memcpy(&this->receive_buffer[this->receive_buffer_size], &data[pos], chunk_size);
        this->receive_buffer_size += chunk_size;
        pos += chunk_size;

        CHECK(this->unpack_can_buffer(this->receive_buffer, this->receive_buffer_size, frames));
      }
    }
  });

  CHECK(frames.size() == can_list_size);
  for (int i = 0; i < frames.size(); ++i) {
    CHECK(frames[i].address == i);
    CHECK(test_data.find(frames[i].dat.size()) != test_data.end());
    const std::string &dat = test_data[frames[i].dat.size()];
    CHECK(memcmp(dat.data(), frames[i].dat.data(), dat.size()) == 0);
  }
}

void test_can_protocol() {
  for (auto hw_type : {cereal::PandaState::PandaType::DOS, cereal::PandaState::PandaType::RED_PANDA}) {
    for (int can_list_size : {1, 3, 5, 10, 30, 60, 100, 200}) {
      PandaTest send_test(can_list_size, hw_type);
      send_test.test_can_send();

      PandaTest receive_test(can_list_size, hw_type);
      receive_test.test_can_recv();

      PandaTest chunked_receive_test(can_list_size, hw_type);
      chunked_receive_test.test_can_recv(0x40);
    }
  }
}

void test_firmware_capability() {
  using Board = cereal::PandaState::PandaType;
  using Match = Panda::FirmwareMatch;
  const char *file = "panda_h7.bin.signed";
  const std::string signature(128, 'x');
  const std::string marker(HONDA_INSIGHT_GAS_OFFSET_CAPABILITY, sizeof(HONDA_INSIGHT_GAS_OFFSET_CAPABILITY));
  const std::string image = "signed body" + marker + signature;

  CHECK(Panda::match_firmware(Board::CUATRO, file, image, signature) == Match::insightGasOffset);
  CHECK(Panda::match_firmware(Board::TRES, file, image, signature) == Match::baseline);
  CHECK(Panda::match_firmware(Board::CUATRO, "panda.bin.signed", image, signature) == Match::baseline);
  CHECK(Panda::match_firmware(Board::CUATRO, file, "older image" + signature, signature) == Match::baseline);
  constexpr char old_marker[] = "honda-insight-acc-offset/v1:01df-128";
  const std::string v1(old_marker, sizeof(old_marker));
  CHECK(Panda::match_firmware(Board::CUATRO, file, v1 + signature, signature) == Match::baseline);
  CHECK(Panda::match_firmware(Board::CUATRO, file, marker.substr(0, marker.size() - 1) + "0" + signature, signature) == Match::baseline);
  CHECK(Panda::match_firmware(Board::CUATRO, file, image, std::string(128, 'y')) == Match::mismatch);
  CHECK(Panda::match_firmware(Board::CUATRO, file, signature, signature) == Match::mismatch);
  CHECK(Panda::match_firmware(Board::CUATRO, file, image, signature.substr(1)) == Match::mismatch);
  const std::string sig_with_marker = marker + std::string(128 - marker.size(), 'z');
  CHECK(Panda::match_firmware(Board::CUATRO, file, "older image" + sig_with_marker, sig_with_marker) == Match::baseline);
}

void test_insight_reset_detection() {
  using Mode = cereal::CarParams::SafetyModel;
  health_t health{};
  PandaResetDetector detector;
  auto sample = [&](uint32_t uptime, Mode mode, bool enrolled = true) {
    health.uptime_pkt = uptime;
    health.safety_mode_pkt = static_cast<uint8_t>(mode);
    return detector.observe(health, enrolled);
  };
  CHECK(!sample(0, Mode::SILENT, false));
  CHECK(!sample(0, Mode::HONDA_BOSCH));
  CHECK(!sample(0, Mode::HONDA_BOSCH));
  CHECK(sample(0, Mode::SILENT));
  CHECK(!sample(0, Mode::SILENT));
  CHECK(!sample(0, Mode::NO_OUTPUT));
  CHECK(sample(1, Mode::SILENT));
  CHECK(!sample(1, Mode::SILENT));
  CHECK(!sample(1, Mode::HONDA_BOSCH));
  health.flags_pkt = HEALTH_FLAG_HEARTBEAT_LOST;
  CHECK(!sample(1, Mode::SILENT));
  health.flags_pkt = 0;
  CHECK(!sample(1, Mode::SILENT));
  CHECK(!sample(1, Mode::HONDA_BOSCH));
  health.faults_pkt = 1;
  CHECK(!sample(1, Mode::SILENT));
  health.faults_pkt = 0;
  CHECK(!sample(2, Mode::HONDA_BOSCH));
  CHECK(!sample(2, Mode::SILENT));
  CHECK(sample(0, Mode::SILENT));
  CHECK(!sample(1, Mode::HONDA_BOSCH, false));
  CHECK(!sample(1, Mode::SILENT, false));
  CHECK(sample(0, Mode::SILENT, false));
}

int main() {
  return run_native_test([] { test_can_protocol(); test_firmware_capability(); test_insight_reset_detection(); });
}
