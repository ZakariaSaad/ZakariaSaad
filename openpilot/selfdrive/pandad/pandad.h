#pragma once

#include <string>

#include "common/params.h"
#include "selfdrive/pandad/panda.h"

void pandad_main_thread(std::string serial);

// deprecated devices
static const std::vector<cereal::PandaState::PandaType> SUPPORTED_PANDA_TYPES = {
  cereal::PandaState::PandaType::RED_PANDA,
  cereal::PandaState::PandaType::TRES,
  cereal::PandaState::PandaType::CUATRO,
};


class PandaResetDetector {
public:
  bool observe(const health_t &health, bool insight_offset_requested) {
    // Uptime is quantized to whole seconds. A very early reboot can return
    // an equal (or greater) value but put a configured board back in SILENT.
    const bool silent = health.safety_mode_pkt == static_cast<uint8_t>(cereal::CarParams::SafetyModel::SILENT);
    const bool early_silent = insight_offset_requested && silent && health.uptime_pkt <= 1U;
    const bool reset = (last_uptime_ && health.uptime_pkt < *last_uptime_) ||
                       (early_silent && !early_silent_ && health.faults_pkt == 0U &&
                        (health.flags_pkt & HEALTH_FLAG_HEARTBEAT_LOST) == 0U);
    last_uptime_ = health.uptime_pkt;
    early_silent_ = early_silent;
    return reset;
  }

private:
  std::optional<uint32_t> last_uptime_;
  bool early_silent_ = false;
};


class PandaSafety {
public:
  PandaSafety(Panda *panda) : panda_(panda) {}
  void configureSafetyMode(bool is_onroad);
  void observeHealth(const health_t &health);
  bool getOffroadMode();

private:
  void updateMultiplexingMode();
  std::vector<std::string> fetchCarParams();
  void setSafetyMode(const std::vector<std::string> &params_string);

  PandaResetDetector resets_;
  bool insight_offset_requested_ = false;
  bool initialized_ = false;
  bool log_once_ = false;
  bool safety_configured_ = false;
  bool prev_obd_multiplexing_ = false;
  Panda *panda_;
  Params params_;
};
