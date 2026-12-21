#include "selfdrive/pandad/pandad.h"
#include "openpilot/cereal/messaging/messaging.h"
#include "common/swaglog.h"
#include "opendbc/safety/modes/honda_insight_gas_offset.h"

void PandaSafety::observeHealth(const health_t &health) {
  if (resets_.observe(health, insight_offset_requested_)) {
    // A board reset can preserve the host connection. Verify its running image again.
    panda_->up_to_date();
    if (insight_offset_requested_) {
      initialized_ = false;
      safety_configured_ = false;
    }
  }
}

void PandaSafety::configureSafetyMode(bool is_onroad) {
  if (is_onroad && !safety_configured_) {
    updateMultiplexingMode();

    auto car_params = fetchCarParams();
    if (!car_params.empty()) {
      LOGW("got %lu bytes CarParams", car_params[0].size());
      LOGW("got %lu bytes CarParamsSP", car_params[1].size());
      setSafetyMode(car_params);
      // A firmware refusal configures NO_OUTPUT once. Only a new boot
      // or an offroad transition can rearm this configuration attempt.
      safety_configured_ = true;
    }
  } else if (!is_onroad) {
    insight_offset_requested_ = false;
    initialized_ = false;
    safety_configured_ = false;
    log_once_ = false;
  }
}

void PandaSafety::updateMultiplexingMode() {
  // Initialize to ELM327 without OBD multiplexing for initial fingerprinting
  if (!initialized_) {
    prev_obd_multiplexing_ = false;
    panda_->set_safety_model(cereal::CarParams::SafetyModel::ELM327, 1U);
    initialized_ = true;
  }

  // Switch between multiplexing modes based on the OBD multiplexing request
  bool obd_multiplexing_requested = params_.getBool("ObdMultiplexingEnabled");
  if (obd_multiplexing_requested != prev_obd_multiplexing_) {
    const uint16_t safety_param = obd_multiplexing_requested ? 0U : 1U;
    panda_->set_safety_model(cereal::CarParams::SafetyModel::ELM327, safety_param);
    prev_obd_multiplexing_ = obd_multiplexing_requested;
    params_.putBool("ObdMultiplexingChanged", true);
  }
}

// TODO-SP: Use structs instead of vector
std::vector<std::string> PandaSafety::fetchCarParams() {
  if (!params_.getBool("FirmwareQueryDone")) {
    return {};
  }

  if (!log_once_) {
    LOGW("Finished FW query, Waiting for params to set safety model");
    log_once_ = true;
  }

  if (!params_.getBool("ControlsReady")) {
    return {};
  }

  std::string car_params = params_.get("CarParams");
  std::string car_params_sp = params_.get("CarParamsSP");
  if (car_params.empty() || car_params_sp.empty()) {
    return {};
  }
  return {car_params, car_params_sp};
}

// TODO-SP: Use structs instead of vector
void PandaSafety::setSafetyMode(const std::vector<std::string> &params_string) {
  AlignedBuffer aligned_buf;
  AlignedBuffer aligned_buf_sp;

  capnp::FlatArrayMessageReader cmsg(aligned_buf.align(params_string[0].data(), params_string[0].size()));
  cereal::CarParams::Reader car_params = cmsg.getRoot<cereal::CarParams>();

  capnp::FlatArrayMessageReader cmsg_sp(aligned_buf_sp.align(params_string[1].data(), params_string[1].size()));
  cereal::CarParamsSP::Reader car_params_sp = cmsg_sp.getRoot<cereal::CarParamsSP>();

  auto safety_configs = car_params.getSafetyConfigs();
  if (safety_configs.size() == 0) {
    panda_->set_safety_model(cereal::CarParams::SafetyModel::NO_OUTPUT);
    return;
  }
  uint16_t alternative_experience = car_params.getAlternativeExperience();
  uint16_t safety_param_sp = car_params_sp.getSafetyParam();

  cereal::CarParams::SafetyModel safety_model = safety_configs[0].getSafetyModel();
  uint16_t safety_param = safety_configs[0].getSafetyParam();

  // A replacement or restarted Panda must independently support the latched drive.
  // An older Honda firmware can echo an unknown param without implementing its policy.
  insight_offset_requested_ = safety_model == cereal::CarParams::SafetyModel::HONDA_BOSCH && (safety_param & HONDA_INSIGHT_GAS_OFFSET_FLAG);
  if (insight_offset_requested_ &&
      (!panda_->insight_gas_offset_supported || car_params.getCarFingerprint() != "HONDA_INSIGHT" ||
       !car_params.getOpenpilotLongitudinalControl() || car_params.getPassive() || car_params.getPcmCruise() ||
       safety_configs.size() != 1 || !honda_insight_gas_offset_config(safety_param, safety_param_sp))) {
    LOGE("Insight gas offset unavailable on connected Panda; leaving safety in noOutput");
    panda_->set_safety_model(cereal::CarParams::SafetyModel::NO_OUTPUT);
    return;
  }

  LOGW("setting safety model: %d, param: %d, alternative experience: %d, param_sp: %d", (int)safety_model, safety_param, alternative_experience, safety_param_sp);
  panda_->set_alternative_experience(alternative_experience, safety_param_sp);
  panda_->set_safety_model(safety_model, safety_param);
}

bool PandaSafety::getOffroadMode() {
  auto offroad_mode = params_.getBool("OffroadMode");
  return offroad_mode;
}
