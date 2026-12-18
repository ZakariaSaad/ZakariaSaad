from opendbc.car.structs import car
from openpilot.cereal import log


def seed_control_state(controls):
  CS = car.CarState.new_message(vEgo=20.0, canValid=True, steeringAngleDeg=0.0, steeringRateDeg=0.0)
  lp = log.VehicleParameters.new_message(steerRatio=controls.CP.steerRatio, stiffnessFactor=1.0)
  state = log.SelfdriveState.new_message(enabled=True, active=True, state='enabled')
  model = log.ModelDataV2.new_message()
  model.action.desiredCurvature = 0.001
  plan = log.LongitudinalPlan.new_message(aTarget=-0.5, shouldStop=False)
  for service, data in [('carState', CS), ('vehicleParameters', lp), ('selfdriveState', state),
                        ('modelV2', model), ('longitudinalPlan', plan)]:
    controls.sm.data[service] = data.as_reader()
  controls.sm.valid['modelV2'] = True
