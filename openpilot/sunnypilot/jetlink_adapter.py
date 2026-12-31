"""
Jetlink on this fork: the adapter it runs over, and the hooks that manager, modeld, hardwared,
selfdrived and the UI call. From jetlink's docs/porting.md, with zoompilot's sunnypilot overrides (MIT).

manager imports this and runs it as jetlinkd, the resident USB gadget owner, so the top level is the
standard library only. The hooks never raise, and answer as if the link were off when jetlink is
missing or broken.
"""
import contextlib
import functools
import os
import time

API = 4  # the jetlink.openpilot API this adapter is written to
OWNER = 'jetlinkd'


@functools.cache
def _adapter_class():
  from jetlink.openpilot.stock import Stock

  class Adapter(Stock):
    # no KEYS.big_model or catalog: the big model is picked on the host
    IN_CONTROL_SERVICES = ('carState', 'carControl', 'carControlSP')

    def model_constants(self):
      # modeld_v2 reads its own off the model
      from openpilot.sunnypilot.modeld_v2.constants import ModelConstants
      return ModelConstants

    def parser(self):
      from openpilot.selfdrive.modeld.constants import Meta, ModelConstants
      from openpilot.selfdrive.modeld.parse_model_outputs import Parser

      class HostParser(Parser):
        def parse_outputs(self, outs):
          # The standard parser reshapes the other required heads. Check the
          # ones indexed directly by the publisher before leaving run().
          widths = {'lane_lines_prob': 2 * ModelConstants.NUM_LANE_LINES, 'lead_prob': len(ModelConstants.LEAD_T_OFFSETS),
                    'meta': Meta.RIGHT_BLINKER.stop, 'action': 2}
          for name, width in widths.items():
            if name == 'action' and name not in outs:  # plan-only model
              continue
            if outs[name].shape[1] < width:
              raise ValueError(f"Jetlink model has a short {name} output")
          if 'sim_pose' in outs:  # modeld_v2 also publishes its standard deviations
            self.parse_mdn('sim_pose', outs, out_N=0, out_shape=(ModelConstants.POSE_WIDTH,))
          result = super().parse_outputs(outs)
          # Blendful divides by the sum of the inner lane variances. Two
          # finite log deviations can both square to zero in float32.
          inner = result['lane_lines_stds'][0, 1:3, :, 0]
          if ((inner ** 2).sum(axis=0) == 0).any():
            raise ValueError("Jetlink returned zero combined lane variance")
          return result

      return HostParser()

    def engaged(self, sm) -> bool:
      # selfdrived's enabled or mads.enabled. MADS counts while paused: it steers again on its own
      return bool(sm['carControl'].enabled or sm['carControlSP'].mads.enabled)

    def camera_clients(self):
      # lets jetlink warp a frame before camerad publishes it
      from msgq.visionipc import VisionIpcClient
      from openpilot.cereal.visionipc import VisionStreamType
      available = VisionIpcClient.available_streams('camerad', False)
      if not available:
        return None
      kinds = [VisionStreamType.VISION_STREAM_WIDE_ROAD]
      if VisionStreamType.VISION_STREAM_NARROW_ROAD in available:
        kinds.insert(0, VisionStreamType.VISION_STREAM_NARROW_ROAD)
      clients = [VisionIpcClient('camerad', kind, True) for kind in kinds]
      end = time.monotonic() + 5.0
      for client in clients:
        while not client.connect(False):
          if time.monotonic() > end:
            return None
          time.sleep(0.05)
      return clients[0], clients[-1]

  return Adapter


def adapter():
  return _adapter_class()()


def owner_config():
  return _adapter_class().owner_config()


def main() -> None:
  _adapter_class().main()


def _link_mode() -> int:
  """JetlinkLink: 0 off, 1 USB, 2 iPhone, 3 Wi-Fi (testing). Read as a file, so it works with no jetlink at all."""
  prefix = os.environ.get('OPENPILOT_PREFIX', '')
  root = os.environ.get('PARAMS_ROOT') or ('/data/params' if os.path.isfile('/AGNOS') else os.path.expanduser(f'~/.comma{prefix}/params'))
  try:
    with open(os.path.join(root, prefix or 'd', 'JetlinkLink')) as f:
      mode = int(f.read())
  except (OSError, ValueError):
    return 0
  return mode if 0 <= mode <= 3 else 0


def link_on() -> bool:
  return _link_mode() != 0


def link_holds_port() -> bool:
  """A cable on the USB-C port is then the host's, not a chestnut still enumerating."""
  return _link_mode() in (1, 2)


def _cloudlog():
  from openpilot.common.swaglog import cloudlog
  return cloudlog


class _NoJetlink:
  """The hooks with no usable jetlink checkout: the link off on every one."""
  def __init__(self, why: str): self._why = why
  def should_run(self, started, params, CP): return False
  def status(self): return None
  def reason(self): return self._why if link_on() else None
  def prepare(self, chestnut): return False
  def attach(self, model, small, cam_w, cam_h): return model
  def handed_over(self, model): return False
  def state(self, model): return "none"
  def shutdown_step(self, should_shutdown, reason=''): return should_shutdown
  def runtime(self): return None
  def swap_events(self, tick_s): return None


class _FreshModel:
  """Apply the host's input layout and only publish the answer to this frame.

  Jetlink 0.12.1 normally holds the last output on a missed reply. Raising
  inside JoiningModelState._run_big takes its normal failure path instead:
  retire the link, reset both recurrent buffers and run this frame locally.
  """
  def __init__(self, big, budget):
    self._big = big
    self._budget = budget

  def __getattr__(self, name):
    return getattr(self._big, name)

  @property
  def lat_delay(self):
    return self._big.lat_delay

  @lat_delay.setter
  def lat_delay(self, value):
    self._big.lat_delay = value

  @property
  def PLANPLUS_CONTROL(self):
    return self._big.PLANPLUS_CONTROL

  @PLANPLUS_CONTROL.setter
  def PLANPLUS_CONTROL(self, value):
    self._big.PLANPLUS_CONTROL = value

  def run(self, bufs, transforms, inputs, after_enqueue=None):
    from openpilot.selfdrive.modeld.jetlink_inputs import for_host
    started = time.monotonic()
    bufs, transforms, inputs = for_host(self._big, bufs, transforms, inputs)
    result = self._big.run(bufs, transforms, inputs, after_enqueue)
    if self._big.held or self._big.behind or time.monotonic() - started > self._budget:
      raise TimeoutError("Jetlink missed the current model frame")
    return result


def _guard_frames(joined):
  # Pinned API 4 constructs each new model on the frame thread via _build.
  # Wrap that factory once before the first run, including every reconnect.
  from jetlink.openpilot.model_state import SLOW_FRAME
  build = joined._build

  def build_fresh(client, spec):
    client.deadline = min(client.deadline, SLOW_FRAME)
    return _FreshModel(build(client, spec), SLOW_FRAME)

  joined._build = build_fresh
  return joined


@functools.cache
def hooks():
  """What every hook line calls, one per process. Never raises."""
  try:
    from jetlink.openpilot.hooks import Hooks

    class InsightHooks(Hooks):
      def attach(self, model, small, cam_w, cam_h):
        joined = super().attach(model, small, cam_w, cam_h)
        if joined is model:
          return model
        try:
          return _guard_frames(joined)
        except Exception:
          with contextlib.suppress(Exception):
            joined.close()
          with contextlib.suppress(Exception):
            _cloudlog().exception("Jetlink frame checks unavailable, keeping the native model")
          return model

    return InsightHooks(API, adapter, link_on=link_on, log=_cloudlog)
  except Exception as e:
    return _NoJetlink(f"jetlink cannot be used: {e}")


def should_run(started, params, CP) -> bool:
  return hooks().should_run(started, params, CP)
