import dataclasses
import gettext
import json
import logging
import pathlib
import shutil

from nion.device_kit import CameraDevice
from nion.instrumentation import camera_base
from nion.instrumentation import scan_base
from nion.instrumentation import stem_controller
from nion.swift.model import Utility
from nion.usim_device import EDXSDetectorSimulator
from nion.usim_device import EELSCameraSimulator
from nion.usim_device import InstrumentDevice
from nion.usim_device import RonchigramCameraSimulator
from nion.usim_device import ScanDevice
from nion.utils import Geometry
from nion.utils import Registry


_ = gettext.gettext


def read_instrument_configuration(file_path: pathlib.Path) -> InstrumentDevice.InstrumentConfiguration:
    """Read an instrument configuration from a JSON file, and return it.

    The file holds a JSON object whose keys are the field names of the configuration. A field which the file doesn't
    give takes its default, and a key which isn't a field is ignored. A missing file gives the default configuration,
    and so does a file which can't be used, with a warning in the log.
    """
    default_configuration = InstrumentDevice.InstrumentConfiguration()
    try:
        # utf-8-sig also reads a file which an editor saved with a byte order mark.
        with open(file_path, encoding="utf-8-sig") as file:
            configuration_dict = json.load(file)
        if not isinstance(configuration_dict, dict):
            raise ValueError("the file doesn't hold a JSON object")

        # check each value, since a value such as the string "false" would otherwise act as true.
        def read_bool(key: str, default_value: bool) -> bool:
            value = configuration_dict.get(key, default_value)
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            return value

        return InstrumentDevice.InstrumentConfiguration(has_monochromator=read_bool("has_monochromator", default_configuration.has_monochromator),
                                                        has_eels=read_bool("has_eels", default_configuration.has_eels))
    except FileNotFoundError:
        return default_configuration
    except (OSError, ValueError) as e:
        # a bad file shouldn't keep the simulator from loading. the warning reaches the Output panel, which also shows
        # messages logged before it opens.
        logging.warning(f"uSim configuration {file_path} is not used, since {e}.")
        return default_configuration


def write_instrument_configuration(file_path: pathlib.Path, instrument_configuration: InstrumentDevice.InstrumentConfiguration) -> None:
    """Write an instrument configuration to a JSON file, which read_instrument_configuration reads.

    The fields replace their keys in the JSON object which the file already holds, and the file keeps its other keys, so
    that the keys of a later version survive. The earlier file stays in place until the new one is complete. Raises
    OSError when the file can't be written.
    """
    configuration_dict = dict[str, object]()
    try:
        with open(file_path, encoding="utf-8-sig") as file:
            existing_configuration = json.load(file)
        if isinstance(existing_configuration, dict):
            configuration_dict.update(existing_configuration)
    except (OSError, ValueError):
        # a missing or bad file has no keys to keep, so the new file holds only the fields.
        pass
    configuration_dict.update(dataclasses.asdict(instrument_configuration))
    with Utility.AtomicFileWriter(file_path) as file:
        json.dump(configuration_dict, file, indent=4)


class AcquisitionContextConfiguration:
    def __init__(self, *, sample_index: int = 0, set_configuration_location: bool = True,
                 instrument_configuration: InstrumentDevice.InstrumentConfiguration = InstrumentDevice.InstrumentConfiguration()) -> None:
        # when starting as a plug-in package, configuration_location is unused.
        # to avoid creating directories, we set it to an empty string.
        if set_configuration_location:
            configuration_location = pathlib.Path.cwd() / "test_data"
            if configuration_location.exists():
                shutil.rmtree(configuration_location)
            pathlib.Path.mkdir(configuration_location, exist_ok=True)
            self.configuration_location = str(configuration_location)
        else:
            self.configuration_location = str()

        self.instrument_id = "usim_stem_controller"
        value_manager = InstrumentDevice.ValueManager(instrument_configuration=instrument_configuration)
        axis_manager = InstrumentDevice.AxisManager()
        scan_data_generator = InstrumentDevice.ScanDataGenerator(sample_index=sample_index)
        instrument = InstrumentDevice.Instrument(self.instrument_id, value_manager, axis_manager, scan_data_generator)
        self._instrument = instrument
        self.instrument: stem_controller.STEMController = instrument
        self.ronchigram_camera_device_id = "usim_ronchigram_camera"
        self.eels_camera_device_id = "usim_eels_camera"
        self.edxs_camera_device_id = "usim_edxs_camera"
        self._scan_module = ScanDevice.ScanModule(instrument)
        self.scan_module: scan_base.ScanModule = self._scan_module

        ronchigram_simulator = RonchigramCameraSimulator.RonchigramCameraSimulator(instrument, Geometry.IntSize.make(instrument.camera_sensor_dimensions("ronchigram")), instrument.counts_per_electron, instrument.stage_size_nm)
        self._ronchigram_camera_device = CameraDevice.Camera("usim_ronchigram_camera", "ronchigram", _("uSim Ronchigram Camera"), ronchigram_simulator, instrument)
        self._ronchigram_camera_settings = CameraDevice.CameraSettings(self.ronchigram_camera_device_id)

        eels_camera_simulator = EELSCameraSimulator.EELSCameraSimulator(instrument, Geometry.IntSize.make(instrument.camera_sensor_dimensions("eels")), instrument.counts_per_electron)
        self._eels_camera_device = CameraDevice.Camera("usim_eels_camera", "eels", _("uSim EELS Camera"), eels_camera_simulator, instrument)
        self._eels_camera_settings = CameraDevice.CameraSettings(self.eels_camera_device_id)

        edxs_camera_simulator = EDXSDetectorSimulator.EDXSDetectorSimulator(instrument, Geometry.IntSize.make(instrument.camera_sensor_dimensions("edxs")))
        self._edxs_camera_device = CameraDevice.Camera(self.edxs_camera_device_id, "edxs", _("uSim EDXS Detector"), edxs_camera_simulator, instrument)
        self._edxs_camera_settings = CameraDevice.CameraSettings(self.edxs_camera_device_id)

        self.ronchigram_camera_device: camera_base.CameraDevice3 = self._ronchigram_camera_device
        self.ronchigram_camera_settings: camera_base.CameraSettings = self._ronchigram_camera_settings
        self.eels_camera_device: camera_base.CameraDevice3 = self._eels_camera_device
        self.eels_camera_settings: camera_base.CameraSettings = self._eels_camera_settings
        self.edxs_camera_device: camera_base.CameraDevice3 = self._edxs_camera_device
        self.edxs_camera_settings: camera_base.CameraSettings = self._edxs_camera_settings

        value_manager.ronchigram_camera = self._ronchigram_camera_device
        value_manager.eels_camera = self._eels_camera_device
        value_manager.edxs_camera = self._edxs_camera_device

    def run(self) -> None:
        logging.disable(logging.CRITICAL)
        try:
            Registry.register_component(self.instrument, {"instrument_controller", "stem_controller"})
            component_types = {"camera_module"}  # the set of component types that this component represents
            setattr(self.ronchigram_camera_device, "camera_panel_type", "ronchigram")
            Registry.register_component(CameraDevice.CameraModule("usim_stem_controller", self._ronchigram_camera_device, self._ronchigram_camera_settings), component_types)
            setattr(self.eels_camera_device, "camera_panel_type", "eels")
            Registry.register_component(CameraDevice.CameraModule("usim_stem_controller", self._eels_camera_device, self._eels_camera_settings), component_types)
            Registry.register_component(CameraDevice.CameraModule("usim_stem_controller", self._edxs_camera_device, self._edxs_camera_settings), component_types)
            Registry.register_component(self.scan_module, {"scan_module"})
        finally:
            logging.disable(logging.NOTSET)

    def stop(self) -> None:
        for component in Registry.get_components_by_type("camera_module"):
            Registry.unregister_component(component, {"camera_module"})
        Registry.unregister_component(Registry.get_component("scan_module"), {"scan_module"})
        Registry.unregister_component(Registry.get_component("stem_controller"), {"instrument_controller", "stem_controller"})
        # remove the configuration files written during the test run so no residue is left in the working directory.
        if self.configuration_location:
            configuration_location = pathlib.Path(self.configuration_location)
            if configuration_location.exists():
                shutil.rmtree(configuration_location)
