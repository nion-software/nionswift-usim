import pathlib

from nion.device_kit import CameraDevice
from nion.swift import Facade
from nion.ui import PreferencesDialog
from nion.usim_device import DeviceConfiguration
from nion.utils import Registry
from nionswift_plugin.usim import InstrumentPanel
from nionswift_plugin.usim import PreferencePane


def run() -> None:
    # read the choice of simulated hardware from the Nion Swift configuration directory.
    instrument_configuration_file_path = pathlib.Path(Facade.get_api("1", "1").application.configuration_location) / "usim_configuration.json"
    instrument_configuration = DeviceConfiguration.read_instrument_configuration(instrument_configuration_file_path)
    acquisition_context_configuration = DeviceConfiguration.AcquisitionContextConfiguration(set_configuration_location=False, instrument_configuration=instrument_configuration)
    Registry.register_component(acquisition_context_configuration.instrument, {"instrument_controller", "stem_controller"})
    component_types = {"camera_module"}  # the set of component types that this component represents
    setattr(acquisition_context_configuration.ronchigram_camera_device, "camera_panel_type", "ronchigram")
    Registry.register_component(CameraDevice.CameraModule("usim_stem_controller", acquisition_context_configuration._ronchigram_camera_device, acquisition_context_configuration._ronchigram_camera_settings), component_types)
    setattr(acquisition_context_configuration.eels_camera_device, "camera_panel_type", "eels")
    Registry.register_component(CameraDevice.CameraModule("usim_stem_controller", acquisition_context_configuration._eels_camera_device, acquisition_context_configuration._eels_camera_settings), component_types)
    Registry.register_component(CameraDevice.CameraModule("usim_stem_controller", acquisition_context_configuration._edxs_camera_device, acquisition_context_configuration._edxs_camera_settings), component_types)
    Registry.register_component(acquisition_context_configuration.scan_module, {"scan_module"})
    InstrumentPanel.run(acquisition_context_configuration._instrument)
    # register the Simulator Config pane in Preferences.
    PreferencesDialog.PreferencesManager().register_preference_pane(PreferencePane.InstrumentConfigurationPreferencePane(instrument_configuration_file_path, instrument_configuration))


def stop() -> None:
    # unregister the Preferences pane which run registered.
    preferences_manager = PreferencesDialog.PreferencesManager()
    for preference_pane_delegate in list(preferences_manager.preference_pane_delegates):
        if isinstance(preference_pane_delegate, PreferencePane.InstrumentConfigurationPreferencePane):
            preferences_manager.unregister_preference_pane(preference_pane_delegate)
    for component in Registry.get_components_by_type("camera_module"):
        Registry.unregister_component(component, {"camera_module"})
    Registry.unregister_component(Registry.get_component("scan_module"), {"scan_module"})
    Registry.unregister_component(Registry.get_component("stem_controller"), {"instrument_controller", "stem_controller"})
