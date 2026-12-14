from __future__ import annotations

# standard libraries
import asyncio
import gettext
import logging
import pathlib
import typing

# local libraries
from nion.ui import Declarative
from nion.ui import UserInterface
from nion.usim_device import DeviceConfiguration
from nion.usim_device import InstrumentDevice
from nion.utils import Model


_ = gettext.gettext


class InstrumentConfigurationHandler(Declarative.Handler):
    """Handle a Simulator Config pane in Preferences, binding its check boxes to the choices which the pane holds."""

    def __init__(self, preference_pane: InstrumentConfigurationPreferencePane) -> None:
        super().__init__()
        self.preference_pane = preference_pane

        # the pane shows a check box for each simulated device, and a note that changes apply at the next launch.
        u = Declarative.DeclarativeUI()
        self.ui_view = u.create_column(
            u.create_label(text=_("Simulated hardware")),
            u.create_check_box(text=_("Monochromator"), checked="@binding(preference_pane.has_monochromator_model.value)", widget_id="monochromator_check_box"),
            u.create_check_box(text=_("EELS spectrometer"), checked="@binding(preference_pane.has_eels_model.value)", widget_id="eels_check_box"),
            u.create_label(text=_("Changes take effect when Nion Swift next launches.")),
            u.create_stretch(),
            spacing=8
        )


class InstrumentConfigurationPreferencePane:
    """A Preferences pane which edits the uSim configuration file.

    The pane holds the choices for as long as it is registered, so that each copy of the pane which the Preferences
    dialog builds shows and writes the same choices.
    """

    def __init__(self, file_path: pathlib.Path, instrument_configuration: InstrumentDevice.InstrumentConfiguration) -> None:
        self.identifier = "nion.usim-configuration"
        self.label = _("Simulator Config")
        self.__file_path = file_path
        self.has_monochromator_model = Model.PropertyModel(instrument_configuration.has_monochromator)
        self.has_eels_model = Model.PropertyModel(instrument_configuration.has_eels)

        # the listeners write the file when the user changes a check box.
        self.__has_monochromator_listener = self.has_monochromator_model.property_changed_event.listen(self.__handle_property_changed)
        self.__has_eels_listener = self.has_eels_model.property_changed_event.listen(self.__handle_property_changed)

    def build(self, ui: UserInterface.UserInterface, event_loop: asyncio.AbstractEventLoop, **kwargs: typing.Any) -> Declarative.DeclarativeWidget:
        return Declarative.DeclarativeWidget(ui, event_loop, InstrumentConfigurationHandler(self))

    def __handle_property_changed(self, property_name: str) -> None:
        instrument_configuration = InstrumentDevice.InstrumentConfiguration(has_monochromator=bool(self.has_monochromator_model.value), has_eels=bool(self.has_eels_model.value))
        try:
            DeviceConfiguration.write_instrument_configuration(self.__file_path, instrument_configuration)
        except OSError as e:
            logging.warning(f"uSim configuration {self.__file_path} is not saved, since {e}.")
