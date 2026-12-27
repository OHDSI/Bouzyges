import asyncio
import logging
from bouzyges.utils.constants import (
    AVAILABLE_PROMPTERS,
    AVAILABLE_SNOMED_SCHEMAS,
)
from bouzyges.parameters.defaults import (
    DEFAULT_GUIDE_CACHE_DIR,
    DEFAULT_MODEL,
    DEFAULT_SNOMED_URLS,
)
from bouzyges.parameters import PARAMS, read_config

from bouzyges.core import Bouzyges
from bouzyges.utils.logger import LOGGER, run_log_file
from .log_handler import BouzygesLoggingSpace
from .widgets import EnvironmentVariableEditor, IOParametersWidget
from bouzyges.file_io import FileWriter, FileReader

from typing import (
    Literal,
)

import webbrowser
from importlib import resources
import qasync
import yaml
from PyQt6 import QtGui, QtWidgets
from bouzyges.parameters.defaults import (
    DEFAULT_REPEAT_PROMPTS,
    DEFAULT_REQUEST_TIMEOUT,
)
from bouzyges.utils.types import (
    Url,
)


CONFIG_FILE_FILTER = "Configuration (*.yaml *.yml *.json);;All files (*)"


class BouzygesWindow(QtWidgets.QMainWindow):
    """\
Main window and start config for the Bouzyges system.
"""

    def __init__(self, loop: asyncio.AbstractEventLoop, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger = LOGGER.getChild("GUI")
        self.setWindowTitle("OHDSI Bouzyges")
        self.setWindowIcon(
            QtGui.QIcon(str(resources.files("bouzyges") / "icon.png"))
        )
        # .env is loaded by now; secrets reach PARAMS from the environment
        PARAMS.env.fill_from_env()

        layout = QtWidgets.QVBoxLayout()
        self.__populate_layout(layout)
        widget = QtWidgets.QWidget()
        widget.setLayout(layout)
        self.setCentralWidget(widget)

        # Menu bar
        menubar = self.menuBar()
        if menubar is not None:
            self.populate_menu(menubar)

        # Async support
        self.loop = loop

    @staticmethod
    def _vertical_spacer() -> QtWidgets.QSpacerItem:
        # A layout takes ownership of its items, so each use needs its own
        return QtWidgets.QSpacerItem(
            20,
            40,
            QtWidgets.QSizePolicy.Policy.Minimum,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

    @staticmethod
    def _fixed_vertical_spacer() -> QtWidgets.QSpacerItem:
        return QtWidgets.QSpacerItem(
            20,
            20,
            QtWidgets.QSizePolicy.Policy.Minimum,
            QtWidgets.QSizePolicy.Policy.Fixed,
        )

    def _build_options_container(self) -> QtWidgets.QFrame:
        container = QtWidgets.QFrame()
        container.setFrameStyle(QtWidgets.QFrame.Shape.StyledPanel)
        container.setMaximumWidth(350)
        options_layout = QtWidgets.QVBoxLayout()
        options_subtitle = QtWidgets.QLabel("Options")
        options_subtitle.setStyleSheet("font-weight: bold;")
        options_layout.addWidget(options_subtitle)
        options_contents = QtWidgets.QVBoxLayout()
        self.__populate_option_contents(options_contents)
        options_layout.addLayout(options_contents)
        options_layout.addItem(self._vertical_spacer())
        container.setLayout(options_layout)
        return container

    def _build_io_container(self) -> QtWidgets.QWidget:
        container = QtWidgets.QWidget()
        io_layout = QtWidgets.QVBoxLayout()
        self.__populate_io_layout(io_layout)
        container.setLayout(io_layout)
        return container

    def _rebuild_settings(self) -> None:
        """\
Replace the widgets that edit PARAMS: loading a config changes their values and
the objects they write to.
"""
        layout = self.centralWidget().layout()
        for name, build in (
            ("options_container", self._build_options_container),
            ("io_container", self._build_io_container),
        ):
            old = getattr(self, name)
            new = build()
            layout.replaceWidget(old, new)
            old.hide()
            old.deleteLater()
            setattr(self, name, new)

    def __populate_layout(self, layout):
        # Options
        self.options_container = self._build_options_container()

        # Input and output
        right_quarter_layout = QtWidgets.QVBoxLayout()
        self.io_container = self._build_io_container()
        right_quarter_layout.addWidget(self.io_container)
        right_quarter_layout.addItem(self._vertical_spacer())

        # Run layout
        run_layout = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton("Run")
        self.run_button.setMaximumWidth(150)
        self.run_button.clicked.connect(self.spin_bouzyges)
        self.run_status = QtWidgets.QLabel("Status: Ready")
        self.run_status.setStyleSheet("font-weight: bold;")
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setDisabled(True)

        run_layout.addWidget(self.run_button)
        run_layout.addWidget(self.run_status)
        right_quarter_layout.addLayout(run_layout)
        right_quarter_layout.addWidget(self.progress_bar)
        # Logging space
        logging_layout = QtWidgets.QVBoxLayout()
        logging_subtitle = QtWidgets.QLabel("Run log")
        logging_subtitle.setStyleSheet("font-weight: bold;")
        self.log_display = BouzygesLoggingSpace()

        LOGGER.addHandler(self.log_display)

        self.logger.info("Logging to GUI is initialized")
        log_widget = self.log_display.widget
        logging_layout.addWidget(logging_subtitle)
        logging_layout.addWidget(log_widget)

        top_half_layout = QtWidgets.QHBoxLayout()
        top_half_layout.addWidget(self.options_container)
        top_half_layout.addLayout(right_quarter_layout)

        layout.addLayout(top_half_layout)
        layout.addLayout(logging_layout)

    def __populate_io_layout(self, layout) -> None:
        # Input file selection
        input_frame = QtWidgets.QFrame()
        input_frame.setFrameStyle(QtWidgets.QFrame.Shape.StyledPanel)
        input_layout = QtWidgets.QVBoxLayout()
        input_subtitle = QtWidgets.QLabel("Input file")
        input_subtitle.setStyleSheet("font-weight: bold;")
        input_layout.addWidget(input_subtitle)
        input_doc = QtWidgets.QLabel()
        input_doc.setText(FileReader.input_doctext)
        input_layout.addWidget(input_doc)
        input_contents = QtWidgets.QHBoxLayout()
        self.input_file = QtWidgets.QLineEdit()
        self.input_file.setPlaceholderText("Select input CSV file")
        self.input_file.setText(PARAMS.read.file)
        self.input_file.setReadOnly(True)
        input_contents.addWidget(self.input_file)
        input_select = QtWidgets.QPushButton("Select")
        input_select.clicked.connect(self.select_input)
        input_contents.addWidget(input_select)
        input_layout.addLayout(input_contents)
        self.input_options_widget = IOParametersWidget(PARAMS.read, "Read")
        input_layout.addWidget(self.input_options_widget)
        input_frame.setLayout(input_layout)

        # Output selection
        output_frame = QtWidgets.QFrame()
        output_frame.setFrameStyle(QtWidgets.QFrame.Shape.StyledPanel)
        output_layout = QtWidgets.QVBoxLayout()
        output_subtitle = QtWidgets.QLabel("Output file")
        output_subtitle.setStyleSheet("font-weight: bold;")
        output_layout.addWidget(output_subtitle)
        out_dir_contents = QtWidgets.QHBoxLayout()
        out_dir_label = QtWidgets.QLabel("Output directory:")
        out_dir_contents.addWidget(out_dir_label)
        self.output_dir = QtWidgets.QLineEdit()
        self.output_dir.setPlaceholderText("Select output directory")
        self.output_dir.setText(PARAMS.out_dir)
        self.output_dir.setReadOnly(True)
        out_dir_contents.addWidget(self.output_dir)
        output_select = QtWidgets.QPushButton("Select")
        output_select.clicked.connect(self.select_output)
        out_dir_contents.addWidget(output_select)

        out_file_contents = QtWidgets.QHBoxLayout()
        out_file_label = QtWidgets.QLabel("File name:")
        out_file_contents.addWidget(out_file_label)
        output_filename = QtWidgets.QLineEdit()
        self.out_options_widget = IOParametersWidget(PARAMS.write, "Write")
        output_filename.setPlaceholderText("Output file name")
        output_filename.setText(PARAMS.write.file)
        output_filename.textChanged.connect(self.out_options_widget.update_file)
        out_file_contents.addWidget(output_filename)
        out_format_label = QtWidgets.QLabel("Format:")
        out_file_contents.addWidget(out_format_label)
        out_format_select = QtWidgets.QComboBox()
        out_format_select.addItems(FileWriter.get_formats())
        out_format_select.setCurrentIndex(
            FileWriter.get_formats().index(PARAMS.format)
        )
        out_format_select.currentIndexChanged.connect(self.format_changed)
        self.out_options_widget.setEnabled(PARAMS.format != "JSON")
        out_file_contents.addWidget(out_format_select)

        output_layout.addLayout(out_dir_contents)
        output_layout.addLayout(out_file_contents)
        output_layout.addWidget(self.out_options_widget)
        output_frame.setLayout(output_layout)

        layout.addWidget(input_frame)
        layout.addItem(self._vertical_spacer())
        layout.addWidget(output_frame)
        layout.addItem(self._vertical_spacer())

    def format_changed(self, idx: int) -> None:
        PARAMS.format = FileWriter.get_formats()[idx]
        self.out_options_widget.setEnabled(PARAMS.format != "JSON")
        self.logger.info(f"Output format changed to {PARAMS.format}")

    def select_input(self):
        file = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select input CSV file",
        )
        if file[0]:  # empty if the dialog was cancelled
            self.input_options_widget.update_file(
                file[0], self.input_file.setText
            )

    def select_output(self):
        dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select directory for output",
        )
        if dir:
            self.output_dir.setText(dir)
            PARAMS.out_dir = dir
            self.logger.info(f"Output directory changed to {dir}")

    def select_guide_dir(self):
        dir = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select directory for the Editorial Guide",
        )
        if dir:
            self.guide_dir_input.setText(dir)

    def select_cache_db(self):
        file = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select cache database file",
        )
        if file[0]:  # empty if the dialog was cancelled
            PARAMS.api.cache_db = file[0]

    @qasync.asyncSlot()
    async def spin_bouzyges(self) -> None:
        with run_log_file(PARAMS.log.log_to_file, PARAMS.out_dir):
            self.options_container.setEnabled(False)
            self.io_container.setEnabled(False)
            self.run_button.setEnabled(False)
            bouzyges_capture: dict[Literal["success"], Bouzyges] = {}
            bouzyges: Bouzyges

            async def prepare(progress_callback):
                try:
                    bouzyges_capture["success"] = await Bouzyges.prepare(
                        progress_callback=progress_callback
                    )
                except Exception as e:
                    self.logger.error(f"Could not prepare Bouzyges: {e}")
                    self.logger.error(
                        "Could not prepare Bouzyges. Check the configuration."
                    )
                    self.reset_ui(fail=True)
                    return

            await self.__start_job("Preparation", prepare)
            bouzyges = bouzyges_capture["success"]

            run_success = await self.__start_job("Run", bouzyges.run)
            if not run_success:
                self.reset_ui(fail=True)
                return

    def reset_ui(self, fail=False) -> None:
        self.input_options_widget.set_values()
        self.out_options_widget.set_values()
        self.snomed_schema_options.blockSignals(True)
        self.snomed_schema_options.setCurrentIndex(
            list(AVAILABLE_SNOMED_SCHEMAS).index(PARAMS.api.snomed_api_schema)
        )
        self.snomed_schema_options.blockSignals(False)
        self.show_snomed_url_hints(PARAMS.api.snomed_api_schema)
        self.snomed_url_input.setText(PARAMS.api.snomed_url)
        self.guide_checkbox.setChecked(PARAMS.api.editorial_guide)
        self.guide_compress_checkbox.setChecked(
            PARAMS.api.editorial_guide_compress
        )
        self.guide_compress_checkbox.setEnabled(PARAMS.api.editorial_guide)
        self.guide_tag_input.setText(PARAMS.api.editorial_guide_tag or "")
        self.guide_dir_input.setText(PARAMS.api.editorial_guide_dir or "")
        self.options_container.setEnabled(True)
        self.io_container.setEnabled(True)
        self.run_button.setEnabled(True)
        self.run_status.setText(
            "Status: Error occured" if fail else "Status: Ready"
        )
        self.progress_bar.setValue(0)
        self.progress_bar.setEnabled(False)
        self.progress_bar.setTextVisible(False)

    def update_progress(self, value: int, max: int) -> None:
        self.progress_bar.setRange(0, max)
        self.progress_bar.setValue(value)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat(f"{value}/{max}")

    def reset_progress(self) -> None:
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFormat("")

    async def __start_job(self, name: str, async_target, *args, **kwargs):
        self.logger.info(f"Starting {name} thread")
        self.run_status.setText(f"Status: Bouzy ({name})")
        self.progress_bar.setEnabled(True)
        result = await async_target(
            *args, **kwargs, progress_callback=self.update_progress
        )
        self.reset_progress()
        self.logger.info(f"{name} thread finished")
        return result

    def __populate_option_contents(self, layout) -> None:
        # Prompter choice:
        prompter_layout = QtWidgets.QVBoxLayout()

        ## Prompter imlementations
        impl_layout = QtWidgets.QHBoxLayout()
        impl_label = QtWidgets.QLabel("Prompter:")
        impl_label.setStyleSheet("font-weight: bold;")
        impl_options = QtWidgets.QComboBox()
        impl_options.addItems(AVAILABLE_PROMPTERS.values())
        current_impl_idx = list(AVAILABLE_PROMPTERS).index(PARAMS.api.prompter)
        impl_options.setCurrentIndex(current_impl_idx)
        impl_options.currentIndexChanged.connect(self.prompter_changed)
        impl_layout.addWidget(impl_label)
        impl_layout.addWidget(impl_options)

        ## Model id
        model_layout = QtWidgets.QHBoxLayout()
        model_label = QtWidgets.QLabel("Model ID:")
        model_input = QtWidgets.QLineEdit()
        model_input.setPlaceholderText(DEFAULT_MODEL)
        model_input.setText(PARAMS.api.llm_model_id)
        model_input.textChanged.connect(self.model_id_changed)
        model_layout.addWidget(model_label)
        model_layout.addWidget(model_input)

        ## OpenAI-compatible endpoint
        endpoint_layout = QtWidgets.QHBoxLayout()
        endpoint_label = QtWidgets.QLabel("OpenAI endpoint:")
        endpoint_label.setToolTip(
            "URL of an OpenAI-compatible server, e.g. a local llama.cpp. "
            "Leave empty for OPENAI_BASE_URL or the OpenAI API."
        )
        endpoint_input = QtWidgets.QLineEdit()
        endpoint_input.setPlaceholderText("Default: OpenAI API")
        endpoint_input.setText(PARAMS.api.openai_endpoint or "")
        endpoint_input.textChanged.connect(self.openai_endpoint_changed)
        endpoint_layout.addWidget(endpoint_label)
        endpoint_layout.addWidget(endpoint_input)

        ## Prompt repetition
        repeat_layout = QtWidgets.QHBoxLayout()
        repeat_label = QtWidgets.QLabel("<u>Repeat each prompt:</u>")
        repeat_label.setToolTip(
            "Number of times to repeat each prompt for the LLM. The final "
            "output will be the best result of all repetitions, e.g. for 5 "
            "repetitions queries will stop after getting 3 of the same results."
        )
        repeat_input = QtWidgets.QLineEdit()
        repeat_input.setPlaceholderText(f"Default: {DEFAULT_REPEAT_PROMPTS}")
        repeat_text = (
            "" if (rp := PARAMS.api.repeat_prompts) is None else str(rp)
        )
        repeat_input.setText(repeat_text)
        repeat_input.textChanged.connect(self.repeat_prompts_changed)
        repeat_layout.addWidget(repeat_label)
        repeat_layout.addWidget(repeat_input)

        prompter_layout.addLayout(impl_layout)
        prompter_layout.addLayout(model_layout)
        prompter_layout.addLayout(endpoint_layout)
        prompter_layout.addLayout(repeat_layout)

        # SNOMED server connection options
        snomed_layout = QtWidgets.QVBoxLayout()
        snomed_subtitle = QtWidgets.QLabel("SNOMED server:")
        snomed_subtitle.setStyleSheet("font-weight: bold;")
        snomed_layout.addWidget(snomed_subtitle)
        snomed_contents = QtWidgets.QVBoxLayout()

        snomed_schema_layout = QtWidgets.QHBoxLayout()
        snomed_schema_label = QtWidgets.QLabel("Schema:")
        self.snomed_schema_options = QtWidgets.QComboBox()
        self.snomed_schema_options.addItems(AVAILABLE_SNOMED_SCHEMAS.values())
        self.snomed_schema_options.setCurrentIndex(
            list(AVAILABLE_SNOMED_SCHEMAS).index(PARAMS.api.snomed_api_schema)
        )
        self.snomed_schema_options.currentIndexChanged.connect(
            self.snomed_schema_changed
        )
        snomed_schema_layout.addWidget(snomed_schema_label)
        snomed_schema_layout.addWidget(self.snomed_schema_options)
        snomed_contents.addLayout(snomed_schema_layout)

        snomed_url_layout = QtWidgets.QHBoxLayout()
        self.snomed_url_label = QtWidgets.QLabel()
        self.snomed_url_input = QtWidgets.QLineEdit()
        self.show_snomed_url_hints(PARAMS.api.snomed_api_schema)
        self.snomed_url_input.setText(PARAMS.api.snomed_url)
        self.snomed_url_input.textChanged.connect(self.snomed_url_changed)
        snomed_url_layout.addWidget(self.snomed_url_label)
        snomed_url_layout.addWidget(self.snomed_url_input)
        snomed_contents.addLayout(snomed_url_layout)
        snomed_layout.addLayout(snomed_contents)

        # Sqlite database options
        sqlite_layout = QtWidgets.QVBoxLayout()
        sqlite_subtitle = QtWidgets.QLabel(
            "Prompt cache path (set to empty to disable):"
        )
        sqlite_subtitle.setStyleSheet("font-weight: bold;")
        sqlite_db_file = QtWidgets.QLineEdit()
        sqlite_db_file.setPlaceholderText("None")
        sqlite_db_file.setText(PARAMS.api.cache_db)
        sqlite_db_file.textChanged.connect(self.cache_db_changed)
        sqlite_select = QtWidgets.QPushButton("Select")
        sqlite_select.clicked.connect(self.select_cache_db)
        sqlite_layout.addWidget(sqlite_subtitle)
        sqlite_selector_layout = QtWidgets.QHBoxLayout()
        sqlite_selector_layout.addWidget(sqlite_db_file)
        sqlite_selector_layout.addWidget(sqlite_select)
        sqlite_layout.addLayout(sqlite_selector_layout)

        # Concurrent workers
        concurrent_layout = QtWidgets.QHBoxLayout()
        concurrent_label = QtWidgets.QLabel("Max concurrent workers:")
        concurrent_input = QtWidgets.QLineEdit()
        concurrent_input.setPlaceholderText("No concurrency")
        concurrent_input.setText(str(PARAMS.api.max_concurrent_workers))
        concurrent_input.textChanged.connect(self.concurrent_workers_changed)
        concurrent_layout.addWidget(concurrent_label)
        concurrent_layout.addWidget(concurrent_input)

        # LLM request timeout
        timeout_layout = QtWidgets.QHBoxLayout()
        timeout_label = QtWidgets.QLabel(
            "LLM request timeout (s, 0 to disable):"
        )
        timeout_input = QtWidgets.QLineEdit()
        timeout_input.setPlaceholderText(f"Default: {DEFAULT_REQUEST_TIMEOUT}")
        timeout_input.setText(f"{PARAMS.api.request_timeout:g}")
        timeout_input.textChanged.connect(self.request_timeout_changed)
        timeout_layout.addWidget(timeout_label)
        timeout_layout.addWidget(timeout_input)

        # Editorial Guide options
        guide_layout = QtWidgets.QVBoxLayout()
        self.guide_checkbox = QtWidgets.QCheckBox(
            "Give attribute definitions to LLM"
        )
        self.guide_checkbox.setToolTip(
            "Definitions are taken from the SNOMED CT Editorial Guide, which "
            "is downloaded from GitHub."
        )
        self.guide_checkbox.setChecked(PARAMS.api.editorial_guide)
        self.guide_checkbox.stateChanged.connect(self.editorial_guide_changed)
        self.guide_compress_checkbox = QtWidgets.QCheckBox(
            "Compress definitions with LLM"
        )
        self.guide_compress_checkbox.setToolTip(
            "The configured LLM distils each definition from the whole section "
            "of the Editorial Guide, once, instead of taking its first "
            "sentence. No effect with the human prompter."
        )
        self.guide_compress_checkbox.setChecked(
            PARAMS.api.editorial_guide_compress
        )
        self.guide_compress_checkbox.setEnabled(PARAMS.api.editorial_guide)
        self.guide_compress_checkbox.stateChanged.connect(
            self.editorial_guide_compress_changed
        )
        guide_tag_layout = QtWidgets.QHBoxLayout()
        guide_tag_label = QtWidgets.QLabel("Editorial Guide tag:")
        self.guide_tag_input = QtWidgets.QLineEdit()
        self.guide_tag_input.setPlaceholderText("Match the SNOMED release")
        self.guide_tag_input.setText(PARAMS.api.editorial_guide_tag or "")
        self.guide_tag_input.textChanged.connect(
            self.editorial_guide_tag_changed
        )
        guide_tag_layout.addWidget(guide_tag_label)
        guide_tag_layout.addWidget(self.guide_tag_input)
        guide_dir_layout = QtWidgets.QHBoxLayout()
        guide_dir_label = QtWidgets.QLabel("Editorial Guide directory:")
        self.guide_dir_input = QtWidgets.QLineEdit()
        self.guide_dir_input.setPlaceholderText(DEFAULT_GUIDE_CACHE_DIR)
        self.guide_dir_input.setText(PARAMS.api.editorial_guide_dir or "")
        self.guide_dir_input.textChanged.connect(
            self.editorial_guide_dir_changed
        )
        guide_dir_select = QtWidgets.QPushButton("Select")
        guide_dir_select.clicked.connect(self.select_guide_dir)
        guide_dir_layout.addWidget(guide_dir_label)
        guide_dir_layout.addWidget(self.guide_dir_input)
        guide_dir_layout.addWidget(guide_dir_select)
        guide_layout.addWidget(self.guide_checkbox)
        guide_layout.addWidget(self.guide_compress_checkbox)
        guide_layout.addLayout(guide_tag_layout)
        guide_layout.addLayout(guide_dir_layout)

        # Developer options
        prof_label = QtWidgets.QLabel("Profiling:")
        prof_label.setStyleSheet("font-weight: bold;")
        prof_layout = QtWidgets.QHBoxLayout()

        early_termination_label = QtWidgets.QLabel("Stop after (s):")
        early_termination_input = QtWidgets.QLineEdit()
        early_termination_input.setPlaceholderText("don't")
        if PARAMS.prof.stop_profiling_after_seconds is not None:
            early_termination_input.setText(
                str(PARAMS.prof.stop_profiling_after_seconds)
            )
        early_termination_input.textChanged.connect(self.et_changed)

        profiling_layout = QtWidgets.QVBoxLayout()
        profiling_checkbox = QtWidgets.QCheckBox("Generate stats.prof")
        profiling_checkbox.setChecked(PARAMS.prof.enabled)
        profiling_checkbox.stateChanged.connect(self.profiling_changed)
        profiling_layout.addWidget(profiling_checkbox)

        prof_layout.addWidget(early_termination_label)
        prof_layout.addWidget(early_termination_input)
        prof_layout.addLayout(profiling_layout)

        logging_label = QtWidgets.QLabel("Logging:")
        logging_label.setStyleSheet("font-weight: bold;")
        logging_layout = QtWidgets.QHBoxLayout()

        log_to_file_checkbox = QtWidgets.QCheckBox("Log to file")
        log_to_file_checkbox.setChecked(PARAMS.log.log_to_file)
        log_to_file_checkbox.stateChanged.connect(self.ltf_changed)

        logging_level_label = QtWidgets.QLabel("Logging level:")
        logging_level_options = QtWidgets.QComboBox()
        logging_level_options.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        current_logging_level_idx = [
            logging.DEBUG,
            logging.INFO,
            logging.WARNING,
            logging.ERROR,
        ].index(PARAMS.log.logging_level)
        logging_level_options.setCurrentIndex(current_logging_level_idx)
        logging_level_options.currentIndexChanged.connect(self.ll_changed)

        logging_layout.addWidget(logging_level_label)
        logging_layout.addWidget(logging_level_options)
        logging_layout.addWidget(log_to_file_checkbox)

        for child in [
            prompter_layout,
            snomed_layout,
            sqlite_layout,
            concurrent_layout,
            timeout_layout,
            guide_layout,
        ]:
            layout.addLayout(child)
            layout.addItem(self._fixed_vertical_spacer())

        layout.addWidget(prof_label)
        layout.addLayout(prof_layout)
        layout.addItem(self._fixed_vertical_spacer())
        layout.addWidget(logging_label)
        layout.addLayout(logging_layout)

    def editorial_guide_changed(self, state) -> None:
        PARAMS.api.editorial_guide = state == 2
        self.guide_compress_checkbox.setEnabled(state == 2)
        self.logger.debug(f"Editorial Guide changed to: {state == 2}")

    def editorial_guide_compress_changed(self, state) -> None:
        PARAMS.api.editorial_guide_compress = state == 2
        self.logger.debug(f"Definition compression changed to: {state == 2}")

    def editorial_guide_dir_changed(self, text) -> None:
        PARAMS.api.editorial_guide_dir = text.strip() or None
        self.logger.debug(f"Editorial Guide directory set to: {text}")

    def editorial_guide_tag_changed(self, text) -> None:
        PARAMS.api.editorial_guide_tag = text.strip() or None
        self.logger.debug(f"Editorial Guide tag set to: {text}")

    def ltf_changed(self, state) -> None:
        PARAMS.log.log_to_file = state == 2
        self.logger.debug(f"Logging to file changed to: {state == 2}")

    def prompter_changed(self, index) -> None:
        new_prompter = list(AVAILABLE_PROMPTERS)[index]
        PARAMS.api.prompter = new_prompter
        self.logger.debug(f"Prompter changed to: {new_prompter}")

    def profiling_changed(self, state) -> None:
        PARAMS.prof.enabled = state == 2
        self.logger.debug(f"Profiling changed to: {state == 2}")

    def et_changed(self, text) -> None:
        try:
            new_et = int(text)
        except ValueError:
            PARAMS.prof.stop_profiling_after_seconds = None
            self.logger.warning(
                "Invalid input for early termination, disabling"
            )
            return

        if new_et <= 0:
            new_et = None

        PARAMS.prof.stop_profiling_after_seconds = new_et
        self.logger.debug(f"Early termination changed to: {new_et}")

    def repeat_prompts_changed(self, text) -> None:
        try:
            new_repeat = int(text)
        except ValueError:
            PARAMS.prof.stop_profiling_after_seconds = None
            self.logger.debug("Invalid input for prompt repeats, resetting")
            return

        if new_repeat <= 1:
            # Make sure it's at least 1
            self.logger.warning("Prompt repetition must be at least 1")
            new_repeat = 1

        PARAMS.api.repeat_prompts = new_repeat
        self.logger.debug(f"Prompt repetition set to: {new_repeat}")

    def concurrent_workers_changed(self, text) -> None:
        try:
            new_workers = int(text)
        except ValueError:
            PARAMS.api.max_concurrent_workers = 1
            self.logger.debug("Invalid input for workers, disabling")
            return

        if new_workers <= 1:
            self.logger.warning("Concurrency implicitly disabled")
            new_workers = 1

        PARAMS.api.max_concurrent_workers = new_workers
        self.logger.debug(f"Max concurrent workers set to: {new_workers}")

    def openai_endpoint_changed(self, text) -> None:
        PARAMS.api.openai_endpoint = text.strip() or None
        self.logger.debug(f"OpenAI endpoint set to: {text}")

    def request_timeout_changed(self, text) -> None:
        try:
            new_timeout = float(text)
        except ValueError:
            new_timeout = -1
        if not 0 <= new_timeout < float("inf"):
            self.logger.debug("Invalid input for timeout, using the default")
            new_timeout = DEFAULT_REQUEST_TIMEOUT

        PARAMS.api.request_timeout = new_timeout
        self.logger.debug(f"LLM request timeout set to: {new_timeout}")

    def ll_changed(self, index) -> None:
        levels = [logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR]
        new_level = levels[index]
        self.logger.debug(f"Logging level changed to: {new_level}")
        PARAMS.log.update(new_level)

    def snomed_url_changed(self, text) -> None:
        if not text:
            text = DEFAULT_SNOMED_URLS[PARAMS.api.snomed_api_schema]
        PARAMS.api.snomed_url = Url(text)
        self.logger.debug(f"SNOMED server URL changed to: {text}")

    def snomed_schema_changed(self, index) -> None:
        new_schema = list(AVAILABLE_SNOMED_SCHEMAS)[index]
        PARAMS.api.snomed_api_schema = new_schema
        self.logger.debug(f"SNOMED schema changed to: {new_schema}")
        # The placeholder always follows the schema. The field is filled with
        # the new default only if it is empty or still holds another schema's
        # default; a user-typed URL is never overwritten.
        self.show_snomed_url_hints(new_schema)
        current = self.snomed_url_input.text()
        if not current or current in DEFAULT_SNOMED_URLS.values():
            self.snomed_url_input.setText(DEFAULT_SNOMED_URLS[new_schema])
            # setText does not fire textChanged when the text is unchanged
            self.snomed_url_changed(self.snomed_url_input.text())

    def show_snomed_url_hints(self, schema) -> None:
        """Label the URL field: the "rf2" schema takes a directory."""
        if schema == "rf2":
            label = "RF2 Snapshot directory:"
            placeholder = "/path/to/SnomedCT_..._.../Snapshot"
        else:
            label = "Endpoint URL:"
            placeholder = DEFAULT_SNOMED_URLS[schema]
        self.snomed_url_label.setText(label)
        self.snomed_url_input.setPlaceholderText(placeholder)

    def model_id_changed(self, text) -> None:
        if not text:
            text = DEFAULT_MODEL

        PARAMS.api.llm_model_id = text
        self.logger.debug(f"LLM model_id set to: {text}")

    def cache_db_changed(self, text) -> None:
        if not text:
            text = None
        PARAMS.api.cache_db = text
        self.logger.debug(f"Cache database path changed to: {text}")

    def populate_menu(self, menubar: QtWidgets.QMenuBar) -> None:
        file_menu = menubar.addMenu("File")
        edit_menu = menubar.addMenu("Edit")
        help_menu = menubar.addMenu("Help")

        if file_menu is None or edit_menu is None or help_menu is None:
            raise RuntimeError("Could not create menu bar")

        # File menu items
        load_config_action = QtGui.QAction(
            icon=QtGui.QIcon.fromTheme("document-open"),
            text="Load configuration",
            parent=self,
        )
        load_config_action.triggered.connect(self.load_config)
        load_config_action.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        file_menu.addAction(load_config_action)

        save_config_action = QtGui.QAction(
            icon=QtGui.QIcon.fromTheme("document-save"),
            text="Save configuration",
            parent=self,
        )
        save_config_action.triggered.connect(self.save_config)
        save_config_action.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        file_menu.addAction(save_config_action)

        quit_action = QtGui.QAction(
            icon=QtGui.QIcon.fromTheme("application-exit"),
            text="Quit",
            parent=self,
        )
        quit_action.setShortcut(QtGui.QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Edit menu items
        edit_env_action = QtGui.QAction(
            icon=QtGui.QIcon.fromTheme("preferences-system"),
            text="Override environment variables",
            parent=self,
        )
        edit_env_action.triggered.connect(
            lambda: EnvironmentVariableEditor(self, PARAMS.env).exec()
        )
        edit_menu.addAction(edit_env_action)

        # Help menu items
        about_action = QtGui.QAction(
            icon=QtGui.QIcon.fromTheme("help-about"), text="About", parent=self
        )
        about_action.triggered.connect(self.about)
        help_menu.addAction(about_action)

        license_action = QtGui.QAction(
            icon=QtGui.QIcon.fromTheme("help-about"),
            text="License",
            parent=self,
        )
        license_action.triggered.connect(self.license)
        help_menu.addAction(license_action)

        report_action = QtGui.QAction(
            icon=QtGui.QIcon.fromTheme("help-report-bug"),
            text="Report an issue or get help",
            parent=self,
        )
        report_action.triggered.connect(self.report_issue)
        report_action.setShortcut(QtGui.QKeySequence.StandardKey.HelpContents)
        help_menu.addAction(report_action)

    def about(self):
        label = (
            "Bouzyges is a tool for identifying the most specific "
            "ancestors of a set of terms in the SNOMED CT ontology."
            "\n\n"
            "All information is available at the project's GitHub page."
        )
        QtWidgets.QMessageBox.about(self, "About Bouzyges", label)

    def report_issue(self):
        webbrowser.open("https://github.com/OHDSI/Bouzyges")

    def license(self):
        QtWidgets.QMessageBox.about(
            self,
            "License",
            """\
Copyright ©️ 2024 Eduard Korchmar, EPAM Systems and OHDSI community

This program is free software: you can redistribute it and/or modify \
it under the terms of the GNU General Public License as published by \
the Free Software Foundation, either version 3 of the License, or \
(at your option) any later version.

This program is distributed in the hope that it will be useful, \
but WITHOUT ANY WARRANTY; without even the implied warranty of \
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the \
GNU General Public License for more details.

You should have received a copy of the GNU General Public License \
along with this program.  If not, see <https://www.gnu.org/licenses/>.

Bouzyges logo is generated by DALL-E model by OpenAI and is not copyrightable.
""",
        )

    def load_config(self):
        file = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select configuration file",
            filter=CONFIG_FILE_FILTER,
        )
        if file[0]:  # empty if the dialog was cancelled
            try:
                PARAMS.update(read_config(file[0]))
            except (OSError, ValueError, yaml.YAMLError) as e:
                self.logger.error(f"Invalid configuration {file[0]}: {e}")
                QtWidgets.QMessageBox.information(
                    self,
                    "Configuration not loaded",
                    "This configuration file could not be loaded. Files "
                    "saved before version 1.0.0 use an old format "
                    "(`snowstorm_url`, `snomed_provider`) and must be "
                    "re-created: use `snomed_url` and `snomed_api_schema` "
                    '("snowstorm", "hermes" or "rf2") instead.\n\n'
                    f"Details:\n{e}",
                )
                return
            self._rebuild_settings()
            self.reset_ui()

            self.logger.info(f"Configuration loaded from {file[0]}")

    def save_config(self):
        file = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save configuration file",
            filter=CONFIG_FILE_FILTER,
        )
        if file[0]:  # empty if the dialog was cancelled
            PARAMS.save(file[0])

            self.logger.info(f"Configuration saved to {file[0]}")
