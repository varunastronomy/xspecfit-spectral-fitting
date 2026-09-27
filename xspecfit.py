#!/usr/bin/python3
# Standalone final spectral fitter.
# This file embeds the reusable helpers from spectral_fit.py so it can run
# without importing the neighboring spectral_fit.py or error_report.py modules.
import csv
from datetime import datetime
import math
import os
from pathlib import Path
import re
import readline
import sys
from collections import OrderedDict, defaultdict
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import xspec
from matplotlib import pyplot as plt

standard_folders = []
standard_subfolders = []
standard_paths = []
obsid_names = []
xcm_files = []
model_source_names = ["standard", "obsid", "local", "within"]
fit_commands = [
    "save",
    "plot",
    "pl",
    "refit",
    "fit",
    "errors",
    "freeze",
    "newpar",
    "ne",
    "thaw",
    "unfreeze",
    "set",
    "ignore",
    "notice",
    "show",
    "skip",
    "next",
    "q",
    "quit",
    "exit",
    "help",
]


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", None)
        self.errors = getattr(streams[0], "errors", None)

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def fileno(self):
        return self.streams[0].fileno()

    def isatty(self):
        return self.streams[0].isatty()


def configure_completion(completer):
    readline.set_completer(completer)

    try:
        readline.set_completer_delims(" \t\n")
    except Exception:
        pass

    if "libedit" in (readline.__doc__ or "").lower():
        bindings = ["bind ^I rl_complete"]
    else:
        bindings = ["tab: complete", '"\\t": complete']

    for binding in bindings:
        try:
            readline.parse_and_bind(binding)
        except Exception:
            pass


def expand_unique_prefix(value, candidates):
    if not value or value in candidates:
        return value

    matches = [candidate for candidate in candidates if candidate.startswith(value)]

    if len(matches) == 1:
        print(f"Using {matches[0]}")
        return matches[0]

    return value


def prompt_with_completion(prompt, completer, default="", candidates=None):
    configure_completion(completer)
    value = input(prompt).strip() or default

    if candidates is not None:
        value = expand_unique_prefix(value, candidates)

    return value


def get_observations_from_list(list_file):
    if not Path(list_file).is_file():
        print(f"List file not found: {list_file}")
        return []

    observations = []

    for line in Path(list_file).read_text().splitlines():
        name = line.strip()

        if not name:
            continue

        folder = Path(name)

        if folder.is_dir():
            observations.append(folder)
        else:
            print(f"Skipping {name}: observation folder not found")

    return observations


def complete_list_file(text, state):
    matches = [
        path.name
        for path in Path(".").iterdir()
        if path.is_file() and path.name.startswith(text) and path.suffix in [".txt", ".list"]
    ]

    if state < len(matches):
        return matches[state]

    return None


def get_list_file_candidates():
    return sorted(
        path.name
        for path in Path(".").iterdir()
        if path.is_file() and path.suffix in [".txt", ".list"]
    )


def get_standard_folders(observations):
    common_folders = None

    for obs in observations:
        folders = {folder.name for folder in obs.iterdir() if folder.is_dir()}

        if common_folders is None:
            common_folders = folders
        else:
            common_folders = common_folders & folders

    return sorted(common_folders or [])


def get_standard_subfolders(observations, folder_name):
    common_subfolders = None

    for obs in observations:
        work_dir = obs / folder_name
        subfolders = {folder.name for folder in work_dir.iterdir() if folder.is_dir()}

        if common_subfolders is None:
            common_subfolders = subfolders
        else:
            common_subfolders = common_subfolders & subfolders

    return sorted(common_subfolders or [])


def complete_folder(text, state):
    matches = [name for name in standard_folders if name.startswith(text)]

    if state < len(matches):
        return matches[state]

    return None


def complete_subfolder(text, state):
    candidates = ["."] + standard_subfolders
    matches = [name for name in candidates if name.startswith(text)]

    if state < len(matches):
        return matches[state]

    return None


def complete_standard_path(text, state):
    matches = [name for name in standard_paths if name.startswith(text)]

    if state < len(matches):
        return matches[state]

    return None


def complete_obsid(text, state):
    before_cursor = readline.get_line_buffer()

    if before_cursor.endswith(" "):
        current = ""
    else:
        current = before_cursor.split()[-1] if before_cursor.split() else text

    candidates = ["all"] + obsid_names
    matches = [name for name in candidates if name.startswith(current)]

    if state < len(matches):
        prefix = before_cursor[: len(before_cursor) - len(current)]
        return prefix + matches[state]

    return None


def complete_xcm_file(text, state):
    matches = [path.name for path in xcm_files if path.name.startswith(text)]

    if state < len(matches):
        return matches[state]

    return None


def complete_model_source(text, state):
    matches = [name for name in model_source_names if name.startswith(text)]

    if state < len(matches):
        return matches[state]

    return None


def complete_fit_command(text, state):
    before_cursor = readline.get_line_buffer()

    if before_cursor.strip() and " " in before_cursor.strip():
        return None

    matches = [name for name in fit_commands if name.startswith(text)]

    if state < len(matches):
        return matches[state]

    return None


def get_standard_paths(observations):
    paths = []

    for folder in get_standard_folders(observations):
        paths.append(folder)

        for subfolder in get_standard_subfolders(observations, folder):
            paths.append(f"{folder}/{subfolder}")

    return sorted(paths)


def split_standard_path(folder_path):
    parts = [part for part in folder_path.strip("/").split("/") if part]

    if len(parts) == 1:
        return parts[0], "."

    if len(parts) == 2:
        return parts[0], parts[1]

    raise ValueError("Use folder or folder/subfolder, for example products/spectra")


def expand_obsid_selection(selection, available_obsids):
    if selection == "all":
        return available_obsids

    selected = []

    for token in selection.split():
        if "-" in token:
            start, stop = token.split("-", 1)

            if start not in available_obsids or stop not in available_obsids:
                print(f"Selected ObsID range not found: {token}")
                raise SystemExit

            start_index = available_obsids.index(start)
            stop_index = available_obsids.index(stop)

            if start_index <= stop_index:
                range_obsids = available_obsids[start_index:stop_index + 1]
            else:
                range_obsids = available_obsids[stop_index:start_index + 1]

            for obsid in range_obsids:
                if obsid not in selected:
                    selected.append(obsid)
        else:
            if token not in available_obsids:
                print(f"Selected ObsID not found: {token}")
                raise SystemExit

            if token not in selected:
                selected.append(token)

    return selected


def find_source_spectrum(spectra_dir):
    source_files = sorted(spectra_dir.glob("*_sr.pha"))

    if len(source_files) == 1:
        return source_files[0]

    if not source_files:
        print(f"No *_sr.pha file found in {spectra_dir}")
    else:
        print(f"Multiple *_sr.pha files found in {spectra_dir}:")
        for path in source_files:
            print(f"  {path.name}")

    return None


def make_output_name(model_expr, date_str):
    compact_expr = re.sub(r"\s+", "", model_expr)
    compact_expr = compact_expr.replace("/", "_")
    return f"{compact_expr}_{date_str}"


def parse_parameter_selection(selection, available_indices):
    selection = selection.strip().lower()

    if selection == "all":
        return set(available_indices)

    if selection in ["none", "no"]:
        return set()

    selected = set()

    for token in selection.split():
        if "-" in token:
            start_text, stop_text = token.split("-", 1)
            start = int(start_text)
            stop = int(stop_text)
            step = 1 if start <= stop else -1

            for index in range(start, stop + step, step):
                if index not in available_indices:
                    raise ValueError(f"Parameter index not found: {index}")
                selected.add(index)
        else:
            index = int(token)

            if index not in available_indices:
                raise ValueError(f"Parameter index not found: {index}")

            selected.add(index)

    return selected


def get_parameter_indices():
    model = xspec.AllModels(1)
    return set(range(1, model.nParameters + 1))


def set_parameter_value(parameter, value):
    values = list(parameter.values)
    values[0] = float(value)
    parameter.values = values


def parameter_state(parameter):
    return "frozen" if parameter.frozen else "free"


def clean_component_label(component_name):
    return re.sub(r"[^0-9A-Za-z_]+", "_", component_name).strip("_")


def get_component_parameter_labels(model):
    labels = {}
    next_index = 1

    try:
        component_names = list(model.componentNames)
    except Exception:
        return labels

    for component_name in component_names:
        try:
            component = getattr(model, component_name)
            parameter_names = list(component.parameterNames)
        except Exception:
            continue

        component_label = clean_component_label(component_name)

        for parameter_name in parameter_names:
            labels[next_index] = f"{component_label}_{parameter_name}"
            next_index += 1

    return labels


def make_parameter_label(index, parameter, component_labels, name_counts):
    parameter_name = parameter.name
    component_label = component_labels.get(index)

    if component_label and (parameter_name.lower() == "norm" or name_counts[parameter_name] > 1):
        return component_label

    return parameter_name


def collect_parameter_rows(error_indices=None, calculate_errors=True, error_delta=2.706):
    rows = []
    model = xspec.AllModels(1)
    available_indices = get_parameter_indices()
    component_labels = get_component_parameter_labels(model)
    name_counts = defaultdict(int)

    for index in range(1, model.nParameters + 1):
        name_counts[model(index).name] += 1

    if error_indices is None:
        error_indices = {
            index
            for index in available_indices
            if not model(index).frozen
        }

    for index in range(1, model.nParameters + 1):
        parameter = model(index)
        value = float(parameter.values[0])
        neg_err = "N/A"
        pos_err = "N/A"
        status = parameter_state(parameter)

        if calculate_errors and not parameter.frozen and index in error_indices:
            try:
                xspec.Fit.error(f"{error_delta} {index}")
                value = float(parameter.values[0])
                neg_err_value = value - parameter.error[0]
                pos_err_value = parameter.error[1] - value

                if (
                    not np.isfinite(neg_err_value)
                    or not np.isfinite(pos_err_value)
                    or neg_err_value < 0
                    or pos_err_value < 0
                ):
                    status = "error_unconstrained"
                else:
                    neg_err = f"{neg_err_value:.6g}"
                    pos_err = f"{pos_err_value:.6g}"
            except Exception as exc:
                status = f"error_failed:{exc}"

        rows.append(
            [
                index,
                make_parameter_label(index, parameter, component_labels, name_counts),
                f"{value:.6g}",
                neg_err,
                pos_err,
                status,
            ]
        )

    return rows


def print_parameter_table(parameter_rows):
    print(
        f"{'#':<4} {'Parameter':<18} {'Value':<14} "
        f"{'Neg_Err':<14} {'Pos_Err':<14} {'Status':<24}"
    )
    print("-" * 96)
    for index, name, value, neg_err, pos_err, status in parameter_rows:
        print(
            f"{index:<4} {name:<18} {value:<14} "
            f"{neg_err:<14} {pos_err:<14} {status:<24}"
        )


def print_fit_summary(obsid, source_pha, model_file, energy_range, systematic, timestamp):
    model_expr = xspec.AllModels(1).expression
    fit_stat = xspec.Fit.statistic
    dof = xspec.Fit.dof
    red_chi = fit_stat / dof if dof > 0 else 999
    if energy_range is None:
        energy_range_text = "saved in model"
    else:
        energy_range_text = f"{energy_range[0]}-{energy_range[1]} keV"

    print("\n" + "=" * 60)
    print(f"ObsID:            {obsid}")
    print(f"Timestamp:        {timestamp}")
    print(f"Spectrum:         {source_pha.name}")
    print(f"Model file:       {model_file.name}")
    print(f"Energy Range:     {energy_range_text}")
    print(f"Systematic:       {systematic}")
    print(f"Model Expression: {model_expr}")
    print(f"Reduced Chi-sq:   {red_chi:.4f} ({fit_stat:.2f}/{dof})")
    print("=" * 60)

    return model_expr, fit_stat, dof, red_chi


def write_parameter_report(report_path, parameter_rows, red_chi, fit_stat, dof):
    with report_path.open("w") as file:
        for index, name, value, neg_err, pos_err, status in parameter_rows:
            file.write(f"{name}: {value}, {neg_err}, {pos_err}\n")

        file.write(f"Reduced_chi_square: {red_chi:.6g}\n")


def apply_freeze_command(command):
    parts = command.split()

    if len(parts) != 3:
        print("Usage: freeze <parameter_index> <value>")
        return

    try:
        index = int(parts[1])
        value = float(parts[2])
        if index not in get_parameter_indices():
            raise ValueError(f"Parameter index not found: {index}")
    except ValueError as exc:
        print(f"Invalid freeze command: {exc}")
        return

    parameter = xspec.AllModels(1)(index)
    set_parameter_value(parameter, value)
    parameter.frozen = True
    print(f"Frozen {index}: {parameter.name} = {value}")


def apply_thaw_command(command):
    parts = command.split(maxsplit=1)

    if len(parts) != 2:
        print("Usage: thaw <indices>")
        return

    try:
        selected_indices = parse_parameter_selection(parts[1], get_parameter_indices())
    except ValueError as exc:
        print(f"Invalid thaw command: {exc}")
        return

    model = xspec.AllModels(1)

    for index in sorted(selected_indices):
        model(index).frozen = False
        print(f"Thawed {index}: {model(index).name}")


def apply_set_command(command):
    parts = command.split()

    if len(parts) != 3:
        print("Usage: set <parameter_index> <value>")
        return

    try:
        index = int(parts[1])
        value = float(parts[2])
        if index not in get_parameter_indices():
            raise ValueError(f"Parameter index not found: {index}")
    except ValueError as exc:
        print(f"Invalid set command: {exc}")
        return

    parameter = xspec.AllModels(1)(index)
    set_parameter_value(parameter, value)
    print(f"Set {index}: {parameter.name} = {value}")


def apply_newpar_command(command):
    parts = command.split()

    if len(parts) != 3:
        print("Usage: newpar <parameter_index> <value>")
        return False

    try:
        index = int(parts[1])
        value = float(parts[2])
        if index not in get_parameter_indices():
            raise ValueError(f"Parameter index not found: {index}")
    except ValueError as exc:
        print(f"Invalid newpar command: {exc}")
        return False

    parameter = xspec.AllModels(1)(index)
    set_parameter_value(parameter, value)
    print(f"New parameter {index}: {parameter.name} = {value}")
    return True


def print_interactive_help():
    print("\nCommands:")
    print("  save                 save report, plot, and .xcm; continue to next ObsID")
    print("  plot | pl            show current Python fit plot")
    print("  refit | fit          run XSPEC fit again, then calculate errors")
    print("  errors [indices]     calculate errors for all free params or selected params")
    print("  newpar | ne <i> <v>  set one parameter value and refit")
    print("  freeze <index> <val> set one parameter value and freeze it")
    print("  thaw <indices>       unfreeze parameters, e.g. thaw 3")
    print("  set <index> <value>  set one parameter value")
    print("  ignore <range>       pass range to AllData(1).ignore")
    print("  notice <range>       pass range to AllData(1).notice")
    print("  show                 print current parameters without recalculating errors")
    print("  q | skip | next      mark this ObsID failed and go to next ObsID")
    print("  quit | exit          stop the script")


def make_fit_figure():
    xspec.Plot("eeufspec delchi")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8, 8),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0},
    )

    ax1.errorbar(
        xspec.Plot.x(),
        xspec.Plot.y(1, 1),
        xerr=xspec.Plot.xErr(),
        yerr=xspec.Plot.yErr(1, 1),
        fmt=".",
        color="black",
        alpha=0.5,
    )
    ax1.step(xspec.Plot.x(), xspec.Plot.model(), where="mid", color="red")
    ax1.set_yscale("log")
    ax1.set_ylabel(r"keV$^2$ (Photons cm$^{-2}$ s$^{-1}$ keV$^{-1}$)")

    ax2.errorbar(
        xspec.Plot.x(),
        xspec.Plot.y(1, 2),
        xerr=xspec.Plot.xErr(),
        yerr=xspec.Plot.yErr(1, 2),
        fmt=".",
        color="black",
        alpha=0.5,
    )
    ax2.axhline(0, color="red", linestyle="--")
    # Set the shared x-axis scale only after both errorbar plots exist.
    # Otherwise Matplotlib can apply the log transform to ax2's x-error
    # limits during autoscaling and create a spurious lower x-limit.
    ax2.set_xscale("log")
    ax2.set_xlabel("Energy (keV)")
    ax2.set_ylabel(r"$\Delta\chi$")

    plt.tight_layout()
    return fig


def show_fit_plot():
    try:
        plt.close("all")
        fig = make_fit_figure()
        manager = getattr(fig.canvas, "manager", None)
        if manager is not None:
            manager.set_window_title("XSPEC fit")
        plt.show(block=False)
        plt.pause(0.1)
    except Exception as exc:
        print(f"Plot display failed: {exc}")


def save_fit_plot(plot_path):
    fig = make_fit_figure()
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)


def run_fit(
    obsid,
    source_pha,
    model_file,
    energy_range,
    systematic,
    error_delta=2.706,
    save_model_path=None,
):
    date_str = datetime.now().strftime("%Y-%m-%d")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    original_cwd = Path.cwd()

    xspec.AllData.clear()
    xspec.AllModels.clear()
    xspec.Xset.chatter = 0
    xspec.Xset.logChatter = 0
    xspec.Xset.abund = "wilm"
    xspec.Xset.xsect = "bcmc"
    xspec.Fit.query = "yes"
    log_opened = False

    try:
        os.chdir(source_pha.parent)
        log_path = f"pyxspec_{date_str}.log"
        if WRITE_LOGS:
            try:
                xspec.Xset.openLog(log_path)
                log_opened = True
            except Exception:
                print(f"Warning: could not open XSPEC log {log_path}")

        xspec.Xset.restore(str(model_file))

        if energy_range is None:
            print("Using energy range saved in the model file")
        else:
            xspec.AllData.clear()
            xspec.AllData(source_pha.name)
            xspec.AllData.notice("all")
            xspec.AllData(1).ignore(f"**-{energy_range[0]} {energy_range[1]}-**")

        xspec.AllModels.setEnergies("0.01 200. 500 log")
        xspec.Fit.statMethod = "chi"
        xspec.AllModels.systematic = systematic

        try:
            xspec.Fit.perform()
        except Exception as exc:
            print(f"Initial fit raised an XSPEC error: {exc}")

        xspec.Plot.device = "/null"
        xspec.Plot.xAxis = "keV"

        model_expr, fit_stat, dof, red_chi = print_fit_summary(
            obsid,
            source_pha,
            model_file,
            energy_range,
            systematic,
            timestamp,
        )
        parameter_rows = collect_parameter_rows(calculate_errors=True, error_delta=error_delta)
        print_parameter_table(parameter_rows)
        print_interactive_help()

        def perform_refit():
            try:
                xspec.Fit.perform()
            except Exception as exc:
                print(f"Fit raised an XSPEC error: {exc}")

            current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print_fit_summary(
                obsid,
                source_pha,
                model_file,
                energy_range,
                systematic,
                current_timestamp,
            )
            updated_rows = collect_parameter_rows(calculate_errors=True, error_delta=error_delta)
            print_parameter_table(updated_rows)
            return updated_rows

        while True:
            configure_completion(complete_fit_command)
            command = input("\nfit> ").strip()
            command_lower = command.lower()

            if command_lower in ["", "help", "?"]:
                print_interactive_help()
                continue

            if command_lower in ["quit", "exit"]:
                raise KeyboardInterrupt

            if command_lower in ["q", "skip", "next"]:
                print(f"Marked {obsid} as failed and moving to next ObsID")
                return False, None

            if command_lower in ["plot", "pl"]:
                show_fit_plot()
                continue

            if command_lower in ["save", "s"]:
                model_expr = xspec.AllModels(1).expression
                fit_stat = xspec.Fit.statistic
                dof = xspec.Fit.dof
                red_chi = fit_stat / dof if dof > 0 else 999
                filename_base = make_output_name(model_expr, date_str)
                report_path = source_pha.parent / f"{filename_base}_error_report.txt"
                plot_path = source_pha.parent / f"{filename_base}_plot.png"
                xcm_path = (
                    Path(save_model_path)
                    if save_model_path is not None
                    else source_pha.parent / f"{filename_base}.xcm"
                )

                write_parameter_report(report_path, parameter_rows, red_chi, fit_stat, dof)

                try:
                    save_fit_plot(plot_path)
                    print(f"Saved plot to {plot_path}")
                except Exception as exc:
                    print(f"Plotting failed for {obsid}: {exc}")

                if xcm_path.exists():
                    tmp_xcm_path = xcm_path.with_name(f"{xcm_path.name}.tmp")
                    if tmp_xcm_path.exists():
                        tmp_xcm_path.unlink()
                    xspec.Xset.save(str(tmp_xcm_path))
                    os.replace(tmp_xcm_path, xcm_path)
                else:
                    xspec.Xset.save(str(xcm_path))
                print(f"Saved report to {report_path}")
                print(f"Saved model to {xcm_path}")
                return True, xcm_path

            if command_lower in ["refit", "fit"]:
                parameter_rows = perform_refit()
                continue

            if command_lower.startswith("newpar ") or command_lower.startswith("ne "):
                if apply_newpar_command(command):
                    parameter_rows = perform_refit()
                continue

            if command_lower.startswith("errors"):
                parts = command.split(maxsplit=1)
                try:
                    if len(parts) == 1:
                        error_indices = None
                    else:
                        error_indices = parse_parameter_selection(
                            parts[1],
                            get_parameter_indices(),
                        )
                    parameter_rows = collect_parameter_rows(
                        error_indices=error_indices,
                        calculate_errors=True,
                        error_delta=error_delta,
                    )
                    print_parameter_table(parameter_rows)
                except ValueError as exc:
                    print(f"Invalid error command: {exc}")
                continue

            if command_lower.startswith("freeze "):
                apply_freeze_command(command)
                parameter_rows = collect_parameter_rows(calculate_errors=False)
                print_parameter_table(parameter_rows)
                continue

            if command_lower.startswith("thaw ") or command_lower.startswith("unfreeze "):
                apply_thaw_command(command)
                parameter_rows = collect_parameter_rows(calculate_errors=False)
                print_parameter_table(parameter_rows)
                continue

            if command_lower.startswith("set "):
                apply_set_command(command)
                parameter_rows = collect_parameter_rows(calculate_errors=False)
                print_parameter_table(parameter_rows)
                continue

            if command_lower.startswith("ignore "):
                range_text = command.split(maxsplit=1)[1]
                xspec.AllData(1).ignore(range_text)
                print(f"Ignored: {range_text}")
                continue

            if command_lower.startswith("notice "):
                range_text = command.split(maxsplit=1)[1]
                xspec.AllData(1).notice(range_text)
                print(f"Noticed: {range_text}")
                continue

            if command_lower == "show":
                parameter_rows = collect_parameter_rows(calculate_errors=False)
                print_parameter_table(parameter_rows)
                continue

            print("Unknown command. Type help for commands.")
    except Exception as exc:
        print(f"Fit failed for {obsid}: {exc}")
        return False, None
    except KeyboardInterrupt:
        print("\nStopping at user request")
        raise
    finally:
        if log_opened:
            try:
                xspec.Xset.closeLog()
            except Exception:
                pass
        os.chdir(original_cwd)


def select_model_file(search_dir=Path(".")):
    global xcm_files

    search_dir = Path(search_dir)
    xcm_files = sorted(search_dir.glob("*.xcm"))

    if not xcm_files:
        print(f"No .xcm model files found in {search_dir}")
        raise SystemExit

    print("\nXCM model files:")
    for path in xcm_files:
        print(path.name)

    default_model = xcm_files[0].name
    model_name = prompt_with_completion(
        f"\nEnter model XCM file [{default_model}]: ",
        complete_xcm_file,
        default_model,
        [path.name for path in xcm_files],
    )

    model_file = Path(model_name)

    selected_file = search_dir / model_file.name

    if selected_file not in xcm_files:
        print("Invalid XCM file")
        raise SystemExit

    return selected_file.resolve()


def choose_model_source():
    source = prompt_with_completion(
        "\nModel file source [standard] (standard/obsid): ",
        complete_model_source,
        "standard",
        model_source_names,
    ).lower()

    if source in ["local", "within"]:
        source = "obsid"

    if source not in ["standard", "obsid"]:
        print("Invalid model file source")
        raise SystemExit

    return source


def parse_energy_range(text):
    cleaned = text.strip().replace(":", "-")
    parts = [part.strip() for part in cleaned.split("-", 1)]

    if len(parts) != 2:
        raise ValueError("Energy range must look like 0.6-8.0")

    low = float(parts[0])
    high = float(parts[1])

    if low <= 0 or high <= low:
        raise ValueError("Energy range must have positive low < high")

    return low, high




def parse_report_content(content):
    param_counter = defaultdict(int)
    parsed_rows = []

    for line in content.splitlines():
        line = line.strip()

        if not line or ":" not in line:
            continue

        param_name, value = line.split(":", 1)
        param_name = param_name.strip()
        value = value.strip()

        if not param_name:
            continue

        param_counter[param_name] += 1

        if param_counter[param_name] > 1:
            row_name = f"{param_name}_{param_counter[param_name] - 1}"
        else:
            row_name = param_name

        parsed_rows.append((row_name, value))

    return parsed_rows


# Compatibility aliases for the existing final workflow code below.
spectral_fit = sys.modules[__name__]
error_report = sys.modules[__name__]
DEFAULT_FINAL_CSV = "Final_spectral_fit_report.csv"
SUCCESS_LOG = "Final_spectral_fit_success_obs.log"
FAILED_LOG = "Final_spectral_fit_failed_obs.log"
REFIT_SUCCESS_LOG = "Final_spectral_refit_success_obs.log"
REFIT_FAILED_LOG = "Final_spectral_refit_failed_obs.log"
FLAGGED_CELLS = "Final_spectral_fit_flagged_cells.csv"
TERMINAL_LOG = "Final_spectral_fit_terminal_output.log"
SCRIPT_DIR = Path(__file__).resolve().parent
WRITE_LOGS = True


def yes_no(prompt, default=True):
    default_text = "yes" if default else "no"
    value = input(f"{prompt} [{default_text}]: ").strip().lower()

    if not value:
        return default

    return value in ["y", "yes", "1", "true"]


def prompt_write_logs():
    return (input("Write log files? y/n [n]: ").strip().lower() or "n") in {"y", "yes"}


def prompt_error_delta():
    value = input("XSPEC error delta statistic [2.706]: ").strip() or "2.706"

    try:
        error_delta = float(value)
    except ValueError:
        print("Invalid error delta statistic")
        raise SystemExit

    if error_delta <= 0:
        print("Error delta statistic must be positive")
        raise SystemExit

    return error_delta


def prompt_mode():
    value = input("\nRun mode [general] (general/refit): ").strip().lower()

    if not value:
        return "general"

    if value in ["g", "general", "first", "normal"]:
        return "general"

    if value in ["r", "refit", "bad", "wrong"]:
        return "refit"

    print("Invalid mode. Use general or refit.")
    raise SystemExit


def prompt_final_csv_path():
    value = input(f"Final CSV file [{DEFAULT_FINAL_CSV}]: ").strip()

    if not value:
        value = DEFAULT_FINAL_CSV

    return Path(value)


def refit_csv_path(csv_path):
    return csv_path.with_name(f"{csv_path.stem}_refit{csv_path.suffix or '.csv'}")


def read_final_csv(path):
    if not path.is_file():
        return OrderedDict(), []

    with path.open(newline="") as csv_file:
        reader = csv.reader(csv_file, delimiter="\t")
        rows = list(reader)

    if not rows:
        return OrderedDict(), []

    obsids = rows[0][1:]
    data = OrderedDict()

    for row in rows[1:]:
        if not row:
            continue

        param_name = row[0]
        values = {}

        for index, obsid in enumerate(obsids, start=1):
            values[obsid] = row[index] if index < len(row) else ""

        data[param_name] = values

    return data, obsids


def unique_obsids(obsids):
    unique = []

    for obsid in obsids:
        if obsid not in unique:
            unique.append(obsid)

    return unique


def parse_numeric_token(token):
    token = token.strip()

    if token.upper() in ["N/A", "NA", "NONE", ""]:
        return None

    try:
        value = float(token)
    except ValueError:
        return None

    if not math.isfinite(value):
        return None

    return value


def has_hard_invalid_value(value):
    text = str(value).strip()

    if not text:
        return True

    lowered = text.lower()
    hard_bad_tokens = [
        "error",
        "failed",
        "unconstrained",
        "nan",
        "inf",
    ]

    if any(token in lowered for token in hard_bad_tokens):
        return True

    parts = [part.strip() for part in text.split(",")]

    if not parts or parse_numeric_token(parts[0]) is None:
        return True

    return False


def has_warning_value(value):
    text = str(value).strip()

    if has_hard_invalid_value(text):
        return True

    parts = [part.strip() for part in text.split(",")]
    return len(parts) >= 3 and any(part.upper() in ["N/A", "NA", "NONE"] for part in parts[1:])


def obsid_needs_update(obsid, existing_data):
    if not existing_data:
        return True

    found_any_value = False

    for values_by_obsid in existing_data.values():
        if obsid not in values_by_obsid:
            continue

        value = values_by_obsid[obsid]

        if str(value).strip():
            found_any_value = True

        if has_hard_invalid_value(value):
            return True

    return not found_any_value


def latest_error_report(spectra_dir):
    reports = sorted(spectra_dir.glob("*error_report.txt"))

    if not reports:
        return None

    return max(reports, key=lambda path: path.stat().st_mtime)


def latest_xcm_file(spectra_dir):
    xcm_files = sorted(spectra_dir.glob("*.xcm"))

    if not xcm_files:
        return None

    return max(xcm_files, key=lambda path: path.stat().st_mtime).resolve()


def saved_fit_xcm_file(spectra_dir):
    xcm_files = [
        path
        for path in spectra_dir.glob("*.xcm")
        if not path.name.endswith("_load.xcm")
        and "cflux" not in path.name.lower()
    ]

    if not xcm_files:
        return latest_xcm_file(spectra_dir)

    return max(xcm_files, key=lambda path: path.stat().st_mtime).resolve()


def parse_report(path):
    parsed = error_report.parse_report_content(path.read_text())
    return OrderedDict(parsed)


def collect_reports(observations, folder_name, subfolder_name):
    reports_by_obsid = OrderedDict()

    for obs in observations:
        work_dir = obs / folder_name
        spectra_dir = work_dir if subfolder_name == "." else work_dir / subfolder_name
        report_path = latest_error_report(spectra_dir)

        if report_path is None:
            continue

        reports_by_obsid[obs.name] = parse_report(report_path)

    return reports_by_obsid


def update_final_outputs(
    observations,
    folder_name,
    subfolder_name,
    fitted_obsids,
    final_csv_path,
    output_csv_path=None,
    flagged_cells_path=None,
    update_hard_invalid=True,
    flagged_issue_prefix="",
    write_flagged_cells_file=True,
):
    if output_csv_path is None:
        output_csv_path = final_csv_path

    if flagged_cells_path is None:
        flagged_cells_path = Path.cwd() / FLAGGED_CELLS

    existing_data, existing_obsids = read_final_csv(final_csv_path)
    reports_by_obsid = collect_reports(observations, folder_name, subfolder_name)
    merged_data, merged_obsids = merge_report_data(
        existing_data,
        existing_obsids,
        reports_by_obsid,
        set(fitted_obsids),
        update_hard_invalid=update_hard_invalid,
    )

    write_final_csv(output_csv_path, merged_data, merged_obsids)

    if write_flagged_cells_file:
        flagged_rows = write_flagged_cells(
            flagged_cells_path,
            merged_data,
            merged_obsids,
            issue_prefix=flagged_issue_prefix,
        )
    else:
        flagged_rows = []

    return output_csv_path, flagged_rows


def merge_report_data(existing_data, existing_obsids, reports_by_obsid, fitted_obsids, update_hard_invalid=True):
    merged = OrderedDict()

    for param_name, values_by_obsid in existing_data.items():
        merged[param_name] = dict(values_by_obsid)

    for _obsid, report_rows in reports_by_obsid.items():
        for param_name in report_rows:
            if param_name not in merged:
                merged[param_name] = {}

    obsids = []
    for obsid in existing_obsids:
        if obsid not in obsids:
            obsids.append(obsid)

    for obsid in reports_by_obsid:
        if obsid not in obsids:
            obsids.append(obsid)

    for obsid, report_rows in reports_by_obsid.items():
        for param_name, new_value in report_rows.items():
            merged[param_name][obsid] = new_value

    return merged, obsids


def write_final_csv(path, data, obsids):
    with path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file, delimiter="\t")
        writer.writerow([" "] + obsids)

        for param_name, values_by_obsid in data.items():
            writer.writerow([param_name] + [values_by_obsid.get(obsid, "") for obsid in obsids])


def write_flagged_cells(path, data, obsids, issue_prefix=""):
    flagged_rows = []

    for param_name, values_by_obsid in data.items():
        for obsid in obsids:
            value = values_by_obsid.get(obsid, "")

            if has_hard_invalid_value(value):
                issue = "missing_or_invalid_value"
            elif has_warning_value(value):
                issue = "missing_error_or_frozen_parameter"
            else:
                continue

            if issue_prefix:
                issue = f"{issue_prefix}{issue}"

            flagged_rows.append([obsid, param_name, value, issue])

    with path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["obsid", "parameter", "value", "issue"])
        writer.writerows(flagged_rows)

    return flagged_rows


def select_observations(observations):
    spectral_fit.obsid_names = [obs.name for obs in observations]

    print("\nObsIDs:")
    print("all")
    for name in spectral_fit.obsid_names:
        print(name)

    selected_obsid_input = spectral_fit.prompt_with_completion(
        "\nObsID(s), spaces or ranges [all]: ",
        spectral_fit.complete_obsid,
        "all",
    )

    if selected_obsid_input == "all":
        return observations

    selected_names = spectral_fit.expand_obsid_selection(
        selected_obsid_input,
        spectral_fit.obsid_names,
    )
    return [obs for obs in observations if obs.name in selected_names]


def select_refit_observations(observations):
    available_obsids = [obs.name for obs in observations]

    spectral_fit.obsid_names = available_obsids

    print("Enter ObsIDs manually. Use spaces, all, or ranges like 5050450102-5050450106.")
    selected_obsid_input = spectral_fit.prompt_with_completion(
        "\nWrong ObsID(s) to refit: ",
        spectral_fit.complete_obsid,
        "",
    )

    if not selected_obsid_input:
        print("No ObsIDs selected for refit")
        raise SystemExit

    if selected_obsid_input == "all":
        selected_names = available_obsids
    else:
        selected_names = spectral_fit.expand_obsid_selection(selected_obsid_input, available_obsids)

    return [obs for obs in observations if obs.name in selected_names]


def select_spectra_location(selected_observations):
    spectral_fit.standard_paths = spectral_fit.get_standard_paths(selected_observations)

    if not spectral_fit.standard_paths:
        print("No standard folders found")
        raise SystemExit

    print("\nStandard folders:")
    for folder_path in spectral_fit.standard_paths:
        print(folder_path)

    spectral_fit.standard_folders = spectral_fit.get_standard_folders(selected_observations)
    default_folder = "products" if "products" in spectral_fit.standard_folders else spectral_fit.standard_folders[0]

    folder_name = spectral_fit.prompt_with_completion(
        f"\nEnter folder name [{default_folder}]: ",
        spectral_fit.complete_folder,
        default_folder,
        spectral_fit.standard_folders,
    )

    if folder_name not in spectral_fit.standard_folders:
        print("Invalid folder name")
        raise SystemExit

    spectral_fit.standard_subfolders = spectral_fit.get_standard_subfolders(
        selected_observations,
        folder_name,
    )
    default_subfolder = "spectra" if "spectra" in spectral_fit.standard_subfolders else "."

    subfolder_name = spectral_fit.prompt_with_completion(
        f"Enter subfolder name [{default_subfolder}]: ",
        spectral_fit.complete_subfolder,
        default_subfolder,
        ["."] + spectral_fit.standard_subfolders,
    )

    if subfolder_name != "." and subfolder_name not in spectral_fit.standard_subfolders:
        print("Invalid subfolder name")
        raise SystemExit

    return folder_name, subfolder_name


def select_fit_settings():
    energy_range_input = input("\nEnter energy range in keV [0.6-8.0]: ").strip() or "0.6-8.0"

    try:
        energy_range = spectral_fit.parse_energy_range(energy_range_input)
    except ValueError as exc:
        print(f"Invalid energy range: {exc}")
        raise SystemExit

    systematic_input = input("Enter systematic [0.005]: ").strip() or "0.005"

    try:
        systematic = float(systematic_input)
    except ValueError:
        print("Invalid systematic value")
        raise SystemExit

    model_source = spectral_fit.choose_model_source()
    model_file = spectral_fit.select_model_file() if model_source == "standard" else None

    return energy_range, systematic, model_source, model_file


def select_refit_settings():
    print("\nRefit mode: using the energy range saved in each ObsID model file")

    systematic_input = input("Enter systematic [0.005]: ").strip() or "0.005"

    try:
        systematic = float(systematic_input)
    except ValueError:
        print("Invalid systematic value")
        raise SystemExit

    return None, systematic


def run_one_fit(
    obs,
    folder_name,
    subfolder_name,
    model_source,
    model_file,
    energy_range,
    systematic,
    error_delta,
    automated,
    prefer_saved_fit_model=False,
):
    work_dir = obs / folder_name
    spectra_dir = work_dir if subfolder_name == "." else work_dir / subfolder_name

    print(f"\nFitting spectrum in {spectra_dir}")
    source_pha = spectral_fit.find_source_spectrum(spectra_dir)

    if source_pha is None:
        return False

    if model_source == "obsid" and automated:
        if prefer_saved_fit_model:
            obs_model_file = saved_fit_xcm_file(spectra_dir)
        else:
            obs_model_file = latest_xcm_file(spectra_dir)

        if obs_model_file is None:
            print(f"No .xcm model files found in {spectra_dir}")
            return False

        print(f"Using ObsID model file: {obs_model_file.name}")
        save_model_path = obs_model_file
    elif model_source == "obsid":
        try:
            obs_model_file = spectral_fit.select_model_file(spectra_dir)
        except SystemExit:
            return False
        save_model_path = obs_model_file
    else:
        obs_model_file = model_file
        save_model_path = None

    try:
        if automated:
            with patch("builtins.input", return_value="save"):
                fit_saved, _saved_model = spectral_fit.run_fit(
                    obs.name,
                    source_pha.resolve(),
                    obs_model_file,
                    energy_range,
                    systematic,
                    error_delta=error_delta,
                    save_model_path=save_model_path,
                )
        else:
            fit_saved, _saved_model = spectral_fit.run_fit(
                obs.name,
                source_pha.resolve(),
                obs_model_file,
                energy_range,
                systematic,
                error_delta=error_delta,
                save_model_path=save_model_path,
            )
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"Fit crashed for {obs.name}: {exc}")
        return False

    return fit_saved


def manually_check_failed_obsids(
    selected_observations,
    folder_name,
    subfolder_name,
    systematic,
    error_delta,
    success_log,
    failure_log,
):
    if not failure_log:
        return success_log, failure_log

    print("\nFailed ObsIDs where fit/errors did not complete:")
    for obsid in failure_log:
        print(obsid)

    manual_check = (input("\nManually check failed ObsIDs? y/n [n]: ").strip().lower() or "n").startswith("y")

    if not manual_check:
        return success_log, failure_log

    obs_by_name = {obs.name: obs for obs in selected_observations}
    failed_obsids = [obsid for obsid in failure_log if obsid in obs_by_name]

    if not failed_obsids:
        return success_log, failure_log

    spectral_fit.obsid_names = failed_obsids
    selected_input = spectral_fit.prompt_with_completion(
        "Failed ObsID(s) to manually check [all]: ",
        spectral_fit.complete_obsid,
        "all",
    )

    if selected_input == "all":
        manual_obsids = failed_obsids
    else:
        manual_obsids = spectral_fit.expand_obsid_selection(selected_input, failed_obsids)

    for obsid in manual_obsids:
        obs = obs_by_name[obsid]
        work_dir = obs / folder_name
        spectra_dir = work_dir if subfolder_name == "." else work_dir / subfolder_name

        print(f"\nManual spectral check in {spectra_dir}")
        source_pha = spectral_fit.find_source_spectrum(spectra_dir)

        if source_pha is None:
            continue

        saved_xcm_file = saved_fit_xcm_file(spectra_dir)

        if saved_xcm_file is None:
            print(f"No saved spectral-fit .xcm found in {spectra_dir}")
            continue

        print(f"Loading saved spectral model: {saved_xcm_file.name}")
        fit_saved, _saved_model = spectral_fit.run_fit(
            obsid,
            source_pha.resolve(),
            saved_xcm_file,
            None,
            systematic,
            error_delta=error_delta,
            save_model_path=saved_xcm_file,
        )

        if fit_saved:
            if obsid not in success_log:
                success_log.append(obsid)
            failure_log = [failed_obsid for failed_obsid in failure_log if failed_obsid != obsid]

    return success_log, failure_log


def flagged_obsids_for_manual_check(flagged_rows):
    obsids = []

    for row in flagged_rows:
        if not row:
            continue

        obsid = row[0]
        issue = row[3] if len(row) > 3 else ""

        if "missing_error" not in issue and "invalid" not in issue:
            continue

        if obsid not in obsids:
            obsids.append(obsid)

    return obsids


def manually_check_flagged_obsids(
    selected_observations,
    folder_name,
    subfolder_name,
    systematic,
    error_delta,
    flagged_rows,
    success_log,
    failure_log,
):
    flagged_obsids = flagged_obsids_for_manual_check(flagged_rows)

    if not flagged_obsids:
        return success_log, failure_log

    print("\nObsIDs with missing/invalid parameter errors:")
    for obsid in flagged_obsids:
        print(obsid)

    return success_log, failure_log


def run_general_mode(observations, final_csv_path):
    selected_observations = select_observations(observations)
    folder_name, subfolder_name = select_spectra_location(selected_observations)
    energy_range, systematic, model_source, model_file = select_fit_settings()
    error_delta = prompt_error_delta()

    automated = yes_no("\nAutomate fit, save, and move to next ObsID?", default=True)
    existing_data, existing_obsids = read_final_csv(final_csv_path)

    update_only_needed = False
    if final_csv_path.is_file():
        update_only_needed = yes_no(
            "Existing final CSV found. Fit only missing/hard-invalid ObsIDs?",
            default=True,
        )

    success_log = []
    failure_log = []
    skipped_log = []

    for obs in selected_observations:
        if update_only_needed and not obsid_needs_update(obs.name, existing_data):
            print(f"\nSkipping {obs.name}: existing final CSV values are present")
            skipped_log.append(obs.name)
            continue

        fit_saved = run_one_fit(
            obs,
            folder_name,
            subfolder_name,
            model_source,
            model_file,
            energy_range,
            systematic,
            error_delta,
            automated,
        )

        if fit_saved:
            success_log.append(obs.name)
        else:
            failure_log.append(obs.name)

    success_log, failure_log = manually_check_failed_obsids(
        selected_observations,
        folder_name,
        subfolder_name,
        systematic,
        error_delta,
        success_log,
        failure_log,
    )

    final_csv_path, flagged_rows = update_final_outputs(
        selected_observations,
        folder_name,
        subfolder_name,
        success_log,
        final_csv_path,
    )

    if flagged_rows:
        success_log, failure_log = manually_check_flagged_obsids(
            selected_observations,
            folder_name,
            subfolder_name,
            systematic,
            error_delta,
            flagged_rows,
            success_log,
            failure_log,
        )
        final_csv_path, flagged_rows = update_final_outputs(
            selected_observations,
            folder_name,
            subfolder_name,
            success_log,
            final_csv_path,
        )

    if WRITE_LOGS:
        with open(SUCCESS_LOG, "w") as file:
            for obsid in success_log:
                file.write(f"{obsid}\n")

        with open(FAILED_LOG, "w") as file:
            for obsid in failure_log:
                file.write(f"{obsid}\n")

    print(f"\nFinal report written to: {final_csv_path}")
    print(f"Flagged cells written to: {Path.cwd() / FLAGGED_CELLS}")
    print(f"Successful fits: {len(success_log)}")
    print(f"Failed fits: {len(failure_log)}")
    print(f"Skipped existing fits: {len(skipped_log)}")
    print(f"Flagged cells: {len(flagged_rows)}")
    if WRITE_LOGS:
        print(f"Saved successful ObsID log: {SUCCESS_LOG}")
        print(f"Saved failed ObsID log: {FAILED_LOG}")
    else:
        print("Log files were not written")


def run_refit_mode(observations, final_csv_path):
    selected_observations = select_refit_observations(observations)
    folder_name, subfolder_name = select_spectra_location(selected_observations)
    energy_range, systematic = select_refit_settings()
    error_delta = prompt_error_delta()
    automated = yes_no(
        "\nUse the edited saved-fit .xcm inside each ObsID, refit, calculate errors, and save automatically?",
        default=True,
    )

    success_log = []
    failure_log = []

    for obs in selected_observations:
        fit_saved = run_one_fit(
            obs,
            folder_name,
            subfolder_name,
            "obsid",
            None,
            energy_range,
            systematic,
            error_delta,
            automated,
            prefer_saved_fit_model=True,
        )

        if fit_saved:
            success_log.append(obs.name)
        else:
            failure_log.append(obs.name)

    success_log, failure_log = manually_check_failed_obsids(
        selected_observations,
        folder_name,
        subfolder_name,
        systematic,
        error_delta,
        success_log,
        failure_log,
    )

    output_csv_path = refit_csv_path(final_csv_path)
    output_csv_path, flagged_rows = update_final_outputs(
        selected_observations,
        folder_name,
        subfolder_name,
        success_log,
        final_csv_path,
        output_csv_path=output_csv_path,
        update_hard_invalid=False,
        flagged_issue_prefix="refit_",
        write_flagged_cells_file=False,
    )

    if WRITE_LOGS:
        with open(REFIT_SUCCESS_LOG, "w") as file:
            for obsid in success_log:
                file.write(f"{obsid}\n")

        with open(REFIT_FAILED_LOG, "w") as file:
            for obsid in failure_log:
                file.write(f"{obsid}\n")

    print(f"\nRefit report written to: {output_csv_path}")
    print(f"Original final CSV left unchanged: {final_csv_path}")
    print(f"Refit successful ObsIDs: {len(success_log)}")
    print(f"Refit failed ObsIDs: {len(failure_log)}")
    if WRITE_LOGS:
        print(f"Saved refit successful ObsID log: {REFIT_SUCCESS_LOG}")
        print(f"Saved refit failed ObsID log: {REFIT_FAILED_LOG}")
    else:
        print("Log files were not written")


def main():
    if len(sys.argv) > 1:
        list_file = sys.argv[1]
    else:
        list_file = spectral_fit.prompt_with_completion(
            "ObsID list file [obs_list.txt]: ",
            spectral_fit.complete_list_file,
            "obs_list.txt",
            spectral_fit.get_list_file_candidates(),
        )

    observations = spectral_fit.get_observations_from_list(list_file)

    if not observations:
        print("No observation folders found")
        raise SystemExit

    print("\n==================================================")
    print("          Final Automated Spectral Fitter          ")
    print("==================================================")

    mode = prompt_mode()
    final_csv_path = prompt_final_csv_path()

    if mode == "refit":
        run_refit_mode(observations, final_csv_path)
    else:
        run_general_mode(observations, final_csv_path)


if __name__ == "__main__":
    os.chdir(SCRIPT_DIR)
    WRITE_LOGS = prompt_write_logs()
    terminal_log = Path(TERMINAL_LOG).resolve()
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    if WRITE_LOGS:
        with terminal_log.open("w") as log_file:
            sys.stdout = spectral_fit.TeeStream(original_stdout, log_file)
            sys.stderr = spectral_fit.TeeStream(original_stderr, log_file)

            try:
                main()
            finally:
                sys.stdout = original_stdout
                sys.stderr = original_stderr
    else:
        main()
