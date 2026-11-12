# Compact console logging helpers shared by optimisation scripts.

from pathlib import Path


# Inputs: title.
# Purpose: Print a compact process section header.
# Printing: prints one header line.
# Output: no explicit return value.
def log_section(title):
    print(f"[{title}]")


# Inputs: message.
# Purpose: Print one regular console status line.
# Printing: prints one line.
# Output: no explicit return value.
def log_info(message):
    print(message)


# Inputs: message.
# Purpose: Print one success summary line.
# Printing: prints one line.
# Output: no explicit return value.
def log_success(message):
    print(f"✓ {message}")


# Inputs: message, verbose.
# Purpose: Print detailed diagnostics only when verbose output is enabled.
# Printing: prints one line when verbose=True.
# Output: no explicit return value.
def log_verbose(message, verbose=False):
    if verbose:
        print(message)


# Inputs: message.
# Purpose: Print one overwritable progress line.
# Printing: prints without a newline.
# Output: no explicit return value.
def log_progress(message):
    print(message, end="\r", flush=True)


# Inputs: message.
# Purpose: Finish an overwritable progress line cleanly.
# Printing: prints one line.
# Output: no explicit return value.
def finish_progress_line(message=""):
    print(message)


# Inputs: path_value, verbose, base_dir.
# Purpose: Display full paths in verbose mode and compact relative paths otherwise.
# Printing: does not print.
# Output: returns a string path representation.
def display_path(path_value, verbose=False, base_dir=None):
    path = Path(path_value)
    if verbose:
        return str(path)
    if base_dir is not None:
        try:
            return str(path.resolve().relative_to(Path(base_dir).resolve()))
        except (OSError, ValueError):
            pass
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except (OSError, ValueError):
        return path.name


# Inputs: value.
# Purpose: Format objective and threshold floats consistently.
# Printing: does not print.
# Output: returns a formatted string.
def fmt4(value):
    return f"{float(value):.4f}"
