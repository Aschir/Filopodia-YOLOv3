from modules.checkpoint_f import expected_checkpoint_epochs
from modules.csv_f import get_logged_checkpoint_epochs


# Inputs: csv_path, cv_i, data_directory, checkpoint_interval, epochs.
# Purpose: Check whether all expected checkpoint evaluations are logged for one fold.
# Printing: does not print.
# Output: returns True when checkpoint evaluation logging is complete.
def is_fold_fully_logged(csv_path, cv_i, data_directory, checkpoint_interval, epochs):
    expected = expected_checkpoint_epochs(checkpoint_interval, epochs)
    if not expected:
        return False
    logged = get_logged_checkpoint_epochs(csv_path, cv_i, data_directory)
    return set(expected).issubset(logged)


# Inputs: checkpoint_logged, checkpoint_bo_logged.
# Purpose: Combine checkpoint evaluation and BO completion state for one fold.
# Printing: does not print.
# Output: returns True when the fold can be skipped.
def is_fold_complete(checkpoint_logged, checkpoint_bo_logged):
    return checkpoint_logged and checkpoint_bo_logged
