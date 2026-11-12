import os
import datetime
from torch.utils.tensorboard import SummaryWriter


class Logger(object):
    def __init__(self, log_dir, log_hist=True):
        """Create a summary writer logging to log_dir."""
        self.writer = None
        self.disabled = False

        if log_hist:    # Check a new folder for each log should be dreated
            log_dir = os.path.join(
                log_dir,
                datetime.datetime.now().strftime("%Y_%m_%d__%H_%M_%S"))
        self.log_dir = log_dir

        if os.environ.get("PYTORCHYOLO_DISABLE_TENSORBOARD", "").lower() in {"1", "true", "yes", "on"}:
            self._disable("disabled by PYTORCHYOLO_DISABLE_TENSORBOARD")
            return

        try:
            self.writer = SummaryWriter(log_dir)
        except Exception as exc:
            self._disable(f"could not create TensorBoard writer at '{log_dir}': {exc}")

    def _disable(self, reason):
        if not self.disabled:
            print(f"TensorBoard logging disabled: {reason}")
        self.disabled = True

        writer = self.writer
        self.writer = None
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass

    def _write_scalar(self, tag, value, step):
        if self.disabled or self.writer is None:
            return

        try:
            self.writer.add_scalar(tag, value, step)
        except Exception as exc:
            self._disable(f"write failed for '{self.log_dir}': {exc}")

    def scalar_summary(self, tag, value, step):
        """Log a scalar variable."""
        self._write_scalar(tag, value, step)

    def list_of_scalars_summary(self, tag_value_pairs, step):
        """Log scalar variables."""
        for tag, value in tag_value_pairs:
            self._write_scalar(tag, value, step)
