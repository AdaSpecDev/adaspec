"""Attach the existing inspector timers to the pinned runner; fail on drift."""

import pathlib
import sys


def main():
    path = pathlib.Path(sys.argv[1]) / "vllm/v1/worker/gpu_model_runner.py"
    source = path.read_text()
    if "adaspec_target_timer" in source:
        return
    before = "            model_output = self._model_forward(\n"
    after = (
        "            adaspec_target_timer = (\n"
        "                self.batch_inspector.start_timing(self.device)\n"
        "                if self.batch_inspector is not None else None\n"
        "            )\n" + before
    )
    assert source.count(before) == 1
    source = source.replace(before, after)
    before = "\n        with record_function_or_nullcontext(\"gpu_model_runner: postprocess\"):"
    after = (
        "\n            if self.batch_inspector is not None:\n"
        "                self.batch_inspector.end_timing(\n"
        "                    adaspec_target_timer,\n"
        "                    step=scheduler_output.inspection_step_id,\n"
        "                    phase=\"target_forward\",\n"
        "                )\n" + before
    )
    assert source.count(before) == 1
    source = source.replace(before, after)
    before = '            with record_function_or_nullcontext("gpu_model_runner: draft"):\n'
    after = (
        "            adaspec_draft_timer = (\n"
        "                self.batch_inspector.start_timing(self.device)\n"
        "                if self.batch_inspector is not None else None\n"
        "            )\n" + before
    )
    assert source.count(before) == 1
    source = source.replace(before, after)
    before = "                self._copy_draft_token_ids_to_cpu(scheduler_output)\n"
    after = before + (
        "            if self.batch_inspector is not None:\n"
        "                self.batch_inspector.end_timing(\n"
        "                    adaspec_draft_timer,\n"
        "                    step=scheduler_output.inspection_step_id,\n"
        "                    phase=\"draft_proposal_including_copy_enqueue\",\n"
        "                )\n"
    )
    assert source.count(before) == 1
    source = source.replace(before, after)
    compile(source, str(path), "exec")
    path.write_text(source)


if __name__ == "__main__":
    main()
