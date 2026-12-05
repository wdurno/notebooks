"""Frozen Qwen decisions with bounded, recorded schema recovery."""

import copy
import time

import torch
from torch.nn import functional as F

from src.robotics.actions import ACTION_NAMES
from numerical_experiment.picar.dense_roles import prepare_conversation
from numerical_experiment.picar.role_repair import vocabulary_scores, last_features
from numerical_experiment.picar.teacher import prepare_teacher_distribution
from numerical_experiment.picar_initialization_repair.execution import Teacher, teacher_context


FORMAT_REMINDER = """
OUTPUT FORMAT REMINDER: choose exactly one of the eight listed action names.
Reverse or reverse straight means drive-backward, not reverse-forward.
Forward while turning means drive-left or drive-right. Do not invent action names.
Return only {"action":"one-listed-name"}.
"""


class SchemaTeacher(Teacher):
    def __init__(self, encoder, prompt):
        super().__init__(encoder, prompt)
        self.provenance.update(schema_recovery="one-format-retry-then-eight-action-choice-v1",
                               format_reminder=FORMAT_REMINDER)

    @torch.no_grad()
    def _finite_choice(self, history, *, probability_floor):
        mapping = "; ".join(f"{i}={name}" for i, name in enumerate(ACTION_NAMES))
        prompt = self.prompt + "\nChoose the action number only: " + mapping + "."
        with self.encoder._lock:
            inputs = prepare_conversation(self.encoder, teacher_context(history), prompt,
                                          frames=self.frames, max_pixels=self.max_pixels)
            hidden = self.encoder.encode_processed(inputs, role="teacher")
            probabilities, diagnostic = vocabulary_scores(
                self.encoder, last_features(hidden, inputs), tuple(map(str, range(8))))
        choices = probabilities.argmax(-1)
        self.last_diagnostic = {"finite_choice": diagnostic, "actions": choices.tolist(),
                                "choice_probabilities": probabilities.detach().cpu().tolist()}
        return prepare_teacher_distribution(F.one_hot(choices, 8).float(),
            probability_floor=probability_floor, target_kind="hard_engineered")

    def distribution(self, history, *, probability_floor):
        started, prompt, attempts = time.monotonic(), self.prompt, []
        try:
            for attempt in range(2):
                self.prompt = prompt + (FORMAT_REMINDER if attempt else "")
                self.last_diagnostic = {}
                try:
                    target = super().distribution(history, probability_floor=probability_floor)
                except ValueError as exc:
                    # Retry generated format failures, not model/input failures.
                    if not self.last_diagnostic.get("raw_text"):
                        raise
                    attempts.append({**copy.deepcopy(self.last_diagnostic), "error": str(exc)})
                else:
                    if attempts:
                        self.last_diagnostic.update(schema_attempts=attempts,
                            schema_recovery="format-reminder", total_seconds=time.monotonic() - started)
                    return target
            self.prompt = prompt + FORMAT_REMINDER
            target = self._finite_choice(history, probability_floor=probability_floor)
            self.last_diagnostic.update(schema_attempts=attempts,
                schema_recovery="eight-action-choice", total_seconds=time.monotonic() - started)
            return target
        finally:
            self.prompt = prompt
