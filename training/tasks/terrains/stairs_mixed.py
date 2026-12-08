"""Unified terrain combining flat ground, vertical-face step-down/step-up boxes, and SCUT obstacles."""

from __future__ import annotations

import numpy as np

from tasks.terrains.lanes import ScutGroundLanes
from tasks.terrains.registry import (
    SCUT_GROUND_COMPOUND_SURFACES,
    SCUT_GROUND_SINGLE_SIDE_SURFACES,
    SCUT_GROUND_SPEED_BUMP,
)

STEP_DOWN_SURFACE = "step_down"
STEP_UP_SURFACE = "step_up"


class StairsMixedLanes(ScutGroundLanes):
    """Vertical-face box lanes for bidirectional step-down and forward step-up, plus flat & SCUT lanes."""

    step_down_half_length = 2.6
    step_down_half_width = 1.8
    step_down_spawn_x = 1.45

    step_up_x_start = 0.0
    step_up_x_end = 4.6
    step_up_half_width = 1.8

    @classmethod
    def surface_names(cls, settings):
        surfaces = ("flat",)
        legacy_fraction = float(settings.get("stairs_legacy_fraction", 0.0))
        if legacy_fraction > 0.0:
            surfaces = super().surface_names(settings)
        if float(settings.get("step_down_fraction", 0.0)) > 0.0:
            surfaces = surfaces + (STEP_DOWN_SURFACE,)
        if float(settings.get("step_up_fraction", 0.0)) > 0.0:
            surfaces = surfaces + (STEP_UP_SURFACE,)
        return surfaces

    def __init__(self, settings):
        self.step_down_heights = tuple(float(h) for h in settings.get("step_down_heights", (0.10, 0.20, 0.30)))
        self.step_up_heights = tuple(float(h) for h in settings.get("step_up_heights", (0.10, 0.16, 0.20)))
        self.step_down_fraction = float(settings.get("step_down_fraction", 0.0))
        self.step_up_fraction = float(settings.get("step_up_fraction", 0.0))
        self.stairs_legacy_fraction = float(settings.get("stairs_legacy_fraction", 0.0))
        self.stairs_flat_fraction = float(settings.get("stairs_flat_fraction", 0.40))
        self.step_down_variant_weights = tuple(float(w) for w in settings.get("step_down_variant_weights", ()))
        self.step_up_variant_weights = tuple(float(w) for w in settings.get("step_up_variant_weights", ()))

        self.step_down_boxes_meta = []
        self.step_up_boxes_meta = []

        if self.stairs_legacy_fraction > 0.0:
            super().__init__(settings)
            self._configure_mixed_weights()
        else:
            # Lightweight layout with only flat + enabled step surfaces (faster scene build & smaller heightfield).
            self.scale = settings["scut_ground_scale"]
            self.staged_bars = False
            self.isolated_bars = False
            self.surfaces = self.surface_names(settings)
            n_var = max(
                3,
                len(self.step_up_heights) if self.step_up_fraction > 0.0 else 0,
                len(self.step_down_heights) if self.step_down_fraction > 0.0 else 0,
            )
            self.variants = n_var
            self.difficulties = tuple(i / max(n_var - 1, 1) for i in range(n_var))
            self.variant_weights = tuple(1.0 / n_var for _ in range(n_var))
            self.spacing = 0.10
            self.lane_width = 4.5
            self.lateral_limit = 1.9
            self.reverse_probabilities = tuple(0.5 for _ in self.surfaces)
            self.surface_variant_weights = None
            self._configure_minimal_weights()
            # Build via ScutV1Lanes.__init__
            from tasks.terrains.lanes import ScutV1Lanes
            ScutV1Lanes.__init__(self, settings)

        # Populate box-backed metadata and lane spawn heights for step_down & step_up lanes
        width = round(self.lane_width / self.spacing)
        for surface_index, surface in enumerate(self.surfaces):
            if surface not in (STEP_DOWN_SURFACE, STEP_UP_SURFACE):
                continue
            heights = self.step_down_heights if surface == STEP_DOWN_SURFACE else self.step_up_heights
            for variant in range(self.variants):
                lane = surface_index * self.variants + variant
                section = slice(lane * width, (lane + 1) * width)
                self.field[:, section] = 0
                h = heights[min(variant, len(heights) - 1)]
                cy = float(self.centers[lane])
                if surface == STEP_DOWN_SURFACE:
                    self.spawn_x[lane] = self.step_down_spawn_x
                    self.spawn_z[lane] = h
                    self.step_down_boxes_meta.append((lane, cy, h))
                else:
                    self.spawn_x[lane] = 1.15
                    self.spawn_z[lane] = 0.0
                    self.step_up_boxes_meta.append((lane, cy, h))
        self.field[:, -1] = self.field[:, -2]

        # Variant weights per surface
        def _fit_weights(w):
            vals = list(w[:self.variants])
            if len(vals) < self.variants:
                vals.extend([vals[-1] if vals else 1.0] * (self.variants - len(vals)))
            tot = sum(vals) or 1.0
            return tuple(v / tot for v in vals)

        overrides = {}
        if self.step_down_variant_weights:
            overrides[STEP_DOWN_SURFACE] = _fit_weights(self.step_down_variant_weights)
        if self.step_up_variant_weights:
            overrides[STEP_UP_SURFACE] = _fit_weights(self.step_up_variant_weights)
        if overrides:
            base = self.surface_variant_weights or tuple(self.variant_weights for _ in self.surfaces)
            self.surface_variant_weights = tuple(
                overrides.get(s, w) for s, w in zip(self.surfaces, base, strict=True)
            )

    def _configure_minimal_weights(self):
        weights = []
        for s in self.surfaces:
            if s == "flat":
                weights.append(self.stairs_flat_fraction)
            elif s == STEP_DOWN_SURFACE:
                weights.append(self.step_down_fraction)
            elif s == STEP_UP_SURFACE:
                weights.append(self.step_up_fraction)
        total = sum(weights)
        self.surface_weights = tuple(w / total for w in weights)

    def _configure_mixed_weights(self):
        # Rescale legacy obstacle weights to match stairs_legacy_fraction, keep flat + step_down + step_up
        legacy_names = [s for s in self.surfaces if s not in ("flat", STEP_DOWN_SURFACE, STEP_UP_SURFACE)]
        base_map = dict(zip(self.surfaces[:len(self.surface_weights)], self.surface_weights))
        legacy_raw = [base_map.get(s, 0.05) for s in legacy_names]
        legacy_sum = sum(legacy_raw) or 1.0
        weights = []
        for s in self.surfaces:
            if s == "flat":
                weights.append(self.stairs_flat_fraction)
            elif s == STEP_DOWN_SURFACE:
                weights.append(self.step_down_fraction)
            elif s == STEP_UP_SURFACE:
                weights.append(self.step_up_fraction)
            else:
                weights.append(self.stairs_legacy_fraction * (base_map.get(s, 0.05) / legacy_sum))
        total = sum(weights)
        self.surface_weights = tuple(w / total for w in weights)

    def _tile(self, surface, difficulty, x, y, radius, rng):
        if surface in (STEP_DOWN_SURFACE, STEP_UP_SURFACE):
            return np.zeros_like(radius)
        return super()._tile(surface, difficulty, x, y, radius, rng)

    def deck_boxes(self):
        yield from super().deck_boxes()
        for _lane, cy, h in self.step_down_boxes_meta:
            if h > 0.0:
                yield (0.0, cy, 0.5 * h), (self.step_down_half_length, self.step_down_half_width, 0.5 * h)
        # Step-up backing deck starts at x_start + wall_t (normal friction);
        # full-height vertical front face [x_start, x_start + wall_t] x [0, h] is ultra-low-friction (mu=0.02)
        # so tires CANNOT climb the vertical face or top corner by friction — robot must land chassis & retract/flip legs!
        wall_t = 0.025
        for _lane, cy, h in self.step_up_boxes_meta:
            if h <= 0.0:
                continue
            if h > 0.03:
                bx0 = self.step_up_x_start + wall_t
                yield (0.5 * (bx0 + self.step_up_x_end), cy, 0.5 * h), (
                    0.5 * (self.step_up_x_end - bx0), self.step_up_half_width, 0.5 * h
                )
            else:
                cx = 0.5 * (self.step_up_x_start + self.step_up_x_end)
                hl = 0.5 * (self.step_up_x_end - self.step_up_x_start)
                yield (cx, cy, 0.5 * h), (hl, self.step_up_half_width, 0.5 * h)

    def low_friction_wall_boxes(self):
        """Full-height ultra-low-friction front face [0, 0.025] x [0, h] preventing unrealistic tire wall-climbing."""
        wall_t = 0.025
        for _lane, cy, h in self.step_up_boxes_meta:
            if h > 0.03:
                yield (self.step_up_x_start + 0.5 * wall_t, cy, 0.5 * h), (
                    0.5 * wall_t, self.step_up_half_width, 0.5 * h
                )

    def describe(self, surface_index, variant):
        surface = self.surfaces[surface_index]
        if surface == STEP_DOWN_SURFACE:
            h = self.step_down_heights[min(variant, len(self.step_down_heights) - 1)]
            return f"垂直下阶 · {1000 * h:g} mm"
        if surface == STEP_UP_SURFACE:
            h = self.step_up_heights[min(variant, len(self.step_up_heights) - 1)]
            return f"垂直上阶 · {1000 * h:g} mm"
        return super().describe(surface_index, variant)
