"""Grade the first directed SCUT crossing independently for each assigned route."""

import torch

from tasks.terrains.bar_recovery import BarRecovery


class DirectionalCourseCurriculum:
    def __init__(self, env, settings):
        self.lanes = env.lanes
        self.level = env.terrain_level
        self.maxed = env.terrain_maxed
        self.surface = torch.multinomial(env.surface_weights, env.num_envs, replacement=True)
        self.reverse = torch.rand(env.num_envs, device=env.device) < env.reverse_probabilities[self.surface]
        self.graded = torch.zeros_like(self.reverse)
        self.deadline = round(self.lanes.course_timeout_s / env.control_dt)
        self.isolated_done = None
        self.outcomes = self.level.new_zeros((len(self.lanes.surfaces), 2, 4))
        self.bar_recovery = BarRecovery(env) if self.lanes.staged_bars else None
        if self.bar_recovery is not None:
            self.bar_surface = self.lanes.surfaces.index("bars")
            self.level[self.surface == self.bar_surface] = 0
            self.bar_counts = self.level.new_zeros((2, self.lanes.variants, 2))
            if self.lanes.isolated_bars:
                self.isolated_done = torch.zeros_like(self.graded)
                self.deadline = torch.where(self.surface == self.bar_surface,
                                            round(self.lanes.isolated_bar_timeout_s / env.control_dt), self.deadline)
        self.max_weights = env.curriculum_max_weights.repeat(len(self.lanes.surfaces), 1)
        for name in ("bars", "rough_slope"):
            weights = settings[f"scut_ground_{name}_variant_weights"]
            if weights and name in self.lanes.surfaces:
                self.max_weights[self.lanes.surfaces.index(name)] = self.max_weights.new_tensor(weights)

    def reset(self, ids):
        self.graded[ids] = False
        if self.bar_recovery is not None:
            self.bar_recovery.reset(ids)
        if self.isolated_done is not None:
            self.isolated_done[ids] = False
        mixed = torch.multinomial(self.max_weights[self.surface[ids]], 1).squeeze(1)
        return torch.where(self.maxed[ids], mixed, self.level[ids])

    def observe(self, x, elapsed_steps, variant, fallen, outside):
        along = torch.where(self.reverse, -x, x)
        active = (self.surface != 0) & ~self.graded
        valid = ~fallen & ~outside & (elapsed_steps <= self.deadline)
        crossed = (along >= self.lanes.course_end_x) & valid
        if self.bar_recovery is not None:
            bars = (active & (self.surface == self.bar_surface)).nonzero(as_tuple=True)[0]
            if bars.numel():
                self.bar_recovery.observe(bars, variant[bars], self.reverse[bars], valid[bars])
                first, last = self.bar_recovery.recovered[bars].unbind(1)
                if self.isolated_done is not None:
                    crossed[bars] = valid[bars] & first
                else:
                    crossed[bars] = valid[bars] & torch.where(variant[bars] == 0, first, crossed[bars] & last)
        finished = (active & (crossed | fallen | outside | (elapsed_steps >= self.deadline))).nonzero(as_tuple=True)[0]
        if not finished.numel():
            return
        self.graded[finished] = True
        passed = crossed[finished]
        attempted = variant[finished]
        top = self.lanes.variants - 1
        mastered = passed & (self.maxed[finished] | (attempted == top))
        self.maxed[finished] = mastered
        new_level = torch.where(passed, attempted + 1, attempted - 1).clamp(0, top)
        self.level[finished] = torch.where(mastered, top, new_level)

        # These four outcomes use the same priority as the held-out course suite.
        outcome = torch.where(fallen[finished], 1, torch.where(outside[finished], 2, 3))
        outcome = torch.where(passed, 0, outcome)
        route = 2 * self.surface[finished] + self.reverse[finished].long()
        self.outcomes.view(-1).index_add_(0, 4 * route + outcome, torch.ones_like(route))
        if self.bar_recovery is not None:
            bars = finished[self.surface[finished] == self.bar_surface]
            if self.isolated_done is not None:
                self.isolated_done[bars] = True
            group = self.reverse[bars].long() * self.lanes.variants + variant[bars]
            recovered = self.bar_recovery.recovered[bars, 0].long()
            self.bar_counts.view(-1, 2).index_add_(0, group, torch.stack((torch.ones_like(recovered), recovered), dim=1))

    def log(self, writer, iteration):
        counts = self.outcomes.tolist()
        self.outcomes.zero_()
        for surface, directions in zip(self.lanes.surfaces, counts, strict=True):
            for direction, outcomes in zip(("forward", "reverse"), directions, strict=True):
                attempts = sum(outcomes)
                if attempts:
                    prefix = f"Course/{surface}/{direction}"
                    writer.add_scalar(f"{prefix}/attempts", attempts, iteration)
                    for name, count in zip(("crossed", "fall", "left_lane", "timeout"), outcomes, strict=True):
                        writer.add_scalar(f"{prefix}/{name}", count, iteration)
        if self.bar_recovery is not None:
            levels = ("4cm", "5cm", "6cm") if self.isolated_done is not None else ("single", "double", "full")
            for direction, variants in zip(("forward", "reverse"), self.bar_counts.tolist(), strict=True):
                for label, (attempts, recovered) in zip(levels, variants, strict=True):
                    if attempts:
                        prefix = f"BarRecovery/{direction}/{label}"
                        writer.add_scalar(f"{prefix}/attempts", attempts, iteration)
                        writer.add_scalar(f"{prefix}/recovered", recovered, iteration)
            self.bar_counts.zero_()
