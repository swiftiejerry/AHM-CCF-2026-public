"""Hierarchical external memory implementation."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EpisodicMemory:
    position: tuple[int, int]
    distance_to_goal: int
    action_taken: int
    reward_received: float
    step: int


@dataclass
class SemanticMemory:
    region: str
    avg_distance: float
    best_action: int
    visit_count: int


@dataclass
class ProceduralMemory:
    start_region: str
    goal_region: str
    action_sequence: list[int]
    success_count: int
    total_attempts: int


class AHMMemory:
    def __init__(
        self,
        consolidation_threshold: int = 5,
        override_probability: float = 0.3,
        memory_mode: str = "full",
        disable_semantic_retrieval: bool = False,
        disable_episodic_retrieval: bool = False,
        clue_in_key: bool = False,
    ):
        self.episodic: list[EpisodicMemory] = []
        self.semantic: dict[str, SemanticMemory] = {}
        self.procedural: dict[str, ProceduralMemory] = {}

        self._grid_size: int = 0

        self.consolidation_threshold = consolidation_threshold
        self.override_probability = override_probability
        self.memory_mode = memory_mode
        self.disable_semantic_retrieval = disable_semantic_retrieval
        self.disable_episodic_retrieval = disable_episodic_retrieval
        # Repair B (clue-augmented key): when True, the semantic region key is
        # suffixed with a clue token latched from the observed cue row, so the
        # same junction position can hold clue-specific entries. Default False
        # leaves _region_key == _get_region -> baseline behavior unchanged (R1).
        self.clue_in_key = clue_in_key
        self._episode_clue: str = ""

        self.read_count = 0
        self.write_count = 0
        self.last_retrieved_tier: Optional[str] = None
        self.last_override_used: bool = False

    def store_episodic(
        self,
        position: tuple[int, int],
        distance: int,
        action: int,
        reward: float,
        step: int,
        grid_size: int = 0,
    ):
        if grid_size > 0:
            self._grid_size = grid_size
        # Repair B: latch the clue token from the first observed position of the
        # episode (its row). Derived purely from observed state; for navigation
        # (clue_in_key=False) this is dormant and changes nothing (R1).
        if self.clue_in_key and self._episode_clue == "":
            self._episode_clue = f"_{position[0]}"
        mem = EpisodicMemory(
            position=position,
            distance_to_goal=distance,
            action_taken=action,
            reward_received=reward,
            step=step,
        )
        self.episodic.append(mem)
        self.write_count += 1

        if self.memory_mode != "flat" and len(self.episodic) >= self.consolidation_threshold:
            self._consolidate_episodic_to_semantic()

    def retrieve(
        self,
        position: tuple[int, int],
        grid_size: int,
        rng,
    ) -> Optional[tuple[int, str, bool]]:
        self.read_count += 1
        self.last_override_used = False
        self.last_retrieved_tier = None

        if self.memory_mode == "flat":
            if self.episodic:
                best = min(self.episodic, key=lambda m: m.distance_to_goal)
                self.last_retrieved_tier = "flat"
                if rng.random() < self.override_probability:
                    self.last_override_used = True
                return best.action_taken, "flat", self.last_override_used
            return None

        region = self._region_key(position, grid_size)

        if self.memory_mode == "static":
            if region in self.semantic:
                sem = self.semantic[region]
                self.last_retrieved_tier = "static_semantic"
                if rng.random() < self.override_probability:
                    self.last_override_used = True
                return sem.best_action, "static_semantic", self.last_override_used
            if self.episodic:
                best = min(self.episodic, key=lambda m: m.distance_to_goal)
                self.last_retrieved_tier = "static_episodic"
                if rng.random() < self.override_probability:
                    self.last_override_used = True
                return best.action_taken, "static_episodic", self.last_override_used
            return None

        has_semantic = region in self.semantic and not self.disable_semantic_retrieval
        has_episodic = bool(self.episodic) and not self.disable_episodic_retrieval

        if has_semantic and has_episodic:
            sem = self.semantic[region]
            best_epi = min(self.episodic, key=lambda m: m.distance_to_goal)
            if best_epi.distance_to_goal < sem.avg_distance:
                self.last_retrieved_tier = "episodic"
                if rng.random() < self.override_probability:
                    self.last_override_used = True
                return best_epi.action_taken, "episodic", self.last_override_used
            else:
                self.last_retrieved_tier = "semantic"
                if rng.random() < self.override_probability:
                    self.last_override_used = True
                return sem.best_action, "semantic", self.last_override_used

        if has_semantic:
            sem = self.semantic[region]
            self.last_retrieved_tier = "semantic"
            if rng.random() < self.override_probability:
                self.last_override_used = True
            return sem.best_action, "semantic", self.last_override_used

        if has_episodic:
            best = min(self.episodic, key=lambda m: m.distance_to_goal)
            self.last_retrieved_tier = "episodic"
            if rng.random() < self.override_probability:
                self.last_override_used = True
            return best.action_taken, "episodic", self.last_override_used

        return None

    def has_semantic(self) -> bool:
        return bool(self.semantic)

    def has_episodic(self) -> bool:
        return bool(self.episodic)

    def has_procedural(self) -> bool:
        return bool(self.procedural)

    def _get_region(self, position: tuple[int, int], grid_size: int) -> str:
        sector_size = max(grid_size // 3, 1)
        r_sector = min(position[0] // sector_size, 2)
        c_sector = min(position[1] // sector_size, 2)
        return f"r{r_sector}_c{c_sector}"

    def _region_key(self, position: tuple[int, int], grid_size: int) -> str:
        # Repair B: optional clue-augmented region key. With clue_in_key=False
        # this is exactly _get_region (baseline). With True, append the latched
        # clue token so distinct clues map to distinct semantic entries.
        base = self._get_region(position, grid_size)
        if self.clue_in_key:
            return base + self._episode_clue
        return base

    def _consolidate_episodic_to_semantic(self):
        region_groups: dict[str, list[EpisodicMemory]] = {}
        for mem in self.episodic:
            gs = self._grid_size if self._grid_size > 0 else 8
            region = self._region_key(mem.position, gs)
            region_groups.setdefault(region, []).append(mem)

        for region, mems in region_groups.items():
            if region in self.semantic:
                existing = self.semantic[region]
                best_mem = min(mems, key=lambda m: m.distance_to_goal)
                if best_mem.distance_to_goal < existing.avg_distance:
                    self.semantic[region] = SemanticMemory(
                        region=region,
                        avg_distance=sum(m.distance_to_goal for m in mems) / len(mems),
                        best_action=best_mem.action_taken,
                        visit_count=existing.visit_count + len(mems),
                    )
                else:
                    existing.visit_count += len(mems)
            else:
                best_mem = min(mems, key=lambda m: m.distance_to_goal)
                self.semantic[region] = SemanticMemory(
                    region=region,
                    avg_distance=sum(m.distance_to_goal for m in mems) / len(mems),
                    best_action=best_mem.action_taken,
                    visit_count=len(mems),
                )

        self.episodic = self.episodic[-3:]

    def store_procedural(
        self,
        start_region: str,
        goal_region: str,
        actions: list[int],
        success: bool,
    ):
        key = f"{start_region}->{goal_region}"
        if key in self.procedural:
            proc = self.procedural[key]
            proc.total_attempts += 1
            if success:
                proc.success_count += 1
                proc.action_sequence = actions
        else:
            self.procedural[key] = ProceduralMemory(
                start_region=start_region,
                goal_region=goal_region,
                action_sequence=actions,
                success_count=1 if success else 0,
                total_attempts=1,
            )
        self.write_count += 1

    def reset_counters(self):
        self.read_count = 0
        self.write_count = 0
        self.last_retrieved_tier = None
        self.last_override_used = False
        self._episode_clue = ""
