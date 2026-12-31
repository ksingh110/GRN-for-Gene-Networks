DEFAULT_LEARNING_RATE = 0.1
DEFAULT_MIN_SHARE = 0.10
DEFAULT_MEMORY = 0.9
DEFAULT_STAGNATION_GENERATIONS = 20
DEFAULT_STAGNATION_MIX = 0.5
DEFAULT_STAGNATION_TOLERANCE = 0.001


class AdaptiveMutationWeights:
    def __init__(
        self,
        move_damage,
        learning_rate=DEFAULT_LEARNING_RATE,
        min_share=DEFAULT_MIN_SHARE,
        start_weights=None,
        memory=DEFAULT_MEMORY,
        stagnation_generations=DEFAULT_STAGNATION_GENERATIONS,
        stagnation_mix=DEFAULT_STAGNATION_MIX,
        stagnation_tolerance=DEFAULT_STAGNATION_TOLERANCE,
    ):
        self.learning_rate = learning_rate
        self.min_share = min_share
        self.memory = memory
        self.stagnation_generations = stagnation_generations
        self.stagnation_mix = stagnation_mix
        self.stagnation_tolerance = stagnation_tolerance

        base = {
            move: 1.0 / damage
            for move, damage in move_damage.items()
        }
        self.prior = _normalize(base)
        if start_weights:
            base = {
                move: start_weights.get(move, weight)
                for move, weight in base.items()
            }
        self.weights = _apply_floor(_normalize(base), self.min_share)
        self.initial_weights = dict(self.weights)

        self.attempts = {move: 0 for move in self.weights}
        self.improvements = {move: 0 for move in self.weights}
        self.total_reward = {move: 0.0 for move in self.weights}
        self.recent_attempts = {move: 0.0 for move in self.weights}
        self.recent_improvements = {move: 0.0 for move in self.weights}
        self.history = []

        self.best_score = float("inf")
        self.generations_since_best = 0
        self.stagnation_resets = 0

        self._pending = []

    def weights_for(self, moves):
        return [
            self.weights.get(move, self.min_share)
            for move in moves
        ]

    def record(self, move, parent_score, child_score):
        if move is None:
            return

        reward = _reward(parent_score, child_score)

        self.attempts[move] = self.attempts.get(move, 0) + 1
        if reward > 0:
            self.improvements[move] = (
                self.improvements.get(move, 0) + 1
            )
        self.total_reward[move] = (
            self.total_reward.get(move, 0.0) + reward
        )

        self._pending.append((move, reward, child_score))

    def update(self, generation_number=None):
        if not self._pending:
            return self.weights

        pending = self._pending
        self._pending = []

        generation_attempts = {move: 0 for move in self.weights}
        generation_improvements = {move: 0 for move in self.weights}
        generation_best = float("inf")

        for move, reward, child_score in pending:
            generation_attempts[move] = generation_attempts.get(move, 0) + 1
            if reward > 0:
                generation_improvements[move] = (
                    generation_improvements.get(move, 0) + 1
                )
            if child_score is not None and child_score < generation_best:
                generation_best = child_score

        for move in self.weights:
            self.recent_attempts[move] = (
                self.memory * self.recent_attempts[move]
                + generation_attempts.get(move, 0)
            )
            self.recent_improvements[move] = (
                self.memory * self.recent_improvements[move]
                + generation_improvements.get(move, 0)
            )

        hit_rate = {
            move: (self.recent_improvements[move] + 1.0)
            / (self.recent_attempts[move] + 5.0)
            for move in self.weights
        }
        mean_rate = sum(hit_rate.values()) / len(hit_rate)
        target = _normalize(
            {
                move: self.prior[move] * hit_rate[move] / mean_rate
                for move in self.weights
            }
        )

        blended = {
            move: (1.0 - self.learning_rate) * weight
            + self.learning_rate * target[move]
            for move, weight in self.weights.items()
        }

        if generation_best < self.best_score * (
            1.0 - self.stagnation_tolerance
        ):
            self.best_score = generation_best
            self.generations_since_best = 0
        else:
            self.generations_since_best += 1

        stagnated = (
            self.generations_since_best >= self.stagnation_generations
        )

        if stagnated:
            uniform = 1.0 / len(blended)
            blended = {
                move: (1.0 - self.stagnation_mix) * weight
                + self.stagnation_mix * uniform
                for move, weight in blended.items()
            }
            self.recent_attempts = {move: 0.0 for move in self.weights}
            self.recent_improvements = {move: 0.0 for move in self.weights}
            self.generations_since_best = 0
            self.stagnation_resets += 1

        self.weights = _apply_floor(
            _normalize(blended),
            self.min_share,
        )

        self.history.append(
            {
                "generation": generation_number,
                "weights": {
                    move: round(weight, 6)
                    for move, weight in self.weights.items()
                },
                "attempts": generation_attempts,
                "improvements": generation_improvements,
                "stagnation_reset": stagnated,
            }
        )

        return self.weights

    def summary(self):
        return {
            "learning_rate": self.learning_rate,
            "min_share": self.min_share,
            "memory": self.memory,
            "stagnation_generations": self.stagnation_generations,
            "stagnation_resets": self.stagnation_resets,
            "initial_weights": {
                move: round(weight, 4)
                for move, weight in self.initial_weights.items()
            },
            "final_weights": {
                move: round(weight, 4)
                for move, weight in self.weights.items()
            },
            "attempts": dict(self.attempts),
            "improvements": dict(self.improvements),
            "mean_reward": {
                move: round(
                    self.total_reward[move] / self.attempts[move],
                    6,
                )
                if self.attempts.get(move)
                else 0.0
                for move in self.attempts
            },
            "generations": self.history,
        }


def build_run_summary(target_pattern, trials, refinements, carryover=False):
    def compact(entry):
        return {
            key: value
            for key, value in entry.items()
            if key != "generations"
        }

    counted = trials if trials else refinements

    moves = []
    for entry in counted:
        for move in entry["final_weights"]:
            if move not in moves:
                moves.append(move)

    aggregate = {
        "mean_final_weights": {
            move: round(
                sum(entry["final_weights"].get(move, 0.0) for entry in counted)
                / len(counted),
                4,
            )
            for move in moves
        }
        if counted
        else {},
        "total_attempts": {
            move: sum(entry["attempts"].get(move, 0) for entry in counted)
            for move in moves
        },
        "total_improvements": {
            move: sum(entry["improvements"].get(move, 0) for entry in counted)
            for move in moves
        },
    }

    return {
        "target_pattern": target_pattern,
        "carryover": carryover,
        "trials_run": len(trials),
        "successes": sum(1 for entry in trials if entry["converged"]),
        "aggregate": aggregate,
        "trials": [compact(entry) for entry in trials],
        "refinements": [compact(entry) for entry in refinements],
    }


def _reward(parent_score, child_score):
    if parent_score is None or child_score is None:
        return 0.0

    if parent_score <= 0 or parent_score == float("inf"):
        return 0.0

    improvement = (parent_score - child_score) / parent_score

    return improvement if improvement > 0 else 0.0


def _normalize(weights):
    total = sum(weights.values())

    if total <= 0:
        equal = 1.0 / len(weights) if weights else 0.0
        return {move: equal for move in weights}

    return {
        move: weight / total
        for move, weight in weights.items()
    }


def _apply_floor(weights, min_share):
    if not weights:
        return weights

    if min_share * len(weights) >= 1.0:
        return _normalize({move: 1.0 for move in weights})

    floored = {
        move: max(weight, min_share)
        for move, weight in weights.items()
    }

    return _normalize(floored)
